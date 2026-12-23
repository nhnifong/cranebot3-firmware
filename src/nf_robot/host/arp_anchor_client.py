import asyncio
import numpy as np
from collections import deque
import threading

from nf_robot.host.component_client import ComponentClient
from nf_robot.common.pose_functions import compose_poses
import nf_robot.common.definitions as model_constants
from nf_robot.generated.nf import telemetry, common
from nf_robot.common.cv_common import *
from nf_robot.common.pose_functions  import *
from nf_robot.common.util import *
import json

# looking for cranebot-anchor-arpeggio-service

"""Host-side client for an "Arpeggio" anchor, the 2nd revision of the Stringman anchor.

Each anchor drives two lines and reports both: the direct line from anchor to marker box,
and the indirect line, which runs through a ceramic eyelet on an adjacent wall. The
reference_length handed to a spool controller decides what length it reports back, and for
the indirect line that is eyelet-to-marker-box, so calibration has to locate the eyelet.

The direct drive BLDC motors report continuous torque, not the pilot's binary tight/slack.
"""

# Where each gantry tag sits on the marker most likely to carry it, for a sighting of a tag the
# configured pole's marker does not have. 'gantry' could also be the ABS pole's box marker, but
# the flat marker is what robots carry now.
UNCONFIGURED_GANTRY_TAG_INV = {
    'gantry': invert_pose(model_constants.gantry_flat_april),
    'slanted_marker': invert_pose(model_constants.slant_marker_april),
}

class ArpeggioAnchorClient(ComponentClient):
    def __init__(self, address, port, anchor_num, datastore, ob, pool, stat, telemetry_env):
        super().__init__(address, port, datastore, ob, pool, stat, telemetry_env)
        self.anchor_num = anchor_num
        self.conn_status = telemetry.ComponentConnStatus(
            is_gripper=False,
            anchor_num=self.anchor_num,
            websocket_status=telemetry.ConnStatus.NOT_DETECTED,
            video_status=telemetry.ConnStatus.NOT_DETECTED,
            gripper_model=telemetry.GripperModel.ARPEGGIO,
        )
        self.anchor_pose = np.zeros((2, 3))
        self.camera_pose = np.zeros((2, 3))
        self.eye_pos = np.zeros(3)
        self.raw_gant_poses = deque(maxlen=24)
        # (capture time, camera-frame pose) of recent gantry tag sightings, kept always
        # rather than only while save_raw is on, for park to servo on one camera's view
        self.recent_raw_gant_poses = deque(maxlen=24)
        self.gantry_pos_sightings = deque(maxlen=100)
        self.gantry_tags_seen = {}  # gantry tag name -> capture time of its latest sighting
        self.gantry_pos_sightings_lock = threading.RLock()
        # per spool, what the observer's monitor_spools has not taken yet: the line records,
        # and the onboard SPOOL_DIAG rows when the anchor is sending them
        self.spool_log_rows = [deque(maxlen=5000), deque(maxlen=5000)]
        self.spool_log_diag = [deque(maxlen=5000), deque(maxlen=5000)]

        self.updatePoseAndEye(
            poseProtoToTuple(self.config.anchors[anchor_num].pose),
            tonp(self.config.anchors[anchor_num].indirect_line.eyelet_pos),
        )

    async def send_config(self):
        anchor_config_vars = self.saved_config_vars()
        if len(anchor_config_vars) > 0:
            await self.websocket.send(json.dumps({'set_config_vars': anchor_config_vars}))

    def updatePoseAndEye(self, pose=None, eye=None):
        """Set the anchor's room pose and eyelet position, and rebuild camera_pose from them."""
        if pose is not None:
            self.anchor_pose = pose
        if eye is not None:
            self.eye_pos = eye
        self.camera_pose = arp_anchor_camera_pose(
            self.anchor_pose, self.config.anchors[self.anchor_num].indirect_line.cam_tilt)

    async def handle_update_from_ws(self, update):
        if 'spool0' in update: # high spool (direct line)
            self.storeSpoolData(0, update['spool0'])
        if 'spool1' in update: # low spool (indirect line)
            self.storeSpoolData(1, update['spool1'])
        for spool_no in (0, 1):
            if f'spool{spool_no}_diag' in update:
                self.spool_log_diag[spool_no].extend(update[f'spool{spool_no}_diag'])

        if len(self.gantry_pos_sightings) > 0:
            with self.gantry_pos_sightings_lock:
                self.ob.send_ui(gantry_sightings=telemetry.GantrySightings(
                    sightings=[common.Vec3(*position) for position in self.gantry_pos_sightings]
                ))
                self.gantry_pos_sightings.clear()

    def storeSpoolData(self, spool_no, data):
        """File one spool's [(time, line_length, line_speed, torque), ...] records."""
        line_number = self.anchor_num * 2 + spool_no
        self.spool_log_rows[spool_no].extend(data)
        self.datastore.anchor_line_record[line_number].insertList(np.array(data))
        self.datastore.anchor_line_record_event.set()

    def _gantry_marker_inv(self, tag):
        """Inverse of the pose of the gantry tag `tag` in the gantry frame.

        The configured pole decides it. A tag the configured marker does not carry means the
        marker was swapped since, and until calibration records the new one this is the best
        guess at where that tag sits.
        """
        if tag == self.ob.pole_geometry.gantry_tag:
            return self.ob.gantry_april_inv
        return UNCONFIGURED_GANTRY_TAG_INV[tag]

    def handle_detections(self, detections, timestamp):
        """File one frame's apriltag detections, called back from the detector pool.

        Every pose arrives relative to this anchor's camera and is composed through
        camera_pose into the room frame before anything else sees it.
        """
        self.stat.pending_frames_in_pool -= 1
        self.stat.detection_count += len(detections)

        for detection in detections:
            name = detection['n']
            self.last_known_centers[name] = detection['center']
            self.last_known_half_extents[name] = detection.get('half_extent')

            if name in CAL_MARKERS:
                # kept raw, for calibration to analyze later
                self.origin_poses[detection['n']].append(detection['p'])

            if name in GANTRY_MARKERS:
                # capture time of the latest sighting of each gantry tag, so calibration can
                # tell which marker this robot is wearing
                self.gantry_tags_seen[name] = timestamp
                pose = np.array(compose_poses([
                    self.camera_pose, # config dependent
                    detection['p'], # the pose obtained just now
                    self._gantry_marker_inv(name), # which marker the gantry has, per pole type
                ]))
                # from the tag to the gantry origin, the cross where the lines meet. Everything
                # downstream of the datastore treats this as the cross, not the tag.
                position = pose[1]
                self.datastore.gantry_pos.insert(np.concatenate([[timestamp], [self.anchor_num], position]))
                self.datastore.gantry_pos_event.set()

                self.last_gantry_frame_coords = detection['p'][1]
                self.recent_raw_gant_poses.append((timestamp, detection['p']))
                with self.gantry_pos_sightings_lock:
                    self.gantry_pos_sightings.append(position)

                if self.save_raw:
                    # capture time included so a consumer can select a window of stillness
                    self.raw_gant_poses.append((timestamp, detection['p']))

            if name in OTHER_MARKERS:
                offset = model_constants.basket_offset_inv if name.endswith('back') else model_constants.basket_offset
                pose = np.array(compose_poses([
                    self.camera_pose,
                    detection['p'],
                    offset, # the named location is out in front of the tag
                ]))
                position = pose.reshape(6)[3:]
                self.ob.update_named_pos(detection['n'], position, timestamp, self.anchor_num)
                # sometimes you forget your gamepad tag
                # if detection['n'] == 'trash':
                #     self.ob.update_named_pos('gamepad', position, timestamp, self.anchor_num)


    def process_frame(self, frame_to_encode):
        return frame_to_encode
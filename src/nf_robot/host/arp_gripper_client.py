import asyncio
import logging
from collections import defaultdict, deque
import numpy as np
from scipy.spatial.transform import Rotation
import json
import cv2
import time
import math

from nf_robot.host.component_client import ComponentClient
from nf_robot.common.pose_functions import compose_poses
import nf_robot.common.definitions as model_constants
from nf_robot.common.util import *
from nf_robot.generated.nf import telemetry, common
from nf_robot.common.cv_common import SF_TARGET_SHAPE, OTHER_MARKERS, CAL_MARKERS
from nf_robot.robot.component_server import stream_modes
from nf_robot.host import swing

logger = logging.getLogger(__name__)

"""Host-side client for "Arpeggio", the 2nd revision of the Stringman gripper.

A wrist instead of a winch, smart servos that report exact finger and wrist angles, and a
wide angle camera aimed 1m below the gripper. It sends no line records; grip sensor
messages are the heartbeat instead. Gripper and gantry are one model whose origins are
57cm apart, related by a chain of poses from the gantry tags through the wrist rotation.
"""

R_imu_to_cam = np.array([
    [1, 0,  0],
    [0,  -1, 0],
    [0,  0,  1]
])

def rotate_vector(vec, rad):
    """Rotates a 2D vector [x, y] by a given angle in radians."""
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    return np.array([
        vec[0] * cos_a - vec[1] * sin_a,
        vec[0] * sin_a + vec[1] * cos_a
    ])

# Finger angles, in the (-90, 90) range the gripper clamps commands to: -90 is fully
# open. OPEN is open enough to clear the camera's view and to drop a payload; CLOSED is
# the far end, where a close has run out of travel without finding anything.
OPEN = -30
CLOSED = 90
# (seconds) a rangefinder reading older than this is not evidence of where we are now.
RANGE_MAX_AGE_S = 1.0

# How long a route/cal tag sighting stays usable: a full-scan interval plus detection
# latency, so a run of frames that miss the tag doesn't blank its pose.
ROUTE_TAG_MAX_AGE_S = 0.6
# ~8s of sightings at a 30Hz detection rate, the longest window any caller asks for
ROUTE_TAG_HISTORY = 240
# Two minutes of the gripper's 100Hz IMU loop, which is far longer than the pole
# measurement's swing-and-decay run needs.
RAW_GYRO_HISTORY = 12000

# The camera's two modes, by the names the gripper knows them by. Resolution, bitrate and
# framerate live in the robot side's stream_modes table, where they have to be: they are
# only meaningful next to a measured dts_zero_offset. Imported from component_server
# rather than gripper_arp_server, which pulls in i2c and servo libraries at import.
CONTROL_STREAM_MODE = 'gripper_control'
CAPTURE_STREAM_MODE = 'gripper_capture'
# (width, height) capture mode delivers, so a caller can tell which mode a frame came from
CAPTURE_RESOLUTION_SIZE = (stream_modes[CAPTURE_STREAM_MODE].width,
                           stream_modes[CAPTURE_STREAM_MODE].height)


# (s) the longest a reset_wrist or untwist command keeps the wrist moving on its own
WRIST_REPOSITION_S = 15.0


class ArpeggioGripperClient(ComponentClient):
    def __init__(self, address, port, datastore, ob, pool, stat, pe, local_telemetry):
        super().__init__(address, port, datastore, ob, pool, stat, local_telemetry)
        self.conn_status = telemetry.ComponentConnStatus(
            is_gripper=True,
            websocket_status=telemetry.ConnStatus.NOT_DETECTED,
            video_status=telemetry.ConnStatus.NOT_DETECTED,
            gripper_model=telemetry.GripperModel.ARPEGGIO,
        )
        self.anchor_num = None
        self.pe = pe
        # tag name -> (capture timestamp, (rotvec, position)) relative to the gripper
        # camera, oldest first. Each detection is appended once, so a window read out of
        # here counts each sighting once.
        self.route_tag_samples = defaultdict(lambda: deque(maxlen=ROUTE_TAG_HISTORY))
        self.gripper_swing_model = np.zeros((2,2))
        self.swing_model_ts = time.time()
        # the pole this robot has. send_config tells the gripper the same length so both
        # ends fit and project the swing at one frequency
        self.pendulum = swing.pendulum_for(self.config)
        self.finger_contact_calibration_complete = asyncio.Event()
        # the gripper streams this with every sensor update; the event exists so a
        # query_angle_from_vertical can wait for one that landed after it asked
        self.angle_from_vertical_received = asyncio.Event()
        self.last_angle_from_vertical = None
        self.angle_from_vertical_ts = 0.0
        # accelerometer x/y in the gripper body frame, streamed by grippers new enough to
        # send it; None from older firmware. See pole_straighten_direction.
        self.last_tilt_accel_xy = None
        self.tilt_accel_ts = 0.0
        # grip force set point last reported by the gripper. Kept because it is one of the
        # three state inputs the visual servoing model takes, and unlike the range and the
        # finger angle it has no home in the datastore.
        self.last_target_force = 0.0
        
        # (time, gyro x, gyro y) samples, only while record_raw_gyro has the gripper
        # sending them. Bounded so a recording nobody stops cannot grow without end.
        self.raw_gyro = deque(maxlen=RAW_GYRO_HISTORY)

        # integrated drift from swing cancellation, which compute_swing_correction
        # subtracts back out so the platform holds its place
        self._swing_position_offset = np.zeros(2)
        self._last_future_time = 0

        # When something other than the observer's marker yaw hold last turned the wrist, and
        # until when a reset or untwist it sent keeps the wrist busy. See send_commands.
        self.last_wrist_command_t = 0.0
        self.wrist_busy_until = 0.0

        # look_towards_vector's controller
        self.smoothed_error = 0.0
        self.ema_alpha = 0.3
        self.deadband = 0.02  # radians, ~1.1 degrees
        self.p_gain = 2.0

    async def send_commands(self, update, wrist_hold=False):
        """Send an update to the gripper, noting any wrist command in it.

        The observer's marker yaw hold turns the wrist only while nothing else is, so every
        other wrist command is timestamped here for it to stand aside for. A zero wrist speed
        does not count: teleop sends one whenever the stick is centered, and it turns
        nothing. The hold's own commands pass wrist_hold=True.
        """
        if not wrist_hold:
            turning = ('set_wrist_angle' in update or 'reset_wrist' in update or 'untwist' in update
                       or update.get('set_wrist_speed', 0) not in (0, None))
            if turning:
                self.last_wrist_command_t = time.monotonic()
            if 'reset_wrist' in update or 'untwist' in update:
                self.wrist_busy_until = time.monotonic() + WRIST_REPOSITION_S
        return await super().send_commands(update)

    async def handle_update_from_ws(self, update):
        if 'st' in update:
            self.swing_model_ts = float(update['st'])

        if 'sm' in update:
            self.gripper_swing_model = np.array(update['sm'])

        if 'gyro_record' in update:
            self.raw_gyro.extend(update['gyro_record'])
            
        if 'grip_sensors' in update:
            gs = update['grip_sensors']
            timestamp = gs['time']

            # rotation of gripper as quaternion. not present if IMU not installed.
            if 'quat' in gs:
                self.datastore.imu_quat.insert(np.concatenate([np.array([timestamp], dtype=float), gs['quat']]))

            distance_measurement = self.datastore.range_record.getLast()[1]
            if 'range' in gs:
                distance_measurement = float(gs['range'])
                self.datastore.range_record.insert([timestamp, distance_measurement])

            if 'raw_accel' in gs:
                logger.debug(f"raw_accel: {gs['raw_accel']}")

            if 'vel_from_imu' in gs:
                self.vel_from_imu = np.array(gs['vel_from_imu'])

            target_force = 0
            if 'dforce' in gs:
                target_force = float(gs['dforce'])
            self.last_target_force = target_force

            # (-90, 90), not the true angle; -90 is open
            finger_angle = float(gs['fing_a'])

            # finger pad pressure, inverted: 3.3V is no pressure, lower is more
            voltage = float(gs['fing_v'])

            # degrees from the servo's zero point, possibly past a full revolution. Zero is
            # where the wire is least twisted; how it aligns with the gantry or the room
            # comes out of calibration.
            wrist_angle = float(gs['wrist_a'])
            
            self.datastore.winch_line_record.insert([timestamp, wrist_angle, 0])
            self.datastore.finger.insert([timestamp, finger_angle, voltage])
            
            self.ob.send_ui(grip_sensors=telemetry.GripperSensors(
                range = distance_measurement,
                angle = finger_angle,
                pressure = voltage,
                wrist = wrist_angle,
                target_force = target_force,
            ))

        if 'finger_contact_calibration_complete' in update:
            self.finger_contact_calibration_complete.set()

        if 'angle_from_vertical' in update:
            self.last_angle_from_vertical = float(update['angle_from_vertical'])
            self.angle_from_vertical_ts = time.time()
            self.angle_from_vertical_received.set()

        if 'tilt_accel_xy' in update:
            self.last_tilt_accel_xy = np.array(update['tilt_accel_xy'], dtype=float)
            self.tilt_accel_ts = time.time()

    async def query_angle_from_vertical(self, timeout=2.0):
        """Degrees the pole is tilted from vertical, from the accelerometer, or None if
        the gripper does not reply within `timeout`."""
        self.angle_from_vertical_received.clear()
        await self.send_commands({'query_angle_from_vertical': None})
        try:
            await asyncio.wait_for(self.angle_from_vertical_received.wait(), timeout)
        except asyncio.TimeoutError:
            logger.warning('Timed out waiting for angle_from_vertical reply from gripper')
            return None
        return self.last_angle_from_vertical

    async def record_raw_gyro(self, enabled):
        """Turn the gripper's raw gyro stream on or off.

        Enabling drops whatever the last recording left, on both ends, so a caller reads
        only what its own run produced.
        """
        if enabled:
            self.raw_gyro.clear()
        await self.send_commands({'record_gyro': enabled})

    def collect_raw_gyro(self):
        """Everything recorded so far as (n, 3) of (time, gyro x, gyro y), oldest first."""
        return np.array(self.raw_gyro, dtype=float) if self.raw_gyro else np.zeros((0, 3))

    def compute_swing_correction(self, future_time):
        """Room-frame gantry velocity that will cancel the gripper's swing at future_time.

        The model is projected forward to future_time rather than used as-is, which is
        what compensates for control latency.
        """
        sm = self.gripper_swing_model
        st = self.swing_model_ts
        if sm is None or st is None:
            return None

        raw_vel = self.pendulum.cancel_velocity(sm, future_time - st)

        dt = future_time - self._last_future_time
        self._last_future_time = future_time
        vel, self._swing_position_offset = swing.integrate_centering(
            raw_vel, self._swing_position_offset, dt)

        wrist = self.datastore.winch_line_record.getLast()[1]
        imu_to_room_z = (wrist / 180 * np.pi + self.config.gripper.frame_room_spin - np.pi/2
                         - self.marker_yaw())
        return rotate_vector(vel, -imu_to_room_z)

    def handle_detections(self, detections, timestamp):
        """File one frame's tag detections, called back from the detector pool."""
        self.stat.pending_frames_in_pool -= 1
        self.stat.detection_count += len(detections)

        for detection in detections:
            name = detection['n']
            self.last_known_centers[name] = detection['center']
            self.last_known_half_extents[name] = detection.get('half_extent')

            if name in OTHER_MARKERS or name in CAL_MARKERS:
                # poses stay in the raw (unstabilized, tilted) camera optical frame, with
                # their capture time; readers apply their own staleness bound. CAL_MARKERS
                # are here for the gripper card survey.
                self.route_tag_samples[name].append((timestamp, detection['p']))

    def get_route_tag_pose(self, name, max_age_s=ROUTE_TAG_MAX_AGE_S):
        """Latest (rotvec, position) of a route-point or calibration tag relative to the
        gripper camera, or None if it has not been seen within max_age_s.

        Ages run from the frame's capture time, so they include streaming and detection
        latency, not just the gap since the last sighting.
        """
        samples = self.route_tag_samples.get(name)
        if not samples:
            return None
        seen_at, pose = samples[-1]
        if time.time() - seen_at > max_age_s:
            return None
        return pose

    def get_route_tag_samples(self, name, since=None, max_age_s=None):
        """Buffered (capture timestamp, pose) sightings of a tag, oldest first, bounded by
        since / max_age_s.

        Copies the deque before filtering: detections are appended from a pool callback
        thread.
        """
        samples = list(self.route_tag_samples.get(name, ()))
        if since is not None:
            samples = [s for s in samples if s[0] >= since]
        if max_age_s is not None:
            cutoff = time.time() - max_age_s
            samples = [s for s in samples if s[0] >= cutoff]
        return samples

    async def send_config(self):
        """Push host-side settings on every connect, before the gripper is used.

        The gripper boots with a default pole length, so a robot wearing the other pole
        fits its swing model at the wrong frequency until this arrives. Saved overrides go
        last so a value set with savevar wins over the host's own.
        """
        await self.websocket.send(json.dumps({'set_config_vars': {
            'POLE_LENGTH': self.pendulum.length,
            **self.saved_config_vars(),
        }}))

    def get_gripper_rvec(self, timestamp=None):
        """Tilt of the gripper in its own frame, wrist rotation excluded. timestamp reads
        it at that moment instead of now."""
        dt = 0.0 if timestamp is None else timestamp - self.swing_model_ts
        return self.pendulum.tilt(self.gripper_swing_model, dt)

    def get_swing_amplitude(self):
        """Angular amplitude of the swing in radians, 0.0 if there is none (or no IMU)."""
        return self.pendulum.amplitude(self.gripper_swing_model)

    async def use_capture_stream(self):
        """Switch the gripper camera to stills-capture mode: higher res, lower fps.

        For the synthetic dataset's plates, which want detail and don't care about
        latency. The low framerate comes with the mode - a pi zero 2w cannot encode this
        resolution at streaming rates - and the captures hold still at each stop anyway.
        Both modes share a sensor mode, so the field of view is unchanged and captures
        stay geometrically comparable to the control stream.

        Costs a stream restart, so frames stop for a second or two. Re-selecting the
        running mode is a no-op, and the mode holds until something asks for the control
        stream back.
        """
        await self.send_commands({'set_config_vars': {'STREAM_MODE': CAPTURE_STREAM_MODE}})

    async def restore_default_stream(self):
        """Put the camera back to the control stream."""
        await self.send_commands({'set_config_vars': {'STREAM_MODE': CONTROL_STREAM_MODE}})

    def get_spin(self, debug=False, timestamp=None):
        # Rotation of the gripper camera relative to the room, in radians. timestamp picks
        # the wrist reading nearest that capture time, for measurements made after the fact.
        if timestamp is None:
            wrist = self.datastore.winch_line_record.getLast()[1]
        else:
            wrist = self.datastore.winch_line_record.getClosest(timestamp)[1]
        roomspin = wrist / 180 * np.pi
        if not self.calibrating_room_spin and self.config.gripper.frame_room_spin is not None:
            # undo the rotation that the room would appear to have at the wrist's 540 position
            extra = self.config.gripper.frame_room_spin - np.pi
            if debug:
                print(f'gripper spin should be wrist {roomspin} plus extra spin from config {extra}')
            # the slanted marker's bar turns the whole gripper with it, counterclockwise
            # against this clockwise bearing
            roomspin = roomspin + extra - self.marker_yaw()
        return roomspin

    def marker_yaw(self):
        """How far the gantry marker has turned the gripper from where frame_room_spin was
        measured, in radians counterclockwise: the position estimator's marker_yaw on the
        slanted marker, zero on any other, which does not turn.

        It comes from where the gantry is now, so a heading read for an older timestamp
        takes the present twist. That is a small error: the twist changes slowly across
        the room."""
        yaw = getattr(self.pe, 'marker_yaw', None)
        return yaw if isinstance(yaw, float) else 0.0

    def unrolled_wrist_angle_for_spin(self, spin):
        """The wrist angle in degrees, 0 to 1080 unclamped, at which get_spin would read `spin`:
        wrist_angle_for_spin without folding into a single turn, so a spin read off the wrist
        maps back to the turn it was read in."""
        spin = spin - (self.config.gripper.frame_room_spin - np.pi) + self.marker_yaw()
        return float(np.degrees(spin))

    def wrist_angle_for_spin(self, spin):
        """The wrist angle in degrees that would leave the camera at this room heading.

        The inverse of get_spin, and kept beside it because the offset applied there is the
        one undone here. Answers within a single turn; three wrist angles face the same way
        and picking between them is the caller's business.
        """
        if not self.calibrating_room_spin and self.config.gripper.frame_room_spin is not None:
            spin = spin - (self.config.gripper.frame_room_spin - np.pi) + self.marker_yaw()
        return float(np.degrees(spin) % 360.0)

    def pole_straighten_direction(self, max_age=1.0):
        """Room-frame XY unit vector to move the gantry along to straighten a leaning pole,
        or None without a fresh accelerometer reading (or with no lean to speak of).

        The gantry is a pivot with the gripper hanging below it, so the move is the way that
        brings the gantry back over the gripper. The accelerometer's horizontal part, turned
        from the body frame into the room by the heading alone (the lean itself is small, and
        is what is being measured), points along the lean as the IMU is mounted - found on
        the robot, where moving along it made the lean worse - so the move is against it.
        """
        if self.last_tilt_accel_xy is None or time.time() - self.tilt_accel_ts > max_age:
            return None
        horizontal = np.array([*self.last_tilt_accel_xy, 0.0])
        if np.linalg.norm(horizontal) < 1e-3:
            return None
        room = Rotation.from_rotvec([0.0, 0.0, -self.get_spin()]).apply(horizontal)[:2]
        return -room / np.linalg.norm(room)

    def gripper_body_room_rotation(self, timestamp=None):
        """Rotation taking a vector in the z-up gripper body frame (pole down -z, x/y horizontal)
        to the room frame: the room heading from get_spin() composed with the swing tilt from
        get_gripper_rvec(). timestamp evaluates both at that moment instead of now.

        get_spin() is a clockwise bearing, so gripper->room is a rotation by -spin."""
        R_heading = Rotation.from_rotvec([0.0, 0.0, -self.get_spin(timestamp=timestamp)])
        R_tilt = Rotation.from_rotvec(self.get_gripper_rvec(timestamp))
        return R_heading * R_tilt

    def measure_gantry_minus_card(self, pose_cam, timestamp=None):
        """Room-frame (gantry_position - card_position), from a calibration card's pose in
        the raw camera optical frame as stored in route_tag_samples.

        The gantry's absolute room position cancels, so this needs only the body
        orientation and the observed pose; the caller adds the card's known room position
        to recover where the gantry is.

        Frame chain:
        * model_constants.gripper_camera places the card in the CAD 'gripper frame' (y-up:
          grommet at +y, optical axis looking down -y).
        * Rx(90 deg) re-expresses that in the z-up body frame the rest of the system uses.
        * the gantry sits the configured pole offset up the +z body axis from the gripper
          origin.
        * gripper_body_room_rotation() rotates the body frame into the room.

        Pass timestamp (the pose's capture time) when working from a buffered sample: the
        body orientation that belongs with the card pose is the one from when the frame
        was taken, not whatever the gripper is doing now.
        """
        # card position in the CAD y-up gripper frame
        card_in_gripper = compose_poses([model_constants.gripper_camera, pose_cam])[1]
        # re-express in the z-up body frame, then measure relative to the gantry (pole up +z)
        y_up_to_z_up = Rotation.from_euler('x', 90, degrees=True)
        card_in_body = y_up_to_z_up.apply(card_in_gripper) - self.ob.pole
        # rotate the card-relative-to-gantry vector into the room, then negate for gantry-card
        card_minus_gantry_room = self.gripper_body_room_rotation(timestamp).apply(card_in_body)
        return -card_minus_gantry_room

    def look_towards_vector(self, vec2):
        """Turn the wrist to face along the room-space XY vector [x, y].

        Spin runs 0 to 6*pi (nose at +Y is spin % 2pi == 0), so three wrist angles face
        the same way. The choice between them is what keeps the cable from winding up
        against either limit.
        """
        target_angle_base = math.atan2(vec2[0], vec2[1]) # (-pi, pi]
        current_spin = self.get_spin()

        norm_target = target_angle_base % (2 * math.pi)
        candidates = [norm_target, norm_target + 2 * math.pi, norm_target + 4 * math.pi]

        lower_bound = 0.5 * math.pi
        upper_bound = 5.5 * math.pi
        center_point = 3 * math.pi

        # near either limit, take a candidate that moves back toward the center even if a
        # closer one exists; otherwise just the closest
        if current_spin < lower_bound:
            target = min([c for c in candidates if c > current_spin] or [candidates[-1]])
        elif current_spin > upper_bound:
            target = max([c for c in candidates if c < current_spin] or [candidates[0]])
        else:
            target = min(candidates, key=lambda c: abs(c - current_spin))

        raw_error = target - current_spin

        if abs(raw_error) < self.deadband:
            raw_error = 0.0

        self.smoothed_error = (self.ema_alpha * raw_error) + (1.0 - self.ema_alpha) * self.smoothed_error

        wrist_speed_deg = self.smoothed_error * self.p_gain * (180.0 / math.pi)

        wrist_speed = clamp(wrist_speed_deg, -120, 120)
        asyncio.create_task(self.send_commands({'set_wrist_speed': wrist_speed}))

    def process_frame(self, frame_to_encode):
        # Downscale only; the image is deliberately left unstabilized and unrotated. The
        # network's action space is then relative to the gripper image whatever
        # perspective the operator drives with: +Y means up in this frame.
        input_shape = (frame_to_encode.shape[1], frame_to_encode.shape[0])
        if input_shape != SF_TARGET_SHAPE:
            temp_image = cv2.resize(frame_to_encode, SF_TARGET_SHAPE, interpolation=cv2.INTER_AREA)
        else:
            temp_image = frame_to_encode
        return temp_image
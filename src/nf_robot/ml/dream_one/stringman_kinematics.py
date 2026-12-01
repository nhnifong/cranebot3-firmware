"""
Stringman as Dream-1 reads it: one right arm whose hand is the arp gripper's tool center point,
and a parked left arm. Shared by the live adapter (stringman_adapter.py) and the dataset
conversion for fine-tuning (dream_dataset.py), so a fine-tuned model sees at run time exactly
the poses it trained on.

Frames:
- Room: Stringman's own, z up, floor at z=0.
- Base: what Dream calls the arm's base frame, x forward into the workspace, y to the arm's
  left, z up. Placed on the floor under the overhead camera (anchor_camera_0), x along that
  camera's view projected onto the floor, so "forward" for the model is the way the overhead
  camera looks.
- TCP: the midpoint between the closed fingertips. z the way the fingers point (down), x along
  the line the fingers close on, y = z cross x. eef_rot6 is that frame's x then y axis in the
  base frame, the rotation matrix's first two columns.
"""

import math
from dataclasses import dataclass

import numpy as np

# Kept to numpy at import, so the Dream upload can read FINETUNE_EMBODIMENT from a venv of its own:
# Dream's dataset tools need av>=17, which lerobot's pin (av<16) keeps out of the repo's venv.

# --- The tool center point, measured on the arp gripper and confirmed by its owner, 2026-11-30 ---
# Metres from gripper_pose.position (the gripper origin, the bottom of the pole) straight down
# to the midpoint between the closed fingertips, with the gripper hanging straight.
TCP_BELOW_GRIPPER_POSE_M = 0.08255
# The line the fingers close along, as an angle in the gripper frame (z up, +y toward the nose,
# the camera side; +x toward the gripper's right). The arp fingers close ear to ear, along +x.
# Keep it fixed: the model reads the opposite end of the line as the hand turned half a turn.
JAW_ANGLE_IN_GRIPPER_FRAME_RAD = 0.0
# The fingers point straight down (room -z) when the gripper hangs free.

# --- Gripper opening: GripperSensors.angle runs from full open (-90) to full closed (90),
# confirmed by the robot's owner 2026-11-30 ---
FINGER_OPEN_DEG = -90.0
FINGER_CLOSED_DEG = 90.0

# --- The parked left arm, in its own base frame ---
LEFT_PARKED_XYZ = (0.25, 0.0, 0.15)
LEFT_PARKED_ROT6 = (0.0, 1.0, 0.0, 0.0, 0.0, 1.0)  # hand pointing straight forward
LEFT_PARKED_GRIP = 1.0

# The fine-tuning body. Dream trains end-effector poses only on a two-arm body naming these six
# parts at these widths, in both state and action.
EEF_PARTS = (
    ("right_eef_xyz", 3), ("right_eef_rot6", 6), ("right_grip", 1),
    ("left_eef_xyz", 3), ("left_eef_rot6", 6), ("left_grip", 1),
)


def _spans(parts):
    spans, start = {}, 0
    for name, width in parts:
        spans[name] = [start, start + width]
        start += width
    return spans


EEF_SPANS = _spans(EEF_PARTS)
EEF_WIDTH = sum(width for _, width in EEF_PARTS)
EEF_NAMES = [f"{name}_{i}" for name, width in EEF_PARTS for i in range(width)]

# Camera roles of the fine-tuning body -> the dataset's video keys. Role names are settled when
# the body is registered (add_embodiment), not in the dataset. anchor_camera_1 is not a wrist
# camera, but Dream's docs do not say whether a fine-tune matches roles to the base model's
# camera slots by name or by order: under the base model's own names, in its own order, it
# reuses a pretrained slot either way, where a new name might get none.
FINETUNE_VIDEO = {
    "overhead": "observation.images.anchor_camera_0",
    "wrist_l": "observation.images.anchor_camera_1",
    "wrist_r": "observation.images.gripper_camera",
}
FINETUNE_EMBODIMENT = {
    "state": EEF_SPANS,
    "action": EEF_SPANS,
    "video": FINETUNE_VIDEO,
    "head_camera": "overhead",
}


def wrap(angle):
    """Wraps an angle in radians into [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass
class BaseFrame:
    """The virtual arm's base frame, placed in the room: origin on the floor, x forward at yaw."""
    origin: np.ndarray  # room-frame position of the origin, metres
    yaw: float          # radians, room heading of the base frame's +x

    @classmethod
    def from_overhead_anchor(cls, anchor_pose):
        """On the floor under the overhead anchor's camera, x along its view.

        @param anchor_pose (rotvec, position) of the anchor carrying anchor_camera_0, as the
            observer's AnchorPoses telemetry and the datasets' anchor_poses feature hold it.
        """
        import cv2
        from nf_robot.common.pose_functions import arp_anchor_camera_pose
        # The default tilt: datasets do not all record it, and it pitches the camera without
        # turning its heading.
        cam_rvec, cam_pos = arp_anchor_camera_pose(
            (np.asarray(anchor_pose[0], dtype=float), np.asarray(anchor_pose[1], dtype=float)))
        R, _ = cv2.Rodrigues(np.asarray(cam_rvec, dtype=float))
        view = R @ np.array([0.0, 0.0, 1.0])  # the optical axis
        return cls(origin=np.array([cam_pos[0], cam_pos[1], 0.0]), yaw=float(math.atan2(view[1], view[0])))

    def to_base(self, p_room):
        """Room-frame point(s) [..., 3] to base-frame point(s)."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        d = np.asarray(p_room, dtype=float) - self.origin
        return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]], axis=-1)

    def to_room(self, p_base):
        """Base-frame point(s) [..., 3] to room-frame point(s)."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        p = np.asarray(p_base, dtype=float)
        return self.origin + np.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1], p[..., 2]],
                                      axis=-1)


def rot6_from_heading(heading):
    """TCP rotation(s) for a gripper hanging straight down with its jaw line at this heading.

    @param heading Radians in the frame the rotation is wanted in; a scalar or an array.
    @return [..., 6]: [r00, r10, r20, r01, r11, r21].
    """
    c, s = np.cos(heading), np.sin(heading)
    z = np.zeros_like(c)
    return np.stack([c, s, z, s, -c, z], axis=-1)


def heading_from_rot6(rot6):
    """Jaw-line heading of a TCP rotation, or None when the jaw line is near vertical."""
    x = np.asarray(rot6[:3], dtype=float)
    if math.hypot(x[0], x[1]) < 0.3:
        return None
    return math.atan2(x[1], x[0])


# The gripper frame's +x is (cos spin, -sin spin) in the room (observer._handle_movement rotates
# gripper-frame directions into the room by -spin), so a jaw line at angle a in the gripper
# frame has room heading a - spin.
def jaw_heading_room(spin):
    return wrap(JAW_ANGLE_IN_GRIPPER_FRAME_RAD - np.asarray(spin, dtype=float))


def spin_for_jaw_heading(heading_room):
    return wrap(JAW_ANGLE_IN_GRIPPER_FRAME_RAD - heading_room)


def grip_from_finger(finger_deg):
    """Finger angle(s) to Dream's grip, 0 closed to 1 open."""
    g = (np.asarray(finger_deg, dtype=float) - FINGER_CLOSED_DEG) / (FINGER_OPEN_DEG - FINGER_CLOSED_DEG)
    return np.clip(g, 0.0, 1.0)


TCP_OFFSET = np.array([0.0, 0.0, -TCP_BELOW_GRIPPER_POSE_M])


def tcp_pose(frame: BaseFrame, gripper_pos, spin, finger_deg):
    """Stringman's hand as Dream reads it, from telemetry or recorded state.

    Works on one sample or on arrays of them.

    @param gripper_pos [..., 3] room-frame gripper_pose.position.
    @param spin [...] the gripper camera's rotation relative to the room, radians.
    @param finger_deg [...] GripperSensors.angle.
    @return (xyz [..., 3], rot6 [..., 6], grip [...]) in the base frame.
    """
    xyz = frame.to_base(np.asarray(gripper_pos, dtype=float) + TCP_OFFSET)
    rot6 = rot6_from_heading(wrap(jaw_heading_room(spin) - frame.yaw))
    return xyz, rot6, grip_from_finger(finger_deg)


def parked_left():
    """The left arm's pose and grip, as (xyz, rot6, grip)."""
    return np.array(LEFT_PARKED_XYZ), np.array(LEFT_PARKED_ROT6), LEFT_PARKED_GRIP

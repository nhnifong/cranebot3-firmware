import numpy as np
from math import pi, sqrt
from typing import NamedTuple

from nf_robot.generated.nf import common

# data obtained manually from onshape
# poses are specified as tuples of (rvec, tvec) # ROTATION IS FIRST
# distances are in meters
# rotation vectors are Rodrigues

# rotation and translation vectors of the gripper camera (the frame of reference used in marker detection) in the gripper reference frame
# The camera is not pointed straight down: it sits ~2.7cm toward the front (-z, the nose side) of the
# CAD origin (~4cm from the hang centerline at the grommet) and is tilted 9.06 deg back toward center.
# That tilt is a rotation about the gripper x axis, the same axis as the pi/2 that maps the optical
# axis to straight-down, so it adds to that term. Tilting the optical axis from -y toward +z (center)
# is a negative x rotation, hence pi/2 minus the tilt.
gripper_camera = (np.array([pi/2 - np.radians(9.06),0,0], dtype=float), np.array([0,0.006,-0.027], dtype=float))

# rotation and translation vectors of the gripper IMU in the gripper reference frame
# the BNO085 is mounted in the gripper with it's y axis up, x axis out of the grippers right ear, and X axis pointing out of the back of it's head.
# to translate it into the reference frame of the gripper
hpi = sqrt(2*pi**2)/2 # half hypoteneuse of a right triangle with legs=pi
gripper_imu = (np.array([0., -hpi, -hpi], dtype=float), np.array([0.022, 0.03, 0.029], dtype=float))
# gripper_imu = (np.array([pi/2, 0, 0], dtype=float), np.array([0, 0, 0], dtype=float))

# position of the gripper grommet point in the reference frame of the gripper. rotation is irrelevant
gripper_grommet = (np.array([0,0,0], dtype=float), np.array([0,0.115,0.013], dtype=float))

# position of the gripper center of gravity in the gripper reference frame. rotation is irrelevant
gripper_cog = (np.array([0,0,0], dtype=float), np.array([0,0.055,0.011], dtype=float))

# Effective length of pole based on measured swing with 'polecal'
pole_length_abs500 = 0.4526
pole_length_carbon400 = 0.4389
pole_length_carbon270 = pole_length_carbon400 - 0.13

# distance between gantry origin (where lines meet) and gripper origin
pole_offset_abs500 = 0.5334
pole_offset_carbon400 = 0.5757
pole_offset_carbon270 = pole_offset_carbon400 - 0.13

# How far the gripper's laser rangefinder sits below the gripper origin, in meters. From CAD it
# is 2.3 mm above it, hence negative, and 50.125 mm behind it, which only matters when the
# gripper tilts. Rangefinder height above the floor = gantry z - pole offset - laser_offset.
laser_offset = -0.0023

# position of the anchor grommet point in the reference frame of the anchor. rotation is irrelevant
anchor_grommet = (np.array([0,0,0], dtype=float), np.array([0.018,-0.033,-0.035], dtype=float))

# Which entries of the position estimator's anchor points sit on an anchor itself, the rest
# being the passive eyelets each anchor's indirect line runs through. The cameras are on the
# anchors, so this is also which ends of the room can see anything. Ordering follows
# AsyncObserver.save_poses_arp.
ANCHOR_MOUNTED_POINTS = (0, 2)

# position in the anchor model where the two walls and top surface meet. rotation is irrelevant
anchor_wall_corner = (np.array([0,0,0], dtype=float), np.array([0.005978, 0.089425, 0.042], dtype=float))

# rotation and translation vectors of the 'gantry' april tag in the gantry reference frame.
# the point where the lines meet is the gantry's origin.
# gantry_april = (np.array([0,pi/2,0], dtype=float), np.array([0.055,0,0.105], dtype=float))
gantry_april = (np.array([pi/2,0,0], dtype=float), np.array([0, -0.065, -0.055], dtype=float))
# flat marker
# tag center is 85.1875 mm below the cross where the lines meet, from CAD
gantry_flat_april = (np.array([pi/2,0,0], dtype=float), np.array([0, -0.007, -0.0851875], dtype=float))
# Slanted marker: the same tag on both faces of a 14 mm card, under a hang bar that crosses the
# card at 45 degrees. The card is symmetric under a half turn about the pole, so this one pose
# serves for whichever face a camera sees, and both give the same gantry origin.
slant_marker_april = (np.array([pi/2,0,0], dtype=float), np.array([0, -0.007, -0.090], dtype=float))

# position of a carabiner attachment point in the frame of reference of the slant marker of the same side.
# The two carabiners of a pair sit 9 mm apart in curved channels through the end of the bar; this
# is the point between them. In the gantry frame it is (-38.8, -38.8, +0.6) mm: on the bar's
# diagonal, 54.85 mm out from the pole axis.
slant_marker_attachment = (np.array([0,0,0], dtype=float), np.array([-0.038807, 0.090639, 0.031787], dtype=float))
# how far each end's attachment point sits from the pole axis, horizontally
# (the tag frame is turned a quarter turn about x from the gantry frame: tag y is gantry z and
# tag z is gantry -y. Written out because pose_functions imports this module.)
_attach = slant_marker_attachment[1]
slant_bar_radius = float(np.hypot(_attach[0] + slant_marker_april[1][0], -_attach[2] + slant_marker_april[1][1]))

# position in front of a basket marker where objects should be dropped
basket_offset = (np.array([0,0,0], dtype=float), np.array([0,0,0.20], dtype=float))
basket_offset_inv = (np.array([0,0,0], dtype=float), np.array([0,0,-0.202], dtype=float))

assumed_full_line_length = 7.5 # meters

# damiao spool
damiao_empty_spool_diameter = 72.0
damiao_full_spool_diameter_fishing_line = 73.1
damiao_full_spool_diameter_power_line = 86.1

# How much line anchor_arp_eval.py winds onto each spool, by the winding name server.conf records,
# as (lower spool m, upper spool m). The lower (indirect) line takes more because it routes out
# around the eyelet. A power line, when fitted, is always on the upper spool.
winding_lengths = {
    'short':  (15.0, 7.5),
    'medium': (18.5, 10.0),
    'long':   (20.0, 12.0),
}
# what anchor_arp_eval winds on a new anchor. Not what a server.conf without a winding field
# means: those anchors were all built before the field existed, and were short-wound.
default_winding = 'medium'

# The state each anchor spool is built to, as (line on a full spool in m, the diameter the spool
# reaches with that much on it in mm). SpiralCalculator ramps the diameter from
# damiao_empty_spool_diameter up to full_diameter across full_length, so both numbers have to
# describe the same spool: get full_length wrong and the reported diameter is right for the wrong
# point on the spiral, which biases length-per-revolution at every angle.
#
# Power line is much thicker than fishing line, so its pile grows far faster and it is the entry
# that really moves between windings.
#
#   (winding, spool, line type) -> (full_length_m, full_diameter_mm)
damiao_spool_geometry = {
    # Short winding keeps the values every already-calibrated robot was built against. The low
    # spool carries 15 m but has always been modeled at 7.5; correcting that would shift the
    # indirect line on every short-wound robot, so it is left alone here.
    ('short', 'high', 'fishing'): (assumed_full_line_length, damiao_full_spool_diameter_fishing_line),
    ('short', 'high', 'power'):   (assumed_full_line_length, damiao_full_spool_diameter_power_line),
    ('short', 'low',  'fishing'): (assumed_full_line_length, damiao_full_spool_diameter_fishing_line),
    # Medium winding, not measured. The two fishing measurements agree on 0.15 mm of diameter per
    # meter wound (1.1/7.5 and 3.0/20), which puts 10 m at 73.5 mm and 15 m at 74.2 mm. Power line
    # is interpolated linearly between its two measurements (7.5 m -> 86.1, 12 m -> 100).
    ('medium', 'high', 'fishing'): (winding_lengths['medium'][1], 73.5),
    ('medium', 'high', 'power'):   (winding_lengths['medium'][1], 93.8),
    ('medium', 'low',  'fishing'): (winding_lengths['medium'][0], 74.2),
    # Long winding, measured: 20 m of fishing line piles to 75 mm, 12 m of power line to 100 mm.
    # The 12 m fishing case was not measured directly; by the 0.15 mm/m above it is 73.8 mm.
    ('long',  'high', 'fishing'): (winding_lengths['long'][1], 73.8),
    ('long',  'high', 'power'):   (winding_lengths['long'][1], 100.0),
    ('long',  'low',  'fishing'): (winding_lengths['long'][0], 75.0),
}

# arp anchor model
# your "right" when looking at it's face. right is direct line
# Positions from CAD, in meters. The line exit sits 94 mm above the camera lens; these once had
# both z values negated, which put it 93 mm below and every calibrated pull point ~19 cm low.
# The left eyelet is the right one mirrored in x.
arp_anchor_right_eyelet = (np.array([0,0,0], dtype=float), np.array([0.0313,-0.061,0.0205], dtype=float))
arp_anchor_left_eyelet = (np.array([0,0,0], dtype=float), np.array([-0.0313,-0.061,0.0205], dtype=float))
# compose_poses([(np.array([0,pi,0], dtype=float), np.array([0.0075, -0.039868, -0.07382], dtype=float)), (np.array([(90-22)/180*pi,0,0], dtype=float), np.array([0,0,0], dtype=float))])
arp_anchor_camera = (np.array([0.0, 2.60449835, -1.75675632]), np.array([ 0.0075, -0.039868, -0.07382]))

rpi_cam_3_wide_fov = np.array([102, 67])


class PoleGeometry(NamedTuple):
    """Everything about the robot that the gripper's pole changes.

    The gantry origin is where the support lines meet, so swapping the pole moves the
    gripper, the marker, or both relative to that point. Which pole a robot has is in
    config.gripper.pole_type; look the geometry up with pole_geometry().
    """

    # (m) effective pendulum length, gantry pivot to gripper center of mass. Sets the
    # swing frequency the gripper's onboard fit and the host's cancellation both run at,
    # so the wrong one lands the correction at the wrong phase. See host/swing.py.
    swing_length: float
    # (m) straight down from the gantry model origin to the gripper model origin
    gantry_to_gripper: float
    # where the gantry marker sits in the gantry frame, since the two poles carry
    # different markers mounted at different points
    gantry_april: tuple
    # name of the tag the gantry marker carries, from cv_common.MARKER_NAMES
    gantry_tag: str = 'gantry'
    # Lines meet at a point (the cross) when None. Otherwise they clip in two pairs to the ends
    # of a hang bar this far from the pole axis, lines 0 and 1 at one end and 2 and 3 at the
    # other, and the bar turns with the lines. See tension_height.slant_bar_yaw.
    bar_radius: float | None = None


POLE_GEOMETRY = {
    # A config with no pole recorded predates the field, so it belongs to a robot built
    # with the ABS pole; config_loader backfills it to ABS500 on load.
    common.PoleType.UNSPECIFIED: PoleGeometry(pole_length_abs500, pole_offset_abs500, gantry_april),
    common.PoleType.ABS500: PoleGeometry(pole_length_abs500, pole_offset_abs500, gantry_april),
    common.PoleType.CARBON400: PoleGeometry(pole_length_carbon400, pole_offset_carbon400, gantry_flat_april),
    common.PoleType.CARBON270: PoleGeometry(pole_length_carbon270, pole_offset_carbon270, gantry_flat_april),
    # same pole as CARBON270, so assumed to swing and hang the same: neither length has been
    # measured with this marker.
    common.PoleType.CARBON270_SLANT: PoleGeometry(pole_length_carbon270, pole_offset_carbon270, slant_marker_april,
                                                  gantry_tag='slanted_marker', bar_radius=slant_bar_radius),
}


def pole_geometry(config):
    """The PoleGeometry this robot's configured pole gives it."""
    return POLE_GEOMETRY[config.gripper.pole_type]
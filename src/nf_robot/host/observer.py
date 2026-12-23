from __future__ import annotations
print("Loading stringman motion controller")

import signal
import sys
import faulthandler
import threading
import contextlib
import time
import socket
import asyncio
import argparse
import logging
import importlib.metadata
from zeroconf import IPVersion, ServiceStateChange, Zeroconf
from zeroconf.asyncio import (
    AsyncServiceBrowser,
    AsyncServiceInfo,
    AsyncZeroconf,
    InterfaceChoice,
)
from multiprocessing import Pool, Process
import numpy as np
import scipy.optimize as optimize
from scipy.spatial.transform import Rotation
from random import random
import traceback
import cv2
import pickle
import inspect
import itertools
from contextlib import asynccontextmanager, contextmanager
from collections import deque, defaultdict
from dataclasses import dataclass, replace
import uuid
from functools import partial, wraps
from pathlib import Path
import json
import re
import subprocess
import zipfile
from imageio_ffmpeg import get_ffmpeg_exe
from packaging.version import parse as parse_version, InvalidVersion

from nf_robot.common.model_revisions import pinned_revision
from nf_robot.common.pose_functions import compose_poses, invert_pose
from nf_robot.common.cv_common import *
from nf_robot.common.config_loader import *
import nf_robot.common.definitions as model_constants
from nf_robot.common.util import *
from nf_robot.common.kalman_filter import KalmanFilter
from nf_robot.generated.nf import telemetry, control, common
import nf_robot.generated.nf.config as nf_config
from nf_robot.common.image_motion import image_shift, heading_error, mean_heading_error, wrap_angle
from nf_robot.host.data_store import DataStore
from nf_robot.host.stats import StatCounter
from nf_robot.host.eyelet_calibration import (optimize_arp_anchors, analyze_diamond_data,
                                             refinement_is_plausible, estimate_cam_tilts,
                                             DIAMOND_SIZE)
from nf_robot.host.component_client import max_origin_detections, parse_config_var
from nf_robot.host.derail_detector import DerailDetector
from nf_robot.host.arp_gripper_client import (ArpeggioGripperClient, rotate_vector,
                                              ROUTE_TAG_MAX_AGE_S, CAPTURE_RESOLUTION_SIZE,
                                              OPEN, CLOSED, RANGE_MAX_AGE_S)
from nf_robot.host import swing
from nf_robot.host.person_locator import PersonLocator
from nf_robot.host.visual_servo import VisualServo, GRASP_PROFILES, PROFILE_WANDER, SERVO_MODE_GRASP, SERVO_MODE_OBSERVE, SERVO_MODE_CENTER
from nf_robot.host.arp_anchor_client import ArpeggioAnchorClient
from nf_robot.host.position_estimator import Positioner2
from nf_robot.host.zones import Zones, validate_zone
from nf_robot.host.telemetry_manager import TelemetryManager, LOCAL, normalize_control_plane_host
from nf_robot.host.webui_server import WebUiServer
from nf_robot.host.maneuver import (SafetyPolicy, OverTension, RESERVED_KEY_PREFIXES, ItemImage,
                                    DROP_POSITION_NAME, PREDICTED_DROP_NAME, ROUTE_POINT_TAG_NAMES,
                                    MotionResult, RunningMotion, SwingCalibration)
from nf_robot.host.maneuvers import BUILTIN_MANEUVERS

logger = logging.getLogger(__name__)

# Define the service names for network discovery
arp_gripper_service_name = 'cranebot-gripper-arpeggio-service'
arp_anchor_service_name = 'cranebot-anchor-arpeggio-service'
# every component advertises under this type (component_server.register_mdns_service)
component_service_type = '_http._tcp.local.'

N_ANCHORS = 2
N_LINES = 4
DEFAULT_MAX_SAFE_TENSION = 28.0  # newtons, when config.max_safe_tension says nothing
INPUT_VELOCITY_TTL_S = 2.0 # a commanded velocity keyed by a source expires this long after its last update
INFO_REQUEST_TIMEOUT_MS = 3000 # milliseconds
# visual centering nudges. The move is open loop (commanded speed for a computed duration), so
# the speed trades travel time against how much overshoot and swing each step leaves behind.
NUDGE_SPEED_MPS = 0.12
NUDGE_SETTLE_S = 0.3
NUDGE_STEP_S = 0.05   # how often the eased velocity is re-issued while a nudge runs
# (seconds) how long a nudge takes to reach its speed, and to come off it again. Comparable
# to a quarter of the pole's swing period, which is what makes the move start and stop
# without setting the gripper swinging under the gantry.
NUDGE_RAMP_S = 0.4
# The same easing for the wrist, which swings the gripper under the gantry when it starts
# or stops abruptly. Degrees per second at the top of the move, and the time spent getting
# there; a turn smaller than the minimum is left to the servo, since it cannot build a swing.
WRIST_EASE_DPS = 90.0
WRIST_RAMP_S = 0.4
WRIST_STEP_S = 0.05
WRIST_EASE_MIN_DEG = 5.0
# Velocity source keys of the observer's own. Inbound moves may not use the 'ob:' prefix,
# so none of these can be driven or zeroed from outside.
DEFAULT_VELOCITY_KEY = 'ob:default'
SWING_VELOCITY_KEY = 'ob:swingc'
NUDGE_VELOCITY_KEY = 'ob:centering'
SPIN_VELOCITY_KEY = 'ob:spin'
HEIGHT_HOLD_VELOCITY_KEY = 'ob:heighthold'
# Camera based height hold ('heighthold on|off'). While the gantry is being driven, the lines
# carry it up a little whatever the move (spool acceleration lag, line lengths that disagree
# with the anchor geometry, the soft mute), about 1.5 cm/s in fast driving. The hold keeps a
# target height that only moves with commanded vertical speed, and adds a vertical correction
# toward it, but only while the cameras have seen the gantry recently: away from them the
# estimate's height comes from the line lengths, which do not see this drift.
HEIGHT_HOLD_PERIOD_S = 0.1
# Marker yaw hold ('yawhold on|off', on by default). The slanted marker's hang bar turns with
# the lines as the gantry crosses the room (tension_height.slant_bar_yaw), turning the gripper
# with it. The hold keeps the gripper at the heading it was last left at by turning the wrist
# the other way, standing aside whenever anything else turns the wrist.
MARKER_YAW_HOLD_PERIOD_S = 0.1
# (deg) wrist error left alone, so the servo is not chased about over nothing
MARKER_YAW_HOLD_DEADBAND_DEG = 1.0
# (s) after another wrist command before the hold takes up the heading it left the gripper at
MARKER_YAW_HOLD_QUIET_S = 0.5
# (deg) wrist movement per period under which the wrist counts as at rest, and how many such
# periods in a row it takes to read the heading to hold
MARKER_YAW_HOLD_STEADY_DEG = 0.3
MARKER_YAW_HOLD_STEADY_PERIODS = 3
# (1/s) correction speed per meter of height error
HEIGHT_HOLD_GAIN = 0.5
# (m/s) the most the correction adds, so coming back into view after a long blind stretch
# eases the gantry back instead of lurching. Comfortably above the drift it has to cancel.
HEIGHT_HOLD_MAX_MPS = 0.08
# (m) height error left alone
HEIGHT_HOLD_DEADBAND_M = 0.02
# (s) the newest camera sighting must be at most this old for the hold to correct
HEIGHT_HOLD_MAX_SIGHTING_AGE_S = 1.0
# (m) below this rangefinder reading the gripper is at or near whatever is under it, where
# its height is not meant to be held; the target follows the gantry instead
HEIGHT_HOLD_MIN_RANGE_M = 0.3
# (m/s) a driving velocity slower than this counts as not driving
HEIGHT_HOLD_DRIVE_MPS = 0.001
# (m/s) the correction is only re-sent once it has changed by this much
HEIGHT_HOLD_RESEND_MPS = 0.002
# Gantry acceleration limit ('accellimit on|off|M_S2', saved as config.gantry_accel_limit;
# 'on' and new configs get this value, mirrored in config_loader). The spools' own acceleration limits
# act per line, so a sharp change in gantry velocity leaves the lines briefly disagreeing
# about where the gantry is and it jumps in altitude. Ramping the lateral part of the summed
# velocity in gantry space keeps every line within what its spool can track; the vertical
# part is left alone. Swing cancellation is exempt: it has to respond within its latency to
# damp anything.
GANTRY_ACCEL_LIMIT_MPS2 = 0.9
# (s) how often the limited velocity is re-sent while it is still catching up to the command
GANTRY_ACCEL_STEP_S = 0.02
# (s) the most time one step may ramp over, so a late send can't jump the velocity
GANTRY_ACCEL_MAX_DT_S = 0.1
# Input shaping ('inputshaping off|zv|zvd', saved as config.input_shaper and suspended
# during swing tuning, see suspend_input_shaping). The lateral part of the same summed velocity is
# replaced by a weighted sum of itself delayed by fractions of the pendulum's period, timed so
# the swing each delayed copy starts is cancelled by the next. Every change in the command
# then leaves no swing behind, at the cost of reaching it a half (zv) or whole (zvd) period
# late. The weights assume no damping, which the gripper on its pole nearly has. zvd's extra
# impulse makes it tolerate a pendulum length that is somewhat off.
# {name: [(delay in periods, weight)]}
INPUT_SHAPERS = {
    'zv': [(0.0, 0.5), (0.5, 0.5)],
    'zvd': [(0.0, 0.25), (0.5, 0.5), (1.0, 0.25)],
}
# Acceleration sink ('accelsink on|off|GAIN', saved as config.accel_sink_gain; 'on' and new
# configs get this value, mirrored in config_loader). The gantry rises a little whenever it changes
# lateral velocity, so this adds a downward velocity of GAIN times the magnitude of the lateral
# acceleration being commanded (s, so (m/s) per (m/s^2)). The acceleration is that of the
# shaped, limited velocity, without swing cancellation, averaged over ACCEL_SINK_WINDOW_S.
ACCEL_SINK_GAIN_S = 0.07
ACCEL_SINK_WINDOW_S = 0.1
# The step names set_startup_sequence starts with, which is what an --auto_start robot did
# before the sequence was configurable.
DEFAULT_STARTUP_SEQUENCE = ('unpark', 'pick_and_place', 'park')
# Commands, ControlItem fields and Debug verbs AsyncObserver handles itself. A maneuver
# claiming one would never be reached, so add_maneuver refuses it.
BUILTIN_COMMANDS = frozenset({
    control.Command.STOP_ALL, control.Command.TIGHTEN_LINES, control.Command.HALF_CAL,
    control.Command.FULL_CAL, control.Command.SHUTDOWN, control.Command.RECORD_DROP,
    control.Command.GRASP, control.Command.UPDATE_FIRMWARE,
    control.Command.DISABLE_TORQUE, control.Command.ENABLE_TORQUE,
    control.Command.DEBUG_LOG_OVER_T, control.Command.ENABLE_TENSION_REG,
    control.Command.DISABLE_TENSION_REG, control.Command.SAFE_COMPONENT_SHUTDOWN,
    control.Command.ENABLE_PERSON_LOCATOR, control.Command.DISABLE_PERSON_LOCATOR,
})
BUILTIN_CONTROL_FIELDS = frozenset({
    'command', 'move', 'gantry_goal_pos', 'jog_spool', 'debug', 'set_swing_cancellation',
    'single_component_action', 'set_point', 'popup_ack', 'add_relay_creds', 'set_zones',
})
BUILTIN_VERBS = frozenset({
    'spincal', 'spin-recover', 'fingercal', 'eyelets', 'gripcards', 'stow', 'upright', 'swinglatency',
    'swinglatencycal', 'polecal', 'reset_wrist', 'spind', 'sync_timezone', 'pull_logs', 'fan',
    'untwist', 'setvar', 'savevar', 'spoollog', 'holdtension', 'tensionreg', 'findorigin', 'centerorigin',
    'servograsp', 'servowatch', 'servocenter', 'servoloop', 'heighthold', 'accellimit', 'inputshaping',
    'accelsink', 'yawhold',
    'grab-profile',
    'feedback', 'zones',
})
# (seconds) how far a wrist record may be from a frame's capture time and still describe
# where the wrist was when that frame was taken. Grip sensors arrive with the gripper's
# heartbeat, so in normal running the nearest record is milliseconds away; this only fires
# across a telemetry gap, where the honest move is to skip the correction.
TRIM_SPEED_MPS = 0.08 # altitude trim moves slower than a lateral nudge; it is closing centimeters
# (seconds) typical delay between a camera capturing a frame and its detections landing here.
# Frames carry their capture time, so this is not an offset to correct for: it is how long a
# step that wants a view of what it just did has to wait before the first such frame can arrive,
# and the margin by which a cutoff is pushed into the future so clock skew between the host and
# a component cannot let a frame from before the step slip past the filter.
VIDEO_LATENCY_S = 0.25
# monitor_gantry_visibility's cadence, and how long every camera may go without a new sighting
# of the gantry marker before that is called a fault rather than a gap.
VISIBILITY_POLL_S = 1.0
UNSEEN_LIMIT_S = 120.0
# Motion tasks (by coroutine name) and startup steps (by step name) allowed to run while the
# gantry is recorded as parked. Anything else could drag the lines across the hook. Record
# park starts from the hook by design, and the startup sequence checks each of its steps.
PARKED_ALLOWED_MOTION_TASKS = {'unpark', 'record_park', 'startup_sequence'}
# Sightings of the gantry marker at least this far (m) from the recorded parking location, in
# one of monitor_gantry_visibility's polls, mean a parked robot was unparked by hand.
MANUAL_UNPARK_DISTANCE_M = 0.5
MANUAL_UNPARK_SIGHTINGS = 3
# (s) of spool records monitor_spools keeps, to write out with a derailment
SPOOL_HISTORY_S = 60.0
# (m) below this rangefinder reading monitor_spools ignores the derail detector: with the
# gripper this close to whatever is under it, lines are resisted without having derailed.
DERAIL_MIN_RANGE_M = 0.20
# Card filters: one per named card, each anchor camera a sensor with its own bias, as for
# the gantry. Cards are still unless someone moves them.
CARD_SENSOR_NAMES = ['v0', 'v1', 'v2', 'v3']
CARD_ACCELERATION_STD_DEV = 0.001
# m/sqrt(s). Set where 0.0001 per filter call was, at ~40 calls/s (a predict and an update per
# sighting, two anchor cameras): KalmanFilter now scales bias drift by elapsed time instead.
CARD_BIAS_STD_DEV = 0.0006
# (m) a card is smaller and usually farther from the cameras than the gantry marker
CARD_VISUAL_NOISE_COVARIANCE = np.diag([0.03**2] * 3)

USER_TARGETS_DIR = "user_targets_data"
METADATA_PATH = os.path.join(USER_TARGETS_DIR, "metadata.jsonl")

# threshold of non slack tension in newtons for arp anchors
TENSION_THRESH = 1.38


# distance from the tip of the pole (self.pole[2] below the gantry) down to the bottom of
# the arp gripper fingers when they hang straight. gantry -> fingertip is self.pole[2] + this.
GRIPPER_FINGER_LEN_M = 0.18

# Laser range to an item under the gripper at which last_clear_item_image keeps a frame of it:
# near enough that the item fills the frame, far enough that the fingers are not across it.
# The drop point model was trained on frames from this band (placer
# mine_teleop.SNAPSHOT_RANGE_M).
CLEAR_ITEM_RANGE_M = (0.12, 0.4)
CLEAR_ITEM_INTERVAL_S = 0.25
# While the visual servo model is predicting, a clear item frame is only kept with the item
# it sees inside this band of the frame in both u and v - the inner third - so the item is
# centered under the gripper rather than half out of view. Predictions older than
# CLEAR_ITEM_SERVO_MAX_AGE_S mean the model is not running, and the condition is not applied.
CLEAR_ITEM_CENTERED_UV = (1.0 / 3.0, 2.0 / 3.0)
CLEAR_ITEM_SERVO_MAX_AGE_S = 0.5

# feature key -> minimum nf_robot version every connected component must run to use it
VERSION_GATES = {
    "speed_0.45": "4.1.0",
    "gripper_card_survey": "4.2.0",
}

# Which commit the published models are downloaded at lives in
# common/model_revisions.json, written by nf_robot.ml.pin_latest_model. Same kind of
# declaration as VERSION_GATES above - what this build expects to run against - kept as
# data because bumping a pin should read as a data change. --local_models ignores it and
# reads models/ instead, which is how a checkpoint gets flown before it is pinned.

def host_nf_robot_version():
    """This host's installed nf_robot version, or None when it runs from a source tree that was
    never installed and so has no package metadata to read."""
    try:
        return importlib.metadata.version('nf_robot')
    except importlib.metadata.PackageNotFoundError:
        return None

def _ignore_sigint():
    signal.signal(signal.SIGINT, signal.SIG_IGN)

def _robust_spread(points):
    """Median distance from the median position: how far apart a handful of position samples
    are, unmoved by the one bad detection a standard deviation would let dominate."""
    P = np.asarray(points, dtype=float)
    return float(np.median(np.linalg.norm(P - np.median(P, axis=0), axis=1)))


# A run of camera-frame sightings of one tag counts as stable only when every sighting sits
# within these limits of the run's center. Pose noise grows with range, so the position limit
# is a fraction of the tag's distance from the camera, with a floor for close tags. Stationary
# cards 4-5 m out have strayed up to 13 mm and 1.2 deg; a slowly waved card 42-64 mm and 1.8-4 deg.
STABLE_RUN_MAX_POS_DEV_FRACTION = 0.004
STABLE_RUN_MIN_POS_LIMIT_M = 0.010
STABLE_RUN_MAX_ROT_DEV_DEG = 2.0
# fewer sightings than this cannot show that a tag held still
STABLE_RUN_MIN_POSES = 6

# Pass 1's room is what the robot first moves in, so a fit whose card sightings miss where it
# puts the cards by more than this rms is not trusted to move on: the commanded line lengths
# fight the real geometry and trip the tension limit. A pass 1 fed stale sightings scored 0.42;
# the same data without them scored 0.02.
PASS1_MAX_ORIGIN_CONSISTENCY_RMS_M = 0.40


def _pose_run_instability(poses, min_poses=STABLE_RUN_MIN_POSES):
    """None when this run of camera-frame (rotation vector, translation) poses held still,
    otherwise a short reason it did not, for the log."""
    if len(poses) < min_poses:
        return f'only {len(poses)} sightings, need {min_poses}'
    poses = np.asarray(poses, dtype=float)
    positions = poses[:, 1]
    center = np.median(positions, axis=0)
    pos_dev = float(np.linalg.norm(positions - center, axis=1).max())
    pos_limit = max(STABLE_RUN_MIN_POS_LIMIT_M,
                    STABLE_RUN_MAX_POS_DEV_FRACTION * float(np.linalg.norm(center)))
    rotations = Rotation.from_rotvec(poses[:, 0])
    rot_dev = float(np.degrees((rotations.mean().inv() * rotations).magnitude().max()))
    reasons = []
    if pos_dev > pos_limit:
        reasons.append(f'position strays {pos_dev * 1000:.0f} mm (limit {pos_limit * 1000:.0f})')
    if rot_dev > STABLE_RUN_MAX_ROT_DEV_DEG:
        reasons.append(f'rotation strays {rot_dev:.1f} deg (limit {STABLE_RUN_MAX_ROT_DEV_DEG:.1f})')
    return '; '.join(reasons) or None


def _widest_gap(points):
    """The largest distance between any two of these positions."""
    P = np.asarray(points, dtype=float)
    return float(max(np.linalg.norm(a - b) for a, b in itertools.combinations(P, 2)))


def _spiral_waypoints(step, max_r):
    """(x, y) offsets along an Archimedean spiral out to max_r, starting one step from the
    center. Points sit about step apart along the path and the spiral gains step per turn, so
    a downward camera whose footprint is step wide sweeps the whole disc as it follows them."""
    points = []
    theta = 0.0
    r = step
    while r <= max_r:
        points.append((r * np.cos(theta), r * np.sin(theta)))
        dtheta = step / r
        theta += dtheta
        r += step * dtheta / (2 * np.pi)
    return points


def eased_speed(elapsed, total, ramp):
    """Speed as a fraction of the peak, for a move that eases in and out over `ramp` seconds.

    Raised cosine at both ends, flat in between. A move that starts and stops abruptly kicks
    the pole, and the swing that leaves behind outlasts the move by a long way - the gripper
    camera hangs off that pole, so it is the difference between a sharp photograph and a
    smeared one. Distance works out to peak * (total - ramp), which is what the callers size
    `total` from.
    """
    if elapsed <= 0.0 or elapsed >= total:
        return 0.0
    if elapsed < ramp:
        return 0.5 * (1 - np.cos(np.pi * elapsed / ramp))
    if elapsed > total - ramp:
        return 0.5 * (1 - np.cos(np.pi * (total - elapsed) / ramp))
    return 1.0


def eased_move_time(dist, peak, ramp):
    """(total duration, ramp duration) for an eased move of dist at peak speed.

    A move too short to reach the peak gets a shorter ramp and never does, which keeps the
    distance right instead of overshooting it.
    """
    ramp = min(ramp, dist / peak)
    return dist / peak + ramp, ramp


def with_swing_cancellation_preferred(func):
    """Decorate an AsyncObserver coroutine method to run under prefer_swing_cancellation.

    AsyncObserver.prefer_swing_cancellation is the primitive and says what the preference
    means; this is that primitive applied to a whole method, for the long tasks that want it
    from their first move to their last and would otherwise have to indent their entire body
    to say so. Keeps __name__, which is what invoke_motion_task names the motion task by.
    """
    @wraps(func)
    async def wrapper(self, *args, **kwargs):
        async with self.prefer_swing_cancellation():
            return await func(self, *args, **kwargs)
    return wrapper


@dataclass
class _MotionRun:
    """What is known about a running motion task that its asyncio.Task does not hold."""
    owner: str | None
    started_at: float | None
    cancel_reason: str | None = None
    cancel_detail: str | None = None


class TelemetryLogHandler(logging.Handler):
    """Forwards log records to the telemetry stream via send_ui."""

    def __init__(self, observer):
        super().__init__()
        self._observer = observer

    def emit(self, record):
        try:
            line = self.format(record)
            self._observer.send_ui(logs=telemetry.Logs(line=[line]))
        except Exception:
            self.handleError(record)


def _suspends_marker_yaw_hold(method):
    """Run an AsyncObserver coroutine method with the marker yaw hold kept off the wrist:
    for calibration steps that put the wrist where they want it and measure from there."""
    @wraps(method)
    async def wrapper(self, *args, **kwargs):
        with self.suspend_marker_yaw_hold():
            return await method(self, *args, **kwargs)
    return wrapper


class AsyncObserver:
    """
    Manager of multiple tasks running clients connected to each robot component
    The job of this class in a nutshell is to discover four anchors and a gripper on the network,
    connect to them, and forward data between them and the position estimator, shape tracker, and UI.

    It reads from the config file to find any components it already knows about.
    It starts zeroconf to discover any components it doesn't know about and add them to the config.
    it starts keep_robot_connected to continually reconnect to all known components.
    It starts position_estimator to continually run kalman filters on the observed variables.
    It starts run_perception to continually run inference on the camera feeds.
    It hands every telemetry item to the TelemetryManager, which owns the local websocket
    server and the cloud relay link and hands inbound control messages back here.

    It reads from the config file to find any components it already knows about.
    It starts zeroconf to discover any components it doesn't know about and add them to the config.
    As soon as a component in the config has a known address, it starts keep_robot_connected to continually reconnect to all known components.
    As soon as the first component websocket is connected, It starts position_estimator to continually run kalman filters on the observed variables.
    As soon as a feed from the first preferred camera is up, It starts run_perception to continually run inference on the camera feeds.

    Since this class serves as the coordination center of all the robot compnents, it also contains methods to perform
    various actions like calibration and the pick and place routine.

    Other high-level behaviors are maneuvers (see nf_robot.host.maneuver), registered with
    add_maneuver. A maneuver may call any method here without a leading underscore, and
    reads sensors and positions through the getters (gantry_position, laser_range,
    gripper_frame, ...) rather than through pe, datastore, gripper_client or anchors, which
    together with calibration and the robot geometry are the observer's own.
    """
    def __init__(self, terminate_with_ui, config_path, telemetry_env=None, run_ortho=True, auto_start=False, local_models=False, port=4245, debug=False, bind_address="127.0.0.1", rec_diagnostics=True, serve_ui=True, ui_port=8090, diamond_size=DIAMOND_SIZE, lerobot_grasp=False) -> None:
        self.port = port
        # (half height, half width, floor clearance) of the calibration diamond, in meters.
        # Overridable with --diamond_size. Consumed both by the physical diamond motion in
        # collect_arp_anchor_eyelet_experiment_data and by optimize_arp_anchors.
        self.diamond_size = diamond_size
        # Interface the local telemetry websocket and all local mjpeg video streams bind to.
        # Defaults to loopback (single-machine use). Set to a LAN IP or 0.0.0.0 to let a
        # record/eval client on another machine connect. See src/nf_robot/ml/README.md.
        self.bind_address = bind_address
        self.serve_ui = serve_ui
        self.ui_port = ui_port
        self.terminate_with_ui = terminate_with_ui
        self.position_update_task = None
        self.aiobrowser: AsyncServiceBrowser | None = None
        self.aiozc: AsyncZeroconf | None = None
        self.run_command_loop = True
        self.datastore = DataStore()
        self.pool = None
        # all clients by server name
        self.bot_clients = {}
        # all connected anchors keyed by anchor num
        self.anchors = {}
        # per line, the last (time, value, 'aim'|'jog'|'stop') sent to its spool, for the spool log
        self.line_speed_cmds = [None] * N_LINES
        # the last SPOOL_HISTORY_S of what monitor_spools read, written out if it sees a derailment
        self.spool_history = deque(maxlen=int(SPOOL_HISTORY_S / 0.1))
        # the open file start_spool_log is writing everything to, if any
        self.spool_log = None
        self.spool_monitor_task = None
        # convenience reference to gripper client
        self.gripper_client = None
        # TODO allow a command line argument to override the config file path
        self.config_path = config_path
        self.config = load_config(config_path)
        self.apply_pole_geometry()
        # keep out and keep in zones from the config, enforced in move_direction_speed once
        # the 'zones on' debug command turns enforcement on
        self.zones = Zones(self.config)
        self._last_zone_block_log = 0.0
        self.telemetry_env = telemetry_env
        self.debug = debug
        self.loop_monitor = None  # only created in main() when --debug is passed
        # when set, full_auto_calibration pickles the args of every optimize_arp_anchors call
        # (Arpeggio hardware only) to calibration_diagnostics_<timestamp>.pkl for offline
        # analysis, one file per calibration run so a new run never overwrites an old one.
        self.rec_diagnostics = rec_diagnostics
        self._calibration_diagnostics = []
        self._calibration_diagnostics_path = None
        # (percent_complete, current_action) of the last calibration step reported to the UI,
        # captured in send_ui so that every step counts, including the ones sent from the
        # helpers calibration calls rather than from full_auto_calibration itself. Read only
        # when a run aborts, to record what it was doing at the time.
        self._calibration_step = (0.0, None)
        self.stat = StatCounter(self)
        self.enable_shape_tracking = False
        self.shape_tracker = None
        # Position Estimator. this used to be a seperate process so it's still somewhat independent.
        self.pe = Positioner2(self.datastore, self)
        # moves are kept in the work area through the zones, as a keep in zone
        self.zones.positioner = self.pe
        self.locate_anchor_task = None
        # only one motion task can be active at a time
        self.motion_task = None
        # where seek_goal is steering, and the flight doing it. Shared by every caller of
        # seek_goal, so a second call re-aims the flight instead of starting another.
        self._goal_pos = None
        self._seek_task = None
        # the maneuver the running motion task belongs to (None for the observer's own), and
        # the policy the safety monitors apply to it
        self._motion_owner = None
        self._motion_safety = SafetyPolicy()
        # motion task -> _MotionRun, from its start until its MotionResult is made
        self._motion_runs = {}
        self._last_motion_result = None
        # set by passive_safety when line tension exceeds the safe limit during a running
        # motion task. Swing latency cal runs under OverTension.NOTIFY and polls it to back
        # off and retry the current trial.
        self.tension_over_limit = False
        # onboard tension regulation (floor + soft mute) on/off state, mirrored to the UI
        # via tension_regulation_state whenever it changes. Both this and torque below
        # start on because that is what a spool comes up in (see spool_dm); nothing
        # commands either at startup, so anything else would be a wrong initial guess.
        self.tension_reg_enabled = True
        # motor torque on/off state, mirrored to the UI via torque_state whenever it
        # changes. Sourced from what the anchors report rather than what was commanded.
        self.torque_enabled = True
        # set by monitor_gantry_visibility to the phrase describing why it aborted a running
        # calibration, so the calibration's own cancel handler can report the real reason.
        self.gantry_marker_fault = None
        # set while full calibration has not yet stood the pole upright. A leaning pole can
        # face the marker away from every camera, so it going unseen until then is expected.
        self._marker_may_be_hidden = False
        # which gantry marker faults have already been reported, so a standing fault is not a
        # repeating popup. A key is dropped when its condition clears, and the whole set is
        # cleared when a calibration starts, so a re-run of a calibration that was aborted by
        # a fault says so again instead of proceeding quietly.
        self._gantry_marker_warned = set()
        # keys whose popup the operator has already seen. Never cleared, so a fault that keeps
        # coming back still aborts calibration but stops interrupting with the same message.
        self._gantry_marker_popped = set()
        # only used for integration test only to allow some code to run right after sending the gantry to a goal point
        self.test_gantry_goal_callback = None
        # event used to notify tasks that gripper is connected.
        self.gripper_client_connected = asyncio.Event()
        self.last_user_move_time = time.time()
        # last known positions of named tags/objects live in self.config.named_positions
        # (the single source of truth). It's written to disk on shutdown, in async_close.
        # update_named_pos keeps a filter per card behind it, and which cameras fed each.
        self.card_filters = {}
        self.card_sensors_seen = {}
        # Grasps with the visual servoing model, which is how grasping works unless
        # --lerobot_grasp hands it to a policy instead. Holds the checkpoint, loaded on
        # first use.
        self.servo = VisualServo(self)
        # Publishes 'person', the person holding the gamepad as seen from the anchor
        # cameras, which the UI can orbit around.
        self.person_locator = PersonLocator(self)
        self.perception_task = None
        self.webui_server = None
        # owns every telemetry destination: the local websocket server and the cloud relay
        # link. Constructed here rather than in main() so send_ui works before the sockets
        # are up. Both transports also carry inbound control, hence the callbacks.
        self.telemetry = TelemetryManager(
            config=self.config,
            telemetry_env=telemetry_env,
            bind_address=bind_address,
            port=port,
            on_control_message=self.handle_command,
            on_peer_connected=self._on_telemetry_peer_connected,
            on_peer_disconnected=self._on_telemetry_peer_disconnected,
        )
        self.startup_complete = asyncio.Event()
        self.any_anchor_connected = asyncio.Event() # fires as soon as first anchor connects, starting pe
        self.gip_task = None
        self.passive_safety_task = None
        self.gantry_visibility_task = None
        # last attempt to connect, keyed by service name
        self.connection_tasks: dict[str, asyncio.Task] = {}
        self.time_last_grip_sensors_retain_key = 0
        # {key: (velocity, monotonic_timestamp)} last velocities commanded by different subsystems. all keys in active_set are summed.
        # Entries expire INPUT_VELOCITY_TTL_S after their last update; expiration is lazy (pruned at read time in move_direction_speed),
        # so a source key that stops sending moves stops contributing without needing any timer or background task.
        self.input_velocities = {DEFAULT_VELOCITY_KEY: (np.zeros(3), time.monotonic())}
        self.active_set = {DEFAULT_VELOCITY_KEY}
        self.run_ortho = run_ortho
        self.auto_start = auto_start
        self._device = None
        self._telem_log_handler: TelemetryLogHandler | None = None
        self.swing_cancellation_task = None
        self.height_hold_task = None
        # see run_marker_yaw_hold
        self.marker_yaw_hold_enabled = True
        self._marker_yaw_hold_suspensions = 0
        # the gantry velocity move_direction_speed last sent apart from the height hold's own
        # correction, after the speed limit and work area: what the gantry is being driven at
        self.drive_velocity = np.zeros(3)
        # the sum of every velocity source but swing cancellation, as last sent after the
        # acceleration limit, and when
        self._accel_limited_vel = np.zeros(3)
        self._accel_limited_t = time.monotonic()
        self._accel_caught_up = True
        # while above zero, input shaping is off whatever the config says. See suspend_input_shaping.
        self._shaping_suspended = 0
        self._stabilizers_suspended = 0  # see suspend_stabilizers
        # [(monotonic time, lateral velocity)] the shaper's input, each held until the next.
        # The first entry is always at least one shaper length old.
        self._shape_history = [(-np.inf, np.zeros(2))]
        # re-sends the combined velocity while the limiter or shaper is still changing it
        self._settle_task = None
        # [(monotonic time, lateral velocity)] as sent, each held until the next; the first
        # entry is always at least ACCEL_SINK_WINDOW_S old
        self._sink_history = [(-np.inf, np.zeros(2))]
        # (m/s) the downward velocity last added, <= 0
        self._accel_sink_vz = 0.0
        self.local_models = local_models
        # ortho projection state - written by _ortho_worker thread, read by run_perception AI task
        self.ortho_event = threading.Event()
        # rgb24, the order the anchor clients decode to
        self.last_ortho_rgb = None
        # see last_clear_item_image
        self._clear_item_image = None
        self._clear_item_task = None
        # list of (NfVideoStreamer, feed_number) for ortho feeds, so send_setup_telemetry can replay them
        self.ortho_streamers: list = []
        # futures awaiting a PopupAck, keyed by the Popup.id they were sent with
        self.pending_popup_acks: dict[int, asyncio.Future] = {}
        self._next_popup_id = 1
        # source and destination for pick and place. self.config is the source of truth;
        # these are kept in sync with self.config.last_route_source/last_route_destination.
        self.pnp_src = self.config.last_route_source
        self.pnp_dst = self.config.last_route_destination
        # where maneuvers write files of their own (Maneuver.output_dir)
        self.output_root = Path('.')
        # registered maneuvers by name, and what each one answers to
        self.maneuvers = {}
        self._maneuver_commands = {}    # control.Command -> (handler, motion, safety, owner)
        self._maneuver_controls = {}    # ControlItem field name -> handler
        self._maneuver_verbs = {}       # first word of a Debug action -> (handler, motion, safety, owner)
        self._startup_steps = {}        # step name -> (coroutine function, safety, owner)
        self.startup_sequence_names = list(DEFAULT_STARTUP_SEQUENCE)
        builtin_options = {'lerobot': {'use_for_grasp': lerobot_grasp}}
        for maneuver_class in BUILTIN_MANEUVERS:
            self.add_maneuver(maneuver_class, **builtin_options.get(maneuver_class.name, {}))

    def add_maneuver(self, maneuver_class, **options):
        """Construct a maneuver, route everything it declared to it, and return it.

        Refuses a name that is taken, and a command, control field, verb or startup step that
        the observer or another maneuver already answers to, since only one could ever run.
        Call before main(); once it is running, use add_running_maneuver.
        """
        maneuver = maneuver_class(self, **options)
        if not maneuver.name:
            raise ValueError(f'{maneuver_class.__name__} has no name')
        if maneuver.name in self.maneuvers:
            raise ValueError(f'A maneuver named {maneuver.name!r} is already registered')

        commands, controls, verbs, steps = {}, {}, {}, {}
        for attr in dir(type(maneuver)):
            entries = getattr(getattr(type(maneuver), attr, None), '_maneuver_entries', ())
            for kind, key, motion, safety in entries:
                handler = getattr(maneuver, attr)
                safety = safety or maneuver.safety
                if kind == 'command':
                    if key in BUILTIN_COMMANDS or key in self._maneuver_commands or key in commands:
                        raise ValueError(f'{maneuver.name}: command {key!r} is already handled')
                    commands[key] = (handler, motion, safety, maneuver)
                elif kind == 'control_item':
                    if key in BUILTIN_CONTROL_FIELDS or key in self._maneuver_controls or key in controls:
                        raise ValueError(f'{maneuver.name}: control item {key!r} is already handled')
                    controls[key] = handler
                elif kind == 'verb':
                    if key in BUILTIN_VERBS or key in self._maneuver_verbs or key in verbs:
                        raise ValueError(f'{maneuver.name}: debug verb {key!r} is already handled')
                    verbs[key] = (handler, motion, safety, maneuver)
                elif kind == 'startup_step':
                    if key in self._startup_steps or key in steps:
                        raise ValueError(f'{maneuver.name}: startup step {key!r} already exists')
                    steps[key] = (handler, safety, maneuver)

        self.maneuvers[maneuver.name] = maneuver
        self._maneuver_commands.update(commands)
        self._maneuver_controls.update(controls)
        self._maneuver_verbs.update(verbs)
        self._startup_steps.update(steps)
        return maneuver

    async def add_running_maneuver(self, maneuver_class, **options):
        """add_maneuver for an observer that is already running: the maneuver is also started
        and replays its state to connected UIs. If its start() raises, it is removed again and
        the exception propagates."""
        maneuver = self.add_maneuver(maneuver_class, **options)
        try:
            await maneuver.start()
        except Exception:
            await self.remove_maneuver(maneuver.name)
            raise
        maneuver.send_setup_telemetry()
        return maneuver

    async def remove_maneuver(self, name):
        """Stop a maneuver and forget everything it answered to, so a new version of it can be
        added. A motion task it owns is cancelled first, with reason 'removed'. Built-in
        maneuvers cannot be removed."""
        maneuver = self.maneuvers[name]
        if type(maneuver) in BUILTIN_MANEUVERS:
            raise ValueError(f'{name} is built in and cannot be removed')
        task = self.motion_task
        if task is not None and not task.done() and self._motion_owner is maneuver:
            self._cancel_motion_task(task, 'removed')
            # wait() rather than await, so the task's cancellation is not raised here
            await asyncio.wait([task])
        try:
            await maneuver._cancel_spawned()
            await maneuver.stop()
        except Exception:
            logger.exception(f'Maneuver {name} failed to stop cleanly')
        del self.maneuvers[name]
        for table in (self._maneuver_commands, self._maneuver_verbs, self._startup_steps):
            for key in [k for k, entry in table.items() if entry[-1] is maneuver]:
                del table[key]
        for field in [f for f, handler in self._maneuver_controls.items()
                      if handler.__self__ is maneuver]:
            del self._maneuver_controls[field]

    def maneuver_entries(self):
        """Everything a client can trigger, as dicts of kind ('command', 'verb', 'control_item'
        or 'startup_step'), key, owner (a maneuver name, or 'observer' for the observer's own
        handlers), motion, and doc (the handler's docstring)."""
        entries = [dict(kind='command', key=cmd.name, owner='observer', motion=None, doc=None)
                   for cmd in sorted(BUILTIN_COMMANDS, key=lambda c: c.name)]
        entries += [dict(kind='verb', key=word, owner='observer', motion=None, doc=None)
                    for word in sorted(BUILTIN_VERBS)]
        for kind, table in (('command', self._maneuver_commands), ('verb', self._maneuver_verbs)):
            for key, (handler, motion, _, owner) in table.items():
                entries.append(dict(kind=kind, key=getattr(key, 'name', key), owner=owner.name,
                                    motion=motion, doc=inspect.getdoc(handler)))
        for field, handler in self._maneuver_controls.items():
            entries.append(dict(kind='control_item', key=field, owner=handler.__self__.name,
                                motion=False, doc=inspect.getdoc(handler)))
        for name, (handler, _, owner) in self._startup_steps.items():
            entries.append(dict(kind='startup_step', key=name, owner=owner.name if owner else 'observer',
                                motion=True, doc=inspect.getdoc(handler)))
        return entries

    def maneuver(self, name):
        """The registered maneuver of that name."""
        return self.maneuvers[name]

    def set_startup_sequence(self, names):
        """The startup steps an --auto_start robot runs, in order, once every component is
        connected. Names are checked when main() starts, so maneuvers can be added after."""
        self.startup_sequence_names = list(names)

    def _check_startup_sequence(self):
        unknown = [n for n in self.startup_sequence_names if n not in self._startup_steps]
        if unknown:
            raise ValueError(f'Unknown startup steps {unknown}; known steps are '
                             f'{sorted(self._startup_steps)}')

    async def _run_maneuver_handler(self, handler, motion, safety, owner, *args):
        if motion:
            return await self.invoke_motion_task(handler(*args), owner=owner, safety=safety)
        result = handler(*args)
        if inspect.isawaitable(result):
            return await result
        return result

    @contextmanager
    def override_safety(self, **changes):
        """Change the running motion task's SafetyPolicy until the block exits."""
        previous = self._motion_safety
        self._motion_safety = replace(previous, **changes)
        try:
            yield
        finally:
            self._motion_safety = previous

    @contextmanager
    def _running_as(self, owner, safety):
        """Attribute the running motion task to owner under safety until the block exits,
        for a step that runs inside a motion task rather than as one."""
        previous = self._motion_owner, self._motion_safety
        self._motion_owner, self._motion_safety = owner, safety
        if owner is not None:
            owner.abort_reason = None
        try:
            yield
        finally:
            self._motion_owner, self._motion_safety = previous

    async def _start_maneuvers(self):
        for maneuver in self.maneuvers.values():
            try:
                await maneuver.start()
            except Exception:
                logger.exception(f'Maneuver {maneuver.name} failed to start')

    async def _stop_maneuvers(self):
        for maneuver in self.maneuvers.values():
            try:
                await maneuver._cancel_spawned()
                await maneuver.stop()
            except Exception:
                logger.exception(f'Maneuver {maneuver.name} failed to stop cleanly')

    def apply_pole_geometry(self):
        """Re-derive everything the configured pole decides.

        What the pole affects on this robot: how far the gripper hangs below the gantry,
        which marker the gantry has, and the pendulum it swings as. All four are cached
        rather than looked up per use, so swapping the pole at runtime has to come back
        through here or the robot keeps flying the old geometry.
        """
        self.pole_geometry = model_constants.pole_geometry(self.config)
        self.pole = np.array([0, 0, self.pole_geometry.gantry_to_gripper])
        self.gantry_april_inv = invert_pose(self.pole_geometry.gantry_april)
        self.pendulum = swing.pendulum_for(self.config)

    def send_anchor_poses(self):
        """Push the stored poses and the setup values that ride with them.

        Only arpeggio anchors have eyelets and tilt adapters to report. A fresh config is still
        UNSPECIFIED until anchors are discovered but holds the default arpeggio layout, so it
        reports them too; otherwise the UI is left drawing its own placeholder eyelets. The pole goes in
        either way: every robot hangs from one. So does the host's own version, which is how
        a UI tells which setup steps this host still needs it to ask about.
        """
        host_version = host_nf_robot_version()
        if self.config.anchor_type != common.AnchorType.PILOT:
            self.send_ui(new_anchor_poses=telemetry.AnchorPoses(
                poses=[a.pose for a in self.config.anchors],
                eyelets=[a.indirect_line.eyelet_pos for a in self.config.anchors],
                tilt=[a.indirect_line.cam_tilt for a in self.config.anchors],
                swing_latency=self.config.swing_latency,
                calibrated=self.config.calibrated_status,
                pole_type=self.config.gripper.pole_type,
                host_version=host_version,
            ))
        else:
            self.send_ui(new_anchor_poses=telemetry.AnchorPoses(
                poses=[a.pose for a in self.config.anchors],
                calibrated=self.config.calibrated_status,
                pole_type=self.config.gripper.pole_type,
                host_version=host_version,
            ))

    async def send_setup_telemetry(self):
        logger.debug('Sending setup telemetry')
        self.send_anchor_poses()
        for maneuver in self.maneuvers.values():
            try:
                maneuver.send_setup_telemetry()
            except Exception:
                logger.exception(f'Maneuver {maneuver.name} failed to send setup telemetry')
        self.send_ui(zones=telemetry.ZoneList(zones=list(self.config.zones)))
        for name, position in self.config.named_positions.items():
            self.send_ui(named_position=telemetry.NamedObjectPosition(
                name = name,
                position = position
            ))
        for client in self.bot_clients.values():
            client.send_conn_status()
            if (client.local_video_uri is not None or client.remote_stream_path is not None) and client.anchor_num in [None, *self.config.preferred_cameras]:
                self.send_ui(video_ready=telemetry.VideoReady(
                    is_gripper=client.anchor_num is None,
                    anchor_num=client.anchor_num,
                    local_uri=client.local_video_uri,
                    feed_number=client.feed_number,
                    stream_path=client.remote_stream_path,
                ))
        for vs, feed_number in self.ortho_streamers:
            if vs._ready_sent:
                self.send_ui(video_ready=telemetry.VideoReady(
                    is_gripper=None,
                    anchor_num=None,
                    local_uri=vs.local_uri,
                    stream_path=vs.stream_path,
                    feed_number=feed_number,
                ))
        self.send_ui(task_status=telemetry.TaskStatus(
            route_source=self.pnp_src, route_destination=self.pnp_dst,
        ))
        self.send_ui(swing_cancellation_state=telemetry.SwingCancellationState(enabled=(SWING_VELOCITY_KEY in self.active_set), present='.'))
        self.send_ui(tension_regulation_state=telemetry.TensionRegulationState(enabled=self.tension_reg_enabled, present=True))
        self.send_ui(torque_state=telemetry.TorqueState(enabled=self.torque_enabled, present=True))
        task = self.motion_task
        if task is not None and not task.done():
            self._send_motion_task_status(task)
        else:
            self.send_ui(motion_task_status=telemetry.MotionTaskStatus(present=True))
        r = await self.flush_tele_buffer()

    async def _on_telemetry_peer_connected(self, peer):
        """A local UI/lerobot session or the cloud relay just connected. Bring it up to date
        before it starts issuing commands."""
        r = await self.send_setup_telemetry()

    async def _on_telemetry_peer_disconnected(self, peer, local_remaining):
        self.zero_input_velocities()
        if peer == LOCAL and local_remaining == 0 and self.terminate_with_ui:
            # The only local UI has disconnected and we were asked to shutdown when it disconnects
            self.run_command_loop = False

    def zero_input_velocities(self):
        """ Reset all commanded velocities to zero.

        Called when a websocket connection (local UI or control plane) is lost so
        that the last velocity commanded from a now-disconnected source key does
        not keep driving the robot indefinitely. Since source keys are arbitrary
        and not tracked per-connection, we clear them all; subsystems like swing
        cancellation recompute their entry on the next tick.
        """
        self.input_velocities = {DEFAULT_VELOCITY_KEY: (np.zeros(3), time.monotonic())}

    def _prune_input_velocities(self):
        """ Lazily drop commanded velocities older than INPUT_VELOCITY_TTL_S.

        Called at read time (from move_direction_speed) rather than on a timer, so
        stale source keys are cleaned up as a side effect of the next combined move.
        The common case where nothing has expired is a cheap scan with no deletions.
        """
        now = time.monotonic()
        expired = [k for k, (_, ts) in self.input_velocities.items() if now - ts > INPUT_VELOCITY_TTL_S]
        for k in expired:
            del self.input_velocities[k]

    async def handle_command(self, message: bytes):
        """ Decodes a binary batch of commands """
        # betterproto .parse() returns a standard python dataclass
        batch = control.ControlBatchUpdate().parse(message)
        for update in batch.updates:
            r = await self._dispatch_update(update)

    async def _dispatch_update(self, item: control.ControlItem):
        # In betterproto2, 'oneof' fields appear as attributes. 
        # Only one will be non-None.
        # not that checking if the field is truthy is insufficient, as a default instance of the proto is false
        # and default instances can carry meaningful information such as zeroing out a value.
        
        # Standard Commands (Stop, Calibrate, Zero)
        if item.command is not None:
            r = await self._handle_common_command(item.command.name)

        # Movement Vector (Gamepad/AI Policy)
        elif item.move is not None:
            r = await self._handle_movement(item.move)

        # Setting gantry goal
        elif item.gantry_goal_pos is not None:
            r = await self._handle_gantry_goal_pos(tonp(item.gantry_goal_pos.pos))

        # Manual Spool Control
        elif item.jog_spool is not None:
            r = await self._handle_jog_spool(item.jog_spool)

        elif item.debug is not None:
            r = await self._handle_debug_command(item.debug)

        elif item.set_swing_cancellation is not None:
            r = await self._handle_set_swing_cancellation(item.set_swing_cancellation)

        elif item.single_component_action is not None:
            r = await self._handle_single_component_action(item.single_component_action)

        elif item.set_point is not None:
            asyncio.create_task(self._handle_set_point(item.set_point))

        elif item.popup_ack is not None:
            self._handle_popup_ack(item.popup_ack)

        elif item.add_relay_creds is not None:
            self._handle_add_relay_creds(item.add_relay_creds)

        elif item.set_zones is not None:
            self._handle_set_zones(item.set_zones)

        else:
            for field, handler in self._maneuver_controls.items():
                payload = getattr(item, field, None)
                if payload is not None:
                    r = await self._run_maneuver_handler(handler, False, None, None, payload)
                    break

    def _handle_set_zones(self, item: control.SetZones):
        """Replace the config's zones with ones edited in the UI. All or nothing: if any is
        invalid none are taken. Either way the UI is sent the zones in force, so a rejected
        edit snaps back."""
        problems = [p for zone in item.zones for p in validate_zone(zone)]
        if problems:
            logger.warning(f'Rejected zone edit: {"; ".join(problems)}')
            self.send_ui(pop_message=telemetry.Popup(message=f'Zone edit not saved: {problems[0]}'))
        else:
            # the wire carries 32 bit floats; rounding keeps 0.3 from being saved as 0.30000001
            for zone in item.zones:
                for p in zone.polygon:
                    p.x, p.y = round(p.x, 4), round(p.y, 4)
                if zone.circle is not None:
                    zone.circle.radius = round(zone.circle.radius, 4)
                    if zone.circle.center is not None:
                        c = zone.circle.center
                        c.x, c.y = round(c.x, 4), round(c.y, 4)
                if zone.z_min is not None:
                    zone.z_min = round(zone.z_min, 4)
                if zone.z_max is not None:
                    zone.z_max = round(zone.z_max, 4)
            self.config.zones = list(item.zones)
            save_config(self.config, self.config_path)
            self.zones.reload()
            logger.info(f'Zones edited in the UI: {[z.name for z in item.zones]}')
        self.send_ui(zones=telemetry.ZoneList(zones=list(self.config.zones)))

    async def _handle_set_point(self, item: control.SetPoint):
        """Set either the route source or destination (the To: and From: fields in the UI)"""
        logger.debug(f'_handle_set_point {item}')
        self.set_route(source=item.route_source or None, destination=item.route_destination or None)
        r = await self.flush_tele_buffer()

    def route(self):
        """The (source, destination) RoutePoints things are carried between."""
        return self.pnp_src, self.pnp_dst

    def set_route(self, source=None, destination=None):
        """Change either end of the route, save it, and show it in the UI's To: and From:."""
        if source is not None:
            self.pnp_src = source
            self.config.last_route_source = source
        if destination is not None:
            self.pnp_dst = destination
            self.config.last_route_destination = destination
        save_config(self.config, self.config_path)
        self.send_ui(task_status=telemetry.TaskStatus(
            route_source=self.pnp_src, route_destination=self.pnp_dst,
        ))

    def route_point_position(self, route_point):
        """Floor position of a route point, or None if it has none.

        Quiet about failures: this is consulted every targeting round, and NA (drop where
        each target says) genuinely has no single position.
        """
        if route_point == common.RoutePoint.ORIGIN:
            return np.zeros(3)
        name = ROUTE_POINT_TAG_NAMES.get(route_point)
        return self.named_position(name) if name is not None else None

    def named_position(self, name):
        """Last known room position of a named place, or None if it has never been seen."""
        if name not in self.config.named_positions:
            return None
        return tonp(self.config.named_positions[name])

    def set_named_position(self, name, position, save=True):
        """Remember a named place, show it in the UI, and write it out unless save is False."""
        self.config.named_positions[name] = fromnp(np.asarray(position, dtype=float))
        if save:
            save_config(self.config, self.config_path)
        self.send_ui(named_position=telemetry.NamedObjectPosition(
            position=fromnp(np.asarray(position, dtype=float)), name=name))

    async def _handle_single_component_action(self, item: control.SingleComponentAction):
        """Issue a special command to a single component"""
        client = None
        if item.is_gripper:
            client = self.gripper_client
        else:
            client = self.anchors.get(item.anchor_num, None)
        if client is not None:
            if item.action == control.ComponentAction.REBOOT:
                r = await client.send_commands({'reboot': None})
            elif item.action == control.ComponentAction.IDENTIFY:
                r = await client.send_commands({'identify': None})
            elif item.action == control.ComponentAction.TIGHTEN:
                r = await client.send_commands({'tighten': None})
            elif item.action == control.ComponentAction.RELAX:
                r = await client.send_commands({'relax': None})
            elif item.action == control.ComponentAction.SET_CAM_ANGLE and self.config.anchor_type == common.AnchorType.ARPEGGIO:
                self.config.anchors[item.anchor_num].indirect_line.cam_tilt = item.cam_angle
                save_config(self.config, self.config_path)
                self.anchors[item.anchor_num].updatePoseAndEye()
                self.send_ui(new_anchor_poses=telemetry.AnchorPoses(
                    poses=[a.pose for a in self.config.anchors],
                    eyelets=[a.indirect_line.eyelet_pos for a in self.config.anchors],
                    tilt=[a.indirect_line.cam_tilt for a in self.config.anchors],
                    swing_latency=self.config.swing_latency,
                    pole_type=self.config.gripper.pole_type,
                ))
            elif item.action == control.ComponentAction.SET_POLE_TYPE and item.pole_type is not None:
                await self.set_pole_type(item.pole_type)
            elif item.action == control.ComponentAction.SHUTDOWN:
                name = 'the gripper' if item.is_gripper else f'anchor {item.anchor_num}'
                await self.shutdown_one_bot(client, name)

    async def set_pole_type(self, pole_type: common.PoleType):
        """Record which pole is installed and re-derive everything hanging off it.

        Saved rather than held for the session: the pole is a property of the robot, and
        the calibration this precedes is stored against the geometry chosen here.

        The gripper fits its own swing model, so it needs the new length too - it is told
        once on connect and would otherwise keep the old frequency until it reboots.
        """
        if self.config.gripper.pole_type == pole_type:
            return
        self.config.gripper.pole_type = pole_type
        save_config(self.config, self.config_path)
        self.apply_pole_geometry()

        gc = self.gripper_client
        if gc is not None:
            gc.pendulum = swing.pendulum_for(self.config)
            await gc.send_config()
        logger.info(f'Pole type set to {pole_type.name}, '
                    f'swing length now {self.pole_geometry.swing_length:.3f}m')
        self.send_anchor_poses()

    def set_swing_cancellation(self, enabled: bool) -> bool:
        """Start or stop the swing cancellation task, idempotently.

        Enabling when it is already running (or disabling when it is already stopped) is a
        no-op, so callers can just declare the state they want. Returns whether the task was
        running before this call, which lets a caller decide if it needs to restart it later.
        """
        was_running = self.swing_cancellation_task is not None and not self.swing_cancellation_task.done()
        if enabled and not was_running:
            self.swing_cancellation_task = asyncio.create_task(self.run_swing_cancellation())
        elif not enabled and was_running:
            self.swing_cancellation_task.cancel()
        return was_running

    @asynccontextmanager
    async def prefer_swing_cancellation(self):
        """Run a block with swing cancellation on, for a robot that has one which works.

        Only a calibration run that watched a test swing actually damp sets
        swing_cancellation_verified, so a robot whose check failed, or one calibrated before
        the check existed, is left alone instead. That is the conservative half of the trade:
        cancellation drives the spools from the gripper's IMU, and where the geometry or the
        latency is off it pumps the swing rather than damping it, which is worse than the
        swing it was asked to remove.

        The state on the way in is restored on the way out, so this states a preference for
        the length of the block without overriding the operator's switch."""
        if not self.config.swing_cancellation_verified:
            logger.debug('Swing cancellation not verified on this robot; leaving it as it is')
            yield
            return
        if self.gripper_client is None:
            # it reads the gripper's IMU, so without one it has nothing to cancel from
            logger.debug('No gripper connected; leaving swing cancellation as it is')
            yield
            return
        was_running = self.set_swing_cancellation(True)
        try:
            yield
        finally:
            self.set_swing_cancellation(was_running)

    async def _handle_set_swing_cancellation(self, item: control.SetSwingCancellation):
        logger.info(f'Swing cancellation set {item.enabled}')
        if item.enabled:
            if self.gripper_client is None:
                self.send_ui(pop_message=telemetry.Popup(
                    message=f'Swing cancellation requires a connected gripper'
                ))
                return
        self.set_swing_cancellation(item.enabled)

    async def run_swing_cancellation(self):
        """ Task which adds swing cancellation inputs. """

        # config.swing_latency is the round trip time between an IMU measurement on the
        # gripper and our input moving the spools. Tune it with calibrate_swing_latency
        # (the 'swinglatencycal' debug command). It varies by host machine.
        try:
            self.send_ui(swing_cancellation_state=telemetry.SwingCancellationState(enabled=True, present='.'))
            r = await self.flush_tele_buffer()
            self.active_set.add(SWING_VELOCITY_KEY)
            while self.run_command_loop:
                if self.gripper_client is None:
                    await asyncio.sleep(1)
                    continue
                vel2 = self.gripper_client.compute_swing_correction(time.time() + self.config.swing_latency)
                if vel2 is not None:
                    await self.move_direction_speed(np.array([vel2[0], vel2[1], 0]), key=SWING_VELOCITY_KEY, downward_bias=0)
                await asyncio.sleep(1/100)
        except asyncio.CancelledError:
            pass
        finally:
            self.active_set.remove(SWING_VELOCITY_KEY)
            self.send_ui(swing_cancellation_state=telemetry.SwingCancellationState(enabled=False, present='.'))
            r = await self.flush_tele_buffer()
            self.slow_stop_all_spools()

    def set_height_hold(self, enabled: bool) -> bool:
        """Start or stop the camera based height hold. Returns whether it was running."""
        was_running = self.height_hold_task is not None and not self.height_hold_task.done()
        if enabled and not was_running:
            self.height_hold_task = asyncio.create_task(self.run_height_hold())
        elif not enabled and was_running:
            self.height_hold_task.cancel()
        return was_running

    @property
    def gantry_accel_limit(self):
        """Lateral gantry acceleration limit in m/s^2 from the config, None when off or
        suspended."""
        if self._stabilizers_suspended:
            return None
        return self.config.gantry_accel_limit or None

    @property
    def input_shaper(self):
        """Name of the input shaper in use from INPUT_SHAPERS, None when off or suspended."""
        name = self.config.input_shaper
        if self._shaping_suspended or name not in INPUT_SHAPERS:
            return None
        return name

    @property
    def accel_sink_gain(self):
        """Accel sink gain in seconds from the config, None when off or suspended."""
        if self._stabilizers_suspended:
            return None
        return self.config.accel_sink_gain or None

    @contextlib.contextmanager
    def suspend_input_shaping(self):
        """Turn input shaping off for the duration. Swing cancellation tuning needs it off:
        shaping is built to keep the gantry from exciting the swing, which is exactly what
        inducing a test swing has to do."""
        self._shaping_suspended += 1
        self._reset_shaper(self._accel_limited_vel)
        try:
            yield
        finally:
            self._shaping_suspended -= 1
            self._reset_shaper(self._accel_limited_vel)

    @contextlib.contextmanager
    def suspend_stabilizers(self):
        """Turn off everything that smooths or corrects the gantry's motion on its own, for a
        measurement of how the gripper swings when driven: input shaping, the acceleration
        limit, the acceleration sink and the marker yaw hold. Swing cancellation is left to the
        caller, which usually wants it off while measuring and on to settle in between. The
        height hold already stands aside for any motion task."""
        self._stabilizers_suspended += 1
        try:
            with self.suspend_input_shaping(), self.suspend_marker_yaw_hold():
                yield
        finally:
            self._stabilizers_suspended -= 1

    async def set_gantry_accel_limit(self, limit):
        """Limit gantry acceleration to limit m/s^2, or stop limiting it if None. Saved."""
        self.config.gantry_accel_limit = limit or 0.0
        self.save_config()
        logger.info(f'Gantry acceleration limit {"off" if limit is None else f"{limit} m/s^2"}')
        if limit is None:
            # a ramp cut short would leave the gantry at a partial velocity until the next move
            await self._send_combined_velocity()

    async def set_input_shaper(self, name):
        """Shape lateral gantry velocity with the named shaper from INPUT_SHAPERS, or stop if
        None. Saved."""
        self.config.input_shaper = name or 'off'
        self.save_config()
        if self._shaping_suspended:
            logger.info('Input shaping is suspended for swing tuning; the new setting applies after')
        logger.info(f'Input shaping {name or "off"}, period {self.pendulum.period:.3f}s')
        self._reset_shaper(self._accel_limited_vel)
        if name is None:
            # a shaped transition cut short would leave the gantry at a partial velocity
            await self._send_combined_velocity()

    def _shaper_impulses(self):
        """[(delay in seconds, weight)] of the current shaper."""
        return [(d * self.pendulum.period, w) for d, w in INPUT_SHAPERS[self.input_shaper]]

    def _reset_shaper(self, velocity):
        """Treat velocity as having been the shaper's input forever, so its output is velocity."""
        self._shape_history = [(-np.inf, np.array(velocity[:2], dtype=float))]

    def _shape_input(self, target):
        """target with its lateral part input shaped. The vertical part passes through."""
        now = time.monotonic()
        lateral = np.array(target[:2], dtype=float)
        if not np.array_equal(lateral, self._shape_history[-1][1]):
            self._shape_history.append((now, lateral))
        impulses = self._shaper_impulses()
        longest = impulses[-1][0]
        # drop inputs that no delayed copy can reach any more
        while len(self._shape_history) > 1 and self._shape_history[1][0] <= now - longest:
            self._shape_history.pop(0)

        def input_at(t):
            for ts, v in reversed(self._shape_history):
                if ts <= t:
                    return v
            return self._shape_history[0][1]

        shaped = sum(w * input_at(now - d) for d, w in impulses)
        if len(self._shape_history) > 1:
            self._ensure_settle_task()
        return np.array([shaped[0], shaped[1], target[2]])

    async def set_accel_sink(self, gain):
        """Sink the gantry by gain seconds times its lateral acceleration, or stop if None. Saved."""
        self.config.accel_sink_gain = gain or 0.0
        self.save_config()
        logger.info(f'Acceleration sink {"off" if gain is None else f"gain {gain} s"}')
        if gain is None and self._accel_sink_vz != 0.0:
            await self._send_combined_velocity()

    def _accel_sink(self, lateral):
        """Downward velocity for sending lateral velocity now, from its acceleration over the
        last ACCEL_SINK_WINDOW_S. Recorded even when off, so turning it on doesn't see a jump."""
        now = time.monotonic()
        lateral = np.array(lateral, dtype=float)
        if not np.array_equal(lateral, self._sink_history[-1][1]):
            self._sink_history.append((now, lateral))
        start = now - ACCEL_SINK_WINDOW_S
        while len(self._sink_history) > 1 and self._sink_history[1][0] <= start:
            self._sink_history.pop(0)
        if self.accel_sink_gain is None:
            return 0.0
        # the history holds only the one value from before the window starts
        accel = (lateral - self._sink_history[0][1]) / ACCEL_SINK_WINDOW_S
        vz = -self.accel_sink_gain * float(np.linalg.norm(accel))
        if vz != 0.0:
            self._ensure_settle_task()
        return vz

    def _reset_accel_sink(self):
        self._sink_history = [(-np.inf, np.zeros(2))]
        self._accel_sink_vz = 0.0

    def _shaper_settled(self):
        return self.input_shaper is None or len(self._shape_history) <= 1

    def _ensure_settle_task(self):
        if self._settle_task is None or self._settle_task.done():
            self._settle_task = asyncio.create_task(self._run_settle())

    def _limit_acceleration(self, target):
        """target, with as much of the lateral change toward it as the acceleration limit allows
        since the last send. The vertical component passes through. Starts the settle task when it
        falls short."""
        now = time.monotonic()
        dt = min(now - self._accel_limited_t, GANTRY_ACCEL_MAX_DT_S)
        self._accel_limited_t = now
        change = target - self._accel_limited_vel
        change[2] = 0.0
        max_change = self.gantry_accel_limit * dt
        norm = np.linalg.norm(change)
        self._accel_caught_up = norm <= max_change
        if self._accel_caught_up:
            self._accel_limited_vel = np.array(target, dtype=float)
        else:
            self._accel_limited_vel = self._accel_limited_vel + change * (max_change / norm)
            self._accel_limited_vel[2] = target[2]
            self._ensure_settle_task()
        return self._accel_limited_vel

    async def _run_settle(self):
        """Keep re-sending the combined velocity until the limiter and shaper have caught up
        with the command, since a step command may be sent only once."""
        try:
            while ((self.gantry_accel_limit is not None and not self._accel_caught_up)
                   or not self._shaper_settled() or self._accel_sink_vz != 0.0):
                await asyncio.sleep(GANTRY_ACCEL_STEP_S)
                await self._send_combined_velocity()
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception('Gantry velocity settling failed')

    def _height_hold_paused(self):
        """Whether something other than driving owns the gantry's height right now: a motion
        task or seek sends its own line speeds, which a correction summed into them would
        disturb, and a gripper at or near the floor is not meant to be held up."""
        if self.motion_task is not None and not self.motion_task.done():
            return True
        if self._seek_task is not None and not self._seek_task.done():
            return True
        laser = self.laser_range()
        return laser is not None and laser < HEIGHT_HOLD_MIN_RANGE_M

    @contextlib.contextmanager
    def suspend_marker_yaw_hold(self):
        """Keep the marker yaw hold off the wrist for the duration, for work that sets the
        wrist where it wants it and measures from there."""
        self._marker_yaw_hold_suspensions += 1
        try:
            yield
        finally:
            self._marker_yaw_hold_suspensions -= 1

    def _marker_yaw_hold_active(self):
        """Whether the marker yaw hold should be steering the wrist at all right now."""
        client = self.gripper_client
        return (self.marker_yaw_hold_enabled
                and self._marker_yaw_hold_suspensions == 0
                and not self._gantry_parked()
                and self.pole_geometry.bar_radius is not None
                and client is not None and client.connected
                and not client.calibrating_room_spin
                and self.config.gripper.frame_room_spin is not None
                and self.pe.marker_yaw is not None)

    async def run_marker_yaw_hold(self):
        """Task which keeps the gripper at a constant room heading on the slanted marker,
        turning the wrist against the hang bar's yaw. See MARKER_YAW_HOLD_PERIOD_S.

        The heading held is wherever the gripper was left: once nothing else has turned the
        wrist for MARKER_YAW_HOLD_QUIET_S and it has come to rest, get_spin is read and held.
        get_spin already takes the bar's yaw into account, so the wrist angle that holds it
        follows from unrolled_wrist_angle_for_spin as the gantry moves. Any other wrist
        command drops the held heading, and the hold takes up the new one once that command
        is done with the wrist. Does nothing on markers that do not turn.
        """
        held = None          # the room heading being held, or None while there is none
        seen_command = None  # the client's last_wrist_command_t when held was taken
        last_wrist = None
        steady = 0
        sent = None
        while self.run_command_loop:
            await asyncio.sleep(MARKER_YAW_HOLD_PERIOD_S)
            try:
                if not self._marker_yaw_hold_active():
                    held = None
                    continue
                client = self.gripper_client
                wrist = float(self.datastore.winch_line_record.getLast()[1])
                steady = steady + 1 if last_wrist is not None and abs(wrist - last_wrist) < MARKER_YAW_HOLD_STEADY_DEG else 0
                last_wrist = wrist
                now = time.monotonic()
                if held is not None and client.last_wrist_command_t != seen_command:
                    # something else is turning the wrist; let it, and hold where it leaves it
                    held = None
                if held is None:
                    if (now - client.last_wrist_command_t < MARKER_YAW_HOLD_QUIET_S
                            or now < client.wrist_busy_until
                            or steady < MARKER_YAW_HOLD_STEADY_PERIODS):
                        continue
                    held = client.get_spin()
                    seen_command = client.last_wrist_command_t
                    sent = None
                    logger.debug(f'Marker yaw hold: holding heading {np.degrees(held):.1f} deg')
                    continue
                target = clamp(client.unrolled_wrist_angle_for_spin(held), 0, 1080)
                if abs(target - wrist) > MARKER_YAW_HOLD_DEADBAND_DEG and (
                        sent is None or abs(target - sent) > MARKER_YAW_HOLD_DEADBAND_DEG / 4):
                    await client.send_commands({'set_wrist_angle': target}, wrist_hold=True)
                    sent = target
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception('Marker yaw hold failed a step')
                held = None

    async def run_height_hold(self):
        """Task which holds the gantry at the height it was driven to. See HEIGHT_HOLD_PERIOD_S.

        The target starts at the estimated height and moves only with the commanded vertical
        speed. The correction is only applied while the gantry is being driven, so a stopped
        gantry is never moved by it, and only while the cameras see the gantry; in a blind
        stretch the target is kept and the drift is taken out once it is seen again.
        """
        logger.info('Height hold on')
        target = None
        sent = 0.0
        last = time.monotonic()
        try:
            self.active_set.add(HEIGHT_HOLD_VELOCITY_KEY)
            while self.run_command_loop:
                await asyncio.sleep(HEIGHT_HOLD_PERIOD_S)
                now = time.monotonic()
                dt, last = now - last, now
                z = float(self.pe.gant_pos[2])
                seen = time.time() - self.pe.last_visual_time < HEIGHT_HOLD_MAX_SIGHTING_AGE_S
                paused = self._height_hold_paused()
                vz = 0.0
                if target is None or paused:
                    target = z
                else:
                    target += float(self.drive_velocity[2]) * dt
                    error = target - z
                    driven = np.linalg.norm(self.drive_velocity) > HEIGHT_HOLD_DRIVE_MPS
                    if seen and driven and abs(error) > HEIGHT_HOLD_DEADBAND_M:
                        vz = float(np.clip(HEIGHT_HOLD_GAIN * error, -HEIGHT_HOLD_MAX_MPS, HEIGHT_HOLD_MAX_MPS))
                if self.pe.recorder:
                    self.pe.recorder.log('hh', target, z, vz, bool(seen))
                if paused:
                    # whatever owns the gantry sends its own line speeds; only drop our part
                    self.input_velocities[HEIGHT_HOLD_VELOCITY_KEY] = (np.zeros(3), time.monotonic())
                    sent = 0.0
                elif abs(vz - sent) >= HEIGHT_HOLD_RESEND_MPS or (vz == 0.0 and sent != 0.0):
                    await self.move_direction_speed(np.array([0.0, 0.0, vz]), key=HEIGHT_HOLD_VELOCITY_KEY)
                    sent = vz
                else:
                    # keep the entry from expiring without sending a move
                    self.input_velocities[HEIGHT_HOLD_VELOCITY_KEY] = (np.array([0.0, 0.0, sent]), time.monotonic())
        except asyncio.CancelledError:
            pass
        finally:
            self.input_velocities.pop(HEIGHT_HOLD_VELOCITY_KEY, None)
            self.active_set.discard(HEIGHT_HOLD_VELOCITY_KEY)
            logger.info('Height hold off')

    async def _induce_swing(self, direction=np.array([1.0, 0.0, 0.0]), cycles=2, speed=0.05):
        """Pump the gripper into a swing by driving the gantry back and forth at
        the pendulum's resonant frequency.
        """
        direction = np.asarray(direction, dtype=float)
        # shaping would cancel the very swing this is pumping up, and the other stabilizers
        # would reshape it
        with self.suspend_stabilizers():
            try:
                for _ in range(cycles):
                    await self.move_direction_speed(direction, speed, downward_bias=0)
                    await asyncio.sleep(self.pendulum.half_period)
                    await self.move_direction_speed(-direction, speed, downward_bias=0)
                    await asyncio.sleep(self.pendulum.half_period)
            finally:
                self.slow_stop_all_spools()

    async def measure_pendulum_length(self, decay_s=None):
        """Measure what the gripper actually swings as, and report it against the config.

        The pole a robot has is recorded in config.gripper.pole_type, but the number behind
        it is an effective pendulum length: the gripper is a body with its own moment of
        inertia, not a weight on a string, so the length that sets the swing frequency is
        not something to measure with a tape. Swinging it and reading the frequency back
        off the gyro is. Use this after changing a pole, a marker, or anything that moves
        the gripper's mass, and put the answer in definitions.POLE_GEOMETRY.

        The gripper's published swing model is no use here: it is fitted assuming the
        configured frequency, so it would only ever confirm what it was told. This records
        the raw gyro instead, over a free decay with nothing cancelling or driving it.

        This is a motion task. Run it hanging clear, with room to swing.
        """
        # long enough for the spectrum to resolve the peak, short enough that the swing has
        # not decayed into the noise by the end of it
        decay_s = decay_s or 20.0

        gc = self.gripper_client
        if gc is None:
            logger.warning('Measuring the pendulum requires a connected gripper')
            return None

        def report(action):
            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=100.0, name="Measure Pendulum", current_action=action))

        # anything still driving the gantry would show up in the gyro as a second frequency
        was_cancelling = self.set_swing_cancellation(False)
        try:
            await gc.record_raw_gyro(True)
            logger.info('Inducing a swing to measure the pendulum')
            report('Inducing a swing...')
            await self._induce_swing()
            logger.info(f'Letting it swing freely for {decay_s:.0f}s')
            report(f'Recording a free swing for {decay_s:.0f}s...')
            await asyncio.sleep(decay_s)
        finally:
            await gc.record_raw_gyro(False)
            self.slow_stop_all_spools()
            if was_cancelling:
                self.set_swing_cancellation(True)
        # the last samples are still in flight when recording stops
        await asyncio.sleep(0.5)

        samples = gc.collect_raw_gyro()
        freq, length = swing.measure_pendulum(samples)
        if freq is None:
            message = (f'No swing found in {len(samples)} gyro samples. Is the IMU '
                       f'installed, and did the gripper have room to swing?')
            logger.warning(message)
            report(message)
            return None

        configured = self.pendulum.length
        logger.info(f'Measured swing {freq:.4f} Hz ({1 / freq:.3f}s period) from '
                    f'{len(samples)} gyro samples over {samples[-1, 0] - samples[0, 0]:.1f}s')
        logger.info(f'Effective pendulum length {length:.4f} m; configured '
                    f'{configured:.4f} m ({(length - configured) * 1000:+.0f} mm)')
        report(f'{freq:.4f} Hz, effective length {length:.4f} m '
               f'(configured {configured:.4f} m, {(length - configured) * 1000:+.0f} mm off)')
        return length

    async def _identify_pole_type(self, record_s=None):
        """Set config.gripper.pole_type from how the gripper actually swings.

        The pole sets the frequency every swing-latency trial is phased against, so it is
        worth reading rather than trusting: tuned against the wrong pole, the correction
        lands a fraction of a period out and nothing damps well. The gripper's published
        swing model is no use for this, being fitted at the configured frequency, so this
        times a free swing off the raw gyro the way measure_pendulum_length does.

        Only the CARBON270 has to come out right - see swing.nearest_pole_type. Returns the
        pole it settled on, or None when the swing could not be read, leaving the configured
        pole standing. This is a motion task and induces a swing.
        """
        # long enough for measure_swing_frequency to have the swings it wants to time,
        # short enough not to add much to a calibration that already induces one per trial
        record_s = record_s or 12.0

        gc = self.gripper_client
        if gc is None:
            return None

        # anything still driving the gantry would put a second frequency in the gyro
        was_cancelling = self.set_swing_cancellation(False)
        try:
            # Recording starts after the induction, not before it. _induce_swing pumps at
            # the configured half period, so on a misconfigured pole it drives off
            # resonance, and leaving that in the record would offer the spectrum a peak at
            # the very frequency this is trying not to take on faith. The free swing that
            # follows is at the pole's own frequency whatever pumped it.
            await self._induce_swing()
            await gc.record_raw_gyro(True)
            await asyncio.sleep(record_s)
        finally:
            await gc.record_raw_gyro(False)
            self.slow_stop_all_spools()
            if was_cancelling:
                self.set_swing_cancellation(True)
        # the last samples are still in flight when recording stops
        await asyncio.sleep(0.5)

        samples = gc.collect_raw_gyro()
        freq, length = swing.measure_pendulum(samples)
        if freq is None:
            logger.warning(f'Pole identification: no swing in {len(samples)} gyro samples; '
                           f'keeping the configured pole')
            return None

        pole_type, mismatch = swing.nearest_pole_type(length)
        if pole_type is None:
            logger.warning(f'Pole identification: {freq:.3f} Hz is an effective length of '
                           f'{length:.3f} m, {mismatch * 1000:.0f} mm from the nearest pole; '
                           f'keeping the configured pole')
            return None

        was = self.config.gripper.pole_type
        if pole_type == common.PoleType.CARBON270 and was == common.PoleType.CARBON270_SLANT:
            # the same pole; which marker it carries came from the marker's tag
            pole_type = was
        logger.info(f'Pole identification: {freq:.3f} Hz, effective length {length:.3f} m, '
                    f'nearest pole {pole_type.name} ({mismatch * 1000:.0f} mm off)')
        if pole_type != was:
            logger.warning(f'Pole identification: measured {pole_type.name} where '
                           f'{was.name} was configured. Whatever this run fitted before now '
                           f'used the old pole, so rerun calibration after it finishes.')
        await self.set_pole_type(pole_type)
        return pole_type

    def swing_calibration(self):
        """The SwingCalibration in use, to hand to restore_swing_calibration if what
        replaces it turns out no better."""
        return SwingCalibration(self.config.gripper.frame_room_spin, self.config.swing_latency,
                                self.config.gripper.pole_type, self.config.swing_cancellation_verified)

    async def restore_swing_calibration(self, saved):
        """Go back to a SwingCalibration taken earlier, and save it."""
        # everything but the pole before the first await, so a cancel cannot split them
        self.config.gripper.frame_room_spin = saved.frame_room_spin
        self.config.swing_cancellation_verified = saved.verified
        self._broadcast_swing_latency(saved.swing_latency)
        self.save_config()
        await self.set_pole_type(saved.pole_type)

    def _broadcast_swing_latency(self, latency):
        """Set config.swing_latency (in memory) and tell the UI. Does not persist;
        callers save_config only once a value is committed."""
        self.config.swing_latency = float(latency)
        # calibrated rides along because an omitted enum arrives at the UI as
        # CALIBRATEDSTATUS_UNSET, indistinguishable from a robot that lost its calibration.
        self.send_ui(new_anchor_poses=telemetry.AnchorPoses(
            swing_latency=self.config.swing_latency,
            calibrated=self.config.calibrated_status))

    async def _recenter_gantry(self, center_pos):
        """Drive the gantry back to center_pos and stop."""
        await self.seek_goal(np.array(center_pos, dtype=float), head_turn=False, auto_altitude=False)
        self.slow_stop_all_spools()

    async def _recenter_gantry_if_drifted(self, center_pos, drift_limit_m):
        """Recenter only if the gantry has wandered past drift_limit_m. Running swing
        cancellation slowly pushes the gantry off-center (and, because it hangs from
        four lines, upward), so we pull it back between trials to keep them comparable
        and stay in the workspace."""
        drift = np.linalg.norm(self.pe.gant_pos - center_pos)
        if drift <= drift_limit_m:
            return
        logger.info(f'Gantry drifted {drift:.2f} m; recentering')
        await self._recenter_gantry(center_pos)

    async def verify_swing_cancellation(self, log_context, popup_context=None):
        """Re-test swing cancellation against the geometry as it now stands, record the
        verdict, and switch it on only if it passed. True if it did.

        _measure_swing_residual induces a swing, runs cancellation, and reports the leftover
        swing (or the safety cap / no reading if it pumped or drifted). Anything that isn't a
        clearly-damped low residual leaves it OFF. The verdict outlives the process:
        prefer_swing_cancellation reads it to decide whether it may turn cancellation on by
        itself. log_context and popup_context say what changed, for the log and the popup;
        without popup_context a failure is only logged.
        """
        # (s) how long passive_safety holds the torque off after a tension trip, and a little
        TENSION_BACKOFF_S = 1.5
        center_pos = self.gantry_position()
        self.tension_over_limit = False  # a stale trip would end the test before it started
        residual, aborted = await self._measure_swing_residual(self.config.swing_latency, center_pos)
        self.config.swing_cancellation_verified = (
            residual is not None and residual < swing.VERIFIED_RESIDUAL_RAD)
        save_config(self.config, self.config_path)
        if self.config.swing_cancellation_verified:
            logger.info(f'Swing cancellation damps {log_context} (residual {np.degrees(residual):.1f} deg); enabling.')
            self.set_swing_cancellation(True)
        else:
            detail = aborted or (f'{np.degrees(residual):.1f} deg residual' if residual is not None else 'no reading')
            logger.warning(f'Swing cancellation did not damp {log_context} ({detail}); leaving it OFF.')
            self.set_swing_cancellation(False)
            if popup_context is not None:
                self.send_ui(pop_message=telemetry.Popup(
                    message=f'Swing cancellation did not damp {popup_context} and was left OFF. Re-check the calibration before running.'))
            if aborted == 'tension':
                # only reached by a task that outlives a trip, which must not move until the
                # motors hold again
                await asyncio.sleep(TENSION_BACKOFF_S)
                self.tension_over_limit = False
        return self.config.swing_cancellation_verified

    async def _measure_swing_residual(self, latency, center_pos):
        """Run swing cancellation at `latency` and return how much the swing still
        settles to (the residual), plus an abort reason or None.

        A good latency drives the swing to nothing; a bad one leaves a steady
        residual swing. So we induce a fresh swing, run cancellation for a while,
        and report the average swing over the last few periods. Lower is better.

        Returns (residual, abort_reason); see Pendulum.trial_residual for what each abort
        scores.
        """
        RUN_PERIODS = 6.4          # how many pendulum periods to run cancellation per trial (main time cost)
        SETTLE_S = 0.5             # pause after inducing, before turning cancellation on
        DRIFT_LIMIT_M = 0.6        # stop early if the gantry wanders this far
        LOOP_S = 1 / 100

        gc = self.gripper_client

        # A fresh, modest swing so every candidate starts comparably. Cancellation
        # is off during the settle pause, so it cannot pump.
        await self._induce_swing()
        await asyncio.sleep(SETTLE_S)

        gc._swing_position_offset = np.zeros(2)
        gc._last_future_time = 0
        self._broadcast_swing_latency(latency)

        ts, amps = [], []
        self.active_set.add(SWING_VELOCITY_KEY)
        self.send_ui(swing_cancellation_state=telemetry.SwingCancellationState(enabled=True, present='.'))
        start = time.time()
        aborted = None
        try:
            while (t := time.time() - start) < RUN_PERIODS * self.pendulum.period:
                now = time.time()
                v = gc.compute_swing_correction(now + latency)
                vx, vy = (float(v[0]), float(v[1])) if v is not None else (0.0, 0.0)
                vz = swing.altitude_hold_velocity(center_pos[2] - self.pe.gant_pos[2])
                await self.move_direction_speed(np.array([vx, vy, vz]), key=SWING_VELOCITY_KEY, downward_bias=0)
                # passive_safety raised a tension trip; bail out so the caller can back off and retry.
                if self.tension_over_limit:
                    aborted = 'tension'
                    logger.warning(f'latency {latency:.3f}s tripped the tension limit; stopping to recover')
                    break
                amp = gc.get_swing_amplitude()
                if amp is not None:
                    ts.append(t)
                    amps.append(amp)
                    if amp > swing.SAFETY_AMP_RAD:
                        aborted = 'amp_cap'
                        logger.warning(f'latency {latency:.3f}s pumped past cap; stopping (counts as bad)')
                        break
                if np.linalg.norm(self.pe.gant_pos - center_pos) > DRIFT_LIMIT_M:
                    aborted = 'drift'
                    logger.warning(f'latency {latency:.3f}s drifted too far; stopping')
                    break
                await asyncio.sleep(LOOP_S)
        finally:
            self.input_velocities[SWING_VELOCITY_KEY] = (np.zeros(3), time.monotonic())
            self.active_set.discard(SWING_VELOCITY_KEY)
            self.slow_stop_all_spools()
            self.send_ui(swing_cancellation_state=telemetry.SwingCancellationState(enabled=False, present='.'))

        return self.pendulum.trial_residual(ts, amps, aborted), aborted

    async def calibrate_swing_latency(self, progress_range=None, progress_name='Calibration'):
        """Tune config.swing_latency, with input shaping and the other stabilizers off
        throughout (see suspend_stabilizers). See _tune_swing_latency."""
        with self.suspend_stabilizers():
            return await self._tune_swing_latency(progress_range, progress_name)

    async def _tune_swing_latency(self, progress_range=None, progress_name='Calibration'):
        """Tune config.swing_latency by finding the value that damps the swing best.

        A good latency drives the swing to nothing; a bad one leaves a steady
        residual swing. So we try a range of latencies, measure the leftover swing at
        each, and keep the one that leaves the least. Every candidate stays close
        enough to the ideal that it damps (rather than pumps), so nothing gets
        thrown around.

        The coarse pass spreads its candidates across the whole range (0.2, 0, 0.4) rather
        than sweeping a narrow one: the ideal latency depends on host event-loop contention.
        A spread this wide means the outer candidates can pump rather than damp, but the
        safety amplitude cap stops those early, and whichever candidate is nearest the ideal
        still yields a clean, low residual to lock onto.

        0.2 is tried first because it is the middle of the range, and a coarse trial under
        COARSE_GOOD_ENOUGH_RAD is close enough to refine around directly. Stopping there skips
        the two candidates most likely to pump, and the fine pass that follows supplies the
        trials MIN_TRIALS wants.

        Either pass ends outright on a trial under EXCELLENT_RESIDUAL_RAD: that is as well as
        this can damp, so the remaining trials could only tie it, and that latency is taken
        without waiting for MIN_TRIALS.
        """
        DRIFT_LIMIT_M = 0.6          # recenter between trials once drift exceeds this
        MIN_TRIALS = 3               # need at least this many good trials to choose
        TENSION_BACKOFF_S = 1.1      # wait this long after a tension trip before retrying a trial
        MAX_TENSION_RETRIES = 3      # give up (and abort) if a single trial keeps tripping tension

        def report_progress(pct, action):
            """Progress for the enclosing operation, or nothing if the caller wants none.

            The end of progress_range doubles as this routine's completion: for a standalone
            run that is 100, which is what clears the UI's progress bar, and for a run nested
            in full calibration it is just the next step's starting percentage.
            """
            if progress_range is None:
                return
            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=pct, name=progress_name, current_action=action))

        def finish(action):
            report_progress(progress_range[1] if progress_range else 0.0, action)

        if self.gripper_client is None:
            logger.warning('Swing latency calibration requires a connected gripper')
            finish('Swing latency tuning needs a connected gripper')
            return None

        # Before anything is tuned: the pole decides the frequency the trials below are
        # phased against, and the operator picking it from a list is the weakest link in
        # that chain. Ahead of center_pos so it is taken where the trials will actually run.
        report_progress(progress_range[0] if progress_range else 0.0,
                        'Identifying the gripper pole')
        await self._identify_pole_type()

        original_latency = self.config.swing_latency
        center_pos = np.array(self.pe.gant_pos, dtype=float)
        all_results = []      # (latency, residual) from every reliable trial
        excellent = None      # latency of a trial good enough to end the calibration outright

        async def sweep(cands, stop_below=None):
            nonlocal excellent
            out = []
            for idx,lat in enumerate(cands):
                if progress_range is not None:
                    start_pct, end_pct = progress_range
                    pct = start_pct + (end_pct - start_pct) * (idx + 1) / (len(cands) + 1)
                    report_progress(pct, f"Tuning swing cancellation {idx + 1}/{len(cands)} ({lat})")

                lat = float(lat)
                # A tension trip during a trial is recoverable: wait for the back-off, move
                # back to the swing cal starting position, and retry this same latency. Only a
                # trial that keeps tripping gives up and aborts the whole calibration.
                attempts = 0
                while True:
                    await self._recenter_gantry_if_drifted(center_pos, DRIFT_LIMIT_M)
                    residual, aborted = await self._measure_swing_residual(lat, center_pos)
                    if aborted != 'tension':
                        break
                    attempts += 1
                    if attempts > MAX_TENSION_RETRIES:
                        logger.warning(f'Tension kept exceeding the limit at latency {lat:.3f}s; aborting calibration')
                        # leave tension_over_limit set so the abort reports the real reason
                        self._cancel_motion_task(
                            self.motion_task, 'tension',
                            f'a line went over the safe tension {attempts} times in a row '
                            f'at latency {lat:.3f} s')
                        await asyncio.sleep(0)  # let the cancellation take effect
                        return out
                    logger.warning(f'Tension over limit during latency {lat:.3f}s trial (attempt {attempts}); waiting {TENSION_BACKOFF_S}s and returning to start')
                    await asyncio.sleep(TENSION_BACKOFF_S)
                    self.tension_over_limit = False  # cleared after the back-off so the retry starts fresh
                    await self._recenter_gantry(center_pos)
                tag = f' [{aborted}]' if aborted else ''
                if residual is not None:
                    out.append((lat, residual))
                    all_results.append((lat, residual))
                    logger.info(f'swing_latency {lat:.3f}s -> residual {residual*1000:.0f} mrad ({np.degrees(residual):.1f} deg){tag}')
                    if residual < swing.EXCELLENT_RESIDUAL_RAD:
                        logger.info(f'swing_latency {lat:.3f}s damps to under '
                                    f'{swing.EXCELLENT_RESIDUAL_RAD*1000:.0f} mrad; taking it and '
                                    f'skipping the remaining trials')
                        excellent = lat
                        return out
                    if stop_below is not None and residual < stop_below:
                        logger.info(f'swing_latency {lat:.3f}s already damps below {stop_below*1000:.0f} mrad; '
                                    f'skipping the remaining coarse candidates and refining around it')
                        return out
                else:
                    logger.info(f'swing_latency {lat:.3f}s -> unreliable, excluded{tag}')
                await asyncio.sleep(0.3)
            return out

        self.tension_over_limit = False  # clear any stale trip so the first trial isn't cut short
        try:
            # let passive_safety recover (not abort) on a tension trip here
            with self.override_safety(on_over_tension=OverTension.NOTIFY):
                coarse = await sweep(swing.COARSE_CANDS, stop_below=swing.COARSE_GOOD_ENOUGH_RAD)
                if coarse and excellent is None:
                    best_coarse = min(coarse, key=lambda r: r[1])[0]
                    # Recenter before the fine pass so the trials we care about start with
                    # full drift headroom and don't get cut short.
                    await self._recenter_gantry(center_pos)
                    # skip latencies the coarse pass already measured; the fine spread is
                    # centered on the winner, so it always lands on it again
                    await sweep(swing.fine_candidates(best_coarse, [lat for lat, _ in all_results]))
        except asyncio.CancelledError:
            # Reported here rather than left to the caller: a standalone run has no outer
            # handler to clear the progress bar for it.
            finish('Aborted: line tension exceeded the safe limit' if self.tension_over_limit
                   else 'Swing latency tuning cancelled')
            raise
        finally:
            # Do not clear tension_over_limit here: on a max-retry abort it must survive to the
            # calibration's CancelledError handler so it can report the tension reason.
            self.input_velocities[SWING_VELOCITY_KEY] = (np.zeros(3), time.monotonic())
            self.active_set.discard(SWING_VELOCITY_KEY)
            self.slow_stop_all_spools()
            self.send_ui(swing_cancellation_state=telemetry.SwingCancellationState(enabled=False, present='.'))
            # Each trial puts its latency in the config, and anything may save the config
            # meanwhile. Only a result chosen below replaces the original.
            self._broadcast_swing_latency(original_latency)
            self.save_config()
            await self._recenter_gantry(center_pos)

        if excellent is not None:
            # A single trial this good outranks a range picked from mediocre ones, so it
            # stands on its own without the MIN_TRIALS worth of context they need.
            best = excellent
            self._broadcast_swing_latency(best)
            self.config.swing_cancellation_verified = True
            save_config(self.config, self.config_path)
            logger.info(f'Calibrated swing_latency = {best:.3f}s (residual '
                        f'{min(r for _, r in all_results)*1000:.0f} mrad, damps)')
            finish(f'Swing latency set to {best:.3f}s')
            return best

        if len(all_results) < MIN_TRIALS:
            # too little to choose a latency from, and equally too little to say anything
            # about whether cancellation works here, so the stored verdict is left alone
            logger.warning(f'Swing latency calibration got only {len(all_results)} usable trials; keeping existing value')
            finish(f'Only {len(all_results)} usable trials; keeping swing latency {original_latency:.3f}s')
            return None

        best = swing.select_min_residual(all_results)
        self._broadcast_swing_latency(best)
        # The sweep just watched cancellation damp (or fail to) at a spread of latencies, which
        # is the same measurement the end of full calibration makes. Judge it the same way and
        # store it, so a robot tuned by the swinglatencycal debug command alone is as much
        # entitled to prefer_swing_cancellation as one that ran the whole calibration.
        best_residual = min(r for _, r in all_results)
        self.config.swing_cancellation_verified = best_residual < swing.VERIFIED_RESIDUAL_RAD
        save_config(self.config, self.config_path)
        logger.info(f'Calibrated swing_latency = {best:.3f}s (best residual '
                    f'{np.degrees(best_residual):.1f} deg, '
                    f'{"damps" if self.config.swing_cancellation_verified else "does NOT damp"})')
        finish(f'Swing latency set to {best:.3f}s '
               f'({"damps" if self.config.swing_cancellation_verified else "does NOT damp"})')
        return best

    async def _handle_debug_command(self, item: control.Debug):
        logger.debug(f'Debug action "{item.action}"')
        words = item.action.split()
        if words and words[0] in self._maneuver_verbs:
            return await self._run_maneuver_handler(*self._maneuver_verbs[words[0]], *words[1:])
        if item.action == "spincal":
            # as a motion task, so the stop button reaches it
            r = await self.invoke_motion_task(self.calibrate_spin())
        if item.action == 'spin-recover':
            # re-measures the spin with no origin card, by flying a slow circle
            r = await self.invoke_motion_task(self.recover_spin())
        if item.action == 'fingercal':
            asyncio.create_task(self.calibrate_finger_servo())
        if item.action == 'eyelets':
            # use the currently calibrated anchor poses from the config
            anchor_poses = [poseProtoToTuple(a.pose) for a in self.config.anchors]
            # top of work area, from the anchor-side pull points only, as full_auto_calibration does
            upper_z = float(np.mean(self.pe.anchor_points[[0, 2], 2]))
            r = await self.invoke_motion_task(self.collect_arp_anchor_eyelet_experiment_data(anchor_poses, upper_z))
        if item.action == 'gripcards':
            # run the gripper card survey standalone and pickle the result for offline
            # experimentation with the optimizer. cards must still be in place.
            async def survey_and_save():
                gripper_obs = await self.collect_gripper_card_observations()
                with open('gripper_card_obs.pkl', 'wb') as f:
                    pickle.dump(gripper_obs, f)
                logger.info(f'Saved gripper card survey to gripper_card_obs.pkl: {list(gripper_obs.keys())}')
            r = await self.invoke_motion_task(survey_and_save())
        if item.action == 'stow':
            r = await self.stow_lines()
        if item.action == 'upright':
            r = await self.invoke_motion_task(self.ensure_pole_upright())
        if item.action.startswith('swinglatency '):
            parts = item.action.split(' ')
            self.config.swing_latency = float(parts[1])
            save_config(self.config, self.config_path)
        if item.action == 'swinglatencycal':
            # Its own operation name, not "Calibration": this run owns the whole progress bar
            # and its completion must not read as the full calibration having finished.
            r = await self.invoke_motion_task(self.calibrate_swing_latency(
                progress_range=(0.0, 100.0), progress_name='Swing Latency'))
        if item.action.startswith('polecal'):
            # 'polecal [seconds]' - how long to record the free decay for
            parts = item.action.split()
            decay_s = float(parts[1]) if len(parts) == 2 else None
            r = await self.invoke_motion_task(self.measure_pendulum_length(decay_s))
        if item.action == 'reset_wrist':
             r = await self.gripper_client.send_commands({'reset_wrist': None})
        if item.action == 'spind':
            print(self.gripper_client.get_spin(True))
        if item.action == 'sync_timezone':
            await self.sync_timezone_to_bots()
        if item.action == 'pull_logs':
            asyncio.create_task(self.pull_logs_to_zip())
        if words and words[0] == 'feedback':
            await self.play_component_feedback(words[1:])
        if item.action.startswith('fan '):
            # 'fan MIN MAX' sets the duty range every component's fan follows between its low
            # and high temperatures. Kept on each Pi across reboots.
            parts = item.action.split()
            try:
                lo, hi = float(parts[1]), float(parts[2])
                valid = len(parts) == 3 and 0.0 <= lo <= hi <= 1.0
            except (IndexError, ValueError):
                valid = False
            if valid:
                logger.info(f'Setting fan duty range {lo:g}-{hi:g} on all components')
                await asyncio.gather(*[
                    client.send_commands({'set_fan_duty': {'min_duty': lo, 'max_duty': hi}})
                    for client in self.bot_clients.values()
                ])
            else:
                logger.warning(f'invalid fan command, expected "fan MIN MAX" with 0 <= MIN <= MAX <= 1: {item.action}')
        if item.action.startswith('untwist'):
            parts = item.action.split()
            if len(parts)==2 and parts[0]=='untwist':
                r = await self.gripper_client.send_commands({'untwist': int(parts[1])})
        if item.action.startswith(('setvar ', 'savevar ')):
            # 'setvar KEY VALUE' broadcasts a live config override to every component.
            # used for bench tuning of onboard loop constants without restarting firmware.
            # 'savevar KEY VALUE' does the same and keeps it in the robot config, so every
            # component is sent it again each time it connects.
            parts = item.action.split()
            if len(parts) == 3:
                verb, key, text = parts
                value = parse_config_var(text)
                if verb == 'savevar':
                    self.config.component_vars[key] = text
                    save_config(self.config, self.config_path)
                logger.info(f'Broadcasting set_config_vars {key}={value} to all components')
                await asyncio.gather(*[
                    client.send_commands({'set_config_vars': {key: value}})
                    for client in self.bot_clients.values()
                ])
            else:
                logger.warning(f'invalid {parts[0]} command, expected "{parts[0]} KEY VALUE": {item.action}')
        if item.action.startswith('spoollog'):
            # 'spoollog [off]' starts or stops the spool diagnostic log.
            if item.action.split()[-1] == 'off':
                self.stop_spool_log()
            else:
                self.start_spool_log()
        if item.action.startswith('holdtension '):
            # 'holdtension LINE VALUE|off' engages onboard two-sided tension hold on one
            # arpeggio line, or clears it with 'off'. for bench testing hold mode.
            parts = item.action.split()
            if len(parts) == 3:
                line_no = int(parts[1])
                value = None if parts[2] == 'off' else float(parts[2])
                await self.send_line_speed(line_no, 0)
                await self.set_line_tension_target(line_no, value)
                logger.info(f'set tension target on line {line_no} to {value}')
            else:
                logger.warning(f'invalid holdtension command, expected "holdtension LINE VALUE|off": {item.action}')
        if item.action.startswith('yawhold'):
            # 'yawhold on|off' lets the wrist cancel the slanted marker's yaw, or stops it
            parts = item.action.split()
            if len(parts) == 2 and parts[1] in ('on', 'off'):
                self.marker_yaw_hold_enabled = parts[1] == 'on'
                logger.info(f'Marker yaw hold {parts[1]}')
            else:
                logger.warning(f'invalid yawhold command, expected "yawhold on|off": {item.action}')
        if item.action.startswith('heighthold'):
            # 'heighthold on|off' starts or stops the camera based height hold
            parts = item.action.split()
            if len(parts) == 2 and parts[1] in ('on', 'off'):
                self.set_height_hold(parts[1] == 'on')
            else:
                logger.warning(f'invalid heighthold command, expected "heighthold on|off": {item.action}')
        if words and words[0] == 'accellimit':
            # 'accellimit on|off|M_S2' limits gantry acceleration, at the default or given rate
            arg = words[1] if len(words) == 2 else None
            try:
                limit = {'on': GANTRY_ACCEL_LIMIT_MPS2, 'off': None}[arg] if arg in ('on', 'off') else float(arg)
            except (TypeError, ValueError):
                logger.warning(f'invalid accellimit command, expected "accellimit on|off|M_S2": {item.action}')
            else:
                if limit is not None and limit <= 0:
                    logger.warning(f'accellimit must be positive: {item.action}')
                else:
                    await self.set_gantry_accel_limit(limit)
        if words and words[0] == 'inputshaping':
            # 'inputshaping off|zv|zvd' shapes lateral gantry velocity to the pendulum's period
            if len(words) == 2 and (words[1] == 'off' or words[1] in INPUT_SHAPERS):
                await self.set_input_shaper(None if words[1] == 'off' else words[1])
            else:
                logger.warning(f'invalid inputshaping command, expected "inputshaping off|'
                               f'{"|".join(INPUT_SHAPERS)}": {item.action}')
        if words and words[0] == 'accelsink':
            # 'accelsink on|off|GAIN' sinks the gantry in proportion to its lateral acceleration
            arg = words[1] if len(words) == 2 else None
            try:
                gain = {'on': ACCEL_SINK_GAIN_S, 'off': None}[arg] if arg in ('on', 'off') else float(arg)
            except (TypeError, ValueError):
                logger.warning(f'invalid accelsink command, expected "accelsink on|off|GAIN": {item.action}')
            else:
                if gain is not None and gain < 0:
                    logger.warning(f'accelsink gain must not be negative: {item.action}')
                else:
                    await self.set_accel_sink(gain)
        if words and words[0] == 'persondetector':
            # 'persondetector rfdetr|people' picks what the person locator runs until restart
            if len(words) == 2 and words[1] in ('rfdetr', 'people'):
                await self.person_locator.set_detector(words[1])
            else:
                logger.warning(f'invalid persondetector command, expected "persondetector '
                               f'rfdetr|people": {item.action}. It is '
                               f'{self.person_locator.detector}')
        if words and words[0] == 'zones':
            # 'zones on|off' turns keep out and keep in zone enforcement on or off until restart
            if len(words) == 2 and words[1] in ('on', 'off'):
                self.zones.enforced = words[1] == 'on'
                logger.info(f'Zone enforcement {words[1]}')
            else:
                logger.warning(f'invalid zones command, expected "zones on|off": {item.action}. '
                               f'Enforcement is {"on" if self.zones.enforced else "off"}')
        if item.action.startswith('tensionreg'):
            parts = item.action.split()
            if len(parts) == 2:
                offon = parts[1]
                if offon == 'on':
                    r = await self.set_tension_reg(True)
                else:
                    r = await self.set_tension_reg(False)
        if item.action == 'findorigin':
            # The calibration step on its own, so the search can be tuned in the room that breaks
            # it - low ceiling, origin card up on a bed - without running a whole calibration.
            r = await self.invoke_motion_task(self.find_origin_card())
        if item.action == 'centerorigin':
            # the pair calibration runs before measuring spin
            async def find_then_center_origin():
                await self.find_origin_card()
                await self._center_card_in_view('origin')
            r = await self.invoke_motion_task(find_then_center_origin())
        if words and words[0] == 'grab-profile':
            # 'grab-profile NAME' sets the pace of visual servoing grasps until the observer
            # restarts, when it goes back to the default.
            if len(words) == 2 and words[1] in GRASP_PROFILES:
                self.servo.set_profile(words[1])
                logger.info(f'Grasp profile set to {words[1]}')
            else:
                logger.warning(f'invalid grab-profile command, expected "grab-profile NAME" with NAME one of '
                               f'{sorted(GRASP_PROFILES)}: {item.action}. The current profile is {self.servo.profile_name}')
        if item.action == 'servograsp':
            # One visual servoing grasp from wherever the gripper is now, without the
            # pick and place loop. Park it over the object first, roughly - closing the
            # rest is the model's job.
            async def servo_grasp_once():
                if not await self.servo.ensure_model():
                    return
                async with self.prefer_swing_cancellation():
                    success = await self.servo.run(mode=SERVO_MODE_GRASP)
                logger.info(f'servograsp succeeded={success}')
            r = await self.invoke_motion_task(servo_grasp_once())
        if item.action == 'servowatch':
            # The same model on the same frames, reported to the gripper overlay and
            # nothing else, until another motion task or a stop cancels it. Park the
            # gripper over an object and watch where the arrow points before trusting it
            # with the gantry.
            async def servo_watch():
                if not await self.servo.ensure_model():
                    return
                await self.servo.run(mode=SERVO_MODE_OBSERVE)
            r = await self.invoke_motion_task(servo_watch())
        if item.action == 'servocenter':
            # Steers, but only sideways: the lateral servo and the wrist, running until
            # cancelled, with no descent and nothing done to the fingers. Park the gripper
            # somewhere safe above an object and watch whether it settles over it.
            async def servo_center():
                if not await self.servo.ensure_model():
                    return
                await self.servo.run(mode=SERVO_MODE_CENTER)
            r = await self.invoke_motion_task(servo_center())
        if item.action == 'servoloop':
            # Grasp, drop, repeat, keeping score until cancelled. One checkpoint against
            # the next is a question about hit rate on real objects, and a hit rate needs
            # more attempts than anyone will sit through by hand.
            async def servo_score_loop():
                if not await self.servo.ensure_model():
                    return
                async with self.prefer_swing_cancellation():
                    await self.servo.score()
            r = await self.invoke_motion_task(servo_score_loop())

    async def play_component_feedback(self, args):
        """'feedback TARGET KIND' plays one of the WiFi onboarding signals, to check what
        it looks or sounds like without onboarding again. TARGET is gripper, anchors (all of
        them) or an anchor number; KIND is see_code, failed or success."""
        kinds = ('see_code', 'failed', 'success')
        usage = f'expected "feedback gripper|anchors|ANCHOR_NUM {"|".join(kinds)}"'
        if len(args) != 2 or args[1] not in kinds:
            logger.warning(f'invalid feedback command, {usage}: feedback {" ".join(args)}')
            return
        target, kind = args
        if target == 'gripper':
            clients = [self.gripper_client] if self.gripper_client is not None else []
        elif target == 'anchors':
            clients = list(self.anchors.values())
        elif target.isdigit():
            clients = [self.anchors[int(target)]] if int(target) in self.anchors else []
        else:
            logger.warning(f'invalid feedback target "{target}", {usage}')
            return
        if not clients:
            logger.warning(f'feedback: no connected component matches "{target}"')
            return
        await asyncio.gather(*[client.send_commands({'feedback': kind}) for client in clients])

    async def set_tension_reg(self, enabled: bool):
        """Enable or disable onboard tension regulation (the floor + soft mute) on both
        spools of every anchor."""
        logger.info(f'setting tension reg {"on" if enabled else "off"} for all anchors')
        await asyncio.gather(*[
            anchor.send_commands({'set_tension_reg': (enabled, spool_no)})
            for anchor in self.anchors.values()
            for spool_no in (0, 1)
        ])
        if enabled != self.tension_reg_enabled:
            self.tension_reg_enabled = enabled
            self.send_ui(tension_regulation_state=telemetry.TensionRegulationState(enabled=enabled, present=True))

    async def sync_timezone_to_bots(self):
        tz = self._get_local_timezone_name()
        if not tz:
            logger.warning("Could not determine local timezone; skipping timezone sync to bots")
            return
        await asyncio.gather(*[
            client.send_commands({'set_timezone': tz})
            for client in self.bot_clients.values()
        ])

    async def shutdown_all_bots(self):
        """Ask every connected component to power its Pi off cleanly."""
        clients = list(self.bot_clients.items())
        if not clients:
            logger.warning('no components connected; nothing to shut down')
            self.send_ui(pop_message=telemetry.Popup(message='No components are connected.'))
            return
        # nothing should be commanding motion into a component that is about to halt.
        await self.stop_all(detail='a request to power off every component')
        logger.info(f'requesting poweroff of {len(clients)} components: '
                    f'{", ".join(name for name, _ in clients)}')
        results = await asyncio.gather(*[
            client.send_commands({'shutdown_pi': True})
            for _, client in clients
        ] + [asyncio.sleep(10)], return_exceptions=True) # ten seconds to ensure green led is off. user cant see them.
        for (name, _), result in zip(clients, results):
            if isinstance(result, Exception):
                logger.warning(f'{name} may not have received the poweroff request: {result!r}')
        logger.info('poweroff requested; wait 10 seconds before cutting power')
        self.send_ui(pop_message=telemetry.Popup(message='Shutdown complete.'))

    async def shutdown_one_bot(self, client, name):
        """Ask one component to power its Pi off cleanly.

        Motion stops across the whole robot first, not just at this component: the lines
        are coupled, so a spool that goes dead while the others are still pulling is the
        case that leaves the gantry hanging off the remainder.

        The component latches its own poweroff, so asking twice is harmless.
        """
        # nothing should be commanding motion into a component that is about to halt.
        await self.stop_all(detail=f'a request to power off {name}')
        logger.info(f'requesting poweroff of {name}')
        try:
            # ten seconds to ensure green led is off. user cant see them.
            await asyncio.gather(client.send_commands({'shutdown_pi': True}), asyncio.sleep(10))
        except Exception as e:
            logger.warning(f'{name} may not have received the poweroff request: {e!r}')
            self.send_ui(pop_message=telemetry.Popup(
                message=f'{name.capitalize()} may not have received the shutdown request. '
                        f'Check that it is off before cutting power.'))
            return
        logger.info(f'poweroff of {name} requested; safe to cut its power')
        self.send_ui(pop_message=telemetry.Popup(
            message=f'{name.capitalize()} has shut down. Its power can now be cut safely. '
                    f'It will not come back until it is power cycled.'))

    async def pull_logs_to_zip(self):
        """Pull recent log lines from every connected component and bundle them into a
        local zip file, entries named after each component's IP address. Includes the
        thermal watchdog log when the component sends one."""
        clients = list(self.bot_clients.values())
        logs = await asyncio.gather(*[client.pull_logs() for client in clients])
        zip_path = f'pulled_logs_{int(time.time())}.zip'
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for client, (log_text, thermal_text) in zip(clients, logs):
                if log_text is None:
                    logger.warning(f'No logs received from {client.address}; skipping')
                    continue
                zf.writestr(f'{client.address}.log', log_text)
                if thermal_text:
                    zf.writestr(f'{client.address}_thermal.log', thermal_text)
        logger.info(f'Saved logs from {len(clients)} component(s) to {zip_path}')

    @staticmethod
    def _get_local_timezone_name():
        """Return the host's IANA timezone name (e.g. 'America/New_York').

        The bots run Linux and expect an IANA name. On Linux `timedatectl` is
        authoritative, but it doesn't exist on Windows (and Windows names zones
        differently), so fall back to tzlocal, which maps to IANA on every platform.
        """
        if sys.platform != 'win32':
            try:
                tz = subprocess.check_output(
                    ['timedatectl', 'show', '--property=Timezone', '--value']
                ).decode().strip()
                if tz:
                    return tz
            except (FileNotFoundError, subprocess.CalledProcessError):
                pass
        try:
            from tzlocal import get_localzone_name
            return get_localzone_name()
        except Exception:
            logger.exception("Failed to determine local timezone name")
            return None

    async def calibrate_finger_servo(self):
        self.gripper_client.finger_contact_calibration_complete.clear()
        await asyncio.create_task(self.gripper_client.send_commands({'measure_finger_contact': None}))
        await asyncio.wait_for(self.gripper_client.finger_contact_calibration_complete.wait(), 20)

    async def _handle_common_command(self, cmd: control.Command):
        # betterproto Enums are IntEnums, comparable directly
        match cmd:
            case control.Command.STOP_ALL:
                r = await self.stop_all(detail='the stop button in the UI')
            case control.Command.TIGHTEN_LINES:
                r = await self.tension_lines()
            case control.Command.HALF_CAL:
                r = await self.invoke_motion_task(self.half_auto_calibration())
            case control.Command.FULL_CAL:
                # it turns sightings of the gantry marker into stored geometry, so a marker
                # fault would be fitted rather than merely degrade it
                r = await self.invoke_motion_task(self.full_auto_calibration(),
                                                  safety=SafetyPolicy(needs_gantry_marker=True))
            case control.Command.SHUTDOWN:
                self.run_command_loop = False
            case control.Command.RECORD_DROP:
                self.record_drop_position()
            case control.Command.GRASP:
                r = await self.invoke_motion_task(self.grasp())
            case control.Command.UPDATE_FIRMWARE:
                r = await self._handle_update_firmware()
            case control.Command.DISABLE_TORQUE:
                await self.set_torque(False)
            case control.Command.ENABLE_TORQUE:
                await self.set_torque(True)
            case control.Command.DEBUG_LOG_OVER_T:
                self._enable_debug_log_over_telemetry()
            case control.Command.ENABLE_TENSION_REG:
                r = await self.set_tension_reg(True)
            case control.Command.DISABLE_TENSION_REG:
                r = await self.set_tension_reg(False)
            case control.Command.SAFE_COMPONENT_SHUTDOWN:
                r = await self.shutdown_all_bots()
            case control.Command.ENABLE_PERSON_LOCATOR:
                # the UI orbiting its controls around the person
                await self.person_locator.want('orbit', True)
            case control.Command.DISABLE_PERSON_LOCATOR:
                await self.person_locator.want('orbit', False)
            case _:
                entry = self._maneuver_commands.get(cmd)
                if entry is None:
                    logger.warning(f'No handler for command {cmd!r}')
                else:
                    r = await self._run_maneuver_handler(*entry)

    def _enable_debug_log_over_telemetry(self):
        if self._telem_log_handler is not None:
            return
        nf_logger = logging.getLogger('nf_robot')
        nf_logger.setLevel(logging.DEBUG)
        handler = TelemetryLogHandler(self)
        handler.setFormatter(logging.Formatter('%(levelname)s %(name)s %(message)s'))
        nf_logger.addHandler(handler)
        self._telem_log_handler = handler
        logger.info('Debug logging over telemetry enabled')

    async def _handle_update_firmware(self):
        r = await self.stop_all(detail='a component firmware update')
        async def update_bar_task():
            for i in range(100):
                self.send_ui(operation_progress=telemetry.OperationProgress(
                    percent_complete=float(i),
                    name="Update Component Firmware",
                    current_action="updating...",
                ))
                if not self.run_command_loop:
                    break
                await asyncio.sleep(0.5)
        bar = asyncio.create_task(update_bar_task())
        await self.sync_timezone_to_bots()
        await asyncio.sleep(0.3)
        tasks = []
        # capture each client's address now, while it still exists in bot_clients. a
        # successful update restarts the component, which removes it from the dict before
        # we build the results table below, so we can't look it up again afterward.
        addresses = []
        for name, client in self.bot_clients.items():
            tasks.append(client.firmware_update())
            addresses.append(client.address)
        results = await asyncio.gather(*tasks)
        bar.cancel()
        lines = []
        for i, r in enumerate(results):
            a = "Not supported"
            if r == True:
                a = "Success"
            elif r == False:
                a = "Failed"
            lines.append(f"({addresses[i]}) {a}")
        table = '\n'.join(lines)
        if any(x is False for x in results):
            message = f"Failed on one or more components \n\n{table}"
        elif all(results):
            message = "Updated successfully. Components are now rebooting. Please wait 10 to 20 seconds."
        else:
            message = f"Successful on some components, others require manual updating \n\n{table}"
        self.send_ui(operation_progress=telemetry.OperationProgress(
            percent_complete=float(100),
            name="Update Component Firmware",
            current_action=message,
        ))

    async def set_torque(self, enabled: bool):
        """Enable or disable position-holding torque on every anchor's motors.

        Counterpart to set_tension_reg. The resulting state is not recorded here: the
        anchors echo the commanded torque state back and publish_torque_state reports it.
        """
        if self.config.anchor_type != common.AnchorType.ARPEGGIO:
            return
        logger.info(f'setting torque {"on" if enabled else "off"} for all anchors')
        command = 'enable_torque' if enabled else 'disable_torque'
        await asyncio.gather(*[
            client.send_commands({command: None})
            for client in self.anchors.values()
        ])

    def publish_torque_state(self):
        """Push the anchors' aggregate torque state to the UI when it changes.

        Called by every anchor client that reports a torque state. Torque counts as on
        only when every connected anchor says it is on.
        """
        states = [client.conn_status.motor_enabled for client in self.anchors.values()]
        enabled = bool(states) and all(s == telemetry.MotorTorque.ENABLED for s in states)
        if enabled != self.torque_enabled:
            self.torque_enabled = enabled
            self.send_ui(torque_state=telemetry.TorqueState(enabled=enabled, present=True))

    async def _handle_jog_spool(self, jog: control.JogSpool):
        """Handles manually jogging a spool motor."""
        # identify the client we need to send the command to
        client = None
        if jog.is_gripper:
            if jog.speed is not None:
                r = await self.gripper_client.send_commands({'aim_speed': jog.speed})
            elif jog.offset is not None:
                r = await self.gripper_client.send_commands({'jog': jog.offset})
        else:
            if jog.speed is not None:
                await self.send_line_speed(jog.anchor_num, jog.speed)
            elif jog.offset is not None:
                await self.send_line_speed(jog.anchor_num, jog.offset, jog=True)

    async def _handle_gantry_goal_pos(self, goal_pos: np.ndarray):
        """Handles moving the marker box to a specific goal position."""
        await self.invoke_motion_task(self.seek_goal(goal_pos))

    async def _handle_slow_stop_one(self, stop_data: dict):
        """Handles stopping a single spool motor."""
        if stop_data.get('id') == 'gripper' and self.gripper_client:
            r = await self.gripper_client.slow_stop_spool()
        else:
            for client in self.anchors.values():
                if client.anchor_num == stop_data.get('id'):
                    r = await client.slow_stop_spool()

    async def _handle_movement(self, move: control.CombinedMove):
        if move.source_key and move.source_key.startswith(RESERVED_KEY_PREFIXES):
            logger.warning(f'Ignoring a move under the reserved source key {move.source_key!r}')
            return
        winch = None
        wrist = None
        if self.gripper_client is not None:
            # if we have to clip these values to legal limits, save what they were clipped to
            if move.finger_speed is not None or move.wrist_speed is not None:
                winch, finger, wrist = await self.send_gripper_move(move.winch, move.finger_speed, move.wrist_speed)
            else:
                # this type of message may be sent from older UIs. probably safe to removed by end of Feb.
                winch, finger, wrist = await self.send_gripper_move_legacy(move.winch, move.finger, move.wrist)

        direction = np.zeros(3)
        if move.direction:
            direction = tonp(move.direction)

            if self.gripper_client is not None:
                if move.direction_is_in_gripper_frame:
                    if move.speed is not None:
                        velocity = direction * move.speed # make sure the network receives information on speed as well
                    else:
                        velocity = direction
                    self.send_ui(raw_commanded_vel=telemetry.CommandedVelocity(velocity=fromnp(velocity)))
                    # rotate later component of direction into room frame
                    direction[:2] = rotate_vector(direction[:2], -self.gripper_client.get_spin())
                else:
                    # direction is already in room frame, and we can use it, but we still want to send the lerobot record script a direction in gripper frame
                    gf_direction = direction.copy()
                    gf_direction[:2] = rotate_vector(gf_direction[:2], self.gripper_client.get_spin())
                    if move.speed is not None:
                        velocity = gf_direction * move.speed # make sure the network receives information on speed as well
                    else:
                        velocity = gf_direction
                    self.send_ui(raw_commanded_vel=telemetry.CommandedVelocity(velocity=fromnp(velocity)))

        # Allow source keys to be used to distinguish the input
        commanded_vel = await self.move_direction_speed(direction, move.speed, key=move.source_key)

        self.last_user_move_time = time.time()

    @property
    def max_safe_tension(self):
        """Line tension passive_safety sheds torque (and aborts a motion task) over."""
        if self.config.max_safe_tension is not None:
            return self.config.max_safe_tension
        return DEFAULT_MAX_SAFE_TENSION

    async def measure_free_tension(self, samples=5, interval_s=0.1):
        """Per-line tension while the gantry hangs free, as the (4,) median of a short burst.

        A reading under TENSION_THRESH is not a light load being measured, it is a line not
        reporting one, so each line is floored there: taken at face value it would leave any
        threshold derived from this trivially trippable. Sample it somewhere the gantry is
        hanging from all four lines and nothing else.
        """
        burst = []
        for _ in range(samples):
            burst.append(np.asarray(self.pe.tension, dtype=float))
            await asyncio.sleep(interval_s)
        return np.maximum(np.median(burst, axis=0), TENSION_THRESH)

    def _tension_near_limit(self, frac):
        """True once the tightest line is within frac of the tension passive_safety trips at.
        Reading it lets a move back off before the trip; after it, the motion task is gone."""
        tension = self.pe.tension
        return tension is not None and float(np.max(tension)) > frac * self.max_safe_tension

    def _respond_to_over_tension(self, tensions):
        """Deal with the running motion task as its SafetyPolicy says, once a line is over."""
        line = int(np.argmax(tensions))
        detail = (f'line {line} reached {float(tensions[line]):.1f} N against a limit of '
                  f'{self.max_safe_tension:.1f} N')
        self._publish_safety_event(
            'over_tension', f'Over tension: {detail}. The motors are being put into a damped '
                            f'mode for 1 s to relax the tension.')
        if self.motion_task is None or self.motion_task.done():
            return
        self.tension_over_limit = True
        name = self.motion_task.get_name()
        owner = self._motion_owner
        match self._motion_safety.on_over_tension:
            case OverTension.ABORT:
                logger.warning(f'Tension overload during motion task "{name}" - aborting it')
                if owner is not None:
                    owner.abort_reason = 'tension'
                self._cancel_motion_task(self.motion_task, 'tension', detail)
            case OverTension.NOTIFY:
                logger.warning(f'Tension overload during motion task "{name}" - letting it back off')
                if owner is not None:
                    try:
                        owner.on_over_tension(tensions)
                    except Exception:
                        logger.exception(f'{owner.name}.on_over_tension failed')
            case OverTension.IGNORE:
                logger.warning(f'Tension overload during motion task "{name}" - it runs on')

    async def passive_safety(self):
        """If any line becomes too tight, switch all motors to damped movement for one second.
        That happens whatever is running. What becomes of a motion task that was running at
        the time is its SafetyPolicy's call: by default it is aborted, since backing off
        mid-motion corrupts whatever it was doing."""
        max_safe_tension = self.max_safe_tension

        ema = np.zeros(4)
        while self.run_command_loop and self.pe.tension is not None:
            ema = ema * 0.9 + self.pe.tension * 0.1
            if np.any(ema > max_safe_tension):
                logger.warning(f'Tension limit reached! backing off. limit={max_safe_tension} actual={ema}')
                self.zero_input_velocities()
                self._respond_to_over_tension(ema.copy())
                await self.set_torque(False)
                await asyncio.sleep(1)
                await self.set_torque(True)
                await asyncio.sleep(1)
            await asyncio.sleep(0.2)

    def _report_gantry_marker_fault(self, key, phrase, message, detail, once_per_session=False):
        """Show the operator a gantry marker fault once, and abort a running calibration.

        Calibration is what cannot survive one of these: it reads a batch of sightings as
        repeated looks at one point and writes the result out as room geometry, so a marker
        seen in two places, or last seen minutes ago, is fitted rather than rejected and the
        run finishes 'successfully' on a room that does not exist. Everything else that uses
        the marker is a live estimate that recovers on the next good frame."""
        if key in self._gantry_marker_warned:
            return
        self._gantry_marker_warned.add(key)
        logger.warning(f'Gantry marker fault: {detail}')
        if not (once_per_session and key in self._gantry_marker_popped):
            self.send_ui(pop_message=telemetry.Popup(message=message))
        self._gantry_marker_popped.add(key)
        self._publish_safety_event('marker', message)
        if (self.motion_task is not None and not self.motion_task.done()
                and self._motion_safety.needs_gantry_marker):
            logger.warning(f'Gantry marker fault during motion task '
                           f'"{self.motion_task.get_name()}" - aborting it')
            self.gantry_marker_fault = phrase
            if self._motion_owner is not None:
                self._motion_owner.abort_reason = 'marker'
            self._cancel_motion_task(self.motion_task, 'marker', phrase)

    def _gantry_parked(self):
        """Whether the gantry is on the parking hook, as far as the saved park data knows."""
        park_data = self.config.park_data
        return park_data is not None and park_data.parked

    async def monitor_gantry_visibility(self):
        """Watch how the anchor cameras see the gantry marker for the two faults that produce
        confident, wrong observations rather than an obvious absence of them:

        1. one camera seeing the marker in several places at once, which means there is a
           second robot tag in the room or a mirror showing it this one, and
        2. no camera having seen it for a while. Losing it from one camera is normal,
           losing it from both means that its in a blind spot or it's mounted wrong.

        Cheap enough to leave running: once a second it reads the position buffer the detection
        callback already fills, and the only measurement it takes is between sightings that
        share a capture time, of which there is normally at most one per frame.
        """
        # Every detection from one frame is filed under that frame's capture time, so sightings
        # sharing a timestamp are one camera's account of one instant. Two of them this far
        # apart is two tags: the gantry cannot be in both places, and unlike a spread measured
        # across time this says nothing about how fast the real one was moving.
        SPLIT_LIMIT_M = 0.75
        # Detection runs on crops around the last known position of each tag, with a full frame
        # scan once a second, so a duplicate is not seen every frame. Keep enough history for
        # several of those scans, and require more than one to have split before calling it.
        HISTORY_S = 10.0
        MIN_SPLIT_FRAMES = 2

        await self.any_anchor_connected.wait()
        history = {}                # anchor num -> its recent rows, older than the buffer holds
        newest_per_anchor = {}      # anchor num -> newest capture time already taken from it
        # host clock, so a component whose clock is skewed cannot fake staleness
        last_advance = time.time()
        newest_parked_check = 0.0   # newest capture time the parked check has looked at

        # Warmup time. Seconds until this task becomes active
        await asyncio.sleep(30)

        while self.run_command_loop:
            await asyncio.sleep(VISIBILITY_POLL_S)
            advanced = False        # did any camera deliver a sighting it had not before
            # The live array, not deepCopy: nothing here depends on row order, and an insert
            # racing this read can only replace one row of the several being weighed.
            rows = self.datastore.gantry_pos.asNpa()
            rows = rows[rows[:, 0] > 0]  # rows never written hold zeros

            # ---- 1. the marker in more than one place at once, per camera
            for anchor_num in {int(n) for n in rows[:, 1]}:
                mine = rows[rows[:, 1] == anchor_num]
                newest = float(mine[:, 0].max())
                # Nothing new from this camera. Its old sightings are still in the buffer and
                # would otherwise be re-judged, and re-reported, forever.
                if newest <= newest_per_anchor.get(anchor_num, 0.0):
                    continue
                advanced = True
                # The datastore's buffer is only a second or two deep and is shared between the
                # anchors, which is too little to catch a duplicate that shows up on the once-a-
                # second full scans, so keep our own window of what it has held.
                fresh = mine[mine[:, 0] > newest_per_anchor.get(anchor_num, 0.0)]
                kept = history.get(anchor_num)
                window = fresh if kept is None else np.concatenate([kept, fresh])
                window = window[window[:, 0] > newest - HISTORY_S]
                history[anchor_num] = window
                newest_per_anchor[anchor_num] = newest

                times, counts = np.unique(window[:, 0], return_counts=True)
                gaps = [_widest_gap(window[window[:, 0] == t][:, 2:]) for t in times[counts > 1]]
                split = [g for g in gaps if g > SPLIT_LIMIT_M]
                if len(split) >= MIN_SPLIT_FRAMES:
                    self._report_gantry_marker_fault(
                        ('duplicate', anchor_num),
                        f'the gripper marker was seen in more than one place by anchor {anchor_num}',
                        f"The gripper's marker tag appears to anchor {anchor_num} in multiple "
                        f"places. Please check the room for other robot tags, or mirrors which "
                        f"are visible to this anchor, and cover them.",
                        f'anchor {anchor_num} saw the gantry marker in two places at once in '
                        f'{len(split)} of the last {len(times)} frames, up to {max(split):.2f} m '
                        f'apart',
                    )
                else:
                    self._gantry_marker_warned.discard(('duplicate', anchor_num))

            # ---- manual unparking. Driving by hand is allowed while parked so a trained
            # operator can lift the gantry off the hook themselves, and nothing else would
            # then clear the parked flag. Several sightings well away from the hook mean it
            # has left; one alone could be a stray detection, and wrongly clearing the flag
            # would let automatic moves run with the gantry on the hook.
            fresh = rows[rows[:, 0] > newest_parked_check]
            if len(fresh):
                newest_parked_check = float(fresh[:, 0].max())
                if self._gantry_parked() and self.config.park_data.pos is not None:
                    park_pos = tonp(self.config.park_data.pos)
                    away = np.linalg.norm(fresh[:, 2:] - park_pos, axis=1)
                    if np.count_nonzero(away > MANUAL_UNPARK_DISTANCE_M) >= MANUAL_UNPARK_SIGHTINGS:
                        logger.info(f'Gantry marker seen {float(np.median(away)):.2f}m from the '
                                    f'parking location; it has been unparked by hand')
                        self.maneuver('parking').set_parked(False)

            # ---- 2. no camera seeing the marker at all. Judged on whether any one camera's
            # own newest sighting moved on, so two components whose clocks disagree cannot
            # leave the slower one's fresh sightings looking older than the faster one's.
            if advanced:
                last_advance = time.time()
                self._gantry_marker_warned.discard('unseen')
            elif not self.anchors or self._marker_may_be_hidden or self._gantry_parked():
                # nothing is looking, which is a connection problem and reported as one; or
                # calibration has yet to stand the pole upright, which is what brings the
                # marker into view, and the clock starts from there; or the gantry is on
                # the parking hook, where the marker is partly hidden and goes undetected
                last_advance = time.time()
            elif time.time() - last_advance > UNSEEN_LIMIT_S:
                self._report_gantry_marker_fault(
                    'unseen',
                    f'the gripper marker has not been seen for {UNSEEN_LIMIT_S:.0f} seconds',
                    f"The gripper's marker tag hasn't been detected in {UNSEEN_LIMIT_S:.0f} "
                    f"seconds. Please confirm the carabiners are attached such that the markers "
                    f"face the anchor cameras and that nothing is obscuring it",
                    f'no anchor camera has seen the gantry marker in '
                    f'{time.time() - last_advance:.0f}s',
                    # a marker that keeps dropping out would otherwise pop this every time it
                    # came back and went away again
                    once_per_session=True,
                )

    def update_named_pos(self, key: str, position: np.ndarray, timestamp: float, anchor_num: int):
        """Fold one anchor camera's sighting of a named card into that card's Kalman filter,
        keeping self.config.named_positions as the single source of truth so the last known
        position survives a restart."""
        kf = self.card_filters.get(key)
        if kf is None:
            kf = KalmanFilter(CARD_SENSOR_NAMES, CARD_ACCELERATION_STD_DEV, CARD_BIAS_STD_DEV)
            kf.state_estimate[:3] = position
            # still, so velocity starts known rather than free to soak up the first noise
            kf.state_covariance[3:6, 3:6] = np.eye(3) * 1e-6
            self.card_filters[key] = kf
            self.card_sensors_seen[key] = set()
        sensor = CARD_SENSOR_NAMES[anchor_num]
        self.card_sensors_seen[key].add(sensor)
        kf.predict_present()
        kf.update(position, timestamp, CARD_VISUAL_NOISE_COVARIANCE, 'position', sensor)
        # Only cameras see a card, so nothing else separates its position from their biases.
        # Asking the biases of the cameras that see it to average zero does.
        kf.enforce_bias_constraint(sensor_names=self.card_sensors_seen[key])
        position = kf.state_estimate[:3].copy()
        self.config.named_positions[key] = fromnp(position)
        self.send_ui(named_position=telemetry.NamedObjectPosition(
            position=fromnp(position),
            name=key,
        ))

    async def invoke_motion_task(self, coro, owner=None, safety=None, cancel_reason='replaced',
                                 cancel_detail=None):
        """
        Cancel whatever else is happening and start a new long running motion task
        Any task that can be called this way is known in this file as a "motion task"
        The defining feature of a motion task is that it could send a second motion command to any client after any amount of sleeping
        every motion task must have the follwing structure

        try:
            # do something
        except asyncio.CancelledError:
            raise
        finally:
            # perform any clean up work

        Do not call invoke_motion_task from within a motion task or it will cancel itself.
        It is ok to call a motion task from within another, just don't start it with invoke_motion_task
        Do not call stop_all from within a motion task. use slow_stop_all_spools instead

        owner is the maneuver the task belongs to, if any, and safety the SafetyPolicy the
        safety monitors hold it to (the default one if not given). cancel_reason and
        cancel_detail are what the MotionResult of a task this cancels says about why;
        a detail for any reason but 'replaced' should read as a sentence after "because".

        While parked, only the motion tasks in PARKED_ALLOWED_MOTION_TASKS run; anything else
        could drag the lines across the hook, so it is dropped, and whatever is running is
        left alone. Manual driving does not go through here and is unaffected.
        """
        if self._gantry_parked() and coro.__name__ not in PARKED_ALLOWED_MOTION_TASKS:
            coro.close()
            logger.info(f"Can't move while in the parking hook; ignoring {coro.__name__}. "
                        f"Unpark first.")
            now = time.time()
            self._publish_motion_result(MotionResult(
                name=coro.__name__, owner=owner.name if owner else None, outcome='refused',
                reason='parked', started_at=now, ended_at=now,
                message=f'{self._title(coro.__name__)} was not started because the gantry is '
                        f'parked on the hook. Unpark first.'))
            return None
        if self.motion_task is not None and not self.motion_task.done():
            logger.debug(f'current motion task {self.motion_task} done={self.motion_task.done()}')
            logger.info(f"Cancelling previous motion task: {self.motion_task.get_name()}")
            if cancel_reason == 'replaced':
                cancel_detail = self._title(coro.__name__)
            self._cancel_motion_task(self.motion_task, cancel_reason, cancel_detail)
            try:
                # Wait briefly for the old task's cleanup to complete.
                result = await self.motion_task
            except asyncio.CancelledError:
                pass # Expected behavior
        # a seek outlives a caller that stopped waiting on it, so it is ended here as well
        await self._end_seek()

        self._motion_owner = owner
        self._motion_safety = safety or SafetyPolicy()
        if owner is not None:
            owner.abort_reason = None
        self.motion_task = asyncio.create_task(coro)
        self.motion_task.set_name(coro.__name__)
        self._motion_runs[self.motion_task] = _MotionRun(owner.name if owner else None, time.time())
        self.motion_task.add_done_callback(self._report_motion_task_done)
        self._send_motion_task_status(self.motion_task)
        return self.motion_task

    def _cancel_motion_task(self, task, reason, detail=None):
        """Cancel a motion task, recording why for its MotionResult. The first reason given
        is kept: a stop that lands on a task a safety monitor already aborted changes nothing."""
        run = self._motion_runs.get(task)
        if run is not None and run.cancel_reason is None:
            run.cancel_reason, run.cancel_detail = reason, detail
        task.cancel()

    def last_motion_result(self):
        """The MotionResult of the most recent motion task to end or be refused, or None."""
        return self._last_motion_result

    def current_motion_task(self):
        """A RunningMotion for the motion task running now, or None."""
        task = self.motion_task
        if task is None or task.done():
            return None
        run = self._motion_runs.get(task)
        return RunningMotion(task.get_name(), run.owner if run else None,
                             run.started_at if run else None)

    @staticmethod
    def _title(name):
        """A coroutine name as something to show a person: seek_goal -> Seek goal."""
        return name.replace('_', ' ').strip().capitalize()

    @classmethod
    def _motion_task_title(cls, task):
        return cls._title(task.get_name())

    def _motion_result(self, task):
        run = self._motion_runs.pop(task, None) or _MotionRun(None, None)
        ended = time.time()
        title = self._motion_task_title(task)
        took = f' after {ended - run.started_at:.1f} s' if run.started_at else ''
        reason = error = value = None
        if task.cancelled():
            outcome = 'cancelled'
            reason, detail = run.cancel_reason, run.cancel_detail
            if reason == 'stopped':
                message = f'{title} was stopped{took} by {detail or "a stop command"}.'
            elif reason == 'replaced':
                message = f'{title} was cancelled{took} because {detail} started in its place.'
            elif reason == 'tension':
                message = (f'{title} was aborted{took} by the tension safety monitor: {detail}. '
                           f'The motors were put into a damped mode for 1 s to relax the tension.')
            elif reason == 'marker':
                message = f'{title} was aborted{took} by the gantry marker monitor: {detail}.'
            elif reason == 'removed':
                message = f'{title} was cancelled{took} because its maneuver was removed.'
            elif detail:
                message = f'{title} was cancelled{took} because {detail}.'
            else:
                message = f'{title} was cancelled{took}.'
        elif task.exception() is not None:
            outcome = 'failed'
            exc = task.exception()
            error = ''.join(traceback.format_exception(exc))
            message = f'{title} failed{took} with {type(exc).__name__}: {exc}'
        else:
            outcome = 'finished'
            value = task.result()
            message = f'{title} finished{took}.'
        return MotionResult(name=task.get_name(), owner=run.owner, outcome=outcome, reason=reason,
                            message=message, started_at=run.started_at or ended, ended_at=ended,
                            error=error, value=value)

    def _publish_motion_result(self, result):
        self._last_motion_result = result
        for maneuver in list(self.maneuvers.values()):
            try:
                maneuver.on_motion_task_done(result)
            except Exception:
                logger.exception(f'{maneuver.name}.on_motion_task_done failed')

    def _publish_safety_event(self, kind, message):
        for maneuver in list(self.maneuvers.values()):
            try:
                maneuver.on_safety_event(kind, message)
            except Exception:
                logger.exception(f'{maneuver.name}.on_safety_event failed')

    def _send_motion_task_status(self, task, outcome=None):
        """Tell the UI which motion task is running, or that task ended and how."""
        self.send_ui(motion_task_status=telemetry.MotionTaskStatus(
            name=self._motion_task_title(task) if task is not None else '',
            running=outcome is None and task is not None,
            outcome=outcome or '',
            present=True,
        ))

    def _report_motion_task_done(self, task):
        """Done callback of every motion task: publish its MotionResult, and show the UI how
        it ended unless a newer task has already replaced it, so the UI does not see the new
        one reported as ended."""
        result = self._motion_result(task)
        if result.outcome == 'failed':
            # reading the exception marks it retrieved, which silences asyncio's own report
            # of it, so say it here instead
            logger.error(f'Motion task {task.get_name()} failed', exc_info=task.exception())
        self._publish_motion_result(result)
        current = self.motion_task
        if current is not None and current is not task and not current.done():
            return
        self._send_motion_task_status(task, result.outcome)

    async def tension_lines(self):
        """Request all anchors to reel in all lines until tight."""
        sends = []
        for client in self.anchors.values():
            sends.append(client.send_commands({'tighten': 0}))
            sends.append(client.send_commands({'tighten': 1}))
        # Awaiting only delivers the command; it does not wait for confirmation that every
        # anchor has finished tightening, as that would just hold up the processing of the ob_q.
        # this is similar to sending a manual move command. it can be overridden by any subsequent command.
        # thus, it should be done while paused.
        await asyncio.gather(*sends)

    async def stow_lines(self):
        """Request all anchors to reel in all lines until tight and then disable motors"""
        await self.set_tension_reg(False)
        sends = []
        for client in self.anchors.values():
            sends.append(client.send_commands({'stow': 0}))
            sends.append(client.send_commands({'stow': 1}))
        await asyncio.gather(*sends)

    async def wait_for_tension(self):
        """this function returns only once all anchors are reporting tight lines in their regular line record"""
        POLL_INTERVAL_S = 0.1 # seconds
        SPEED_SUM_THRESHOLD = 0.01 # m/s
        threshold = 0.5
        if self.config.anchor_type == common.AnchorType.ARPEGGIO:
            threshold = TENSION_THRESH
        
        complete = False
        timeout = time.time() + 10
        while not complete and time.time() < timeout:
            await asyncio.sleep(POLL_INTERVAL_S)
            records = np.array([alr.getLast() for alr in self.datastore.anchor_line_record])
            speeds = np.array(records[:,2])
            tension = np.array(records[:,3])
            complete = np.all(tension > threshold) and abs(np.sum(speeds)) < SPEED_SUM_THRESHOLD
        logger.debug(f'tension on lines = {tension}')
        return True

    async def tension_and_wait(self):
        """Send tightening command and wait until lines appear tight. This is not a motion task"""
        logger.info('Tightening all lines')
        await self.tension_lines()
        await self.wait_for_tension()

    async def sendReferenceLengths(self, lengths):
        if len(lengths) != N_LINES:
            logger.warning(f'Cannot send {len(lengths)} ref lengths to anchors')
            return
        for client in self.anchors.values():
            # which two lines is this anchor responsible for?
            asyncio.create_task(client.send_commands({
                'two_reference_lengths': (lengths[client.anchor_num*2], lengths[client.anchor_num*2+1])
            }))

        # reset biases on kalman filter, to where the anchor cameras have seen the gantry.
        # The buffer starts zero filled, and those rows (timestamp 0) are not sightings: averaged
        # in, they drag the assumed position toward the origin, and with no sightings at all
        # they make it the origin, so the next move drives the gantry up toward the ceiling.
        data = self.datastore.gantry_pos.deepCopy()
        data = data[data[:, 0] > 0]
        if len(data) == 0:
            logger.warning('No gantry sightings from any anchor camera; '
                           'not resetting filter biases.')
            return
        position = np.mean(data[:,2:], axis=0)
        logger.debug(f'Resetting filter biases with assumed position of {position}')
        if self.pe.recorder:
            self.pe.recorder.log('r', position.tolist())
        self.pe.kf.reset_biases(position)

    async def stop_all(self, reason='stopped', detail=None):
        """Stop everything. reason and detail are what the MotionResult of a cancelled
        motion task says about why; detail completes "was stopped by ..." for 'stopped', and
        "because ..." for any other reason."""
        # stop swing cancellation so it does not keep commanding moves
        self.set_swing_cancellation(False)

        # zero input velocities from all sources
        self.zero_input_velocities()

        for maneuver in self.maneuvers.values():
            try:
                maneuver.on_stop_all()
            except Exception:
                logger.exception(f'Maneuver {maneuver.name} failed in on_stop_all')

        # Cancel any active motion task
        if self.motion_task is not None:
            # Store the handle and clear the class attribute immediately.
            # This prevents race conditions if another command comes in.
            task_to_stop = self.motion_task
            self.motion_task = None

            # Only cancel the task if it's actually still running.
            if not task_to_stop.done():
                logger.info(f"Cancelling motion task: {task_to_stop.get_name()}")
                self._cancel_motion_task(task_to_stop, reason, detail)

            # await the task's completion.
            try:
                # Awaiting a task will re-raise any exception it had, or raise CancelledError if we just cancelled it.
                await task_to_stop
            except asyncio.CancelledError:
                # This is the expected, non-error outcome of a clean cancellation.
                logger.debug(f"Task '{task_to_stop.get_name()}' was successfully stopped.")
            except Exception:
                # If any other exception occurred, log it with traceback so it reaches every handler, not just stdout.
                logger.exception(f"An unhandled exception occurred in motion task '{task_to_stop.get_name()}'")

        await self._end_seek()
        self.slow_stop_all_spools()

    def slow_stop_all_spools(self):
        now = time.time()
        self.line_speed_cmds = [(now, 0.0, 'stop')] * N_LINES
        for name, client in self.bot_clients.items():
            # Slow stop all spools. gripper too
            asyncio.create_task(client.slow_stop_spool())
        self.pe.record_commanded_vel(np.zeros(3))
        self.drive_velocity = np.zeros(3)
        # a ramp still running would start the spools again
        if self._settle_task is not None and not self._settle_task.done():
            self._settle_task.cancel()
        self._accel_limited_vel = np.zeros(3)
        self._reset_shaper(np.zeros(3))
        self._reset_accel_sink()
        self._accel_caught_up = True
        # this stops the spools directly, bypassing move_direction_speed, so the stale
        # 'default' velocity must be cleared here too or it'll get summed back in the
        # next time anything (e.g. swing cancellation) triggers a combined move.
        self.input_velocities[DEFAULT_VELOCITY_KEY] = (np.zeros(3), time.monotonic())

    def snapshot_tag_observations(self, gantry_since=None):
        """Recent origin detections and cal_assist marker detections

        returns a dict of raw observations of various markers
        the shape of a pose is (2,3) with rotation coming first
        the first dimension is anchor number, the next is observation
        # for the arp anchor, the shape would be (2,12,2,3)

        'marker_name': array(n_anchors, n_observations, 2, 3)

        gantry_since keeps only gantry sightings captured at or after that time.time() timestamp.
        The consistency residual reads a marker's batch as repeated looks at one static point, so
        restrict it to a window in which the gantry was standing still.
        """
        markers = ['origin'] + CAL_ASSIST_MARKERS + ['gantry']
        raw_obs = defaultdict(lambda: [[]]*N_ANCHORS)
        for client in self.anchors.values():
            # copy each list of detections, but leave them in the camera's reference frame.
            for marker in markers:
                if marker == 'gantry':
                    raw_obs[marker][client.anchor_num] = [
                        pose for ts, pose in list(client.raw_gant_poses)
                        if gantry_since is None or ts >= gantry_since
                    ]
                else:
                    raw_obs[marker][client.anchor_num] = list(client.origin_poses[marker])
                # print(f'anchor {client.anchor_num} has {len(raw_obs[marker][client.anchor_num])} observations of {marker}')
        return dict(raw_obs)

    async def await_still_gantry_window(self, min_dets=6, max_spread_m=0.04, timeout_s=12.0,
                                        what='measurement'):
        """Wait until the anchor cameras have delivered a batch of gantry sightings, all captured
        after this call, in which the gantry was standing still. Returns the capture time the
        batch starts at, or None if no settled batch turned up within timeout_s.
        """
        deadline = time.time() + timeout_s
        # Capture times come from the bot's clock, so start the window slightly in the future to
        # keep skew from letting a frame taken before this call through.
        window_start = time.time() + VIDEO_LATENCY_S

        while True:
            batches = {
                client.anchor_num: [pose for ts, pose in list(client.raw_gant_poses) if ts >= window_start]
                for client in self.anchors.values()
            }
            counts = {num: len(b) for num, b in batches.items()}
            # Only an anchor with a full batch can be judged. A partial one needs no check of its
            # own: its sightings fall inside the same window.
            spreads = {num: _robust_spread([p[1] for p in b])
                       for num, b in batches.items() if len(b) >= min_dets}
            if spreads:
                if max(spreads.values()) <= max_spread_m:
                    logger.info(
                        f'Settled gantry window for {what} after '
                        f'{timeout_s - (deadline - time.time()):.1f}s: {counts} sightings per '
                        f'anchor, camera-frame spread '
                        f'{({n: round(s * 100, 1) for n, s in spreads.items()})} cm'
                    )
                    return window_start
                logger.info(
                    f'Gantry still moving (camera-frame spread '
                    f'{({n: round(s * 100, 1) for n, s in spreads.items()})} cm '
                    f'> {max_spread_m * 100:.0f} cm); discarding this window, '
                    f'{deadline - time.time():.0f}s left before giving up.'
                )
                window_start = time.time() + VIDEO_LATENCY_S

            if time.time() >= deadline:
                logger.warning(
                    f'No settled gantry window for {what} within {timeout_s:.0f}s (last counts '
                    f'{counts}, wanted {min_dets} from at least one anchor under '
                    f'{max_spread_m * 100:.0f} cm spread).'
                )
                return None
            await asyncio.sleep(0.05)

    async def await_stable_gantry_batches(self, min_dets=STABLE_RUN_MIN_POSES, timeout_s=12.0,
                                          grace_s=1.0):
        """Wait for a window of fresh gantry sightings that passes _pose_run_instability, judged
        one anchor camera at a time.

        A window closes once every camera that saw the gantry in it has min_dets sightings, or
        grace_s after the first one did. Cameras are judged separately because a camera can be
        steadily bad on its own (a tag at the frame edge, a far tag that pose-flips) while the
        other sees a gantry that is holding still. Keeping only the stable batches drops that
        camera without waiting out the timeout on it.

        Returns {anchor_num: poses} for the stable batches. Returns {} if no camera saw the
        gantry at all, and None if it was seen but no window held still within timeout_s.
        """
        deadline = time.time() + timeout_s
        # capture times come from the bot's clock; see await_still_gantry_window
        window_start = time.time() + VIDEO_LATENCY_S
        first_full = None
        ever_seen = False
        while True:
            batches = {
                client.anchor_num: [pose for ts, pose in list(client.raw_gant_poses) if ts >= window_start]
                for client in self.anchors.values()
            }
            seen = {num: b for num, b in batches.items() if b}
            ever_seen = ever_seen or bool(seen)
            full = {num: b for num, b in seen.items() if len(b) >= min_dets}
            if full and first_full is None:
                first_full = time.time()
            if full and (len(full) == len(seen) or time.time() - first_full >= grace_s):
                stable = {}
                for num, batch in seen.items():
                    why = _pose_run_instability(batch, min_dets)
                    if why is None:
                        stable[num] = batch
                    else:
                        logger.info(f'Gantry sightings from anchor {num} not stable: {why}')
                if stable:
                    logger.info(f'Stable gantry sightings for the tag snapshot from anchors '
                                f'{sorted(stable)} ({ {n: len(b) for n, b in stable.items()} })')
                    return stable
                window_start = time.time() + VIDEO_LATENCY_S
                first_full = None
            if time.time() >= deadline:
                return None if ever_seen else {}
            await asyncio.sleep(0.05)

    def _require_all_anchors_connected(self):
        """Raise, with a popup, if an anchor has dropped off since calibration started.

        Everything the first pass reads is keyed by anchor number, and a disconnect removes
        that anchor from self.anchors, so without this the run carries on with one camera's
        data and fails later on an unrelated KeyError."""
        missing = [num for num in range(N_ANCHORS) if num not in self.anchors]
        if missing:
            self.slow_stop_all_spools()
            self.send_ui(pop_message=telemetry.Popup(
                message=f"Calibration stopped: anchor {', '.join(map(str, missing))} disconnected."))
            raise RuntimeError(f'Anchor {missing} disconnected during calibration')

    async def snapshot_tag_observations_still(self, min_dets=STABLE_RUN_MIN_POSES, timeout_s=12.0):
        """snapshot_tag_observations for the first calibration pass, keeping only stable runs.

        The first pass reads every marker's run of sightings as repeated looks at one static
        point, so a run that wandered (a gantry that swung, a card that jumped between two
        places, a pose that flipped) skews the whole fit. An unstable card run is dropped from
        that camera's list.

        The origin card is required, so an unstable origin run raises. Gantry sightings come
        only from a fresh window that held still; the spools are stopped first. If no camera
        saw the gantry at all, the gantry lists are left empty for wait_for_gantry_marker to
        handle. If it was seen but never held still, this raises.
        """
        self.slow_stop_all_spools()
        gantry = await self.await_stable_gantry_batches(min_dets=min_dets, timeout_s=timeout_s)
        if gantry is None:
            self.send_ui(pop_message=telemetry.Popup(
                message="Calibration stopped: the anchor cameras never saw the gripper's marker "
                        "tag hold still. Make sure the gripper is hanging still and its tag is "
                        "clearly in view of an anchor camera."))
            raise RuntimeError(f'No stable window of gantry sightings within {timeout_s:.0f}s')

        self._require_all_anchors_connected()
        raw_obs = self.snapshot_tag_observations()
        raw_obs['gantry'] = [gantry.get(num, []) for num in range(N_ANCHORS)]
        for num in range(N_ANCHORS):
            why = _pose_run_instability(raw_obs['origin'][num], min_dets)
            if why is not None:
                self.send_ui(pop_message=telemetry.Popup(
                    message="Calibration stopped: the origin card's position kept changing "
                            f"in anchor {num}'s camera. Make sure it lies flat and nothing "
                            "is moving or covering it."))
                raise RuntimeError(f'Origin card sightings from anchor {num} not stable: {why}')
            for marker in CAL_ASSIST_MARKERS:
                run = raw_obs[marker][num]
                # an unseen card is fine; only a run that wandered is dropped
                if run and (why := _pose_run_instability(run, min_dets)) is not None:
                    logger.warning(f'Dropping {marker} sightings from anchor {num}, not stable: {why}')
                    raw_obs[marker][num] = []
        return raw_obs

    def _fresh_gantry_sighting_counts(self, since):
        """Number of gantry marker sightings each anchor camera has captured since `since`."""
        return {client.anchor_num: sum(1 for ts, _ in list(client.raw_gant_poses) if ts >= since)
                for client in self.anchors.values()}

    async def record_gantry_marker(self, since):
        """Record the pole type the gantry's marker shows, from which tag the anchor cameras saw.

        Only the slanted marker has a tag of its own, so only it settles the pole outright.
        Seeing the 'gantry' tag on a robot recorded as wearing the slanted marker means the
        marker was changed back, and CARBON270 is the guess: the swing identification later in
        calibration tells it from the longer poles. Any other robot seeing 'gantry' is left on
        the pole it has. Returns the tag that decided it, or None if no gantry tag was seen
        since `since`.
        """
        latest = {}
        for client in self.anchors.values():
            for tag, ts in list(getattr(client, 'gantry_tags_seen', {}).items()):
                if ts >= since:
                    latest[tag] = max(ts, latest.get(tag, ts))
        if not latest:
            return None
        if len(latest) > 1:
            logger.warning(f'Anchor cameras saw more than one gantry tag during calibration: '
                           f'{sorted(latest)}. Going by the most recent.')
        tag = max(latest, key=latest.get)
        slant = common.PoleType.CARBON270_SLANT
        was = self.config.gripper.pole_type
        if tag == 'slanted_marker' and was != slant:
            logger.info(f'Gantry carries the slanted marker; pole type {was.name} -> {slant.name}')
            await self.set_pole_type(slant)
        elif tag == 'gantry' and was == slant:
            logger.warning(f'Gantry carries the flat marker, not the slanted one; pole type '
                           f'{was.name} -> CARBON270 until swing identification says otherwise')
            await self.set_pole_type(common.PoleType.CARBON270)
        return tag

    async def wait_for_gantry_marker(self, appear_timeout_s=60.0, collect_timeout_s=30.0,
                                     min_dets=6):
        """Ask the operator to bring the gripper's marker tag into view of an anchor camera, and
        return a fresh snapshot_tag_observations_still once one has seen it enough times.

        For when no anchor camera has seen the gantry at all. Without a sighting the first pass
        has nothing to place the gantry with, and the filter would be reset to the origin while
        the gantry hangs somewhere above it, so calibration would drive it toward the ceiling.

        Waits up to appear_timeout_s for any sighting, then up to collect_timeout_s more for
        min_dets of them from one anchor. Raises RuntimeError if either runs out."""
        self.slow_stop_all_spools()
        self.send_ui(pop_message=telemetry.Popup(
            message="The gripper's marker tag cannot be seen from any anchor camera. "
                    "please move it into view."))
        logger.warning(f'No anchor camera can see the gantry marker; waiting up to '
                       f'{appear_timeout_s:.0f}s for it to come into view.')
        since = time.time() + VIDEO_LATENCY_S

        deadline = time.time() + appear_timeout_s
        while max(self._fresh_gantry_sighting_counts(since).values(), default=0) == 0:
            if time.time() >= deadline:
                self.send_ui(pop_message=telemetry.Popup(
                    message="Calibration stopped: the gripper's marker tag never came into "
                            "view of an anchor camera."))
                raise RuntimeError(f'Gantry marker not seen by any anchor camera within '
                                   f'{appear_timeout_s:.0f}s')
            await asyncio.sleep(0.1)

        deadline = time.time() + collect_timeout_s
        while True:
            counts = self._fresh_gantry_sighting_counts(since)
            if max(counts.values(), default=0) >= min_dets:
                break
            if time.time() >= deadline:
                self.send_ui(pop_message=telemetry.Popup(
                    message="Calibration stopped: the gripper's marker tag was only seen "
                            "intermittently. Make sure an anchor camera has a clear view of it."))
                raise RuntimeError(f'Gantry marker seen too rarely to calibrate: {counts} '
                                   f'sightings per anchor in {collect_timeout_s:.0f}s, '
                                   f'wanted {min_dets}')
            await asyncio.sleep(0.1)
        logger.info(f'Gantry marker in view: {counts} sightings per anchor; continuing calibration.')
        return await self.snapshot_tag_observations_still(min_dets=min_dets)

    def save_poses_arp(self, anchor_poses, eyelet_positions):
        # Use the optimization output to update anchor poses and spool params
        for anum, client in self.anchors.items():
            self.config.anchors[anum].pose = poseTupleToProto(anchor_poses[anum])
            self.config.anchors[anum].indirect_line.eyelet_pos = fromnp(eyelet_positions[anum])
            client.updatePoseAndEye(anchor_poses[anum], eyelet_positions[anum])
        save_config(self.config, self.config_path)
        # inform UI
        self.send_ui(new_anchor_poses=telemetry.AnchorPoses(
            poses=[poseTupleToProto(p) for p in anchor_poses],
            eyelets=[fromnp(e) for e in eyelet_positions],
            calibrated=self.config.calibrated_status,
        ))
        # inform position estimator
        anchor_points = np.array([
            compose_poses([anchor_poses[0], model_constants.arp_anchor_right_eyelet])[1],
            eyelet_positions[0],
            compose_poses([anchor_poses[1], model_constants.arp_anchor_right_eyelet])[1],
            eyelet_positions[1],
        ])
        self.pe.set_anchor_points(anchor_points)

    async def touch_floor(self):
        await self.gripper_client.send_commands({'set_finger_angle': -30})
        laser_range = self.datastore.range_record.getLast()[1]
        logger.info(f'Touch the floor. current range: {laser_range}')
        try:
            await self.move_direction_speed(np.array([0, 0, -0.1]))
            timeout = time.time()+20
            while laser_range > 0.12 and time.time() < timeout:
                await asyncio.sleep(0.1)
                laser_range = self.datastore.range_record.getLast()[1]
                logger.debug(f'Laser range: {laser_range}')
        finally:
            self.slow_stop_all_spools()


    @_suspends_marker_yaw_hold
    async def collect_arp_anchor_eyelet_experiment_data(self, anchor_poses, upper_z):
        """
        Perform experiments in which only the eyelet lines are tight and a diamond pattern is observed

        upper_z is the height (top of the work area, i.e. mean anchor z) in the room frame whose
        floor is at z=0. The diamond's vertical extent is sized automatically from it so that the
        top point leaves TOP_MARGIN_M of headroom below the work area while the bottom point (the
        gantry's current settled height) keeps the gripper fingers off the floor.
        """
        # target tension in newtons to hold the direct (anchor) lines at during the diamond
        DIAMOND_DIRECT_TENSION_N = 0.65
        # Stop a diamond move once an eyelet line is pulling this hard. The commanded jog comes
        # from eyelet positions guessed from origin-card views alone, so it can ask for a length
        # the geometry cannot reach and pull the lines up taut at the top of the work area. Well
        # under config.max_safe_tension, so this stops the move instead of passive_safety
        # aborting the whole procedure.
        DIAMOND_MAX_EYELET_TENSION_N = 20.0
        TENSION_RISE_N = 1.0   # a move must add at least this much to count as pulling taut
        SPOOL_SPIN_UP_S = 2.0  # ignore the stopped test until the spools have had time to start

        tilts = (self.config.anchors[0].indirect_line.cam_tilt, self.config.anchors[1].indirect_line.cam_tilt)

        try:
            for a in self.anchors.values():
                a.save_raw = True

            # touch the floor using the rangefinder
            # await self.touch_floor()

            self.slow_stop_all_spools()

            logger.info('Relax the direct lines, tighten the indirect line')

            # half_h (the diamond's vertical half-extent, as an eyelet line-length delta) is sized
            # automatically once the gantry has settled at the bottom point; see below. half_w (the
            # horizontal half-extent) keeps its configured value.
            _, half_w, _ = self.diamond_size
            # how far below the top of the work area (upper_z) the gantry's top point should stay.
            TOP_MARGIN_M = 1.15

            results = {}
            line_deltas = {}

            def get_eyelet_lengths():
                l1 = self.datastore.anchor_line_record[1].getLast()[1]
                l3 = self.datastore.anchor_line_record[3].getLast()[1]
                return l1, l3

            def eyelet_tension():
                """Highest tension on either eyelet (indirect) line, in newtons."""
                return max(float(self.pe.tension[1]), float(self.pe.tension[3]))

            async def wait_for_lines_to_stop(deadband=0.05, timeout=30, tension_limit=None):
                """Wait for every line to stop moving. Returns 'settled', or 'tension' as soon as
                an eyelet line passes tension_limit, or 'timeout'."""
                start = asyncio.get_event_loop().time()
                deadline = start + timeout
                while asyncio.get_event_loop().time() < deadline:
                    if tension_limit is not None and eyelet_tension() > tension_limit:
                        return 'tension'
                    # the spools take a moment to get going, so don't test for stopped until they have
                    if asyncio.get_event_loop().time() - start > SPOOL_SPIN_UP_S:
                        speeds = [abs(self.datastore.anchor_line_record[i].getLast()[2]) for i in range(N_LINES)]
                        if all(s < deadband for s in speeds):
                            await asyncio.sleep(2)
                            return 'settled'
                    await asyncio.sleep(1/30)
                logger.warning('wait_for_lines_to_stop timed out; proceeding with current line lengths')
                return 'timeout'

            async def move_to_diamond_point(jog1=0.0, jog3=0.0):
                """Reposition the gantry to a diamond point by jogging the two eyelet
                (indirect) lines. The two anchor (direct) lines are held at
                DIAMOND_DIRECT_TENSION_N by the onboard tension loop (set up below), so we
                only have to wait until every line has stopped moving before measuring.

                Stops short if an eyelet line goes taut. Wherever it stops is still a usable
                corner: each leg's length delta is measured after the move rather than assumed
                from the jog, and the corner's position comes from the anchor cameras. Only a
                rise counts, so a leg that pays line back out can start from an already-taut
                corner without being cut short immediately.

                A descending leg (the jogs lengthening on average) gets no tension check at all:
                descending is the only way out of a corner reached at the limit, and any check
                would trip on the tension already there. passive_safety still holds
                config.max_safe_tension throughout."""
                descending = (jog1 + jog3) > 0
                limit = None if descending else max(DIAMOND_MAX_EYELET_TENSION_N,
                                                    eyelet_tension() + TENSION_RISE_N)
                if descending:
                    logger.info('Diamond move descends; no tension check on this leg')
                if jog1:
                    await self.send_line_speed(1, jog1, jog=True)
                if jog3:
                    await self.send_line_speed(3, jog3, jog=True)
                reason = await wait_for_lines_to_stop(tension_limit=limit)
                await self.send_line_speed(1, 0)
                await self.send_line_speed(3, 0)
                if reason == 'tension':
                    logger.warning(
                        f'Diamond move stopped early: eyelet line reached {eyelet_tension():.1f}N '
                        f'(limit {limit:.1f}N). Measuring the position it got to.'
                    )
                return reason

            async def observe_corner(label):
                """Record this corner's gantry sightings once the anchor cameras have shown it
                standing still there. The corner is only reached when the lines stop, and the
                buffer still holds sightings from the move, so the batch has to be cut to frames
                captured after the move ended. await_still_gantry_window both makes that cut and
                waits for the swing to die down, in whatever time that actually takes."""
                # A corner is one point in the fit, so it wants a batch behind it rather than the
                # bare minimum that proves stillness; raw_gant_poses holds 24. The timeout is
                # short because the old fixed wait was 5s: a corner that will not settle should
                # cost about what it used to, not four times more.
                reached = time.time() + VIDEO_LATENCY_S
                since = await self.await_still_gantry_window(
                    min_dets=12, timeout_s=6.0, what=f'diamond {label}')
                if since is None:
                    # Nothing settled in time, but frames captured since the corner was reached
                    # are still the right ones, just fewer or more scattered than wanted.
                    since = reached
                    logger.warning(f'Diamond {label}: no settled window; measuring on whatever '
                                   f'arrived since the move ended.')
                batch = self.snapshot_tag_observations(gantry_since=since)['gantry']
                if not any(len(b) for b in batch):
                    # An empty corner would take a point out of the fit entirely, so a batch that
                    # spans the move is still the better of the two bad options.
                    logger.warning(f'Diamond {label}: no gantry sightings at all since the move '
                                   f'ended; falling back to the unfiltered buffer.')
                    batch = self.snapshot_tag_observations()['gantry']
                results[label] = batch

            # hand the direct lines to the onboard tension loop to hold at the target.
            # this runs at the component's loop rate with no wifi round trip, replacing the
            # host-side regulator that suffered from latency.
            await self.send_line_speed(0, 0)
            await self.send_line_speed(2, 0)
            await self.set_line_tension_target(0, DIAMOND_DIRECT_TENSION_N)
            await self.set_line_tension_target(2, DIAMOND_DIRECT_TENSION_N)

            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=3.0,
                name="Calibration",
                current_action="Observe diamond bottom",
            ))
            logger.info('This position is the bottom of the diamond. Observe the gantry here')
            # regulate the anchor lines to the target tension and wait for everything to settle before measuring
            await move_to_diamond_point()
            await observe_corner('bottom')

            # Now that the gantry has settled at the bottom point, size the diamond's vertical
            # extent. Bottom is fixed (the gantry is here, with the fingers held off the floor by
            # the pre-diamond seek); the top point should sit TOP_MARGIN_M below the work area, so
            # the vertical travel we need is:
            gantry_pos = np.array(self.pe.gant_pos, dtype=float)
            target_span = (upper_z - TOP_MARGIN_M) - gantry_pos[2]
            # Convert that metric rise into an eyelet line-length delta. Raising the gantry straight
            # up by dz shortens each eyelet line by dz*cos(theta), where theta is that line's angle
            # from vertical. Over bottom->top each eyelet line shortens by 2*half_h, so
            # half_h = 0.5 * mean(cos theta) * span, using the current eyelet estimate.
            cosines = []
            for anchor in self.config.anchors:
                to_eyelet = tonp(anchor.indirect_line.eyelet_pos) - gantry_pos
                line_len = np.linalg.norm(to_eyelet)
                if line_len > 1e-6:
                    cosines.append((to_eyelet[2]) / line_len)
            cos_mean = float(np.mean(cosines)) if cosines else 1.0
            half_h = 0.5 * cos_mean * target_span
            # guard against a non-positive/degenerate span collapsing or inverting the diamond
            half_h = max(half_h, 0.05)
            logger.info(
                f'Sized diamond: bottom gantry z={gantry_pos[2]:.3f}, upper_z={upper_z:.3f}, '
                f'target vertical span={target_span:.3f} m, mean cos(theta)={cos_mean:.3f} '
                f'-> half_h={half_h:.3f} m (half_w={half_w:.3f} m)'
            )

            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=6.0,
                name="Calibration",
                current_action="Observe diamond right",
            ))
            # RIGHT:
            logger.info('Move to RIGHT')
            l1_before, l3_before = get_eyelet_lengths()
            await move_to_diamond_point(jog1=-half_w-half_h, jog3=half_w-half_h)
            l1_after, l3_after = get_eyelet_lengths()
            line_deltas['bot_to_rig'] = (l1_after - l1_before, l3_after - l3_before)
            logger.info(f'bot_to_rig actual deltas: line1={line_deltas["bot_to_rig"][0]:.4f}, line3={line_deltas["bot_to_rig"][1]:.4f}')
            await observe_corner('right') # it is to the right from the perspective of camera 0

            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=12.0,
                name="Calibration",
                current_action="Observe diamond top",
            ))
            # TOP:
            logger.info('Move to TOP')
            l1_before, l3_before = get_eyelet_lengths()
            await move_to_diamond_point(jog1=half_w-half_h, jog3=-half_w-half_h)
            l1_after, l3_after = get_eyelet_lengths()
            line_deltas['rig_to_top'] = (l1_after - l1_before, l3_after - l3_before)
            logger.info(f'rig_to_top actual deltas: line1={line_deltas["rig_to_top"][0]:.4f}, line3={line_deltas["rig_to_top"][1]:.4f}')
            await observe_corner('top')

            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=17.0,
                name="Calibration",
                current_action="Observe diamond left",
            ))
            # LEFT:
            logger.info('Move to LEFT')
            l1_before, l3_before = get_eyelet_lengths()
            await move_to_diamond_point(jog1=half_w+half_h, jog3=-half_w+half_h)
            l1_after, l3_after = get_eyelet_lengths()
            line_deltas['top_to_lef'] = (l1_after - l1_before, l3_after - l3_before)
            logger.info(f'top_to_lef actual deltas: line1={line_deltas["top_to_lef"][0]:.4f}, line3={line_deltas["top_to_lef"][1]:.4f}')
            await observe_corner('left')

            # release the direct lines back to the normal tension floor
            await self.set_line_tension_target(0, None)
            await self.set_line_tension_target(2, None)

            logger.info('Return result')
            for a in self.anchors.values():
                a.save_raw = False

            analyze_diamond_data(results, anchor_poses, tilts, gantry_marker_inv=self.gantry_april_inv)

            return results, line_deltas

        except asyncio.CancelledError:
            raise
        finally:
            # always release the direct lines from hold mode, even on cancel, so they
            # don't stay regulating to the diamond target after the experiment ends.
            await self.set_line_tension_target(0, None)
            await self.set_line_tension_target(2, None)
            self.slow_stop_all_spools()

    def card_room_positions(self):
        """Best current estimate of each calibration card's room position, from the anchor
        cameras. Projects every stored anchor-camera sighting of each CAL marker into the room
        using the anchors' calibrated camera poses and averages them. Returns a dict keyed by
        marker name; markers never seen by any anchor are absent. Used to know where to fly the
        gripper for the close-range card survey, and to anchor those measurements in the room."""
        positions = {}
        for name in CAL_MARKERS:
            pts = []
            for client in self.anchors.values():
                for pose_cam in list(client.origin_poses.get(name, [])):
                    pts.append(compose_poses([client.camera_pose, pose_cam])[1])
            if pts:
                positions[name] = np.mean(pts, axis=0)
        return positions

    @_suspends_marker_yaw_hold
    async def collect_gripper_card_observations(self, progress_range=None):
        """Fly the gripper over each calibration card in turn and record, from the gripper
        camera's close-range view, the room vector from the card to the gantry together with the
        four line lengths at that moment. This is a motion task.

        Returns a dict keyed by card name, each value a list of per-height samples; each sample is
        a dict with 'gantry_minus_card' (room vector), 'line_lengths' and 'tensions' (length-4
        arrays, meters and newtons), for passing to optimize_arp_anchors as gripper_obs. Each card
        is visited at several altitudes so the samples span a vertical baseline. Cards (or individual heights) the gripper never sees
        are skipped. Hover altitudes are taken relative to each card's own height, so cards may sit
        on the floor or raised.

        If progress_range=(start_pct, end_pct) is given, a Calibration operation_progress message
        is sent as each card is surveyed, spread across that percent range."""
        HOVER_CAMERA_HEIGHTS_M = [1.3, 0.7, 0.25]  # camera heights over each card to sample. Visiting a
                                                  # card from several altitudes gives the length-delta
                                                  # constraints a vertical baseline, which is what lets
                                                  # them begin to observe the far external eyelets (a
                                                  # single-height cluster leaves the eyelet radial
                                                  # direction free). The spread is deliberately wide -
                                                  # a wider baseline recovers more of a bad pass-2 - but
                                                  # each height is clamped under the work-area ceiling.
                                                  # The lowest only works with the fingers fully open;
                                                  # any less and they come into the camera's view.
        SETTLE_S = 4.0                # let swing cancellation settle the gripper before measuring
        # How many views of the card to average the measurement over. A count, not a duration:
        # the averaging wants frames, and waiting on a clock only buys frames indirectly, at
        # whatever rate the gripper stream happens to be running.
        MEASURE_MIN_SAMPLES = 20
        MEASURE_TIMEOUT_S = 6.0       # give up on a card if the gripper never sees it
        SEEK_TIMEOUT_S = 20.0         # cap the move to each hover altitude
        TOP_MARGIN = 0.5              # meters under the top of the work area to keep gantry below

        if self.gripper_client is None:
            logger.warning('collect_gripper_card_observations requires a connected gripper')
            return {}

        card_positions = self.card_room_positions()
        if not card_positions:
            logger.warning('No calibration cards visible to the anchor cameras; cannot run gripper card survey')
            return {}

        # keep the gripper vertical and the lines taut throughout the survey. Put back as it
        # was when the survey finishes; a stop turns it off, as a stop always does.
        was_running = self.set_swing_cancellation(True)
        # fully open is fully retracted, out of the camera's view at the lowest hover
        fingers_before = self.finger_angle()
        await self.settle_fingers(-90)

        # don't fly higher than just under the top of the work area
        upper_z = np.mean(self.pe.anchor_points[:, 2]) - TOP_MARGIN

        # every card the anchor cameras located, however many were put out
        survey_names = [n for n in ['origin'] + CAL_ASSIST_MARKERS if n in card_positions]

        async def measure_hover(name, target_range_m):
            """Center on the card, settle onto the requested height, and average the card-to-gantry
            offset and line lengths over a short window. Returns a sample dict, or None if the
            gripper never sees the card here."""
            # center the card in view so the measurement is taken on the camera's axis, and so the
            # rangefinder is looking at the card rather than past it
            await self._center_card_in_view(name)
            # the seek only gets the altitude approximately right; the rangefinder gets it exact
            camera_height = await self.trim_altitude_to_range(target_range_m, ceiling_z=upper_z)
            # Let sightings accumulate in the gripper client's buffer, then take the whole window
            # at once. The cutoff sits a video latency ahead of now so nothing captured during the
            # trim can be counted; from there it is only a question of how long the stream takes
            # to deliver MEASURE_MIN_SAMPLES frames, which is as short as this step can honestly be.
            start = time.time() + VIDEO_LATENCY_S
            deadline = start + MEASURE_TIMEOUT_S
            while True:
                samples = self.gripper_client.get_route_tag_samples(name, since=start)
                if len(samples) >= MEASURE_MIN_SAMPLES:
                    break
                if time.time() >= deadline:
                    logger.info(f'Card survey: only {len(samples)} views of {name} in '
                                f'{MEASURE_TIMEOUT_S:.0f}s, wanted {MEASURE_MIN_SAMPLES}; '
                                f'measuring on what arrived')
                    break
                await asyncio.sleep(0.02)

            if not samples:
                return None
            # every quantity is evaluated at the frame's capture time, so the card pose,
            # the body orientation it is rotated by, and the line lengths it is paired
            # with all describe the same instant.
            gantry_offsets = [
                self.gripper_client.measure_gantry_minus_card(pose, timestamp=ts)
                for ts, pose in samples
            ]
            # (time, length, speed, tension) of each line, closest to each frame
            line_records = np.array([
                [self.datastore.anchor_line_record[i].getClosest(ts) for i in range(N_LINES)]
                for ts, _ in samples
            ])
            return {
                'gantry_minus_card': np.mean(gantry_offsets, axis=0),
                'line_lengths': np.mean(line_records[:, :, 1], axis=0),
                # the optimizer holds these to the nominal hanging weight at this position
                'tensions': np.mean(line_records[:, :, 3], axis=0),
                'n': len(gantry_offsets),
                # measured, not requested: what the rangefinder read once the trim finished.
                # Recorded for diagnostics; the optimizer reads only the two arrays above.
                'camera_height': camera_height,
            }

        gripper_obs = {}
        try:
            for idx, name in enumerate(survey_names):
                if progress_range is not None:
                    start_pct, end_pct = progress_range
                    pct = start_pct + (end_pct - start_pct) * (idx + 1) / (len(survey_names) + 1)
                    self.send_ui(operation_progress=telemetry.OperationProgress(
                        percent_complete=pct,
                        name="Calibration",
                        current_action=f"Refining geometry: surveying card {idx + 1}/{len(survey_names)} ({name})",
                    ))
                cpos = card_positions[name]
                # gantry altitudes to sample this card from, clamped under the top of the work area,
                # deduplicated (a low ceiling can collapse several requests onto the same height), and
                # ordered highest-first so we approach high and descend through the samples.
                gant_zs = sorted({min(upper_z - 0.1, cpos[2] + self.pole[2] + h) for h in HOVER_CAMERA_HEIGHTS_M}, reverse=True)

                # Fly toward the anchor-camera estimate at the highest sampled height (widest view, so
                # the best chance to catch and center the card), but stop the moment the gripper camera
                # sees the card: its true spot can differ from the estimate, and continuing can carry it
                # back out of the narrow gripper FOV.
                approach_z = gant_zs[0]
                approach_goal = np.array([cpos[0], cpos[1], approach_z])
                logger.info(f'Gripper card survey: flying over {name} at goal {np.round(approach_goal, 3)} (card at {np.round(cpos, 3)})')
                seek_task = asyncio.create_task(self.seek_goal(approach_goal, head_turn=False))
                try:
                    while not seek_task.done():
                        if self.gripper_client.get_route_tag_pose(name) is not None:
                            logger.info(f'Gripper card survey: sighted {name} during approach; stopping to hold it in view')
                            break
                        await asyncio.sleep(0.03)
                finally:
                    if not seek_task.done():
                        seek_task.cancel()
                    try:
                        await seek_task
                    except asyncio.CancelledError:
                        pass
                self.slow_stop_all_spools()

                # Measure the card from each altitude in turn. The spread in height is the whole point:
                # it gives the length-delta constraints a vertical baseline to triangulate the eyelets.
                samples = []
                for i, gz in enumerate(gant_zs):
                    # the camera hangs self.pole below the gantry, so this is the height the camera (and
                    # the rangefinder beside it) should end up at. Derived from the clamped gz rather
                    # than from h, so a height the ceiling cut short trims to what it can reach.
                    target_range = gz - self.pole[2] - cpos[2]
                    if i == 0:
                        # hold the exact target altitude (auto_altitude would cruise at a fixed height and
                        # defeat the point of sampling several).
                        seek_task = asyncio.create_task(self.seek_goal(
                            np.array([cpos[0], cpos[1], gz]), head_turn=False, auto_altitude=False))
                        try:
                            await asyncio.wait_for(seek_task, timeout=SEEK_TIMEOUT_S)
                        except asyncio.TimeoutError:
                            logger.warning(f'Gripper card survey: did not reach z={gz:.2f} over {name} within {SEEK_TIMEOUT_S:.0f}s; measuring anyway')
                    else:
                        # The rest of the heights sit directly under the first one and centering has
                        # already put the gripper over the card, so just drop to them. Another seek
                        # would re-run its whole xy approach only to finish within GOAL_PROXIMITY_M;
                        # the rangefinder trim in measure_hover is what actually lands the height.
                        delta_z = gz - gant_zs[i - 1]
                        logger.info(f'Gripper card survey: dropping {delta_z:+.2f}m to z={gz:.2f} over {name}')
                        await self.nudge_gantry(np.array([0.0, 0.0, delta_z]), max_step=1.0)
                    self.slow_stop_all_spools()
                    await asyncio.sleep(SETTLE_S)

                    sample = await measure_hover(name, target_range)
                    if sample is None:
                        logger.warning(f'Gripper card survey: never saw {name} at gantry z={gz:.2f}; skipping this height')
                        continue
                    samples.append(sample)
                    measured = sample["camera_height"]
                    logger.info(
                        f'Gripper card survey: {name} z={gz:.2f} n={sample["n"]} '
                        f'camera height wanted {target_range:.2f}m got '
                        f'{"unknown" if measured is None else f"{measured:.2f}m"} '
                        f'gantry_minus_card={np.round(sample["gantry_minus_card"], 3)} '
                        f'lines={np.round(sample["line_lengths"], 3)}'
                    )

                if samples:
                    gripper_obs[name] = samples
        except asyncio.CancelledError:
            raise
        finally:
            self.slow_stop_all_spools()
        self.set_swing_cancellation(was_running)
        await self.set_finger_angle(fingers_before)

        total = sum(len(s) for s in gripper_obs.values())
        logger.info(f'Gripper card survey collected {total} hover samples across {len(gripper_obs)} cards: '
                    f'{ {k: len(v) for k, v in gripper_obs.items()} }')
        return gripper_obs

    async def _nudge_gantry_xy(self, delta_xy, speed=NUDGE_SPEED_MPS):
        """Move the gantry a small horizontal step of (approximately) delta_xy meters, then stop."""
        return await self.nudge_gantry(np.array([delta_xy[0], delta_xy[1], 0.0]), speed=speed)

    async def nudge_gantry(self, delta, speed=NUDGE_SPEED_MPS, max_step=0.35):
        """Move the gantry a small step of (approximately) delta meters, then stop.
        Commands a velocity rather than a speed along a direction, so the step follows delta
        apart from move_direction_speed's own downward bias. max_step caps how far one call
        will travel; raise it for a deliberate transit rather than a correction.
        Returns the time the spools were stopped, which bounds when a settled view can appear."""
        dist = float(np.linalg.norm(delta))
        if dist < 0.005:
            return time.time()
        dist = min(dist, max_step)  # cap a single nudge for safety
        uvec = np.asarray(delta, dtype=float)
        uvec = uvec / (np.linalg.norm(uvec) + 1e-9)
        # Hold the velocity on our own source key rather than 'default': a UI sending idle
        # zero-velocity moves owns 'default' and would overwrite the nudge the instant it
        # arrived. Sources sum, so an idle 'default' adds nothing to ours. Re-issued every
        # step, both to follow the ease profile and to recompute the line speeds from where
        # the gantry has actually got to.
        total, ramp = eased_move_time(dist, speed, NUDGE_RAMP_S)
        started = time.monotonic()
        while True:
            elapsed = time.monotonic() - started
            if elapsed >= total:
                break
            await self.move_direction_speed(uvec * speed * eased_speed(elapsed, total, ramp),
                                            None, self.pe.gant_pos, key=NUDGE_VELOCITY_KEY)
            await asyncio.sleep(NUDGE_STEP_S)
        await self.move_direction_speed(np.zeros(3), 0, key=NUDGE_VELOCITY_KEY)
        self.slow_stop_all_spools()
        await asyncio.sleep(NUDGE_SETTLE_S)
        return time.time()

    def laser_range(self):
        """The gripper's rangefinder reading in meters - the distance to whatever is under it -
        or None if it is stale or absent."""
        ts, distance = self.datastore.range_record.getLast()
        if time.time() - ts > RANGE_MAX_AGE_S or distance <= 0:
            return None
        return float(distance)

    # -- getters for maneuvers. Each returns a copy, so nothing a maneuver does to the
    # result reaches the estimator or a component client.

    # Every gantry position below is the gantry origin: the cross where the lines meet, not
    # the gantry's apriltag. The gripper hangs pole_offset() below it.

    def gantry_position(self):
        """Where the position estimate puts the gantry, as a room-frame (3,) array."""
        return np.array(self.pe.gant_pos, dtype=float)

    def visual_gantry_position(self):
        """The anchor cameras' running average of where the gantry is, moved from its marker
        to the cross."""
        return np.array(self.pe.visual_pos, dtype=float)

    def anchor_points(self):
        """The (4, 3) room positions the four lines leave from."""
        return np.array(self.pe.anchor_points, dtype=float)

    def line_tensions(self):
        """Per-line tension in newtons, as a (4,) array, or None before any has been reported."""
        if self.pe.tension is None:
            return None
        return np.array(self.pe.tension, dtype=float)

    def hang_position(self):
        """Where the line lengths alone put the gantry, as a room-frame (3,) array."""
        return np.array(self.pe.hang_pos, dtype=float)

    def line_records(self):
        """The last report from each of the four lines, as a (4, 4) array of
        (time, length m, speed m/s, tension N)."""
        return np.array([alr.getLast() for alr in self.datastore.anchor_line_record], dtype=float)

    def gantry_sightings(self, since):
        """Every anchor camera sighting of the gantry captured after since, as an (n, 5) array
        of (time, anchor_num, x, y, z)."""
        return self.datastore.gantry_pos.deepCopy(cutoff=since)

    def gripper_connected(self):
        return self.gripper_client is not None

    def wrist_angle(self):
        """The wrist angle the gripper last reported, in degrees (0 to 1080)."""
        return float(self.datastore.winch_line_record.getLast()[1])

    def gripper_spin(self, timestamp=None):
        """How far the gripper camera is turned from the room's axes, in radians, as of
        timestamp (now, by default): the spin a room vector is turned by to put it in the
        gripper's frame. The angle the gripper camera models and their mined labels use."""
        return float(self.gripper_client.get_spin(timestamp=timestamp))

    def grip_target_force(self):
        """The grip force the fingers were last told to hold, normalized 0 to 1."""
        return float(self.gripper_client.last_target_force)

    def pole_tilt(self, max_age=1.0):
        """How far the pole leans off vertical, in degrees, or None when the gripper has not
        said for max_age seconds."""
        gripper = self.gripper_client
        if gripper is None or gripper.last_angle_from_vertical is None:
            return None
        if time.time() - gripper.angle_from_vertical_ts > max_age:
            return None
        return float(gripper.last_angle_from_vertical)

    def pole_straighten_direction(self, max_age=1.0):
        """Room-frame XY unit vector to move the gantry along to straighten a leaning pole, or
        None when the gripper has not said which way it leans (older gripper firmware does not
        send it) for max_age seconds."""
        gripper = self.gripper_client
        if gripper is None or not hasattr(gripper, 'pole_straighten_direction'):
            return None
        return gripper.pole_straighten_direction(max_age=max_age)

    def wrist_angle_for_heading(self, heading):
        """The wrist angle that points the gripper's nose along a room-frame heading (radians)."""
        return self.gripper_client.wrist_angle_for_spin(heading)

    def gripper_camera_intrinsics(self):
        """The gripper camera's 3x3 intrinsic matrix."""
        return np.array(self.config.camera_cal_wide.intrinsic_matrix).reshape(3, 3)

    def gripper_camera_to_room(self, vec, timestamp=None):
        """A vector in the gripper camera's optical frame (x right, y down, z along the axis),
        rotated into the room frame, with the gripper as it was at timestamp (now, by default).

        Goes through the same chain as measure_gantry_minus_card, which is the one place that
        knows how the camera is mounted and which way the pole is leaning; guessing it from
        the nose heading instead leaves a 180 degree ambiguity.
        """
        in_gripper = Rotation.from_rotvec(model_constants.gripper_camera[0]).apply(vec)
        in_body = Rotation.from_euler('x', 90, degrees=True).apply(in_gripper)
        return self.gripper_client.gripper_body_room_rotation(timestamp=timestamp).apply(in_body)

    async def gripper_frame(self, after=None, timeout=3.0):
        """An RGB frame from the gripper camera captured after `after` (now, by default), or
        None if none arrives within timeout. after=0 takes the newest frame without waiting
        for a fresher one."""
        if self.gripper_client is None:
            return None
        _, frame = await self.gripper_client.capture_raw_frame(
            time.time() if after is None else after, timeout=timeout)
        return frame

    async def set_finger_angle(self, angle):
        """Command the fingers to angle (degrees, -90 open to 90 closed) without waiting.

        For opening, or shaping the empty hand before a dive. Never close on an object
        this way: an angle the object stops the fingers short of keeps the servo pushing
        until its overload cutout drops what it held, and an angle command takes the
        gripper out of force mode. Grasp with close_grip."""
        if self.gripper_client is not None:
            await self.gripper_client.send_commands({'set_finger_angle': angle})

    async def close_grip(self, hold_force=0.25, speed=40.0, timeout=5.0):
        """Close the fingers at a constant rate until they hold with hold_force, then keep
        holding it. This is the way to grasp anything.

        The gripper closes at the commanded finger speed until its pads feel contact, then
        switches itself to force mode: from there a finger speed is the rate the force it
        holds (normalized 0 to 1, by a PID loop) rises or falls, and speed 0 holds the force
        where it is. Speed commands expire after 0.2 s, so they are repeated here every
        50 ms. Release by opening with set_finger_angle.

        Returns dict(held, force, angle). held is False if the fingers shut without
        feeling anything, or timeout passed before the force was reached."""
        if self.gripper_client is None:
            return dict(held=False, force=0.0, angle=None)
        held = False
        deadline = time.time() + timeout
        try:
            while time.time() < deadline:
                force = self.grip_target_force()
                if force >= hold_force:
                    held = True
                    break
                # fully shut and never felt anything: there was nothing between the pads
                if force == 0 and self.finger_angle() >= 88:
                    break
                await self.gripper_client.send_commands({'set_finger_speed': float(speed)})
                await asyncio.sleep(0.05)
        finally:
            # zero speed holds the force reached, it does not let go
            await self.gripper_client.send_commands({'set_finger_speed': 0.0})
        return dict(held=held, force=self.grip_target_force(), angle=self.finger_angle())

    async def set_wrist_angle(self, angle):
        """Command the wrist to angle (degrees, 0 to 1080) without waiting."""
        if self.gripper_client is not None:
            await self.gripper_client.send_commands({'set_wrist_angle': float(angle)})

    def start_spool_log(self, path=None):
        """Also write everything monitor_spools sees to a JSON Lines file until stop_spool_log:
        every line record, where the gantry is, and what each line was told to do. Turns on the
        anchors' SPOOL_DIAG while it runs, which adds the raw torque and the soft mute's
        decisions from anchors whose firmware has it."""
        if self.spool_log is not None:
            logger.info('spool log already running')
            return
        if path is None:
            path = f'spool_diag_{int(time.time())}.jsonl'
        self.spool_log = open(path, 'w')
        self.spool_log.write(json.dumps({
            'header': True,
            'start': time.time(),
            'anchor_points': np.asarray(self.pe.anchor_points, dtype=float).tolist(),
            'anchors_connected': sorted(self.anchors),
            'component_vars': dict(self.config.component_vars),
            'line_row': ['t', 'length_m', 'speed_mps', 'tension_n'],
            'diag_row': ['t', 'torque_nm', 'hold_nm_motor_frame', 'motor_vel_rad_s',
                         'meters_per_rev', 'aim_mps', 'mute', 'wanted_mps', 'tension_reg',
                         'mute_tension_n', 'tension_n', 'reg_mode', 'target_n', 'credit_nm',
                         'correction_mps'],
            # reg_mode as spool_dm's REG_ constants; anchors on older firmware send only the
            # first ten diag fields
            'reg_modes': {'0': 'off', '1': 'floor', '2': 'payout floor', '3': 'hold'},
        }) + '\n')
        asyncio.create_task(self._set_spool_diag(True))
        logger.info(f'Spool log writing to {path}')

    def stop_spool_log(self):
        if self.spool_log is None:
            return
        logger.info(f'Spool log stopped, {self.spool_log.name}')
        self.spool_log.close()
        self.spool_log = None
        asyncio.create_task(self._set_spool_diag(False))

    def _report_derailed_spool(self, line_no, moved, resisted):
        """Stop whatever is moving the gantry, tell the operator which spool has derailed, and
        write out the spool history that led up to it.
        Carrying on pays out more line from the other spools against one that cannot follow."""
        spool = 'upper (direct)' if line_no % 2 == 0 else 'lower (indirect)'
        logger.warning(f'Line {line_no} looks derailed: paid out {moved:.0%} of what it was told '
                       f'to, {resisted:.0%} of its payout records resisted. Stopping.')
        # not awaited, so the monitor keeps recording while the motion task winds down
        asyncio.create_task(self.stop_all(
            'derail', f'the {spool} spool on anchor {line_no // 2} appears to have lost its line'))
        self.send_ui(pop_message=telemetry.Popup(message=(
            f'The {spool} spool on anchor {line_no // 2} appears to have lost its line: it cannot '
            f'pay out. All motion has been stopped. Check that the line is seated on the spool.')))
        now = time.time()
        header = {
            'header': True,
            't': now,
            'line': line_no,
            'moved_fraction': moved,
            'resisted_fraction': resisted,
            'line_row': ['t', 'speed_mps', 'tension_n'],
            'cmd': 'aim speed in m/s the line was last told, null if unknown or a jog',
        }
        asyncio.create_task(asyncio.to_thread(
            self._write_derail_event, f'derail_event_{int(now * 1000)}.jsonl', header,
            list(self.spool_history)))

    @staticmethod
    def _write_derail_event(path, header, history):
        with open(path, 'w') as f:
            f.write(json.dumps(header) + '\n')
            for tick in history:
                f.write(json.dumps(tick) + '\n')
        logger.info(f'Wrote derailment event to {path}')

    async def _set_spool_diag(self, on):
        await asyncio.gather(*[
            client.send_commands({'set_config_vars': {'SPOOL_DIAG': 1 if on else 0}})
            for client in self.anchors.values()
        ], return_exceptions=True)

    async def monitor_spools(self, period_s=0.1):
        """Watch every spool for having lost its line, for as long as the observer runs.

        Keeps the last SPOOL_HISTORY_S of what the detector reads, trimmed to what it uses, so
        a detection can be written out with what led up to it. With a spool log open, also
        writes everything to that. Suppressed while the rangefinder reads under
        DERAIL_MIN_RANGE_M; no reading at all leaves it running.
        """
        detector = DerailDetector(N_LINES)
        while True:
            await asyncio.sleep(period_s)
            now = time.time()
            laser = self.laser_range()
            suppressed = laser is not None and laser < DERAIL_MIN_RANGE_M
            tick = {'t': now, 'lines': []}
            trips = []
            verbose = [] if self.spool_log is not None else None
            for line_no in range(N_LINES):
                client = self.anchors.get(line_no // 2)
                rows, diag = [], []
                if client is not None:
                    q_rows = client.spool_log_rows[line_no % 2]
                    q_diag = client.spool_log_diag[line_no % 2]
                    while q_rows:
                        rows.append(q_rows.popleft())
                    while q_diag:
                        diag.append(q_diag.popleft())
                cmd = self.line_speed_cmds[line_no]
                cmd_speed = None if cmd is None or cmd[2] == 'jog' else cmd[1]
                detector.add(line_no, rows, cmd_speed)
                derailed, moved, resisted = detector.verdict(line_no)
                if suppressed:
                    # start clean once clear, rather than judging what happened down here
                    detector.reset(line_no)
                    derailed = False
                tick['lines'].append({
                    'cmd': cmd_speed,
                    'rows': [(r[0], r[2], r[3]) for r in rows],
                    'derailed': derailed,
                })
                if verbose is not None:
                    verbose.append({'cmd': cmd, 'rows': rows, 'diag': diag, 'derailed': derailed})
                if derailed:
                    detector.reset(line_no)
                    trips.append((line_no, moved, resisted))
            self.spool_history.append(tick)
            for trip in trips:
                self._report_derailed_spool(*trip)
            if verbose is not None:
                self._write_spool_log_tick(now, verbose)

    def _write_spool_log_tick(self, now, lines):
        def arr(v):
            return None if v is None else np.asarray(v, dtype=float).tolist()
        gant_pos = np.asarray(self.pe.gant_pos, dtype=float)
        geom = np.linalg.norm(np.asarray(self.pe.anchor_points) - gant_pos, axis=1)
        for line_no, line in enumerate(lines):
            line['geom_len'] = float(geom[line_no])
        self.spool_log.write(json.dumps({
            't': now,
            'gant_pos': arr(gant_pos),
            'gant_vel': arr(self.pe.gant_vel),
            'hang_pos': arr(self.pe.hang_pos),
            'visual_pos': arr(self.pe.visual_pos),
            'slack_lines': [bool(x) for x in self.pe.slack_lines],
            'holding': bool(self.pe.holding),
            'lines': lines,
        }) + '\n')
        self.spool_log.flush()

    def save_config(self):
        """Write the robot config out. A maneuver writes only its own field before calling it."""
        save_config(self.config, self.config_path)

    def pole_offset(self):
        """The (3,) offset from the gantry down to where the gripper hangs on its pole. Add
        it to a gripper goal to get the gantry goal seek_goal wants."""
        return np.array(self.pole, dtype=float)

    def gripper_position(self):
        """Where the position estimate puts the gripper, as a room-frame (3,) array."""
        return np.array(self.pe.grip_pose[1], dtype=float)

    def gantry_parked(self):
        """Whether the gantry is on the parking hook, as far as the saved park data knows."""
        return self._gantry_parked()

    def people_seen(self, max_age=2.0):
        """Everyone the person locator saw on its last pass, as (pass time, (n, 3) floor
        positions under their feet), or (None, empty) while it is off or stale. A person seen
        by several anchor cameras appears once per camera."""
        return self.person_locator.people(max_age)

    def is_holding(self):
        """Whether the fingers are closed on something, as the estimator judges it."""
        return bool(self.pe.holding)

    def inside_work_area_2d(self, point, margin=0.0):
        return self.pe.point_inside_work_area_2d(np.asarray(point, dtype=float)[:2], margin=margin)

    def finger_angle(self):
        """The finger angle the gripper last reported, in degrees (-90 open to 90 closed)."""
        return float(self.datastore.finger.getLast()[1])

    def finger_pad_voltage(self):
        """The finger pressure pad reading the gripper last reported."""
        return float(self.datastore.finger.getLast()[2])

    def reset_finger_pressure_rising(self):
        """Forget any finger pressure rise seen so far, so finger_pressure_rose asks afresh."""
        self.pe.finger_pressure_rising.clear()

    def finger_pressure_rose(self):
        """Whether the finger pressure has risen since reset_finger_pressure_rising."""
        return self.pe.finger_pressure_rising.is_set()

    def robot_id(self):
        """This robot's id with the control plane it is running against, or None."""
        return self.telemetry.cloud_robot_id

    def ortho_enabled(self):
        return self.run_ortho

    def latest_ortho(self):
        """The newest orthographic floor view as RGB, or None. Replaced, never written into,
        so holding it is safe; copy it before keeping it past the next frame."""
        return self.last_ortho_rgb

    def anchor_pixel_to_floor(self, anchor_num, norm_xy):
        """Where a point in an anchor camera's image (normalized 0-1 coordinates) lands on the
        floor, or None if that anchor is not connected or the ray misses."""
        if anchor_num not in self.anchors:
            return None
        points = project_pixels_to_floor([list(norm_xy)], self.anchors[anchor_num].camera_pose,
                                         self.config.camera_cal)
        return points[0] if len(points) == 1 else None

    def route_tag_samples(self, name, since):
        """The gripper camera's (timestamp, pose) sightings of a route tag since a time."""
        if self.gripper_client is None:
            return []
        return self.gripper_client.get_route_tag_samples(name, since=since)

    def gantry_minus_card(self, pose, timestamp):
        """Room-frame gantry position relative to a card, from one gripper camera sighting."""
        return self.gripper_client.measure_gantry_minus_card(pose, timestamp=timestamp)

    async def gripper_capture(self, after=None, timeout=3.0, expect_size=None):
        """(timestamp, RGB frame) from the gripper camera captured after `after` (now, by
        default), or (None, None) if none arrives within timeout. expect_size holds out for
        frames of that (width, height)."""
        if self.gripper_client is None:
            return None, None
        return await self.gripper_client.capture_raw_frame(
            time.time() if after is None else after, timeout=timeout, expect_size=expect_size)

    def anchor_cameras(self):
        """The anchor numbers whose camera has delivered a frame."""
        return sorted(num for num, client in self.anchors.items() if client.frame is not None)

    async def anchor_capture(self, anchor_num, after=None, timeout=3.0):
        """(timestamp, RGB frame) from an anchor's camera captured after `after` (now, by
        default), or (None, None) if none arrives within timeout or the anchor is not
        connected. after=0 takes the newest frame without waiting for a fresher one."""
        client = self.anchors.get(anchor_num)
        if client is None:
            return None, None
        return await client.capture_raw_frame(
            time.time() if after is None else after, timeout=timeout)

    async def use_gripper_capture_stream(self):
        """Switch the gripper camera to its full capture resolution. It stays there for the
        rest of the session: switching back costs a stream restart."""
        await self.gripper_client.use_capture_stream()

    def start_gripper_recording(self, path):
        """Record the gripper camera's compressed stream to path, as it arrives."""
        self.gripper_client.recording_path = path

    def gripper_recorded_packets(self):
        return self.gripper_client.recorded_packets

    def stop_gripper_recording(self):
        """Stop recording and return (packets recorded, stream start timestamp). The file is
        closed when the next packet arrives."""
        client = self.gripper_client
        packets, stream_start_ts = client.recorded_packets, client.recording_stream_start_ts
        client.recording_path = None
        return packets, stream_start_ts

    async def set_wrist_speed(self, dps):
        """Turn the wrist at dps degrees per second. The gripper zeroes it after a short
        timeout, so it has to be repeated to keep turning."""
        if self.gripper_client is not None:
            await self.gripper_client.send_commands({'set_wrist_speed': float(dps)})

    def torch_device(self):
        """The torch device every model on this host shares. The first call imports torch,
        so make it from a worker thread."""
        if self._device is None:
            import torch
            self._device = ("cuda" if torch.cuda.is_available()
                            else "mps" if torch.backends.mps.is_available() else "cpu")
        return self._device

    def last_clear_item_image(self):
        """The newest ItemImage: a gripper frame taken while the rangefinder read the distance
        at which an item under the gripper fills the view before the fingers close over it,
        and, while the visual servo model is running, with the item centered in it. None
        until there has been one."""
        return self._clear_item_image

    def _servo_sees_item_centered(self):
        """False only while the visual servo model is predicting and puts the item outside
        the inner third of the frame; True when it is centered or the model is not running."""
        latest = self.servo.last_prediction
        if latest is None or time.time() - latest[0] > CLEAR_ITEM_SERVO_MAX_AGE_S:
            return True
        low, high = CLEAR_ITEM_CENTERED_UV
        u, v = latest[1]['uv']
        return low <= u <= high and low <= v <= high

    async def _watch_for_clear_item(self, interval_s=CLEAR_ITEM_INTERVAL_S):
        """Keep the newest gripper frame taken with the laser in CLEAR_ITEM_RANGE_M and,
        while the visual servo model is running, with the item centered in it."""
        low, high = CLEAR_ITEM_RANGE_M
        while self.run_command_loop:
            await asyncio.sleep(interval_s)
            client = self.gripper_client
            if client is None or client.last_output_frame is None:
                continue
            laser = self.laser_range()
            if laser is None or not (low <= laser <= high):
                continue
            taken = client.last_frame_cap_time
            last = self._clear_item_image
            if last is not None and taken is not None and taken <= last.timestamp:
                continue
            if not self._servo_sees_item_centered():
                continue
            # decoded frames are already rgb24
            self._clear_item_image = ItemImage(
                image_rgb=client.last_output_frame.copy(),
                timestamp=taken or time.time(),
                laser_range=laser,
                gantry_position=self.gantry_position(),
            )

    async def trim_altitude_to_range(self, target_range_m, tol_m=0.02, max_steps=4,
                                      ceiling_z=None, max_travel_m=None):
        """Close the gantry's altitude onto the height where the downward rangefinder reads
        target_range_m, and report the range finally measured (None if it never got a reading).

        The rangefinder is coplanar with the gripper camera, so its reading is the camera's
        height above whatever is beneath it - the card, once centering has put the gripper over
        it. Seeking to a computed gantry z only lands within GOAL_PROXIMITY_M and inherits any
        bias in the position estimate, so the sampled hover heights are otherwise approximate.
        Measuring the height directly makes them what was asked for.

        Call this with the card already centered, or the beam may be reading the floor beside a
        raised card rather than the card itself.

        max_travel_m bounds the total vertical distance this may cover, for a caller that
        knows roughly how wrong the altitude can be and would rather stop than keep hunting
        on a beam that has found something other than what it was aimed at."""
        laser_range = None
        traveled = 0.0
        for step in range(max_steps):
            ts, laser_range = self.datastore.range_record.getLast()
            age = time.time() - ts
            if age > RANGE_MAX_AGE_S:
                logger.warning(f'Altitude trim: rangefinder reading is {age:.1f}s old; leaving altitude as-is')
                return None
            error = target_range_m - laser_range  # positive means we are too low and must rise
            if abs(error) < tol_m:
                logger.info(f'Altitude trim: range {laser_range:.3f}m within {tol_m*100:.0f}cm '
                            f'of target {target_range_m:.3f}m after {step} steps')
                return laser_range
            delta_z = clamp(error, -0.35, 0.35)
            if ceiling_z is not None:
                delta_z = min(delta_z, ceiling_z - self.pe.gant_pos[2])
            if max_travel_m is not None:
                budget = max_travel_m - traveled
                if budget <= 0:
                    logger.info(f'Altitude trim: used the whole {max_travel_m:.2f}m of travel '
                                f'at range {laser_range:.3f}m (target {target_range_m:.3f}m)')
                    return laser_range
                delta_z = clamp(delta_z, -budget, budget)
            traveled += abs(delta_z)
            logger.info(f'Altitude trim: step {step} range {laser_range:.3f}m vs target '
                        f'{target_range_m:.3f}m, moving z by {delta_z:+.3f}m')
            await self.nudge_gantry(np.array([0.0, 0.0, delta_z]), speed=TRIM_SPEED_MPS)
        logger.info(f'Altitude trim: reached max steps at range {laser_range:.3f}m '
                    f'(target {target_range_m:.3f}m)')
        return laser_range

    async def _await_card_pose(self, name, after_ts, timeout=1.5):
        """Newest sighting of the named card captured after after_ts, or None if none arrives
        within timeout. Waiting on capture time rather than a fixed sleep means the next step
        uses a view taken after the previous nudge finished, however long the stream lags."""
        deadline = time.time() + timeout
        while True:
            samples = self.gripper_client.get_route_tag_samples(name, since=after_ts)
            if samples:
                return samples[-1][1]
            if time.time() > deadline:
                return None
            await asyncio.sleep(0.02)

    async def _center_card_in_view(self, name, tol_m=0.03, gain=0.6, max_steps=12):
        """Bounded visual-centering: nudge the gantry so the named card sits under the gripper
        camera. measure_gantry_minus_card gives the room offset from card to gantry; moving the
        gantry by the negative of its horizontal part drives that toward zero (gantry over card,
        card centered). Stops when centered, when the card is lost, when a nudge grows the error
        (the room heading the error is expressed in is only as good as the spin calibration, and
        a bad one sends every nudge off in a fixed wrong direction), or after max_steps."""
        prev = None
        # the first look may use any sighting still inside the normal freshness bound
        after_ts = time.time() - ROUTE_TAG_MAX_AGE_S
        for step in range(max_steps):
            pose_cam = await self._await_card_pose(name, after_ts)
            if pose_cam is None:
                logger.info(f'Centering {name}: lost from view at step {step}; measuring as-is')
                return
            err_xy = self.gripper_client.measure_gantry_minus_card(pose_cam)[:2]
            err = float(np.linalg.norm(err_xy))
            if err < tol_m:
                logger.info(f'Centering {name}: within {err*100:.1f}cm after {step} steps')
                return
            if prev is not None and err > prev + 0.02:
                logger.warning(f'Centering {name}: error grew ({prev*100:.1f}->{err*100:.1f}cm); '
                               f'stopping. Check the room spin calibration.')
                return
            prev = err
            # err_xy points from the card to the gantry, so close it by moving the other way
            nudge = -gain * err_xy
            logger.info(f'Centering {name}: step {step} err {err*100:.1f}cm, '
                        f'nudging {np.round(nudge, 3)} ({np.linalg.norm(nudge)/NUDGE_SPEED_MPS:.1f}s)')
            after_ts = await self._nudge_gantry_xy(nudge)
        logger.info(f'Centering {name}: reached max steps')

    async def find_origin_card(self, card_pos=None, upper_z=None):
        """Park the gripper where its camera can see the origin card, climbing no higher than needed.

        Run after the 2nd optimization pass, where the geometry is good enough to fly to a point
        but not to trust the altitude it arrives at. Flying straight to a nominal height is what
        makes this step fragile: too low and the card never enters the narrow gripper FOV, too
        high and a card up on a bed or table puts the gantry into the ceiling and trips the
        tension limit, which aborts the whole calibration. So the search starts a hand's width
        over the card, where a sighting is nearly certain if the position estimate is good, and
        opens outward from there - upward while there is headroom, then, at the top of the work
        area, in a horizontal spiral around the card.

        Near the ceiling a poorly calibrated robot's horizontal moves pull the gantry up, so
        every spiral step carries a downward correction back to the altitude the search settled
        at, and line tension approaching the safety limit pushes that altitude down.

        Returns the gantry z it finished at, sighting or not: the caller's centering step is
        what makes use of the sighting, and its own approach altitude follows from this one.
        This is a motion task."""
        START_CAM_HEIGHT_M = 0.10    # camera height over the card the search starts at
        MAX_CAM_HEIGHT_M = 1.3       # highest over the card the card is still worth looking for from
        RISE_STEP_M = 0.15           # how far one upward search step climbs
        TOP_MARGIN_M = 0.1           # stay this far under the top of the work area
        SPIRAL_STEP_M = 0.2          # spacing between horizontal search points
        SPIRAL_MAX_R_M = 0.6         # widest the spiral searches around the card
        TENSION_BACKOFF_FRAC = 0.7   # descend once a line passes this fraction of the safe limit
        BACKOFF_DROP_M = 0.1         # how far to descend when tension says the gantry is too high
        LOOK_S = 1.5                 # how long to wait for a view taken after a step

        if self.gripper_client is None:
            logger.warning('Finding the origin card requires a connected gripper')
            return float(self.pe.gant_pos[2])

        if card_pos is None:
            # the room frame puts the origin card at (0, 0) by construction; the anchor cameras
            # are what know how high its perch is, and only if they can see it
            card_pos = self.card_room_positions().get('origin', np.zeros(3))
        card_pos = np.asarray(card_pos, dtype=float)
        if upper_z is None:
            upper_z = float(np.mean(self.pe.anchor_points[[0, 2], 2]))

        # altitudes here are the gantry's; the camera hangs self.pole[2] under it
        ceiling_z = upper_z - TOP_MARGIN_M
        top_z = min(ceiling_z, card_pos[2] + self.pole[2] + MAX_CAM_HEIGHT_M)
        start_z = min(top_z, card_pos[2] + self.pole[2] + START_CAM_HEIGHT_M)

        async def sighted_since(after_ts):
            return (await self._await_card_pose('origin', after_ts, timeout=LOOK_S)) is not None

        logger.info(f'Finding origin card: card at {np.round(card_pos, 3)}, starting at gantry z '
                    f'{start_z:.2f} (ceiling {ceiling_z:.2f}, climbing to at most {top_z:.2f})')

        # Fly to the start, but stop the moment the card appears: the approach can pass over it,
        # and carrying on would take it back out of the gripper camera's narrow view.
        seek = asyncio.create_task(self.seek_goal(
            np.array([card_pos[0], card_pos[1], start_z]), head_turn=False, auto_altitude=False))
        try:
            while not seek.done():
                if self.gripper_client.get_route_tag_pose('origin') is not None:
                    logger.info('Finding origin card: sighted during the approach')
                    break
                await asyncio.sleep(0.03)
        finally:
            if not seek.done():
                seek.cancel()
                try:
                    await seek
                except asyncio.CancelledError:
                    pass
        self.slow_stop_all_spools()
        if self.gripper_client.get_route_tag_pose('origin') is not None:
            return float(self.pe.gant_pos[2])

        # Climb: a higher camera sees more floor, so the card is likelier to fall inside the view
        # even where the position estimate has put the gantry off to one side.
        hold_z = float(self.pe.gant_pos[2])
        while True:
            if self._tension_near_limit(TENSION_BACKOFF_FRAC):
                logger.warning('Finding origin card: line tension near the limit; dropping instead '
                               'of climbing further')
                await self.nudge_gantry(np.array([0.0, 0.0, -BACKOFF_DROP_M]), speed=TRIM_SPEED_MPS)
                hold_z = float(self.pe.gant_pos[2])
                break
            headroom = top_z - float(self.pe.gant_pos[2])
            if headroom < 0.02:
                break
            after_ts = await self.nudge_gantry(np.array([0.0, 0.0, min(RISE_STEP_M, headroom)]),
                                                speed=TRIM_SPEED_MPS)
            hold_z = float(self.pe.gant_pos[2])
            logger.info(f'Finding origin card: looking from gantry z {hold_z:.2f} '
                        f'(camera {hold_z - self.pole[2] - card_pos[2]:.2f} over the card)')
            if await sighted_since(after_ts):
                logger.info('Finding origin card: sighted while climbing')
                return hold_z

        # Out of headroom, so widen the search sideways instead. Every step is a single nudge
        # combining the horizontal move with whatever descent it takes to undo the climb the last
        # one caused; the vertical part is never positive, since climbing is what trips tension.
        for idx, (dx, dy) in enumerate(_spiral_waypoints(SPIRAL_STEP_M, SPIRAL_MAX_R_M)):
            # start_z is the floor of this: it is a hand's width over the card, and any lower
            # looks under it rather than at it, so a robot whose tension never settles gives up
            # altitude only down to there.
            if self._tension_near_limit(TENSION_BACKOFF_FRAC) and hold_z > start_z:
                hold_z = max(start_z, hold_z - BACKOFF_DROP_M)
                logger.warning(f'Finding origin card: line tension near the limit; searching '
                               f'lower, at gantry z {hold_z:.2f}')
            delta = np.array([card_pos[0] + dx, card_pos[1] + dy, hold_z]) - self.pe.gant_pos
            delta[2] = min(0.0, delta[2])
            logger.info(f'Finding origin card: spiral point {idx} at '
                        f'{np.round([card_pos[0] + dx, card_pos[1] + dy], 3)}, '
                        f'moving {np.round(delta, 3)}')
            after_ts = await self.nudge_gantry(delta)
            if await sighted_since(after_ts):
                logger.info(f'Finding origin card: sighted at spiral point {idx}')
                return float(self.pe.gant_pos[2])

        logger.warning('Finding origin card: not seen from any search position; '
                       'continuing from where the search ended')
        return float(self.pe.gant_pos[2])

    async def settle_wrist(self, target, tol=2.0, timeout=6.0):
        """Command the wrist to an absolute angle and wait until telemetry agrees."""
        await self.gripper_client.send_commands({'set_wrist_angle': target})
        deadline = time.time() + timeout
        actual = None
        while time.time() < deadline:
            await asyncio.sleep(0.05)
            actual = self.datastore.winch_line_record.getLast()[1]
            if abs(actual - target) <= tol:
                return actual
        logger.warning(f'Wrist did not reach {target:.1f} within {timeout}s (at {actual})')
        return actual

    async def settle_fingers(self, target, tol=2.0, timeout=6.0):
        """Command the fingers to an absolute angle and wait until telemetry agrees.
        For opening or shaping the empty hand; grasp with close_grip, never with this."""
        await self.gripper_client.send_commands({'set_finger_angle': target})
        deadline = time.time() + timeout
        actual = None
        while time.time() < deadline:
            await asyncio.sleep(0.05)
            actual = self.datastore.finger.getLast()[1]
            if abs(actual - target) <= tol:
                return actual
        logger.warning(f'Fingers did not reach {target:.1f} within {timeout}s (at {actual})')
        return actual

    async def half_auto_calibration(self):
        """
        Set line lengths from observation
        tighten, wait for obs, estimate line lengths, move up slightly, estimate line lengths, move down slightly
        This is a motion task
        """
        NUM_SAMPLE_POINTS = 3
        OPTIMIZER_TIMEOUT_S = 60  # seconds
        
        try:
            if len(self.anchors) < N_ANCHORS:
                logger.warning('Cannot run half calibration until all anchors are connected')
                return

            need_sc_restart = self.set_swing_cancellation(False)
            try:
                for direction in [[0,0,1], [0,0,-1]]:
                    await self.tension_and_wait()
                    # wait for some new obs
                    await asyncio.sleep(0.5)
                    # visual_pos is already the cross where the lines meet, not the tag
                    lengths = np.linalg.norm(self.pe.anchor_points - self.pe.visual_pos, axis=1)
                    await self.sendReferenceLengths(lengths)
                    await asyncio.sleep(0.25)
                    # move in direction for short time
                    await self.move_direction_speed(direction, 0.05, downward_bias=0)
                    await asyncio.sleep(0.25)
                    self.slow_stop_all_spools()
            finally:
                # Put swing cancellation back however this ends, so a calibration cut short
                # (a replaced task, an error) does not silently leave it off. A stop or a
                # safety trip turned it off on purpose, so those are left alone.
                run = self._motion_runs.get(asyncio.current_task())
                reason = run.cancel_reason if run is not None else None
                if need_sc_restart and reason not in ('stopped', 'tension', 'marker', 'derail',
                                                      'disconnected', 'shutdown'):
                    self.set_swing_cancellation(True)

        except asyncio.CancelledError:
            raise

    async def ensure_pole_upright(self):
        """Raise the gripper until its pole is within 10 degrees of vertical.

        Raising the gripper tends to pull a horizontal pole upright, and vertical
        motion is usable even before calibration. Move slowly upward until the
        accelerometer reports the pole is within tolerance, but give up after
        1 meter of travel or 6 seconds since further lifting could break things.
        On giving up, stops the spools, shows a popup, and raises RuntimeError.
        """
        VERTICAL_TOLERANCE_DEG = 10.0
        MAX_LIFT_M = 1.0
        MAX_LIFT_S = 10.0
        MAX_LIFT_GRACE_S = 1.0  # ignore the distance limit briefly so an early gant_pos jump can't trip it
        vertical_start_pos = self.pe.gant_pos
        vertical_start_time = time.time()
        while True:
            angle = await self.gripper_client.query_angle_from_vertical()
            if angle is None:
                # No reply means the gripper is running an older server
                logger.warning('Gripper did not answer angle_from_vertical query (server likely out of date); skipping ensure_pole_upright')
                self.slow_stop_all_spools()
                return
            if angle <= VERTICAL_TOLERANCE_DEG:
                break
            elapsed = time.time() - vertical_start_time
            if ((elapsed >= MAX_LIFT_GRACE_S
                    and np.linalg.norm(self.pe.gant_pos - vertical_start_pos) >= MAX_LIFT_M)
                    or elapsed >= MAX_LIFT_S):
                self.slow_stop_all_spools()
                self.send_ui(pop_message=telemetry.Popup(
                    message='Could not achive a vertical pose to begin calibration. manually position the gripper in the center of the room hovering just over the floor and restart calibration.'
                ))
                raise RuntimeError('Could not achieve a vertical gripper pose to begin calibration')
            await self.move_direction_speed([0, 0, 1], 0.1, downward_bias=0)
            await asyncio.sleep(0.25)
        self.slow_stop_all_spools()

    def _flush_calibration_diagnostics(self):
        """Write self._calibration_diagnostics to this calibration run's own
        calibration_diagnostics_<timestamp>.pkl, picking the name on the first flush of a run.

        Writes to a temp file and renames over the target so a crash or hard kill mid-write
        can never corrupt/truncate the previously-flushed passes still sitting in the file.
        """
        if self._calibration_diagnostics_path is None:
            self._calibration_diagnostics_path = (
                f'calibration_diagnostics_{time.strftime("%Y%m%d-%H%M%S")}.pkl')
        path = self._calibration_diagnostics_path
        tmp_path = path + '.tmp'
        with open(tmp_path, 'wb') as f:
            pickle.dump(self._calibration_diagnostics, f)
        os.replace(tmp_path, path)

    def _record_calibration_diagnostics(self, pass_name, func, args, kwargs=None):
        """Append one optimize_arp_anchors call's bound arguments to the running
        calibration diagnostics list and flush the whole list to a single pickle file.

        Writing on every call (rather than only at the end) means a hang or crash
        partway through calibration still leaves everything recorded so far on disk.
        Bind args to the function's actual parameter names so the pickle is readable
        offline without cross-referencing the call site.
        """
        bound = inspect.signature(func).bind(*args, **(kwargs or {}))
        bound.apply_defaults()
        self._calibration_diagnostics.append({
            'pass': pass_name,
            'timestamp': time.time(),
            'args': dict(bound.arguments),
        })
        self._flush_calibration_diagnostics()
        logger.info(
            f'Saved calibration diagnostics for {pass_name} '
            f'({len(self._calibration_diagnostics)} pass(es) so far) to {self._calibration_diagnostics_path}'
        )

    def _record_calibration_abort(self, reason, error=None):
        """Append why a calibration run stopped, and the step it was on, to the diagnostics
        pickle.

        The passes already in the file say what the optimizer was given; they cannot say that
        the run never reached the next one, or why. Offline that difference is the whole
        question: a file holding two passes reads the same whether the third was skipped for
        want of gripper card views or the run was killed on its way there.

        Carries 'abort' rather than 'pass', so a reader can tell the two apart."""
        if not self.rec_diagnostics:
            return
        percent, step = self._calibration_step
        self._calibration_diagnostics.append({
            'abort': reason,
            'step': step,
            'percent_complete': percent,
            'timestamp': time.time(),
            'error': error,
        })
        self._flush_calibration_diagnostics()
        logger.info(f'Saved calibration abort ({reason}) during step "{step}" '
                    f'to {self._calibration_diagnostics_path}')

    def _record_calibration_fitness(self, pass_name, fit_info):
        """Attach fit_info to this pass's diagnostics record and log its total_cost.

        total_cost is the weighted sum-of-squares residual cost optimize_arp_anchors minimizes
        (see multi_card_residuals in eyelet_calibration.py), computed the same way every call,
        so costs from the pickles of different attempts are directly comparable. Lower is better.
        """
        for record in reversed(self._calibration_diagnostics):
            if record['pass'] == pass_name:
                record['fit_info'] = fit_info
                break
        self._flush_calibration_diagnostics()
        logger.info(f'Calibration {pass_name} fitness: cost={fit_info["total_cost"]:.4f}')

    @_suspends_marker_yaw_hold
    async def full_auto_calibration(self):
        """Automatically determine anchor poses and zero angles
        This is a motion task"""
        self.send_ui(operation_progress=telemetry.OperationProgress(
            percent_complete=0.0,
            name="Calibration",
            current_action="Observing markers",
        ))
        finger_task = None
        DETECTION_WAIT_S = 0.1 # how often to recount the origin card detections
        # how far above the floor to hold the gripper fingertips at the diamond's bottom point
        floor_clearance_m = self.diamond_size[2]
        self.tension_over_limit = False  # clear any stale trip from a previous run
        self.gantry_marker_fault = None
        # re-arm the marker monitor, so a fault that is still standing after an aborted run
        # aborts this one too rather than being counted as already reported
        self._gantry_marker_warned.clear()
        self._marker_may_be_hidden = True
        self._calibration_step = (0.0, 'Starting')
        if self.rec_diagnostics:
            self._calibration_diagnostics = []  # clear any stale data from a previous run
            self._calibration_diagnostics_path = None  # and start a file of this run's own
        try:
            if len(self.anchors) < N_ANCHORS:
                self.send_ui(operation_progress=telemetry.OperationProgress(
                    percent_complete=100.0,
                    name="Calibration",
                    current_action='Cannot run full calibration until all anchors are connected',
                ))
                self._marker_may_be_hidden = False
                return
            elif len(self.anchors) > N_ANCHORS:
                logger.warning(f'Too many anchors found \n{self.anchors}')
            await self.set_torque(True)
            # collect observations of origin card aruco marker to get initial guess of anchor poses.
            #   origin pose detections are actually always stored by all connected clients,
            #   it is only necessary to ensure enough have been collected from each client and average them.
            for a in self.anchors.values():
                a.save_raw = True
            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=0.0,
                name="Calibration",
                current_action="Observing markers",
            ))
            ORIGIN_VISIBILITY_TIMEOUT_S = 30.0 # give up if some anchor camera never sees the origin card
            detecting_start = time.time()
            seeing = None
            # Per anchor, the cards that must show a full, stable run of sightings before the
            # snapshot is taken. Starts as the origin alone. A cal_assist card joins the moment
            # that camera sees it, because every card seen improves the first pass. Each buffer
            # keeps only the latest sightings, so waiting on an unstable run judges a fresh one
            # as the old sightings roll out.
            waiting_on = {num: {'origin'} for num in self.anchors}
            pending = {}  # (anchor num, card) -> why that card is not ready yet
            # cleared so only sightings from this run count, and a card seen some time ago
            # but not now does not hold calibration up
            for client in self.anchors.values():
                for marker in CAL_MARKERS:
                    client.origin_poses[marker].clear()
            while True:
                # num_o_dets only counts connected anchors, so a dropped one would otherwise
                # let the other camera's detections alone satisfy the wait
                self._require_all_anchors_connected()
                num_o_dets = [len(client.origin_poses['origin']) for client in self.anchors.values()]
                # only anchor nums which see the origin card
                now_seeing = [anum for anum, count in enumerate(num_o_dets) if count > 0]
                if now_seeing != seeing:
                    seeing = now_seeing
                    self.send_ui(visibility_states=telemetry.VisibilityStates(anchors_seeing_origin_card=seeing))

                now_pending = {}
                for client in self.anchors.values():
                    cards = waiting_on[client.anchor_num]
                    cards.update(m for m in CAL_ASSIST_MARKERS if client.origin_poses[m])
                    for card in sorted(cards):
                        why = _pose_run_instability(list(client.origin_poses[card]),
                                                    min_poses=max_origin_detections)
                        if why is not None:
                            now_pending[(client.anchor_num, card)] = why
                if not now_pending:
                    break
                if now_pending.keys() != pending.keys():
                    logger.info(f'Waiting for stable card sightings: {now_pending}')
                    self.send_ui(operation_progress=telemetry.OperationProgress(
                        percent_complete=0.0,
                        name="Calibration",
                        current_action="Waiting for cards to hold still: " + ', '.join(
                            f'{card} (anchor {num})' for num, card in sorted(now_pending)),
                    ))
                pending = now_pending

                if time.time() - detecting_start >= ORIGIN_VISIBILITY_TIMEOUT_S:
                    origin_pending = sorted(num for num, card in pending if card == 'origin')
                    if not origin_pending:
                        # cal_assist cards are optional: the snapshot drops the runs that are
                        # still unstable rather than holding calibration up for them
                        logger.warning(f'Proceeding without the cards that never held still: {pending}')
                        break
                    self.slow_stop_all_spools()
                    if all(len(self.anchors[num].origin_poses['origin']) >= max_origin_detections
                           for num in origin_pending):
                        self.send_ui(pop_message=telemetry.Popup(
                            message="The origin card's position kept changing in the view of "
                                    f"anchor camera {', '.join(map(str, origin_pending))}. "
                                    "Make sure it lies flat and nothing is moving or covering it."
                        ))
                        raise RuntimeError(f'Origin card sightings never held still: {pending}')
                    self.send_ui(pop_message=telemetry.Popup(
                        message="The origin card must be placed at a location visible to both cameras. "
                                "If there is no overlap in the camera's views of the room. "
                                "either mount them closer, or install different camera tilt adapters."
                    ))
                    raise RuntimeError('Origin card not visible to all anchor cameras within timeout')

                await asyncio.sleep(DETECTION_WAIT_S)
            logger.info(f'Collected enough observations {num_o_dets} in '
                        f'{time.time() - detecting_start:.1f}s')
            self.send_ui(visibility_states=telemetry.VisibilityStates(anchors_seeing_origin_card=list(
                [anum for anum, count in enumerate(num_o_dets) if count > 0] # only anchor nums which see the origin card
            )))

            raw_obs = await self.snapshot_tag_observations_still()
            if not any(len(b) for b in raw_obs['gantry']):
                raw_obs = await self.wait_for_gantry_marker()
            # before anything reads the sightings through gantry_april_inv
            await self.record_gantry_marker(since=detecting_start)

            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=1.0,
                name="Calibration",
                current_action="Running 1st optimization pass",
            ))
            r = await self.flush_tele_buffer()

            # Measure each camera's real pitch off the cards it just saw, rather than trusting
            # the adapter's nominal angle. A tilt that is wrong shows up as an anchor fitted
            # off plumb, which the anchor_tilt term then fights for the rest of calibration,
            # and the room it settles on drives the moves the later passes are surveyed from.
            # Persisted because arp_anchor_client projects live frames through the configured
            # value: fitting the poses under one tilt and viewing through another puts the two
            # back out of step.
            configured_tilts = (self.config.anchors[0].indirect_line.cam_tilt,
                                self.config.anchors[1].indirect_line.cam_tilt)
            tilts = estimate_cam_tilts(raw_obs, configured_tilts)
            if tilts != configured_tilts:
                logger.info(f'Measured camera tilts {tilts} (configured {configured_tilts})')
                for anchor_num, tilt in enumerate(tilts):
                    self.config.anchors[anchor_num].indirect_line.cam_tilt = tilt
                    self.anchors[anchor_num].updatePoseAndEye()
                save_config(self.config, self.config_path)
                self.send_ui(new_anchor_poses=telemetry.AnchorPoses(
                    poses=[a.pose for a in self.config.anchors],
                    eyelets=[a.indirect_line.eyelet_pos for a in self.config.anchors],
                    tilt=[a.indirect_line.cam_tilt for a in self.config.anchors],
                    swing_latency=self.config.swing_latency,
                    pole_type=self.config.gripper.pole_type,
                ))

            # determine position of two anchors visually and guess at external eyelets.
            pass1_args = (raw_obs, None, None, None, None, tilts)
            pass1_kwargs = {'diamond_size': self.diamond_size, 'gantry_marker_inv': self.gantry_april_inv}
            if self.rec_diagnostics:
                self._record_calibration_diagnostics('anchors_pass1', optimize_arp_anchors, pass1_args, pass1_kwargs)
            async_result = self.pool.apply_async(optimize_arp_anchors, pass1_args, pass1_kwargs)
            anchor_poses, eyelet_positions, floor_z, fit_info = async_result.get(timeout=30)
            if self.rec_diagnostics:
                self._record_calibration_fitness('anchors_pass1', fit_info)
            logger.info(f'Obtained result from optimize_arp_anchors anchor_poses=\n{anchor_poses}\neyelet_positions=\n{eyelet_positions}')

            # before save_poses_arp, so a rejected fit never replaces the poses on disk
            rms = fit_info['origin_consistency_rms_m']
            if rms > PASS1_MAX_ORIGIN_CONSISTENCY_RMS_M:
                self.slow_stop_all_spools()
                self.send_ui(pop_message=telemetry.Popup(
                    message="Calibration stopped: the two anchor cameras disagree about where the "
                            f"calibration cards are (by {rms * 100:.0f} cm on average). Make sure "
                            "every card lies flat, nothing moves or covers them while the cameras "
                            "watch, and try again."))
                raise RuntimeError(
                    f'Pass 1 origin consistency rms {rms:.3f} m exceeds '
                    f'{PASS1_MAX_ORIGIN_CONSISTENCY_RMS_M} m')

            # The room's yaw is a gauge freedom of the residuals, so later passes are free to
            # spin the whole solution about z and silently invalidate the room-spin constant and
            # swing cancellation. Hold every later pass at the orientation pass 1 landed on.
            yaw_reference = anchor_poses

            self.save_poses_arp(anchor_poses, eyelet_positions)
            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=1.0,
                name="Calibration",
                current_action="Moving to safe position",
            ))

            # Tighten lines
            await self.half_auto_calibration()

            # This might be the first time the lines are tightened after connecting the carabiners, and the gripper pole could be horizontal.
            # even if predictable motion is not yet possible do some basic checks to ensure the gripper is veritcal and in the middle of the room
            await self.ensure_pole_upright()
            self._marker_may_be_hidden = False

            await self.move_direction_speed([0, 0, 1], 0.1, downward_bias=0)
            await asyncio.sleep(0.5)
            self.slow_stop_all_spools()

            # Top of work area, from the two anchor-side pull points (indices 0 and 2) only.
            upper_z = float(np.mean(self.pe.anchor_points[[0, 2], 2]))

            # even without full calibration we should be able to make crude movements. go to the center
            # of the room just above the floor. This is the diamond's bottom point, so place the gantry
            # such that the gripper fingertips (self.pole[2] + GRIPPER_FINGER_LEN_M below the gantry) sit
            # floor_clearance_m above the floor.
            gant_z = min(
                upper_z-0.1, # stay at least 0.1 under the top of the work area
                self.pole[2] + GRIPPER_FINGER_LEN_M + floor_clearance_m - floor_z # mind that the origin card might be on a bed or a table, with the origin under the bed
            )
            await self.seek_goal(np.array([0, 0, gant_z]))

            # measure finger contact and reset wrist while doing the diamond pattern to save time.
            async def wait_then_finger():
                await asyncio.sleep(10)
                await self.calibrate_finger_servo()
                await self.gripper_client.send_commands({'reset_wrist': None})
            finger_task = asyncio.create_task(wait_then_finger())

            # collect length_change_data data to estimate eyelets better
            diamond_data, line_deltas = await self.collect_arp_anchor_eyelet_experiment_data(anchor_poses, upper_z)
            # stop saving raw poses
            for a in self.anchors.values():
                a.save_raw = False

            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=22.0,
                name="Calibration",
                current_action="Running 2nd optimization pass",
            ))
            r = await self.flush_tele_buffer()

            pass2_args = (raw_obs, diamond_data, None, None, line_deltas, tilts)
            pass2_kwargs = {'diamond_size': self.diamond_size, 'yaw_reference': yaw_reference,
                            'gantry_marker_inv': self.gantry_april_inv}
            if self.rec_diagnostics:
                self._record_calibration_diagnostics('anchors_pass2', optimize_arp_anchors, pass2_args, pass2_kwargs)
            async_result = self.pool.apply_async(optimize_arp_anchors, pass2_args, pass2_kwargs)
            anchor_poses, eyelet_positions, floor_z, fit_info = async_result.get(timeout=60)
            if self.rec_diagnostics:
                self._record_calibration_fitness('anchors_pass2', fit_info)
            logger.info(f'Obtained result from optimize_arp_anchors anchor_poses=\n{anchor_poses}\neyelet_positions=\n{eyelet_positions}')

            self.save_poses_arp(anchor_poses, eyelet_positions)
            self.config.calibrated_status = common.CalibratedStatus.POSES_ONLY

            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=24.0,
                name="Calibration",
                current_action="Tensioning lines and Locating Gripper",
            ))
            r = await self.flush_tele_buffer()
            await self.half_auto_calibration()

            # open grip enough that we can see an unobstructed view from the palm camera
            r = await finger_task
            asyncio.create_task(self.gripper_client.send_commands({'set_finger_angle': -40}))

            # move over the origin card
            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=27.0,
                name="Calibration",
                current_action="Finding the origin card",
            ))
            # The optimizer's frame puts the floor at z=0, so the card sits at -floor_z: its own
            # height if it is up on a bed or table. Searching from just above it beats flying to a
            # fixed height the ceiling may not have room for.
            gant_z = await self.find_origin_card(card_pos=np.array([0.0, 0.0, -floor_z]),
                                                 upper_z=upper_z)

            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=29.0,
                name="Calibration",
                current_action="Measuring spin. Gripper camera must see origin card to complete this step.",
            ))
            # there should be some swing when we get there. 
            r = await self.half_auto_calibration()
            r = await self._center_card_in_view('origin')

            # roomspin
            r = await self.calibrate_spin(reset_wrist_first=False) # already did that during diamond to save time
            
            await self.half_auto_calibration()

            # Tune swing_latency by inducing swings and finding the value that damps
            # them best. Requires a connected gripper (IMU-driven swing model).
            if self.gripper_client is not None:
                self.send_ui(operation_progress=telemetry.OperationProgress(
                    percent_complete=34.0,
                    name="Calibration",
                    current_action="Tuning swing cancellation",
                ))
                # Swing tuning runs lower than the spin measurement, and the rangefinder says
                # how much lower. A fixed drop from gant_z cannot: that height is chosen so the
                # camera can see the origin card, and the card may be up on a bed or a table, so
                # the same drop leaves a different gap over whatever is really underneath. This
                # descends until the gap itself reads right, from wherever the spin step ended.
                # More steps than the survey's trim takes, because that one starts near its
                # target and this one starts at whatever height found the card.
                SWING_MEASURE_RANGE_M = 0.25
                reached = await self.trim_altitude_to_range(
                    SWING_MEASURE_RANGE_M, max_steps=6, ceiling_z=upper_z - 0.1)
                if reached is None:
                    logger.warning('Swing tuning: no rangefinder reading; measuring at the '
                                   'spin-measurement height instead')
                await self.calibrate_swing_latency(progress_range=(30.0, 61.0))

            await self.half_auto_calibration()

            # Refine the pull-point geometry with close-range gripper-camera views of the
            # calibration cards. The cards are still in place at this point (they are only
            # removed once calibration reports complete), and tension reg + swing cancellation
            # keep all four lines taut while hovering, so the measured (gantry, line-length)
            # pairs are a strong constraint on the anchors and eyelets.
            if (self.config.anchor_type == common.AnchorType.ARPEGGIO
                    and self.gripper_client is not None
                    and self.feature_supported("gripper_card_survey")):
                self.send_ui(operation_progress=telemetry.OperationProgress(
                    percent_complete=61.0,
                    name="Calibration",
                    current_action="Refining geometry with gripper card views",
                ))
                gripper_obs = await self.collect_gripper_card_observations(progress_range=(61.0, 98.0))
                self.send_ui(operation_progress=telemetry.OperationProgress(
                    percent_complete=98.0,
                    name="Calibration",
                    current_action="Running 3rd optimization pass",
                ))
                r = await self.flush_tele_buffer()

                # move over the origin card
                await self.seek_goal(np.array([0,0,gant_z]), head_turn=False)

                # Come to a full stop before the refinement. Swing cancellation goes off first
                # because it re-issues velocities on its own key and would drive the spools again
                # right after the stop. It must also be off before the refined geometry is
                # applied: the new eyelets change the velocity->line-speed mapping it depends on,
                # so a bad refinement could make it pump. Turned back on below only if it damps.
                sc_was_running = self.set_swing_cancellation(False)
                self.slow_stop_all_spools()

                # Require a reading from at least four cards; every card surveyed beyond that is used.
                # With fewer hovers the gripper term has too few length-delta pairs to pin the two
                # far eyelets, and the under-constrained refinement distorts a good rectangular
                # layout into a diamond.
                REQUIRED_GRIPPER_CARDS = 4
                if len(gripper_obs) >= REQUIRED_GRIPPER_CARDS:
                    # Anchors are free here so the gripper's close-range views can refine them
                    # too. The room's absolute rotation about z is unobservable to the
                    # distance-based constraints, so the gripper term (whose measured vectors
                    # live in the real room frame) could otherwise spin the whole solution about
                    # z, invalidating the room-spin constant from the spin step and flipping
                    # swing cancellation from damping to pumping. yaw_reference holds that one
                    # degree of freedom at the orientation pass 1 established.
                    # optimize_arp_anchors returns poses shifted so z=0 is the floor, but it solves
                    # in a frame with the origin card at z=0. Undo that shift on the way back in,
                    # or the warm start (and the eyelet_reg target built from it) sits floor_z off
                    # in z - which is the whole height of the origin card's perch, not a rounding
                    # error, when the card is on a bed or table.
                    warm_anchors = np.array(anchor_poses, dtype=float)
                    warm_anchors[:, 1, 2] += floor_z
                    warm_eyelets = np.array(eyelet_positions, dtype=float)
                    warm_eyelets[:, 2] += floor_z

                    args = (raw_obs, diamond_data, warm_eyelets, None, line_deltas, tilts, gripper_obs)
                    pass3_kwargs = {
                        'diamond_size': self.diamond_size,
                        'yaw_reference': yaw_reference,
                        'initial_anchor_guesses': warm_anchors,
                        'gantry_marker_inv': self.gantry_april_inv,
                    }
                    if self.rec_diagnostics:
                        self._record_calibration_diagnostics('anchors_pass3', optimize_arp_anchors, args, pass3_kwargs)
                    async_result = self.pool.apply_async(optimize_arp_anchors, args, pass3_kwargs)
                    refined_anchors, refined_eyelets, refined_floor_z, fit_info = async_result.get(timeout=60)
                    if self.rec_diagnostics:
                        self._record_calibration_fitness('anchors_pass3', fit_info)
                    # This pass carries far more residuals than the one before it, so its total
                    # cost falls even when it reaches that by leaning the anchors and spreading
                    # the pull points rather than by finding a better room. Weigh the structural
                    # terms on their own and keep pass 2's geometry when they have been spent.
                    plausible, reason = refinement_is_plausible(fit_info)
                    if refined_anchors is None:
                        logger.warning('Gripper-card refinement optimization failed; keeping previous geometry')
                    elif not plausible:
                        logger.warning(f'Rejected gripper-card refinement: it fit the card survey by '
                                       f'deforming the room ({reason}). Keeping previous geometry.')
                    else:
                        anchor_poses, eyelet_positions, floor_z = refined_anchors, refined_eyelets, refined_floor_z
                        logger.info(f'Refined with gripper card views ({reason}):\nanchor_poses=\n{anchor_poses}\neyelet_positions=\n{eyelet_positions}')
                        self.save_poses_arp(anchor_poses, eyelet_positions)

                    # Re-enable swing cancellation only if it still damps a test swing with the new
                    # geometry. _measure_swing_residual induces a swing, runs cancellation, and
                    # reports the leftover swing (or the safety cap / no reading if it pumped or
                    # drifted). Anything that isn't a clearly-damped low residual leaves it OFF.
                    self.send_ui(operation_progress=telemetry.OperationProgress(
                        percent_complete=99.0,
                        name="Calibration",
                        current_action="Verifying swing cancellation is safe",
                    ))
                    # This is the last word on the verdict, taken against the refined geometry,
                    # so it overwrites what the latency sweep earlier in this run concluded
                    # against the old one.
                    await self.verify_swing_cancellation('with refined geometry',
                                                         'after calibration refinement')
                else:
                    logger.warning(f'Only {len(gripper_obs)} of {REQUIRED_GRIPPER_CARDS} gripper card observations; need at least four to refine. Skipping 3rd pass.')
                    # geometry is unchanged, so no damping re-test is needed to restore it, and
                    # nothing was measured, so the stored verdict stays whatever it already was
                    self.set_swing_cancellation(sc_was_running)

            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=100.0,
                name="Calibration",
                current_action="Calibration completed. Sanity check anchor positions before moving. Cards can be removed from the floor. Parking location must be re-recorded.",
            ))
            r = await self.flush_tele_buffer()

        except asyncio.CancelledError:
            self._calibration_abort_cleanup()
            if finger_task is not None:
                await self._cancel_and_wait(finger_task)
            # read and clear both, so whichever did not cause this abort cannot go on to
            # mislabel the next one
            marker_fault, self.gantry_marker_fault = self.gantry_marker_fault, None
            tension_trip, self.tension_over_limit = self.tension_over_limit, False
            if marker_fault is not None:
                # a bad marker makes the lines go where the geometry isn't, so it can trip the
                # tension limit on its way out; it is the reason, and the trip is the symptom
                current_action = f'Aborted: {marker_fault}'
            elif tension_trip:
                current_action = "Aborted: line tension exceeded the safe limit"
            else:
                current_action = "Cancelled by user"
            # before the send_ui below, which reports the abort itself as the current step
            self._record_calibration_abort(current_action)
            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=100.0,
                name="Calibration",
                current_action=current_action,
            ))
            raise
        except Exception as e:
            self._calibration_abort_cleanup()
            if finger_task is not None:
                finger_task.cancel()
            self._record_calibration_abort(f'Failed: {e!r}', error=traceback.format_exc())
            self.send_ui(operation_progress=telemetry.OperationProgress(
                percent_complete=100.0,
                name="Calibration",
                current_action='Calibration failed, see motion controller console',
            ))
            raise

    @staticmethod
    async def _cancel_and_wait(task):
        """Cancel a helper task and wait for it to finish, without raising.

        Awaiting a task that ends cancelled raises CancelledError in the awaiter. In an abort
        handler that would skip the rest of the handler: the abort record, the UI message, and
        clearing the fault flags."""
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception(f'{task.get_name()} failed while being cancelled')

    def _calibration_abort_cleanup(self):
        """On any calibration abort (safety tension trip, user cancel, or error) stop all spools
        and disable swing cancellation so the gripper does not keep moving."""
        self.slow_stop_all_spools()
        self.set_swing_cancellation(False)
        self._marker_may_be_hidden = False

    @_suspends_marker_yaw_hold
    async def calibrate_spin(self, reset_wrist_first=True):
        """Calibration of the relationship between the wrist and the room frame of reference.
        Must be done over the origin card.
        """
        client = self.gripper_client
        if client is None or client.last_output_frame is None:
            logger.warning('Cannot calibrate the relationship between gripper zero angle and camera if gripper camera is offline!')
            return None

        # record the z rotation of the gantry card from the perspective of the gripper camera,
        # with no existing z rotation term applied
        client.calibrating_room_spin = True
        try:
            # measurement must be taken at the wrist's zero point
            center_angle = 540
            if reset_wrist_first:
                asyncio.create_task(client.send_commands({'reset_wrist': None}))
                await asyncio.sleep(10)
            # wait till within 1 degree of target
            actual_wrist = 100
            end_time = time.time() + 2
            logger.info(f'Moved wrist to {center_angle}, waiting to reach position')
            while abs(actual_wrist - center_angle) > 2.0 and time.time() < end_time:
                await asyncio.sleep(0.2)
                actual_wrist = self.datastore.winch_line_record.getLast()[1]
            logger.info(f'Actual wrist position = {actual_wrist}')

            # detect origin card
            try:
                await asyncio.sleep(0.1)
                origin_card_pose = [None]
                def special_handle_det(timestamp, detections):
                    for d in detections:
                        if d['n'] == 'origin':
                            # a pose of the origin card in the frame of reference of the gripper cam.
                            origin_card_pose[0] = d['p']
                end_time = time.time() + 10
                logger.info('Collecting observations of origin card from gripper cam')
                while origin_card_pose[0] is None and time.time() < end_time:
                    async_result = self.pool.apply_async(
                        locate_markers,
                        (client.last_output_frame, self.config.camera_cal_wide),
                        callback=partial(special_handle_det, time.time()))
                    detections = async_result.get(timeout=5)
            except Exception as e:
                logger.exception(e)
                raise
            if origin_card_pose[0] is None:
                raise RuntimeError("Gripper camera was unable to make any observations of the origin card.")

            euler_rot = Rotation.from_rotvec(origin_card_pose[0][0]).as_euler('zyx')
            logger.info(f'Euler rotation of origin card relative to gripper camera {euler_rot}')
            roomspin = euler_rot[0]
            # Stored as if the slanted marker's bar sat at its nominal heading, since get_spin
            # takes off however far it has turned wherever the gantry is. Zero on other markers.
            # Not wrapped: get_spin's range sets which wrist turn look_towards_vector favors.
            roomspin = roomspin + client.marker_yaw()
            self.config.gripper.frame_room_spin = roomspin
            self.config.calibrated_status = common.CalibratedStatus.FULLY_CALIBRATED
            save_config(self.config, self.config_path)
        finally:
            # left set, the client would go on leaving the room spin out of every heading
            client.calibrating_room_spin = False

    @_suspends_marker_yaw_hold
    async def recover_spin(self, check_swing_cancellation=True):
        """Re-measure frame_room_spin without the origin card. This is a motion task.

        get_spin is the wrist angle plus frame_room_spin, so a wrong frame_room_spin turns
        every camera direction the robot reports by the same angle. Moving the gantry and
        watching the floor slide the other way in the gripper camera measures that angle
        directly: the slide, turned into the room frame with the spin as it stands, points
        along the gantry's actual motion rotated by the error.

        The gantry flies a slow circle rather than straight legs, since a corner kicks the
        pole into a swing and a steady turn does not, and a circle takes every heading so
        nothing that favors one direction survives the average. It goes round once each
        way: a lag between frames and positions reads as a heading error of opposite sign
        on the two loops and cancels, where a spin error reads the same on both.

        Wants floor with some texture under it, the laser reading 0.25 to 2m, and room for a
        40cm circle beside the gantry, on the side towards the middle of the room. Swing
        cancellation is switched off first, since with the spin wrong it pumps swing rather
        than damping it. Once the spin is corrected it is re-tested as full calibration does,
        which records swing_cancellation_verified and turns it on only if it damps. With
        check_swing_cancellation False that test and the closing popup are left to the caller.

        Returns the correction in radians, or None if it could not be measured.
        """
        RADIUS_M = 0.20
        SPEED_MPS = 0.03
        RAMP_S = 6.0                   # easing into and out of the circle
        SETTLE_S = 3.0
        RANGE_M = (0.25, 2.0)          # laser range the floor texture is usable over
        MIN_CONFIDENCE = 0.5           # share of feature matches that must agree
        MIN_MOVE_M = 0.004             # a frame pair the gantry barely moved over says little
        OUTLIER_RAD = np.radians(30)   # pairs this far from their loop's consensus are dropped
        MIN_PAIRS = 10                 # per loop
        MAX_LOOP_DISAGREEMENT_RAD = np.radians(20)

        client = self.gripper_client
        if client is None or client.last_output_frame is None:
            message = 'Spin recovery needs a connected gripper with its camera running.'
            logger.warning(message)
            self.send_ui(pop_message=telemetry.Popup(message=message))
            return None
        laser = self.laser_range()
        if laser is None or not RANGE_M[0] <= laser <= RANGE_M[1]:
            self.send_ui(pop_message=telemetry.Popup(
                message=f'Spin recovery needs the gripper {RANGE_M[0]:.2f} to {RANGE_M[1]:.1f}m '
                        f'above the floor; the laser reads {laser}.'))
            return None

        start = self.gantry_position()
        room_middle = np.mean(self.anchor_points()[:, :2], axis=0)
        inward = room_middle - start[:2]
        inward = inward / np.linalg.norm(inward) if np.linalg.norm(inward) > 1e-3 else np.array([1.0, 0.0])
        center = start[:2] + inward * RADIUS_M
        rim = [center + RADIUS_M * np.array([np.cos(a), np.sin(a)])
               for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
        if not all(self.inside_work_area_2d(p) for p in rim):
            self.send_ui(pop_message=telemetry.Popup(
                message='Not enough room for spin recovery here; move the gantry further '
                        'into the room and try again.'))
            return None

        before = self.config.gripper.frame_room_spin
        try:
            self.set_swing_cancellation(False)
            # fully open is fully retracted, out of the camera's view
            await self.settle_fingers(-90)
            await asyncio.sleep(SETTLE_S)

            loop_errors = []
            for turn in (1, -1):
                track, pairs = await self._fly_spin_circle(start, center, RADIUS_M, turn,
                                                           SPEED_MPS, RAMP_S)
                errors = self._spin_errors(track, pairs, MIN_CONFIDENCE, MIN_MOVE_M)
                if len(errors) < MIN_PAIRS:
                    raise RuntimeError(f'only {len(errors)} usable frame pairs going round '
                                       f'{"counterclockwise" if turn > 0 else "clockwise"}; '
                                       f'the floor may have too little texture')
                consensus, _ = mean_heading_error(errors)
                kept = [e for e in errors if abs(wrap_angle(e - consensus)) < OUTLIER_RAD]
                mean, spread = mean_heading_error(kept)
                logger.info(f'Spin recovery, {"counterclockwise" if turn > 0 else "clockwise"}: '
                            f'error {np.degrees(mean):+.1f} deg from {len(kept)} of '
                            f'{len(errors)} frame pairs, within {np.degrees(spread):.1f} deg')
                loop_errors.append(mean)
                self.slow_stop_all_spools()
                await asyncio.sleep(SETTLE_S)

            disagreement = abs(wrap_angle(loop_errors[0] - loop_errors[1]))
            if disagreement > MAX_LOOP_DISAGREEMENT_RAD:
                raise RuntimeError(f'the two loops disagree by {np.degrees(disagreement):.0f} '
                                   f'degrees, so neither can be trusted')
            correction, _ = mean_heading_error(loop_errors)
        except RuntimeError as e:
            logger.warning(f'Spin recovery failed: {e}')
            self.send_ui(pop_message=telemetry.Popup(message=f'Spin recovery failed: {e}'))
            return None
        finally:
            await self.move_direction_speed(np.zeros(3), 0, key=SPIN_VELOCITY_KEY)
            self.slow_stop_all_spools()

        self.config.gripper.frame_room_spin = wrap_angle(before + correction)
        save_config(self.config, self.config_path)
        logger.info(f'Spin recovered: frame_room_spin {np.degrees(before):.1f} -> '
                    f'{np.degrees(self.config.gripper.frame_room_spin):.1f} deg')

        if not check_swing_cancellation:
            return correction

        # the same test full calibration ends with, since the spin is what swing
        # cancellation steers by
        verified = await self.verify_swing_cancellation('with the recovered spin',
                                                        'after spin recovery')
        self.send_ui(pop_message=telemetry.Popup(
            message=f'Spin corrected by {np.degrees(correction):+.1f} degrees. '
                    + ('Swing cancellation damps with it and has been turned on. ' if verified else '')
                    + 'Running this again should find almost nothing left to correct.'))
        return correction

    async def _fly_spin_circle(self, start, center, radius, turn, speed, ramp):
        """Fly once round a horizontal circle through start, easing in and out, while pairing
        up gripper frames. turn is 1 for counterclockwise, -1 for clockwise.

        Returns (track, pairs): track is (time, gantry position) every control step, and
        pairs is (earlier capture time, later capture time, dx, dy, confidence, inliers,
        laser range) for consecutive frames, the slide measured by image_shift.
        """
        LOOP_S = 0.1
        FRAME_GAP_S = 0.4              # enough travel between frames for a measurable slide
        TRACK_GAIN = 0.5               # 1/s pulling the gantry back onto the circle

        track, pairs = [], []

        async def pair_frames():
            last_ts, last_gray = await self.gripper_capture(timeout=2.0)
            if last_gray is not None:
                last_gray = cv2.cvtColor(last_gray, cv2.COLOR_RGB2GRAY)
            while True:
                await asyncio.sleep(FRAME_GAP_S)
                ts, frame = await self.gripper_capture(after=last_ts or 0, timeout=2.0)
                if frame is None:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                if last_gray is not None:
                    dx, dy, confidence, inliers = await asyncio.to_thread(image_shift, last_gray, gray)
                    pairs.append((last_ts, ts, dx, dy, confidence, inliers, self.laser_range()))
                last_ts, last_gray = ts, gray

        start_angle = np.arctan2(start[1] - center[1], start[0] - center[0])
        total, ramp = eased_move_time(2 * np.pi * radius, speed, ramp)
        sampler = asyncio.create_task(pair_frames())
        traveled = 0.0
        began = last = time.monotonic()
        try:
            while True:
                now = time.monotonic()
                elapsed = now - began
                if elapsed >= total:
                    break
                current = speed * eased_speed(elapsed, total, ramp)
                traveled += current * (now - last)
                last = now
                angle = start_angle + turn * traveled / radius
                on_circle = center + radius * np.array([np.cos(angle), np.sin(angle)])
                along = turn * np.array([-np.sin(angle), np.cos(angle)])
                here = self.gantry_position()
                track.append((time.time(), here))
                velocity = np.array([*(along * current + TRACK_GAIN * (on_circle - here[:2])),
                                     TRACK_GAIN * (start[2] - here[2])])
                await self.move_direction_speed(velocity, None, here, downward_bias=0,
                                                key=SPIN_VELOCITY_KEY)
                await asyncio.sleep(LOOP_S)
        finally:
            sampler.cancel()
            await asyncio.gather(sampler, return_exceptions=True)
            await self.move_direction_speed(np.zeros(3), 0, key=SPIN_VELOCITY_KEY)
        return track, pairs

    def _spin_errors(self, track, pairs, min_confidence, min_move_m):
        """The heading error of each usable frame pair: the counterclockwise angle from the
        gantry's actual motion between the two captures to the motion the floor's slide
        implies, turned into the room frame with frame_room_spin as it stands."""
        if len(track) < 2:
            return []
        times = np.array([t for t, _ in track])
        positions = np.array([p for _, p in track])

        def position_at(t):
            return np.array([np.interp(t, times, positions[:, i]) for i in range(3)])

        intrinsics = self.gripper_camera_intrinsics()
        errors = []
        for t_a, t_b, dx, dy, confidence, inliers, laser in pairs:
            if confidence < min_confidence or laser is None:
                continue
            if t_a < times[0] or t_b > times[-1]:
                continue
            moved = (position_at(t_b) - position_at(t_a))[:2]
            if np.linalg.norm(moved) < min_move_m:
                continue
            # a camera that moves by t sees the scene slide by -f*t/depth
            camera_move = np.array([-dx * laser / intrinsics[0][0],
                                    -dy * laser / intrinsics[1][1], 0.0])
            implied = self.gripper_camera_to_room(camera_move, timestamp=t_b)[:2]
            errors.append(heading_error(moved, implied))
        return errors

    def record_drop_position(self):
        """Save where the gantry is standing now as the place to drop things, and route there.

        Stored in named_positions beside the hamper and the toybox, so everything that already
        knows how to fly to a named place can fly to this one.

        Those are positions of things on the floor, and a route hovers the dropoff height above
        them, so what is stored is the point the gantry is currently that height above. Saving
        while hovering where you want things to land therefore brings the gantry back to exactly
        where it was, which is the only behavior that makes the button mean what it says. On a
        robot saved lower than the dropoff height that point is under the floor; nothing minds,
        since it is only ever used as something to hover over and to keep targets away from.

        Saving selects it as the route destination, because recording a place to drop things is
        how you say that is where things should go.
        """
        hover = tonp(self.config.pick_and_place.gantry_height_over_dropoff)
        gantry = self.gantry_position()
        self.set_named_position(DROP_POSITION_NAME, gantry - hover, save=False)
        logger.info(f'Drop position saved: gantry returns to {np.round(gantry, 3)}, '
                    f'stored as {np.round(gantry - hover, 3)} under it')
        # The To: field flipping to the drop position is the confirmation; no popup for a
        # button that did exactly what it says. set_route saves both.
        self.set_route(destination=common.RoutePoint.DROP_POSITION)

    async def settle_wrist_to_heading(self, angle_deg, tol=2.0, peak_dps=WRIST_EASE_DPS):
        """Settle the wrist on whichever of its equivalent angles faces the same way as
        angle_deg and is nearest where it is now.

        The camera only cares about the heading, which repeats every 360 degrees of the
        wrist's 0-1080 range, so reproducing a recorded angle exactly can mean winding the
        cable two turns to look at what is already in front of it.
        """
        current = self.datastore.winch_line_record.getLast()[1]
        candidates = [angle_deg + 360.0 * k for k in (-2, -1, 0, 1, 2) if 0 <= angle_deg + 360.0 * k <= 1080]
        target = min(candidates or [angle_deg], key=lambda c: abs(c - current))
        return await self.ease_wrist(target, tol=tol, peak_dps=peak_dps)

    async def ease_wrist(self, target, tol=2.0, peak_dps=WRIST_EASE_DPS):
        """Walk the wrist to an absolute angle, easing in and out, and wait until it arrives.

        Walked there rather than commanded in one step: an absolute angle sent in one go has
        the servo start and stop at its own rate, and the gripper is a pendulum that gets
        flicked by both ends of that. The commanded angle eases in and out instead, and the
        wait at the end confirms the wrist arrived.
        """
        current = self.datastore.winch_line_record.getLast()[1]
        travel = abs(target - current)
        if travel > WRIST_EASE_MIN_DEG:
            direction = np.sign(target - current)
            total, ramp = eased_move_time(travel, peak_dps, WRIST_RAMP_S)
            started = time.monotonic()
            commanded = current
            while True:
                elapsed = time.monotonic() - started
                if elapsed >= total:
                    break
                commanded += (direction * peak_dps * eased_speed(elapsed, total, ramp)
                              * WRIST_STEP_S)
                await self.gripper_client.send_commands(
                    {'set_wrist_angle': float(clamp(commanded, min(current, target),
                                                    max(current, target)))})
                await asyncio.sleep(WRIST_STEP_S)
        return await self.settle_wrist(target, tol=tol)

    def fresh_gantry_sightings(self, window_s, after=None):
        """Room positions from anchor camera sightings of the gantry marker in the last window_s.

        Every row carries the time the frame was captured, so a short window is the
        difference between "the cameras can see the marker" and "a camera saw it once, a
        while ago". `after` additionally drops anything captured before a moment the caller
        cares about, such as the start of the move that was meant to bring it into view.
        """
        cutoff = time.time() - window_s
        if after is not None:
            cutoff = max(cutoff, after)
        return self.datastore.gantry_pos.deepCopy(cutoff=cutoff)[:, 2:]

    def raw_gantry_tag_sightings(self, window_s, after=None):
        """Recent gantry tag detections per anchor, in each anchor camera's own frame.

        {anchor_num: [(capture_time, (rvec, tvec)), ...]}, oldest first, for sightings in the
        last window_s and (optionally) captured after `after`. Nothing here goes through the
        position estimator or the camera's room pose, so comparing two of these from the
        same camera is unaffected by either being wrong.
        """
        cutoff = time.time() - window_s
        if after is not None:
            cutoff = max(cutoff, after)
        return {
            client.anchor_num: [(ts, pose) for ts, pose in list(client.recent_raw_gant_poses)
                                if ts >= cutoff]
            for client in self.anchors.values()
            if hasattr(client, 'recent_raw_gant_poses')
        }

    def anchor_camera_pose(self, anchor_num):
        """Room pose (rvec, tvec) of an anchor's camera, or None if that anchor is not connected."""
        client = self.anchors.get(anchor_num)
        return None if client is None else client.camera_pose

    async def settle_visual_estimate(self, tol_m=0.05, window_s=1.0, min_sightings=3, timeout=15.0):
        """Wait until pe.visual_pos agrees with where the cameras are seeing the marker now.

        visual_pos is an exponential average that steps a tenth of the way toward each new
        sighting, so after a spell with no sightings at all - being parked, for instance - it
        takes a second or two of them before it stops describing where the gantry used to be.
        half_auto_calibration sets all four reference lengths from it, so calibrating before
        it has converged writes the stale position into every line.

        True once it has caught up, False if it never did.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            seen = self.fresh_gantry_sightings(window_s)
            if len(seen) >= min_sightings:
                error = float(np.linalg.norm(self.pe.visual_pos - np.mean(seen, axis=0)))
                if error < tol_m:
                    return True
            await asyncio.sleep(0.1)
        logger.warning('Visual position estimate never settled onto the live sightings')
        return False

    def on_service_state_change(self, 
        zeroconf: Zeroconf, service_type: str, name: str, state_change: ServiceStateChange
    ) -> None:
        if 'cranebot' in name:
            if state_change is ServiceStateChange.Added:
                asyncio.create_task(self.add_service(zeroconf, service_type, name))
            if state_change is ServiceStateChange.Updated:
                asyncio.create_task(self.update_service(zeroconf, service_type, name))
            if state_change is ServiceStateChange.Removed:
                asyncio.create_task(self.remove_service(service_type, name))
            elif state_change is ServiceStateChange.Updated:
                pass

    async def add_service(self, zc: Zeroconf, service_type: str, name: str) -> None:
        """Records the information about a discovered service in the config"""
        info = AsyncServiceInfo(service_type, name)
        await info.async_request(zc, INFO_REQUEST_TIMEOUT_MS)
        if not info or info.server is None or info.server == '':
            return None;
        namesplit = name.split('.')
        kind = namesplit[1]
        key  = ".".join(namesplit[:3])

        address = socket.inet_ntoa(info.addresses[0])
        logger.debug(f'Service discovered: {namesplit}')

        is_arp_gripper = kind == arp_gripper_service_name
        is_arp_anchor = kind == arp_anchor_service_name

        # the number of lines is always four.
        # there are two arpeggio anchors, each controlling two lines.
        # anchor_num is 0 or 1. refrerences to anchor num that referred to a service, a camera or its pose
        # can still reference anchor num. references to anchor num that were referring to grommet positions
        # or line lengths and speeds, must now refer line numbers 0-3. sending a command to jog a spool or
        # set a line speed must be abstracted through a class that will send the message to the connected
        # server that manages that line.

        if is_arp_anchor:
            found_type = common.AnchorType.ARPEGGIO

            if self.config.anchor_type == common.AnchorType.UNSPECIFIED:
                # the first discovered anchor locks the config to an anchor type
                self.config.anchor_type = found_type
                # replace the default anchors in the config with two default arp anchors having unset addresses and service names
                self.config.anchors = default_arp_anchors() # imported from config_loader

            elif self.config.anchor_type != found_type:
                logger.warning(f'Ignored {found_type} anchor at {address} because config is locked to {self.config.anchor_type}')
                return

            # create a map from service name to anchor num
            anchor_num_map = {a.service_name: a.num for a in self.config.anchors if a.service_name is not None}
            if key in anchor_num_map:
                anchor_num = anchor_num_map[key]
            else:
                anchor_num = len(anchor_num_map)
                if anchor_num >= N_ANCHORS:
                    # Discovering more that four anchors could be a sign that another robot in the same network is turned on.
                    # We need a way to know that, but for now, you'll have to make sure only one is one at a time while discovering.
                    # After discovery, it should be ok to have more than one on at a time.
                    logger.warning(f"Discovered another {found_type} server on the network, but we already know of {N_ANCHORS} {key} {address}")
                    return None
            if self.config.anchors[anchor_num].address != address or self.config.anchors[anchor_num].port != info.port:
                self.config.anchors[anchor_num].num = anchor_num
                self.config.anchors[anchor_num].service_name = key
                self.config.anchors[anchor_num].address = address
                self.config.anchors[anchor_num].port = info.port
                save_config(self.config, self.config_path)

        elif is_arp_gripper:
            # a gripper has been discovered, assume it is ours only if we have never seen one before
            if self.config.gripper.service_name is None or self.config.gripper.service_name == "":
                self.config.gripper.service_name = key
                self.config.gripper.address = address
                self.config.gripper.port = info.port
                save_config(self.config, self.config_path)
                logger.info(f'Discovered gripper at "{address}" and adopted it as the gripper for this robot')
            elif address != self.config.gripper.address:
                logger.info(f'Discovered gripper at "{address}" and ignored it because ours is at {self.config.gripper.address}')

    async def update_service(self, zc: Zeroconf, service_type: str, name: str) -> None:
        # when zerconf has detected a change in address or port
        pass

    async def remove_service(self, service_type: str, name: str) -> None:
        """
        Finds if we have a client connected to this service. if so, ends the task if it is running, and deletes the client
        """
        namesplit = name.split('.')
        kind = namesplit[1]
        key  = ".".join(namesplit[:3])

        # only in this dict if we are connected to it.
        if key in self.bot_clients:
            # await self._handle_set_swing_cancellation(item=control.SetSwingCancellation(enabled=False, present='.'))
            client = self.bot_clients[key]
            await client.shutdown()
            if kind == arp_anchor_service_name:
                del self.anchors[client.anchor_num]
            elif kind == arp_gripper_service_name:
                self.gripper_client = None
                # persist the last observed named positions so they survive losing the gripper
                self.config.last_gantry_pos = fromnp(self.pe.gant_pos)
                save_config(self.config, self.config_path)
            del self.bot_clients[key]

    async def startup_action(self, event):
        """Wait for every component to turn up, then run the startup sequence.

        The waiting is kept out of the motion task: the sequence only becomes the motion
        task once it is about to move something, so a robot sitting waiting for an anchor is
        not occupying the slot that the stop button and every operator command cancel.
        """
        await event.wait()
        await self.invoke_motion_task(self.startup_sequence())

    async def startup_sequence(self):
        """Run the steps named by set_startup_sequence, in order. By default: unpark if the
        robot was left on the hook, work, then park again.

        A motion task, so the stop button ends it. Every step runs inside it, which is what
        makes one press of stop reach whichever step is actually running. Each step is held
        to its own maneuver's SafetyPolicy while it runs.
        This is a motion task.
        """
        try:
            for name in self.startup_sequence_names:
                # the steps run inside this one task, so invoke_motion_task's parked check
                # never sees them; an unpark that failed before clearing the hook leaves
                # the robot parked, and nothing after it may move
                if self._gantry_parked() and name not in PARKED_ALLOWED_MOTION_TASKS:
                    logger.info(f"Can't move while in the parking hook; skipping startup "
                                f"step {name}")
                    continue
                step, safety, owner = self._startup_steps[name]
                logger.info(f'Startup step {name}')
                with self._running_as(owner, safety or SafetyPolicy()):
                    await step()
            # disconnect all components and set flag that they should not reconnect unless control input is received.
        except asyncio.CancelledError:
            logger.info('Startup sequence cancelled')
            raise
        finally:
            self.slow_stop_all_spools()

    async def keep_robot_connected(self):
        """
        Keep a connection open to every robot component known in the config
        components are keyed by their service name which is the first three components of info.name, eg
        123.cranebot-anchor-service.2ccf67bc3fc4
        """
        # If config is empty (first time startup) sleep until zeroconf discovers robot components
        while not config_has_any_address(self.config) and self.run_command_loop:
            await asyncio.sleep(0.5)

        ready = asyncio.Event()
        if self.auto_start:
            s_task = asyncio.create_task(self.startup_action(ready))

        while self.run_command_loop:
            # is everything up the way we want it to be? (N_ANCHORS anchors + 1 gripper)
            if len([b for b in self.bot_clients.values() if b.connected]) == N_ANCHORS + 1:
                ready.set()
                await asyncio.sleep(0.5)
                continue # All websocket connections are up.

            # make sure we have either a live connection to, or an ongoing attempt to connect to every component we know about.
            for cpt in [self.config.gripper, *self.config.anchors]:
                # assume only the common attributes between those two types
                key = cpt.service_name
                if key is None or cpt.address is None or cpt.port is None:
                    continue

                if key not in self.connection_tasks:
                    # Start a connection to this component. connect_component will also remove it when it completes regardless of success or failure.
                    self.connection_tasks[key] = asyncio.create_task(self.connect_component(key))

            await asyncio.sleep(0.5)

        if self.auto_start:
            s_task.cancel()
            r = await s_task

        for task in self.connection_tasks.values():
            task.cancel()
        result = await asyncio.gather(*self.connection_tasks.values())

    async def connect_component(self, service_name):
        """Connect to the component with the given name using the address stored in the config."""
        client = None
        try:
            name_component = service_name.split('.')[1]
        except IndexError:
            logger.warning(f'Invalid service name "{service_name}"')
            return

        is_arp_gripper = name_component == arp_gripper_service_name
        is_arp_anchor = name_component == arp_anchor_service_name

        if is_arp_gripper:
            client = ArpeggioGripperClient(self.config.gripper.address, self.config.gripper.port, self.datastore, self, self.pool, self.stat, self.pe, self.telemetry_env)
            self.gripper_client_connected.clear()
            client.connection_established_event = self.gripper_client_connected
            self.gripper_client = client
        elif is_arp_anchor:
            for a in self.config.anchors:
                if a.service_name != service_name:
                    continue
                client = ArpeggioAnchorClient(a.address, a.port, a.num, self.datastore, self, self.pool, self.stat, self.telemetry_env)
                client.connection_established_event = self.any_anchor_connected
                self.anchors[a.num] = client
        else:
            logger.warning(f"Don't know how to connect to {name_component}")

        if client:
            kind = 'gripper' if is_arp_gripper else 'anchor'
            client.on_connected = partial(self._announce_component, kind, client.anchor_num, True)
            client.on_disconnected = partial(self._announce_component, kind, client.anchor_num, False)
            self.bot_clients[service_name] = client
            # this function runs as long as the client is connected and returns true if the client was forced to disconnect abnormally
            abnormal_close = await client.startup()
            # build a friendly name and capture the address before the client is torn down
            if is_arp_anchor:
                display_name = f'Anchor {client.anchor_num}'
            elif is_arp_gripper:
                display_name = 'Gripper'
            else:
                display_name = name_component
            address = client.address
            # remove client
            r = await self.remove_service(None, service_name)
            # delete this task from the dict as it ends, so keep_robot_connected will try agian.
            # do this before the reconnect check below so a reconnect attempt can start.
            del self.connection_tasks[service_name]
            if abnormal_close:
                # don't alarm on a momentary drop (e.g. a firmware restart); only alert and
                # stop if the component is still gone after a brief grace period.
                asyncio.create_task(self._alert_if_not_reconnected(service_name, display_name, address))

    def _announce_component(self, kind, anchor_num, connected):
        """Tell every maneuver a component's websocket came up or went down."""
        for maneuver in self.maneuvers.values():
            try:
                if connected:
                    maneuver.on_component_connected(kind, anchor_num)
                else:
                    maneuver.on_component_disconnected(kind, anchor_num)
            except Exception:
                logger.exception(f'Maneuver {maneuver.name} failed to handle a component '
                                 f'{"connecting" if connected else "disconnecting"}')

    async def _alert_if_not_reconnected(self, service_name, display_name, address):
        """After a component disconnects abnormally, wait a couple seconds and only alert
        the user and stop the robot if it has not reconnected by then."""
        RECONNECT_GRACE_S = 2.0
        await asyncio.sleep(RECONNECT_GRACE_S)
        client = self.bot_clients.get(service_name)
        if client is not None and client.connected:
            logger.info(f'{display_name} reconnected within {RECONNECT_GRACE_S}s; suppressing lost-connection alert')
            return
        self.send_ui(pop_message=telemetry.Popup(
            message=f'Lost connection to {display_name} at {address}'
        ))
        await self.stop_all('disconnected', f'the connection to {display_name} was lost')

    def speed_limit(self):
        """Fastest total gantry velocity this robot will accept, in m/s.

        move_direction_speed enforces it by scaling the whole vector, which is worth
        knowing before asking for a large one: a descent commanded past the limit does not
        merely get shortened, it shrinks the lateral correction summed with it by the same
        factor. A caller that cares which component survives should budget against this.
        """
        return 0.45 if self.feature_supported("speed_0.45") else 0.35

    def feature_supported(self, feature_key):
        """Return True if every connected component runs an nf_robot version at or above the
        minimum required for the given feature (a key in VERSION_GATES). A component that has
        not reported a version (older firmware) is treated as not meeting the requirement."""
        required_v = parse_version(VERSION_GATES[feature_key])
        for client in self.bot_clients.values():
            if client.nf_robot_v is None:
                return False
            try:
                if parse_version(client.nf_robot_v) < required_v:
                    return False
            except InvalidVersion:
                logger.warning(f'component at {client.address} reported unparseable version {client.nf_robot_v!r}')
                return False
        return True

    def _handle_add_relay_creds(self, item: common.RelayCreds):
        """Store the id + key minted when this robot is bound to a control plane instance.

        Keyed by that instance's ws_protocol_and_host so the telemetry manager can look them
        up. Delivered over a control message (from the account bridge) once, so we persist it,
        then tell the manager to (re)connect with them right away.

        The issuing control plane is whichever one served the page the user bound from, which
        need not be the one this process was started against: binding is offered in LAN mode,
        where control_plane_host is only a default. So we key on the host the UI reports and
        fall back to our own default only when it reports none (older UI)."""
        host = normalize_control_plane_host(item.control_plane_host)
        if host is None:
            if item.control_plane_host:
                logger.warning(
                    f'Ignoring unusable control_plane_host {item.control_plane_host!r} in relay '
                    f'credentials; falling back to this robot\'s own control plane'
                )
            host = self.telemetry.control_plane_host
        logger.info(f'Storing relay credentials for {host} (robot id "{item.robot_id}")')
        # control_plane_host is deliberately not persisted: the map key already carries it,
        # and a second copy is just something that can disagree with it.
        self.config.relay_credentials[host] = common.RelayCreds(robot_id=item.robot_id, key=item.key)
        save_config(self.config, self.config_path)
        if host != self.telemetry.control_plane_host:
            # Bound against a different control plane than this run talks to. The creds are
            # saved and a run started against that plane will find them, but this session
            # stays unbound, so say so rather than leaving the user to wonder why the cloud
            # link never comes up.
            logger.warning(
                f'These credentials are for {host}, but this session is running against '
                f'{self.telemetry.control_plane_host}; restart with a matching --telemetry_env '
                f'to use them.'
            )
        self.telemetry.credentials_updated()

    def _handle_popup_ack(self, item: control.PopupAck):
        fut = self.pending_popup_acks.pop(item.id, None)
        if fut is not None and not fut.done():
            fut.set_result(item.button)

    async def send_popup_and_await_answer(self, message: str, buttons: list[str] | None = None, timeout: float | None = None) -> int | None:
        """
        Send a popup message to the UI and wait for the first PopupAck that answers it.
        Returns the index of the button clicked, or None if no UI answers within timeout.
        """
        popup_id = self._next_popup_id
        self._next_popup_id += 1
        fut = asyncio.get_running_loop().create_future()
        self.pending_popup_acks[popup_id] = fut
        self.send_ui(pop_message=telemetry.Popup(
            message=message,
            id=popup_id,
            buttons=buttons or [],
        ))
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError:
            return None
        finally:
            self.pending_popup_acks.pop(popup_id, None)

    def send_ui(self, **kwargs):
        """
        Ensure that the given telemetry item is sent to every connected UI
        keyword args are passed directly to telemetry item, so you can construct one like this

        self.send_ui(pop_message=telemetry.Popup('hello'))

        Thread safe. Nothing leaves the process until flush_tele_buffer.
        """
        # remember which calibration step is on screen, so an abort can record the step it
        # stopped on. An empty action carries no step and would only erase the last real one.
        progress = kwargs.get('operation_progress')
        if progress is not None and progress.name == 'Calibration' and progress.current_action:
            self._calibration_step = (progress.percent_complete, progress.current_action)
        self.telemetry.send(**kwargs)

    async def flush_tele_buffer(self):
        """
        Flush the teloperation buffer. sending all data to all UI clients.
        Normally called within position estimator's 60hz loop
        """
        await self.telemetry.flush()

    async def start_pe_when_ready(self):
        await self.any_anchor_connected.wait()
        r = await self.pe.main()

    async def main(self) -> None:
        self._check_startup_sequence()
        self.startup_complete.clear()
        if self.debug:
            from nf_robot.host.loop_monitor import LoopMonitor
            self.loop_monitor = LoopMonitor(interval=0.5, threshold=0.2)
            self.loop_monitor.start()

        self.passive_safety_task = asyncio.create_task(self.passive_safety())
        self.gantry_visibility_task = asyncio.create_task(self.monitor_gantry_visibility())
        self.spool_monitor_task = asyncio.create_task(self.monitor_spools())
        self._clear_item_task = asyncio.create_task(self._watch_for_clear_item())
        self.marker_yaw_hold_task = asyncio.create_task(self.run_marker_yaw_hold())

        self.telemetry.start_cloud_link()

        # statistic counter - measures things like average camera frame latency
        asyncio.create_task(self.stat.stat_main())

        # A task that continuously estimates the position of the gantry
        # remains asleep until at least one anchor connects.
        self.pe_task = asyncio.create_task(self.start_pe_when_ready())

        # main process must own pool, and there's only one. multiple subprocesses may submit work.
        with Pool(processes=3, initializer=_ignore_sigint) as pool:
            self.pool = pool

            # zeroconf only discovers services and keeps their addresses and ports up to date in the config.
            # start a task to connect and reconnect to all known robot components.
            self.keeper = asyncio.create_task(self.keep_robot_connected())

            # the only reason it might not be none is if a unit test set before calling main.
            if self.aiozc is None:
                self.aiozc = AsyncZeroconf(ip_version=IPVersion.V4Only, interfaces=InterfaceChoice.All)

            # returns at once; components arrive through on_service_state_change as they answer
            self.aiobrowser = AsyncServiceBrowser(
                self.aiozc.zeroconf, [component_service_type], handlers=[self.on_service_state_change]
            )

            # perception model — always started; target inference activates via SetTargetModel at runtime
            self.perception_task = asyncio.create_task(self.run_perception())
            # the person locator is not started here: it loads its detector only when the UI
            # orbits around the person or 'autododge on' asks for it

            # optionally self-host the playroom-ui frontend, so a browser elsewhere on the LAN
            # can load the full cockpit UI from this machine with no dependency on
            # neufangled.com — see webui_server.py and playroom-ui/README.md.
            if self.serve_ui:
                self.webui_server = WebUiServer(port=self.ui_port, bind_address=self.bind_address)
                try:
                    self.webui_server.start()
                except RuntimeError as e:
                    logger.error(str(e))
                    self.webui_server = None

            # start a websocket server to accept incoming connections from either a local UI or local Lerobot session
            async with self.telemetry.serving():
                # await something that will end when the program closes to keep serving and
                # keep zeroconf alive and discovering services.
                try:
                    await self._start_maneuvers()
                    self.startup_complete.set()

                    # Show an appropriate banner for the user to open in thier browser.
                    server_robotid = self.telemetry.cloud_robot_id
                    if self.webui_server is not None:
                        if self.bind_address in ("0.0.0.0", "::", ""):
                            advertised_host = get_local_ip() or "localhost"
                        else:
                            advertised_host = self.bind_address
                        message = f'To control visit http://{advertised_host}:{self.ui_port}/'
                    elif self.telemetry_env == None:
                        message = f'To control visit https://neufangled.com/playroom?robotid=lan on this machine'
                    elif self.telemetry_env == 'local':
                        message = f'To control visit http://localhost:5173/playroom?robotid={server_robotid}'
                    elif self.telemetry_env == 'production':
                        message = f'To control visit https://neufangled.com/playroom?robotid={server_robotid}'
                    elif self.telemetry_env == 'staging':
                        message = f'To control visit https://nf-site-monolith-staging-690802609278.us-east1.run.app/playroom?robotid={server_robotid}'
                    else:
                        print(f'invalid telemetry_env {self.telemetry_env}')

                    bar = '=' * (len(message) + 12)
                    print(bar)
                    print(f'===== {message} =====')
                    print(bar)

                    result = await self.keeper
                except asyncio.exceptions.CancelledError:
                    pass

            await self.async_close()

    async def async_close(self) -> None:
        print('Stringman Controller Shutdown')

        # Disable the per-client safety watchdogs first.
        for client in self.bot_clients.values():
            if client.safety_task is not None:
                client.safety_task.cancel()

        # Start watchdog that prints diagnostics if shutdown isn't fast
        # This runs in a *thread*, not an asyncio task, on purpose.
        loop = asyncio.get_running_loop()
        watchdog = threading.Timer(3.0, self._dump_shutdown_diagnostics, args=(loop,))
        watchdog.daemon = True
        watchdog.start()
        try:
            await self._async_close_impl()
        finally:
            watchdog.cancel()

    def _dump_shutdown_diagnostics(self, loop) -> None:
        """Watchdog callback (runs in a thread) when async_close() runs long."""
        print('\n=== async_close() still running after 3s — dumping diagnostics ===',
              file=sys.stderr, flush=True)
        # Every thread's Python stack. This reveals the main thread even when it
        # is blocked in synchronous code holding up the event loop.
        faulthandler.dump_traceback()
        _dump_pending_tasks(loop)

    async def _async_close_impl(self) -> None:
        # persist the last observed named positions (e.g. hamper, parking_location) so they survive a restart
        self.config.last_gantry_pos = fromnp(self.pe.gant_pos)
        save_config(self.config, self.config_path)
        # Stop the loop monitor (also restores the patched Handle._run).
        if self.loop_monitor is not None:
            await self.loop_monitor.stop()
        result = await self.stop_all('shutdown', 'the observer is shutting down')
        await self._stop_maneuvers()
        if self.webui_server is not None:
            self.webui_server.stop()
        self.run_command_loop = False
        self.stat.run = False
        self.pe.run = False
        self.pe_task.cancel()
        tasks = [self.pe_task, self.keeper]
        tasks.extend([client.shutdown() for client in self.bot_clients.values()])
        tasks.append(self.telemetry.aclose())
        if self.aiobrowser is not None:
            tasks.append(self.aiobrowser.async_cancel())
        if self.aiozc is not None:
            tasks.append(self.aiozc.async_close())
        if self.locate_anchor_task is not None:
            tasks.append(self.locate_anchor_task)
        if self.gip_task is not None:
            tasks.append(self.gip_task)
        if self.swing_cancellation_task is not None:
            self.swing_cancellation_task.cancel()
            tasks.append(self.swing_cancellation_task)
        if self.height_hold_task is not None:
            self.height_hold_task.cancel()
            tasks.append(self.height_hold_task)
        if self._clear_item_task is not None:
            self._clear_item_task.cancel()
            tasks.append(self._clear_item_task)
        if self.perception_task is not None:
            self.perception_task.cancel()
            tasks.append(self.perception_task)
        if self.person_locator.task is not None:
            self.person_locator.task.cancel()
            tasks.append(self.person_locator.task)
        if self.passive_safety_task is not None:
            self.passive_safety_task.cancel()
            tasks.append(self.passive_safety_task)
        if self.gantry_visibility_task is not None:
            self.gantry_visibility_task.cancel()
            tasks.append(self.gantry_visibility_task)
        if self.spool_monitor_task is not None:
            self.spool_monitor_task.cancel()
            tasks.append(self.spool_monitor_task)
        self.stop_spool_log()

        try:
            result = await asyncio.gather(*tasks)
        except asyncio.exceptions.CancelledError:
            pass

    async def add_simulated_data_point2point(self):
        """Simulate the gantry moving from random point to random point.
        The only purpose of this simulation at the moment is to test the position estimator and it's feedback
        """
        LOWER_Z_BOUND = 1.0 # meters
        UPPER_Z_OFFSET = 0.3 # meters
        MAX_SPEED_MPS = 0.25 # m/s
        GOAL_PROXIMITY_THRESHOLD = 0.03 # meters
        SOFT_SPEED_FACTOR = 0.25
        RANDOM_EVENT_CHANCE = 0.5
        CAM_BIAS_STD_DEV = 0.2 # meters
        OBSERVATION_NOISE_STD_DEV = 0.01 # meters
        WINCH_LINE_LENGTH = 1.0 # meters
        RANGEFINDER_OFFSET = 1.0 # meters
        LOOP_SLEEP_S = 0.05 # seconds
        
        # each camera produces measurements with a position bias that can be around 20x larger than the position noise from a given camera.
        cam_bias = np.random.normal(0, CAM_BIAS_STD_DEV, (4, 3))

        pending_obs = deque()

        lower = np.min(self.pe.anchor_points, axis=0)
        upper = np.max(self.pe.anchor_points, axis=0)
        lower[2] = LOWER_Z_BOUND
        upper[2] = upper[2] - UPPER_Z_OFFSET
        # starting position
        gantry_real_pos = np.random.uniform(lower, upper)
        # initial goal
        travel_goal = np.random.uniform(lower, upper)
        t = time.time()
        while self.run_command_loop:
            try:
                now = time.time()
                elapsed_time = now - t
                t = now
                # move the gantry towards the goal
                to_goal_vec = travel_goal - gantry_real_pos
                dist_to_goal = np.linalg.norm(to_goal_vec)
                if dist_to_goal < GOAL_PROXIMITY_THRESHOLD:
                    # choose new goal
                    travel_goal = np.random.uniform(lower, upper)
                else:
                    soft_speed = dist_to_goal * SOFT_SPEED_FACTOR
                    # normalize
                    to_goal_vec = to_goal_vec / dist_to_goal
                    velocity = to_goal_vec * min(soft_speed, MAX_SPEED_MPS)
                    gantry_real_pos = gantry_real_pos + velocity * elapsed_time
                if random() > RANDOM_EVENT_CHANCE:
                    anchor_num = np.random.randint(4) # which camera it was observed from.
                    observed_position = gantry_real_pos + cam_bias[anchor_num] + np.random.normal(0, OBSERVATION_NOISE_STD_DEV, (3,))
                    dp = np.concatenate([[t], [anchor_num], observed_position])
                    # simulate delayed data
                    pending_obs.appendleft(dp)
                    if len(pending_obs) > 10:
                        dp = pending_obs.pop()
                        self.datastore.gantry_pos.insert(dp)
                        self.datastore.gantry_pos_event.set()
                        self.send_ui(gantry_sightings=telemetry.GantrySightings(sightings=[fromnp(dp[2:])]))
                
                # winch line always 1 meter
                self.datastore.winch_line_record.insert(np.array([t, WINCH_LINE_LENGTH, 0.0]))
                
                # range always perfect
                self.datastore.range_record.insert(np.array([t, gantry_real_pos[2]-RANGEFINDER_OFFSET]))

                # anchor lines always perfectly agree with gripper position
                for i, simanc in enumerate(self.pe.anchor_points):
                    dist = np.linalg.norm(simanc - gantry_real_pos)
                    last = self.datastore.anchor_line_record[i].getLast()
                    timesince = t-last[0]
                    travel = dist-last[1]
                    speed = travel/timesince # referring to the specific speed of this line, not the gantry
                    self.datastore.anchor_line_record[i].insert(np.array([t, dist, speed, 1.0]))
                    self.datastore.anchor_line_record_event.set()
                tt = self.datastore.anchor_line_record[0].getLast()[0]
                await asyncio.sleep(LOOP_SLEEP_S)
            except asyncio.exceptions.CancelledError:
                break

    async def send_gripper_move(self, line_speed, finger_speed, wrist_speed):
        """Command the gripper's motors in one update.
        finger speed is in degrees per second (but it's the fake degrees of the finger which range from -90 (open) to 90 (closed))
        positive values close the fingers. Once the finger pads feel contact while closing,
        the gripper switches to force mode and finger speed becomes the rate of change of
        the grip force it holds; 0 holds the force, and driving it below zero lets go.
        Speed commands expire after 0.2 s and have to be repeated. close_grip does this.
        wrist speed is in real degrees per second."""
        update = {}

        if self.gripper_client is not None:
            cg = telemetry.CommandedGrip()
            if finger_speed is not None:
                finger_speed = clamp(finger_speed, -90, 90)
                update['set_finger_speed'] = finger_speed
                cg.finger_speed = finger_speed
            if wrist_speed is not None:
                wrist_speed = clamp(wrist_speed, -120, 120)
                update['set_wrist_speed'] = wrist_speed
                cg.wrist_speed = wrist_speed
            self.send_ui(last_commanded_grip=cg)
            r = await self.flush_tele_buffer()

        if update:
            asyncio.create_task(self.gripper_client.send_commands(update))
        return line_speed, finger_speed, wrist_speed

    async def send_gripper_move_legacy(self, line_speed, finger_angle, wrist_angle):
        """Command the gripper's motors in one update."""
        update = {}
        if line_speed is not None:
            update['aim_speed'] = line_speed
        if finger_angle is not None:
            update['set_finger_angle'] = clamp(finger_angle, -90, 90)
        if wrist_angle is not None:
            clamped = clamp(wrist_angle, 0, 1080)
            update['set_wrist_angle'] = clamped
        if update and self.gripper_client is not None:
            asyncio.create_task(self.gripper_client.send_commands(update))
        return line_speed, finger_angle, wrist_angle

    async def clear_goal(self):
        """End the seek in flight, if any, wherever it has got to."""
        self._goal_pos = None
        self.send_ui(named_position=telemetry.NamedObjectPosition(name='gantry_goal_marker')) # not setting position causes it to be hidden

    async def seek_goal(self, goal_pos, head_turn=False, auto_altitude=True, timeout=None):
        """
        Fly the gantry to goal_pos, using the constantly updating gantry position provided
        by the position estimator. True once it arrives.

        goal_pos is where the GANTRY goes, not the gripper. The gripper hangs self.pole
        below it, so a caller aiming the gripper at something must add self.pole to the goal.

        A seek already in flight is re-aimed at goal_pos rather than started over, so calling
        this again with a better goal steers the same flight with no stop between. With a
        timeout, returns False after that many seconds and leaves the flight going, for a
        caller that wants to look again while it travels; clear_goal() ends it, as does
        cancelling any caller that is waiting on it.
        head_turn and auto_altitude are fixed when a flight starts.
        This is a motion task.
        when head_turn, turn gripper to face direction of motion.
        when auto_altitude, room traversal is performed at an ideal altitude
        """
        if goal_pos is None:
            return False
        self._goal_pos = np.asarray(goal_pos, dtype=float)
        self.send_ui(named_position=telemetry.NamedObjectPosition(position=fromnp(self._goal_pos), name='gantry_goal_marker'))
        if self._seek_task is None or self._seek_task.done():
            self._seek_task = asyncio.create_task(self._fly_to_goal(head_turn, auto_altitude))
        flight = self._seek_task
        try:
            done, _ = await asyncio.wait([flight], timeout=timeout)
        except asyncio.CancelledError:
            # waited out here, so the flight's own cleanup cannot land on a seek started
            # right after this one
            flight.cancel()
            await asyncio.gather(flight, return_exceptions=True)
            raise
        if flight not in done:
            return False
        return flight.result()

    async def _end_seek(self):
        """Cancel the seek in flight and wait for it to have stopped the spools."""
        flight = self._seek_task
        if flight is not None and not flight.done():
            flight.cancel()
            await asyncio.gather(flight, return_exceptions=True)

    async def _fly_to_goal(self, head_turn, auto_altitude):
        """The flight seek_goal starts: steers onto self._goal_pos, which may change under it,
        until it arrives (True) or the goal is cleared (False)."""
        GOAL_PROXIMITY_M = 0.05
        MAX_SPEED = 0.4 # GANTRY_SPEED_MPS
        ACCEL = 0.15     # m/s^2
        # m/s^2 the approach ramp plans its braking with. Lower brakes earlier and more gently;
        # set well under ACCEL because the position estimate lags the gantry, and a ramp
        # planned at ACCEL started braking 5-10cm too late.
        BRAKE_ACCEL = 0.08
        ARRIVAL_SPEED_MPS = 0.03 # what it should still be doing when it lets go of the goal
        LOOP_SLEEP_S = 0.1
        IDEAL_GANTRY_ALTITUDE = 1.3 # meters. ideal gantry height for room traversal
        CLIMB_RATE = 0.15 # m/s, constant rate of altitude change for auto_altitude
        ALTITUDE_DEADBAND_M = 0.05 # meters, tolerance to avoid hunting around target altitude

        current_speed = 0.0
        final_approach = False # latches once True so the altitude target doesn't flip back to cruise
        arrived = False

        try:
            dist_to_goal = 10
            while self._goal_pos is not None:
                vector = self._goal_pos - self.pe.gant_pos
                dist_to_goal = np.linalg.norm(vector)

                if dist_to_goal < GOAL_PROXIMITY_M:
                    arrived = True
                    logger.info(f'Goal reached {tuple(self._goal_pos)}')
                    break

                # Ramp down as the goal approaches: v = sqrt(2 * a * d). The d that matters
                # is the distance to where this loop lets go, not to the goal itself: a ramp
                # planned to reach zero at the center is still asking for 0.15m/s at the
                # proximity radius, and the gantry carries that straight into an overshoot.
                # It bottoms out at a crawl rather than at zero so the last few centimeters
                # are actually covered.
                ramp_dist_to_goal = np.linalg.norm(vector[:2]) if auto_altitude else dist_to_goal
                braking_dist = max(0.0, ramp_dist_to_goal - GOAL_PROXIMITY_M)
                speed_ramp_down = max(ARRIVAL_SPEED_MPS, np.sqrt(2 * BRAKE_ACCEL * braking_dist))

                # Target speed is the ramp-down limit or the max allowable speed
                target_speed = min(speed_ramp_down, MAX_SPEED)

                # Smoothly interpolate current_speed toward target_speed to prevent
                # instantaneous velocity jumps between loop iterations. Slowing is allowed to
                # be twice as brisk as speeding up, so that what governs the approach is the
                # ramp above and not this limit tracking it a step behind.
                step = ACCEL * LOOP_SLEEP_S
                if current_speed < target_speed:
                    current_speed = min(current_speed + step, target_speed)
                else:
                    current_speed = max(current_speed - 2 * step, target_speed)

                if head_turn:
                    self.gripper_client.look_towards_vector(vector[:2])

                if auto_altitude:
                    # Like an aircraft: climb/descend at a constant rate, cruising at
                    # IDEAL_GANTRY_ALTITUDE, then ramp down to the goal's altitude.
                    # Start descending as soon as the remaining horizontal travel time
                    # (at best case speed) wouldn't be enough to reach the goal altitude
                    # at CLIMB_RATE, so short traversals may never reach cruise altitude.
                    horizontal_dist = np.linalg.norm(vector[:2])
                    current_altitude = self.pe.gant_pos[2]
                    goal_altitude = self._goal_pos[2]
                    altitude_error = goal_altitude - current_altitude
                    time_to_arrive = horizontal_dist / MAX_SPEED
                    time_to_descend = abs(altitude_error) / CLIMB_RATE
                    if time_to_arrive <= time_to_descend:
                        final_approach = True
                    target_altitude = goal_altitude if final_approach else IDEAL_GANTRY_ALTITUDE

                    altitude_diff = target_altitude - current_altitude
                    if abs(altitude_diff) < ALTITUDE_DEADBAND_M:
                        vertical_speed = 0.0
                    else:
                        vertical_speed = np.sign(altitude_diff) * CLIMB_RATE

                    horizontal_uvec = vector[:2] / horizontal_dist if horizontal_dist > 1e-5 else np.zeros(2)
                    velocity = np.array([*(horizontal_uvec * current_speed), vertical_speed])
                    await self.move_direction_speed(velocity, None, self.pe.gant_pos)
                else:
                    # Normalize vector and command movement
                    await self.move_direction_speed(vector / dist_to_goal, current_speed, self.pe.gant_pos)
                await asyncio.sleep(LOOP_SLEEP_S)
            return arrived
        except asyncio.CancelledError:
            logger.debug('Goal move cancelled')
            raise
        finally:
            self.slow_stop_all_spools()
            await self.clear_goal()

    async def send_line_speed(self, line_no, speed, jog=False):
        # send the line speed to the client that controls that line
        # when jog==True, speed is interpreted as a length in meters by which to lengthen the line
        command = 'jog' if jog else 'aim_speed'
        self.line_speed_cmds[line_no] = (time.time(), float(speed), 'jog' if jog else 'aim')
        if line_no//2 in self.anchors:
            spool_no = line_no%2
            # we consider the lower line number to be the direct line
            r = await self.anchors[line_no//2].send_commands({command: (speed, spool_no)})

    async def set_line_tension_target(self, line_no, value):
        """Set (or clear, with None) the onboard two-sided tension hold target in newtons
        for one arpeggio line. The onboard loop then holds that line at the target."""
        if line_no//2 in self.anchors:
            spool_no = line_no % 2
            await self.anchors[line_no//2].send_commands({'set_tension_target': (value, spool_no)})

    async def move_direction_speed(self, uvec, speed=None, starting_pos=None, downward_bias=0.0, key=DEFAULT_VELOCITY_KEY):
        """Move in the direction of the given unit vector at the given speed.
        Any move must be based on some assumed starting position. if none is provided,
        we will use the last one sent from position_estimator

        Due to inaccuaracy in the positions of the anchors and lengths of the lines,
        the speeds we command from the spools will not be perfect.
        On average, half will be too high, and half will be too low.
        Because there are four lines and the gantry only hangs stably from three,
        the actual point where the gantry ends up hanging after any move will always be higher than intended
        downward_bias tilts the requested direction down to account for this. It defaults to zero: the
        upward drift it was compensating for came mostly from the position estimate lagging the gantry,
        and with that fixed a bias of -0.04 sank a 5 s lateral move by about 6 cm in simulation.

        if speed is None, uvec is assumed to be velocity and used directly with no bias

        If key is supplied, the resulting vector overwrites the last one with the same key
        Whenever one of the keys from the set that is being combined changes, all keys in the active set are summed and sent to the anchors.
        """
        # when speed is not provided, use uvec as a velocity vector in m/s (mode used with lerobot)
        if speed is None:
            speed = np.linalg.norm(uvec)

        # when a very small speed is provided, clamp it to zero.
        if speed < 0.001:
            speed = 0

        if speed == 0:
            velocity = np.zeros(3)
        else:
            # normalize, apply downward bias and renormalize
            uvec  = uvec / (np.linalg.norm(uvec) + 1e-5)
            uvec = uvec + np.array([0,0,downward_bias])
            uvec  = uvec / (np.linalg.norm(uvec) + 1e-5)
            velocity = uvec * speed

        # An empty/unset source key maps to the shared 'default' source.
        if not key:
            key = DEFAULT_VELOCITY_KEY
        # this commanded velocity overwrites the last velocity with the same key and all velocities are summed
        # currently this is only used to combine swing cancellation with user inputs.
        self.input_velocities[key] = (velocity, time.monotonic())
        # ensure this source contributes to the sum; stale sources expire lazily via TTL pruning.
        self.active_set.add(key)
        return await self._send_combined_velocity(starting_pos)

    async def _send_combined_velocity(self, starting_pos=None):
        """Sum every active velocity source, apply the limits, and send the result to the lines."""
        KINEMATICS_STEP_SCALE = 10.0 # Determines the size of the virtual step to calculate line speed derivatives

        if starting_pos is None:
            starting_pos = self.pe.gant_pos

        self._prune_input_velocities() # drop any source keys that have gone stale
        def source_sum(keys):
            return sum((self.input_velocities[k][0] for k in keys if k in self.input_velocities), np.zeros(3))
        swing_velocity = source_sum([SWING_VELOCITY_KEY] if SWING_VELOCITY_KEY in self.active_set else [])
        hold_velocity = source_sum([HEIGHT_HOLD_VELOCITY_KEY] if HEIGHT_HOLD_VELOCITY_KEY in self.active_set else [])
        other_velocity = source_sum(self.active_set - {SWING_VELOCITY_KEY})
        if self.gantry_accel_limit is not None:
            other_velocity = self._limit_acceleration(other_velocity)
        else:
            # tracked while off too, so turning the limit on ramps from what is being sent
            self._accel_limited_vel = other_velocity
            self._accel_limited_t = time.monotonic()
        if self.input_shaper is not None:
            other_velocity = self._shape_input(other_velocity)
        self._accel_sink_vz = self._accel_sink(other_velocity[:2])
        sink_velocity = np.array([0.0, 0.0, self._accel_sink_vz])
        total_velocity = other_velocity + swing_velocity + sink_velocity
        # the same without the height hold's correction, which the hold integrates its target
        # from, or the sink, which cancels drift rather than moving the target
        drive_velocity = total_velocity - hold_velocity - sink_velocity

        # Determine the total requested speed before limits
        speed = np.linalg.norm(total_velocity)
        requested_speed = speed

        # enforce a model dependent speed limit
        speed_limit = self.speed_limit()

        if speed > speed_limit:
            total_velocity = total_velocity * (speed_limit / speed)
            speed = speed_limit

        # line lengths at starting pos
        lengths_a = np.linalg.norm(starting_pos - self.pe.anchor_points, axis=1)
        # line lengths at new pos
        new_pos = starting_pos + (total_velocity / KINEMATICS_STEP_SCALE)
        
        # the share of the drive sources' velocity that survives the limits below
        drive_scale = min(1.0, speed_limit / requested_speed) if requested_speed > 0 else 0.0

        # a move out of the work area, into a keep out zone, or out of a keep in zone, slides
        # along the edge, or stops if no part of it is allowed
        zone_correction = np.zeros(3)
        if not self.zones.allows_move(starting_pos, new_pos):
            slid = self.zones.slide(starting_pos, new_pos)
            now = time.monotonic()
            if now - self._last_zone_block_log > 5:
                self._last_zone_block_log = now
                if slid is None:
                    logger.warning(f'Move blocked by zones {self.zones.violated_by(new_pos)}')
                else:
                    logger.info(f'Move slid along zones {self.zones.violated_by(new_pos)}')
            if slid is None:
                speed = 0
                total_velocity = np.zeros(3)
                drive_scale = 0.0
                # line speeds come from new_pos, so it has to stop too
                new_pos = starting_pos
                # the gantry stopped, so leaving the block ramps up from rest
                self._accel_limited_vel = np.zeros(3)
                self._reset_shaper(np.zeros(3))
                self._reset_accel_sink()
            else:
                # what the zones took off, so height hold doesn't integrate motion that never happens
                zone_correction = (new_pos - slid) * KINEMATICS_STEP_SCALE
                total_velocity = (slid - starting_pos) * KINEMATICS_STEP_SCALE
                speed = np.linalg.norm(total_velocity)
                new_pos = slid

        lengths_b = np.linalg.norm(new_pos - self.pe.anchor_points, axis=1)
        deltas = lengths_b - lengths_a
        line_speeds = deltas * KINEMATICS_STEP_SCALE

        # send the move on every line at once
        await asyncio.gather(*[
            self.send_line_speed(i, line_speed)
            for i, line_speed in enumerate(line_speeds)
        ])
            
        self.pe.record_commanded_vel(total_velocity)
        # scaled down, zeroed or slid by the same limits as the total
        self.drive_velocity = drive_velocity * drive_scale - zone_correction
        return total_velocity

    def get_last_frame(self, camera_key):
        """gets the last frame of video from the given camera if possible
        camera_key should be one of 'g' 0, 1, 2, 3
        """
        image = None
        if camera_key == 'g':
            if self.gripper_client is not None:
                image = self.gripper_client.lerobot_jpeg_bytes
        else:
            image = self.anchors[int(camera_key)].lerobot_jpeg_bytes
        if image is not None:
            return image
        return bytes()

    def _ortho_worker(self, ortho_floor_vs):
        """
        Sync thread driven by self.ortho_event, which anchor stream_video_loops set on every
        new processed frame.  Projects all anchor views onto the floor and stores the result so
        the AI task can read it without re-running the projection.
        """
        from nf_robot.host.floor_view import generate_orthographic_floor_maps
        EXTENT = 5.0
        while self.run_command_loop:
            if not self.ortho_event.wait(timeout=1.0):
                continue
            self.ortho_event.clear()
            try:
                valid_clients = [
                    c for c in list(self.anchors.values())
                    if c.last_output_frame is not None and c.anchor_num in self.config.preferred_cameras
                ]
                if not valid_clients:
                    continue

                ortho_rgb = generate_orthographic_floor_maps(
                    valid_clients, self.config.camera_cal,
                    map_size_px=1000, map_extent_meters=EXTENT,
                )
                self.last_ortho_rgb = ortho_rgb

                if ortho_floor_vs is not None:
                    ortho_floor_vs.send_frame(ortho_rgb)
            except Exception:
                logger.exception('_ortho_worker iteration failed')

    async def run_perception(self):
        """
        Orthographic floor projection, published as latest_ortho() and as video feed 3.
        Target inference on it belongs to the pick_and_place maneuver.
        """
        LOOP_DELAY = 0.1

        # wait until at least one preferred camera is producing frames
        logging.info('waiting for camera frames')
        while True:
            await asyncio.sleep(1)
            have_frames = (
                (self.gripper_client is not None and self.gripper_client.last_output_frame is not None)
                or any(
                    anum in self.config.preferred_cameras and c.last_output_frame is not None
                    for anum, c in self.anchors.items()
                )
            )
            if have_frames:
                break

        ortho_floor_vs = None
        if self.run_ortho:
            from nf_robot.host.video_streamer import NfVideoStreamer

            def _make_on_ready(feed_number):
                def on_ready(local_uri, stream_path):
                    t = telemetry.VideoReady(
                        is_gripper=None,
                        anchor_num=None,
                        local_uri=local_uri,
                        stream_path=stream_path,
                        feed_number=feed_number,
                    )
                    logger.debug(f'sending {t}')
                    self.send_ui(video_ready=t)
                return on_ready

            ortho_floor_vs = NfVideoStreamer(
                width=1000, height=1000, fps=10,
                mjpeg_port=8747,
                stream_path=f'stringman/{self.telemetry.cloud_robot_id}/3',
                telemetry_env=self.telemetry_env,
                on_ready=_make_on_ready(3),
                bind_address=self.bind_address,
            )
            ortho_floor_vs.start()
            self.ortho_streamers = [(ortho_floor_vs, 3)]

        ortho_thread = threading.Thread(
            target=self._ortho_worker,
            args=(ortho_floor_vs,),
            daemon=True,
        )
        ortho_thread.start()

        while self.run_command_loop:
            await asyncio.sleep(LOOP_DELAY)

        if self.run_ortho:
            ortho_floor_vs.stop()

    async def servo_center(self):
        """Steer the gripper sideways over the object the visual servoing model sees, and
        turn the wrist to its grasp axis, never descending or touching the fingers. Runs
        until cancelled. Returns False at once if no model could be loaded.

        Its velocity goes under the default key, so a vertical velocity under a key of
        your own is added to it rather than replacing it."""
        if not await self.servo.ensure_model():
            logger.warning('No visual servoing model loaded; cannot center')
            return False
        return await self.servo.run(mode=SERVO_MODE_CENTER)

    def servo_center_offset(self, max_age=0.5):
        """How far, horizontally in meters, the jaws are from the object servo_center is
        steering for, as of its newest pass. None while no object is confidently seen, or
        if servo_center has not reported within max_age seconds."""
        latest = self.servo.center_offset
        if latest is None or time.time() - latest[0] > max_age:
            return None
        return latest[1]

    async def grasp(self, max_wander_m=PROFILE_WANDER):
        """Try to grasp whatever is directly below the gripper. True if it is now held.

        max_wander_m keeps the visual servo within that horizontal distance of where the
        gantry started, so it cannot chase something further off (None for no limit, and by
        default the limit of the current grasp profile); a lerobot grasp ignores it.
        last_grasp() says how it ended."""
        self.servo.last_grasp = None
        lerobot = self.maneuvers.get('lerobot')
        if lerobot is not None and lerobot.use_for_grasp:
            # A lerobot session may be driving from our own subprocess or connected
            # remotely through the prod telemetry relay, so we can't tell locally if one
            # is present. Its grasp broadcasts the eval-start and returns None if no
            # session answers, which is recoverable: servoing needs nothing but the robot.
            result = await lerobot.grasp()
            if result is not None:
                return result
            logger.warning('--lerobot_grasp is set but no session answered; servoing instead')
        if not await self.servo.ensure_model():
            logger.warning('No visual servoing model loaded; cannot grasp')
            self.servo.last_grasp = dict(held=False, reason='no visual servoing model',
                                         evidence='', attempts=0)
            return False
        # the model steers from the palm camera, so a swinging gripper moves the target under
        # it between the frame it decided on and the descent it decided to make
        async with self.prefer_swing_cancellation():
            return await self.servo.run(mode=SERVO_MODE_GRASP, max_wander_m=max_wander_m)

    def last_grasp(self):
        """How the last grasp() ended: dict(held, reason, evidence, attempts), where reason is
        why the final approach ended and evidence what the grip tests found. None if that
        grasp was a lerobot one, or none has run."""
        return self.servo.last_grasp

    def report_to_agent(self, source, kind, image=None, **fields):
        """Hand an agent watching the robot (the MCP bridge) a report: `kind` names it,
        fields are JSON-able values, image an optional RGB frame to show with it. Does
        nothing if no maneuver listens."""
        for maneuver in list(self.maneuvers.values()):
            try:
                maneuver.on_agent_report(source, kind, image, fields)
            except Exception:
                logger.exception(f'{maneuver.name}.on_agent_report failed')


def _dump_pending_tasks(loop) -> None:
    # Suspended coroutines aren't on any thread's stack, so list the pending
    # asyncio tasks and where each parked.
    try:
        for task in asyncio.all_tasks(loop):
            if task.done():
                continue
            print(f'--- pending task {task!r} ---', file=sys.stderr, flush=True)
            task.print_stack(file=sys.stderr)
    except Exception as e:
        print(f'  could not enumerate asyncio tasks: {e!r}', file=sys.stderr, flush=True)


def _register_stack_dump_signal() -> None:
    """kill -USR1 <pid> prints every thread's stack and every pending asyncio task to stderr."""
    def dump_tasks(signum, frame):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return  # still starting up, before the event loop exists
        _dump_pending_tasks(loop)
    signal.signal(signal.SIGUSR1, dump_tasks)
    # faulthandler dumps from the C signal handler, so the thread stacks appear even when the
    # main thread is stuck in C code; chain=True then lets dump_tasks run once it can.
    faulthandler.register(signal.SIGUSR1, all_threads=True, chain=True)


def main():
    """
    Run stringman in a headless manner

    note that connecting to a local telemetry enviroment is distinct from lan mode
    To run in LAN mode, do not pass --telemetry_env
    observer.py will listen on port 4245
    
    Whenever --telemetry_env is set, observer.py is connecting to some telemetry server
    even if it is the full stack running on the local machine
    """
    parser = argparse.ArgumentParser(description="Stringman motion controller")
    parser.add_argument("--config", type=str, default='configuration.json')
    parser.add_argument(
            '--telemetry_env',
            type=str,
            choices=['local', 'staging', 'production'],
            default=None,
            help="The cloud telemetry server to connect to (choices: local, staging, production) Used in development only. The default is None, which allows local connections on port 4245 only"
        )
    parser.add_argument("--prod", action="store_true", help="Shorthand for --telemetry_env=production")
    parser.add_argument("--no_ortho", action="store_true", help="Disable orthographic floor projection and its video streams")
    parser.add_argument("--auto_start", action="store_true", help="Automatically unpark and start cleaning when all components connect")
    parser.add_argument("--local_models", action="store_true", help="Use local models from models/ rather than downloading the production models from huggingface")
    parser.add_argument(
        "--lerobot_grasp",
        action="store_true",
        help="Grasp with a connected lerobot policy session rather than the visual servoing "
             "model (see ml/visual_servoing/readme.md), which is the default. Falls back to "
             "servoing if no session answers."
    )
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG level logging")
    parser.add_argument(
        "--mcp",
        nargs="?",
        type=int,
        const=4250,
        default=None,
        metavar="PORT",
        help="Serve an MCP server for AI agents at http://127.0.0.1:PORT/mcp (4250 if no port "
             "is given). See host/mcp_bridge/GUIDE.md."
    )
    parser.add_argument(
        "--mcp_allow_code",
        action="store_true",
        help="Let MCP clients load maneuvers and run scripts: arbitrary Python inside this "
             "process. Off unless given."
    )
    parser.add_argument(
        "--maneuver_dir",
        type=str,
        default=None,
        help="A folder of maneuver modules (*.py) to load at startup. Agents save the "
             "maneuvers they write here."
    )
    parser.add_argument(
        "--rec_diagnostics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record the arguments of every optimize_arp_anchors call during full_auto_calibration "
             "to calibration_diagnostics_<timestamp>.pkl, for offline analysis. On by default so every "
             "calibration attempt leaves evidence. Arpeggio hardware only."
    )
    parser.add_argument(
        "--bind_address",
        type=str,
        default="127.0.0.1",
        help="Interface for the local telemetry websocket (port 4245) and all local mjpeg video "
             "streams. Set to 0.0.0.0 to access from elsewhere on your network."
    )
    parser.add_argument(
        "--no_serve_ui",
        action="store_true",
        help="Don't serve the playroom-ui frontend from this machine."
    )
    parser.add_argument(
        "--ui_port",
        type=int,
        default=8090,
        help="Port to serve the self-hosted UI on, unless --no_serve_ui is set. Defaults to 8090."
    )
    parser.add_argument(
        "--diamond_size",
        type=float,
        nargs=3,
        metavar=("HALF_HEIGHT", "HALF_WIDTH", "FLOOR_CLEARANCE"),
        default=list(DIAMOND_SIZE),
        help="Calibration diamond geometry in meters: half-height, half-width, and the floor "
             "clearance of the bottom (starting) point. Defaults to %s." % (tuple(DIAMOND_SIZE),)
    )
    args = parser.parse_args()

    if sys.platform != "win32":
        _register_stack_dump_signal()

    # imageio-ffmpeg only bundles a binary for common platforms; elsewhere it falls back to PATH
    try:
        get_ffmpeg_exe()
    except RuntimeError as e:
        print(f"ffmpeg is required but was not found: {e}", file=sys.stderr)
        sys.exit(1)

    if args.prod:
        if args.telemetry_env not in (None, 'production'):
            parser.error("--prod conflicts with --telemetry_env=%s" % args.telemetry_env)
        args.telemetry_env = 'production'

    if args.debug:
        logging.basicConfig(level=logging.WARNING, format='%(asctime)s.%(msecs)03d %(levelname)s %(name)s %(message)s', datefmt='%H:%M:%S')
        logging.getLogger('nf_robot').setLevel(logging.DEBUG)

    async def run_async():
        runner = AsyncObserver(
            False,
            args.config,
            telemetry_env=args.telemetry_env,
            run_ortho=(not args.no_ortho),
            auto_start=args.auto_start,
            local_models=args.local_models,
            debug=args.debug,
            bind_address=args.bind_address,
            rec_diagnostics=args.rec_diagnostics,
            serve_ui=(not args.no_serve_ui),
            ui_port=args.ui_port,
            diamond_size=tuple(args.diamond_size),
            lerobot_grasp=args.lerobot_grasp,
        )

        agent_code = None
        if args.maneuver_dir or args.mcp is not None:
            from nf_robot.host.mcp_bridge.agent_code import AgentCode
            agent_code = AgentCode(runner, args.maneuver_dir)
            agent_code.load_directory()
        if args.mcp is not None:
            from nf_robot.host.mcp_bridge.bridge import McpBridge
            runner.add_maneuver(McpBridge, port=args.mcp, allow_code=args.mcp_allow_code,
                                agent_code=agent_code)

        # Idempotent stop trigger. Runs as a signal-handler callback on the event
        # loop thread, so it must not block: schedule the telemetry-socket abort
        # for later instead of time.sleep()-ing on the loop.
        def stop():
            runner.run_command_loop = False
            asyncio.get_running_loop().call_later(0.5, runner.telemetry.abort_cloud_socket)

        # On Unix, register signal handler.
        # On Windows, catch keyboard interrupt
        if sys.platform != "win32":
            loop = asyncio.get_running_loop()
            loop.add_signal_handler(signal.SIGINT, stop)
        
        try:
            r = await runner.main()
        except KeyboardInterrupt:
            stop()

    asyncio.run(run_async())

if __name__ == "__main__":
    main()

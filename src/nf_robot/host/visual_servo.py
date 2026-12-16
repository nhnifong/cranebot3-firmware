#!/usr/bin/env python

"""Grasping with the visual servoing model, and the debugging modes around it.

The model (ml/visual_servoing/readme.md) predicts object UV location, angle,
ideal grip pressure, object presense, and whether held. But it does not predict how to move.
this code is in charge of turning the predictions into motion.

It can be used in one of three modes.

    grasp     center, descend, close, lift, report
    observe   run the model and report it, commanding no motion.
    center    steer sideways and turn the wrist, but never descend or close the fingers

The two debugging modes exist to aid with debugging the model on a robot.

`VisualServo` holds no robot state of its own beyond the loaded checkpoint - the gripper
client, the datastore, the position estimate and the motion primitives all belong to the
observer it is constructed with, and it drives them the same way the observer's own
motion tasks do. Its coroutines follow the motion task contract: cancellable at any
await, cleaning up in a finally.
"""

import asyncio
from dataclasses import dataclass
import logging
import pathlib
import time

import numpy as np

from nf_robot.common.model_revisions import REVISIONS_PATH, pinned_revision
from nf_robot.common.util import clamp
from nf_robot.generated.nf import telemetry
from nf_robot.host.arp_gripper_client import OPEN, CLOSED, RANGE_MAX_AGE_S
from nf_robot.host.fake_progress import FakeProgress

logger = logging.getLogger(__name__)

# What the routine is allowed to do. Only GRASP descends, closes the fingers or reports
# success; the other two run until cancelled.
SERVO_MODE_GRASP = 'grasp'
SERVO_MODE_OBSERVE = 'observe'
SERVO_MODE_CENTER = 'center'
SERVO_MODES = (SERVO_MODE_GRASP, SERVO_MODE_OBSERVE, SERVO_MODE_CENTER)

# ---------------------------------------------------------------------------
# Approach and descent
# ---------------------------------------------------------------------------
# (m) range to the item below which the grip is started, and where the default descent
# profile aims to run out - so the two agree on where the approach ends.
RANGE_ITEM = 0.02
# (m) below this, a low target-present score no longer aborts: too far in to go looking
# for something better.
COMMIT_RANGE_M = 0.3
# The descent speed and the other constants a grasp's pace comes from are in GRASP_PROFILES.
LATERAL_SPEED_MAX = 0.15    # (m/s)
# Descent depends on being centered, and the tolerance is a fraction of the range, which
# makes it an angular tolerance: 3cm of error at 60cm up is a correction the rest of the
# descent absorbs, and the same 3cm at 8cm up is a miss.
CENTER_TOL_FRACTION = 0.12
CENTER_TOL_MIN_M = 0.012
# TODO adjust downwards after fixing model, it should have such a high bias
PRESENT_THRESHOLD = 0.5     # target-present probability below which the loop holds still
# The other half of "is this answer worth steering at": how much of the position softmax
# the winning cell actually holds. The present head says the frame contains something
# graspable; this says the position head found *where*. They fail apart - on a scene the
# head has no opinion about, the map goes flat and its peak drifts to wherever the
# training positions piled up, near the jaws, while present stays high. Steering at that
# is steering at a prior, and with several objects in frame it reads as the gripper
# hovering between them.
#
# Measured on the eval split of vs-centroid-dataset, over rows carrying a position label:
# a miss (>50px) has a median score of 0.04 and a hit 0.11. This gate keeps 87% of frames
# and 95% of those are within 50px, against 88% with no gate; it costs 5.7% of the good
# frames, which the next frame 30ms later mostly brings back.
#
# It is a fraction of a softmax over the cell grid, so it moves with anything that changes
# that grid's size or the width of the Gaussian it is trained against (train.CELL_SIGMA).
# Re-measure it after either, or after a backbone change.
SCORE_THRESHOLD = 0.05
# (s) how long an approach may go without a confident frame before it gives up, and (m/s)
# how fast it climbs meanwhile. A timeout rather than a frame count, so the patience does
# not change with inference speed.
NOTHING_SEEN_TIMEOUT_S = 2.0
NOTHING_SEEN_RISE_SPEED = 0.1

# (deg, m) the pole leaning this far with the rangefinder reading this short means the
# fingers are planted on something: the lateral command is levering the pole over rather
# than moving the gripper, and steering harder only leans it further.
TILT_STUCK_DEG = 12.0
TILT_STUCK_RANGE_M = 0.12
# (m, s) how far to lift clear of it, and how long to let the swing damp before resuming
TILT_RECOVER_RISE_M = 0.03
TILT_RECOVER_SETTLE_S = 1.5
# (s) how long the lift takes to reach full speed, so that most of a 3cm rise happens
# while still ramping
TILT_RECOVER_EASE_S = 0.4
# (s) the gripper streams its angle with every sensor update, so anything older than a
# handful of those means the stream has stopped and the last angle says nothing about now.
TILT_MAX_AGE_S = 0.25

# (s) time constant of the filter on the target's room position, at about one pendulum
# period. The gripper hangs on half a meter of pole and swings, so a per-frame prediction
# is a picture of where the target was from wherever the lens happened to be at that
# instant; anything faster than this steers at the swing rather than at the object.
TARGET_EMA_S = 1.0
# (m) a jump further than this is a different object, not swing. Slewing across the gap
# would spend seconds pointing at the floor between the two, so the filter re-seeds.
TARGET_EMA_RESET_M = 0.5

# (m, s) how little the gantry may move, for how long, before an approach calls itself
# stuck. The threshold sits well above the position estimate's noise and well below what
# even the slowest part of a descent covers in this time, so it means "not moving" rather
# than "moving slowly".
STUCK_DISTANCE_M = 0.05
STUCK_TIMEOUT_S = 5.0

# Pass as max_wander_m to use the wander limit of the current grasp profile. The other
# values a caller can pass are a limit in meters, or None for no limit.
PROFILE_WANDER = 'profile'
# (s) how long the target may sit outside a grasp's wander limit before the grasp gives up.
# The filtered target still jitters with the swing, so one frame past the edge means little.
WANDER_GIVE_UP_S = 1.0
WANDER_REASON = 'target beyond the wander limit'

APPROACH_TIMEOUT_S = 30.0
PRESSURE_SENSE_WAIT = 6.0  # (s) how long a close may spend looking for a grip
NUM_ATTEMPTS = 3            # tries per call, unless a caller says otherwise
LOOP_DELAY = 0.03           # (s) added to inference time; the loop runs at what that allows
WATCH_LOG_S = 2.0           # (s) how often the debugging modes print

# ---------------------------------------------------------------------------
# Fingers
# ---------------------------------------------------------------------------
# Normalized finger speed (mine_teleop.FINGER_SPEED_FULL_SCALE) to the robot's units.
FINGER_SPEED_FULL_SCALE = 90.0
# (deg) the open end of the finger range, wider than OPEN
FULLY_OPEN = -90
# Consecutive frames of the model asking to close it takes to stop the gantry, so one
# noisy frame cannot end an approach.
CLOSE_CONFIRM_FRAMES = 60

# It replaces a per-frame rate with a decision and a target: hold still until the model
# says the close should have begun, then close at one speed until the grip is carrying
# the force the model expects this object to need. A rate label is a teleoperator's thumb
# and is different on every frame of the same situation; when to start and how hard to
# finish are properties of the object, which is what makes them worth predicting.
CLOSE_PROB_THRESHOLD = 0.45
# (s) how long the close takes to reach the profile's close_speed. The ramp is not
# politeness: a step to full speed puts a jolt through half a meter of hanging pole at the
# moment the jaws are arriving at the object.
CLOSE_RAMP_S = 0.3
# (sensor units) how close the commanded force has to get to the predicted one before the
# close stops pushing. The gripper turns finger speed into a force ramp once it feels
# contact, so this is the point where the ask has reached what the model expects to need.
CLOSE_PRESSURE_TOLERANCE = 0.01

# What it takes to call the object held, and so to lift.
#
# The pressure half is a ratio, not a level: the gripper turns a finger speed into a force
# ramp once it feels contact, so target_force is what the grip *asked* for and
# filtered_force is what it got. Those matching is the difference between a grip that is
# loaded and one still closing on air, and a ratio says that at whatever force this
# particular object wants, where a fixed level has to be set for the softest thing that
# will ever be picked up.
#
# The minimum on the commanded side is what keeps the ratio meaningful: with nothing asked
# for, nothing achieved satisfies any ratio. During teleop carries the median commanded
# force is 0.11 and 41% of frames ask for nothing at all.
HOLD_FORCE_FRACTION = 0.8
HOLD_FORCE_MIN_COMMANDED = 0.02
# Always hold this much more than the model wants
HOLD_FORCE_EXTRA = 0.05
#
# The second way to be loaded needs no reference to what was commanded: a felt force this
# high that has stopped moving is something solid between the pads. The force loop does
# not always converge on its setpoint - a thin or compliant object can leave it short
# indefinitely - and a grip that has settled at a real force is held, however far under
# the setpoint it came to rest.
HOLD_FORCE_MIN_FELT = 0.15
HOLD_FORCE_SETTLE_S = 0.5
# Peak-to-peak the felt force may wander over that window and still count as still.
HOLD_FORCE_SETTLE_BAND = 0.02
# Below this many samples in the window there is nothing to judge stillness from.
HOLD_FORCE_SETTLE_MIN_SAMPLES = 5
# And the model's own opinion, which is the half that can tell a loaded grip on an object
# from a loaded grip on a finger, a carpet edge or the floor.
HOLD_PROB_THRESHOLD = 0.5
# (m/s, s) a close that never loaded the grip gets a short lift before it is given up on,
# judged by the holding head over the last part of the rise. A thin item leaves the fingers
# shut at the stop with no force to read, and lifting is the one test that settles it.
TEST_LIFT_SPEED = 0.05
TEST_LIFT_S = 1.0
TEST_LIFT_JUDGE_S = 0.5
# (s) how long to wait at the top for a grip force the rise disturbed to settle again
TEST_LIFT_SETTLE_WAIT_S = 3.0
# (deg) fingers this close to CLOSED are at the stop: the force loop has no travel left to
# act with, so a moving force there is the object shifting and waiting will not change it.
# Shut fingers report 88-89.6 deg in recordings, never CLOSED itself.
FINGERS_SHUT_MARGIN_DEG = 2.0

# ---------------------------------------------------------------------------
# Wrist
# ---------------------------------------------------------------------------
WRIST_GAIN = 0.5            # fraction of the predicted angle commanded per pass
WRIST_MAX_STEP_DEG = 20.0
# (von Mises kappa) how sure the axis head has to be before the wrist acts on it. Below
# this the head has no real opinion about orientation and its decoded angle is a hedge.
WRIST_MIN_KAPPA = 1.5
WRIST_LOCK_RANGE_M = 0.08   # (m) stop turning the wrist this close in
# (seconds) how far a wrist record may be from a frame's capture time and still describe
# where the wrist was when that frame was taken.
# take this with a grain of salt, video latency estimates aren't even accurate to 0.1s
WRIST_ANCHOR_MAX_AGE_S = 0.4
# The wrist's command range, in degrees from the servo's zero: three revolutions with
# neutral in the middle. gripper_arp_server.setWrist *clamps* to this, silently, so a
# setpoint past the end does not turn the wrist a little way and stop - it stops the wrist
# entirely, and every later correction clamps to the same place.
WRIST_RANGE_DEG = (0.0, 1080.0)
WRIST_NEUTRAL_DEG = 540.0
# (degrees) how far from each end to stay when there is a choice. A setpoint sitting on
# the limit has no room for the next correction in one of its two directions.
WRIST_LIMIT_MARGIN_DEG = 20.0
# How much a degree away from neutral costs, against a degree of travel, when choosing
# between equivalent setpoints. Small: it should decide a near-tie and bias a long run
# back toward the middle, not spend a half turn chasing the center.
WRIST_NEUTRAL_PULL = 0.25
# (s) time constant of the filter on the wrist goal. The axis head's angle wanders from
# frame to frame, and acting on each one set the wrist hunting at about 2 Hz; this is
# long enough to average that out and short enough to still follow a real turn.
WRIST_EMA_S = 0.2

# ---------------------------------------------------------------------------
# Scoring runs
# ---------------------------------------------------------------------------
# How many times a scoring run will redraw a reposition that landed outside the work area
# before giving up on the hop and staying where it is.
REPOSITION_DRAW_TRIES = 20


def choose_wrist_setpoint(goal_deg, wrist_now, neutral=WRIST_NEUTRAL_DEG,
                          limits=WRIST_RANGE_DEG, margin=WRIST_LIMIT_MARGIN_DEG,
                          neutral_pull=WRIST_NEUTRAL_PULL):
    """A reachable wrist angle that puts the jaws on the same line as `goal_deg`.

    A two finger grasp axis is pi-periodic - the jaws close along the same line at X and
    at X+180 - so every target has several equivalent wrist angles, 180 degrees apart,
    and the wrist's three revolutions hold about six of them. That is what makes the
    limits survivable: a goal off the end of the range is still reachable by turning
    around and coming at it the other way.

    Which one to take is a trade between two costs. Travel is the obvious one. The other
    is distance from neutral, because a wrist parked near a limit has nowhere to go the
    next time a correction points that way, and because the cable twists. Weighting them
    together means a near-tie goes to the middle of the range while a clear winner on
    travel still wins - `neutral_pull` sets where that line falls.

    Candidates within `margin` of either limit are dropped when anything else is
    available, so the choice leaves room for the next correction to be acted on rather
    than clamped away.
    """
    low, high = limits
    base = goal_deg + round((wrist_now - goal_deg) / 180.0) * 180.0
    candidates = [base + 180.0 * k for k in range(-8, 9)]
    reachable = [c for c in candidates if low <= c <= high]
    if not reachable:
        return clamp(goal_deg, low, high)
    roomy = [c for c in reachable if low + margin <= c <= high - margin]
    return min(roomy or reachable,
               key=lambda c: abs(c - wrist_now) + neutral_pull * abs(c - neutral))


@dataclass(frozen=True)
class GraspProfile:
    """The constants that set a grasp's pace. Chosen with the 'grab-profile' debug command."""
    # Descent speed is a function of how far there is left to fall, rather than one number
    # for the whole approach. A constant slow enough to be safe at the bottom spends the
    # whole descent being slow where nothing is at stake, and one fast enough to be quick
    # at the top arrives at the object still moving.
    descent_end_range_m: float  # (m) range at which the speed asked for reaches zero
    descent_gain: float         # (1/s) speed asked for per meter of range above that
    descent_speed_max: float    # (m/s) cap while there is plenty of room below
    descent_speed_min: float    # (m/s) floor, or the last centimeters never arrive
    lateral_gain: float         # (1/s) fraction of the remaining offset commanded per second
    # (multiple of the centering tolerance) the error at which descent has tapered to a
    # stop. Inside the tolerance it runs at full speed, and between the two it falls off
    # linearly, so a target wobbling across the tolerance slows the descent rather than
    # stopping and restarting it. None stops the descent outright outside the tolerance.
    center_taper_end: float | None
    # (m) how far a grasp's gantry may wander horizontally from where it started, unless
    # the caller asks for another limit
    max_wander_m: float
    close_speed: float          # (normalized finger speed) how fast the close runs
    # After a successful grasp, the lift goes slowly at first, until the fingers are clear
    # of the floor and the pole is vertical, which keeps unwanted swinging to a minimum.
    lift_slow_speed: float      # (m/s)
    lift_slow_s: float
    # and then all at once
    lift_fast_speed: float      # (m/s)
    lift_fast_s: float


DEFAULT_GRASP_PROFILE = 'default'
GRASP_PROFILES = {
    # Speed proportional to the range still to close makes the approach exponential: fast
    # while there is room, self-limiting as the floor comes up, and no braking phase to tune.
    #
    #   range   0.60  0.40  0.20  0.15  0.10  0.06
    #   m/s     0.12  0.12  0.12  0.08  0.05  0.03
    DEFAULT_GRASP_PROFILE: GraspProfile(
        descent_end_range_m=RANGE_ITEM,
        descent_gain=0.35,
        descent_speed_max=0.20,
        descent_speed_min=0.07,
        lateral_gain=0.9,
        center_taper_end=None,
        max_wander_m=0.5,
        close_speed=0.45,
        lift_slow_speed=0.05,
        lift_slow_s=1.0,
        lift_fast_speed=0.15,
        lift_fast_s=2.0,
    ),
    # Runs at the cap while there is room, brakes hard on a ramp ending at 18cm, and covers
    # the last stretch at the floor speed, where the model needs time to correct.
    #
    #   range   0.60  0.30  0.26  0.22  0.19  0.10
    #   m/s     0.30  0.30  0.28  0.14  0.035 0.035
    'fast': GraspProfile(
        descent_end_range_m=0.18,
        descent_gain=3.5,
        descent_speed_max=0.30,
        descent_speed_min=0.035,
        lateral_gain=0.95,
        center_taper_end=3.0,
        max_wander_m=1.0,
        close_speed=1.1,
        lift_slow_speed=0.07,
        lift_slow_s=0.5,
        lift_fast_speed=0.2,
        lift_fast_s=1.0,
    ),
}


def limit_wander(lateral, error_xy, here_xy, origin_xy, limit_m, tolerance_m):
    """Keep a lateral velocity from carrying the gantry further than limit_m from origin_xy.

    Returns (lateral, target_beyond). At the edge of the circle the outward part of the
    command is dropped and the part along the edge kept, so a target just inside can still
    be reached. target_beyond says the target itself lies outside the circle by more than
    the centering tolerance: no amount of steering inside it will get the jaws over that.
    """
    here = np.asarray(here_xy, dtype=float) - np.asarray(origin_xy, dtype=float)
    target_beyond = float(np.linalg.norm(here + error_xy)) > limit_m + tolerance_m
    dist = float(np.linalg.norm(here))
    if dist >= limit_m and dist > 0:
        outward = here / dist
        radial = float(np.dot(lateral, outward))
        if radial > 0:
            lateral = lateral - radial * outward
    return lateral, target_beyond


def centered_fraction(error_m, tolerance_m, taper_end):
    """The fraction of the descent speed to use at this centering error, from 0 to 1.
    taper_end is GraspProfile.center_taper_end."""
    if taper_end is None:
        return 1.0 if error_m < tolerance_m else 0.0
    taper_width = (taper_end - 1.0) * tolerance_m
    return clamp((taper_end * tolerance_m - error_m) / taper_width, 0.0, 1.0)


class TargetFilter:
    """The target's room position, smoothed over about one swing period.

    The gripper swings on its pole, so the target position predicted from each frame
    jumps around, and steering straight at it would chase the swing. Smoothing the
    gripper-to-target offset doesn't work either: the offset changes as the gantry moves,
    so averaging old offsets makes the loop lag behind its own motion.

    This class keeps an exponential moving average of the target's position in room
    coordinates, which stays still while the gantry moves. Each call returns the offset
    from the current jaw position to that averaged point. The averaging weight comes from
    the actual time since the last call, not a fixed per-frame value, so the smoothing
    time (TARGET_EMA_S) is the same however fast the loop runs. A jump of more than
    TARGET_EMA_RESET_M is treated as a different object, and the average restarts there.
    """

    def __init__(self, tau_s=TARGET_EMA_S, reset_m=TARGET_EMA_RESET_M):
        self.tau_s = tau_s
        self.reset_m = reset_m
        self.reset()

    def reset(self):
        """Forget the run so far. Every attempt starts over: where the last one was
        pointing is not evidence about this one."""
        self.point = None
        self.at = None

    def error(self, prediction):
        """The lateral error to close, in room axes, from this frame's prediction."""
        now = time.time()
        target = prediction['point_room']
        # this frame's *jaw* position in the room, not the lens: driving the lens over the
        # object leaves it 2.7cm past the fingers, which is where this loop used to stop
        jaws = target - prediction['jaw_offset']

        if (self.point is None or self.at is None
                or np.linalg.norm(target - self.point) > self.reset_m):
            self.point = target
        else:
            alpha = 1.0 - float(np.exp(-(now - self.at) / self.tau_s))
            self.point = self.point + alpha * (target - self.point)
        self.at = now
        return (self.point - jaws)[:2]


class WristFilter:
    """The wrist goal, as an absolute angle, smoothed over time.

    Like TargetFilter it filters the thing that holds still - the absolute angle the jaws
    should end up at - rather than the per-frame error, which changes as the wrist turns.
    The goal is pi-periodic, so each new sample is first moved by a multiple of 180
    degrees to the equivalent nearest the running value; otherwise two readings of the
    same line either side of the wrap would average to the perpendicular.
    """

    def __init__(self, tau_s=WRIST_EMA_S):
        self.tau_s = tau_s
        self.reset()

    def reset(self):
        self.goal = None
        self.at = None

    def update(self, goal_deg):
        now = time.time()
        if self.goal is None or self.at is None:
            self.goal = goal_deg
        else:
            goal_deg = goal_deg + round((self.goal - goal_deg) / 180.0) * 180.0
            alpha = 1.0 - float(np.exp(-(now - self.at) / self.tau_s))
            self.goal = self.goal + alpha * (goal_deg - self.goal)
        self.at = now
        return self.goal


class VisualServo:
    """Runs the visual servoing model against a robot, in one of SERVO_MODES.

    Constructed with the observer, whose gripper client, datastore, position estimate and
    motion primitives it drives. Holds the checkpoint and the grasp profile, and nothing else.
    """

    def __init__(self, observer):
        self.ob = observer
        self.model = None
        # How the last grasp ended: dict(held, reason, evidence, attempts), or None before one
        self.last_grasp = None
        # Not saved: every run of the observer starts on the default.
        self.profile_name = DEFAULT_GRASP_PROFILE
        self.profile = GRASP_PROFILES[DEFAULT_GRASP_PROFILE]
        self.filter = TargetFilter()
        self.wrist_filter = WristFilter()
        # Where the staged finger program has got to. Reset per attempt: a close that
        # began on the last one says nothing about this one.
        self.close_started_at = None
        self.close_arrived = False
        # (time, lateral offset in meters or None when no target is confidently seen) from
        # the newest pass of the centering loop
        self.center_offset = None
        # (time, prediction) of the newest frame the model was run on, in any mode
        self.last_prediction = None

    def set_profile(self, name):
        """Switch to one of GRASP_PROFILES. A grasp already running picks it up as it goes,
        apart from the wander limit, which is fixed when the grasp starts."""
        self.profile = GRASP_PROFILES[name]
        self.profile_name = name

    def reset_close(self):
        self.close_started_at = None
        self.close_arrived = False

    # -- model ------------------------------------------------------------

    async def ensure_model(self):
        """Load the checkpoint if it is not loaded. True if there is one to run."""
        if self.model is None:
            await self.load_model()
        return self.model is not None

    async def load_model(self):
        """Load the visual servoing checkpoint onto the eval device, or leave it None.

        Everything happens in the worker thread, including `import torch` and the hub
        lookup. Both are slow enough to matter: the first torch import is most of a
        second, and a download is however long the network takes, and on the event loop
        thread either one stalls the whole robot - the telemetry, the position estimator
        and every other motion task - for exactly that long.

        Nothing here raises. A model that will not load is a robot that cannot use this
        grasping routine, which is a thing to report and decline over, not a traceback out
        of whatever motion task happened to ask for it first.
        """
        def load_sync():
            from nf_robot.ml.visual_servoing import servo

            device = self.ob.torch_device()
            if device == "cpu":
                return None, device, (
                    "The visual servoing grasp cannot be used without some kind of hardware "
                    "acceleration. Loading was aborted because the torch device is CPU.")

            model, checkpoint = servo.load_model(
                device, local_models=self.ob.local_models,
                revision=pinned_revision(servo.SERVO_MODEL_REPOID))
            logger.info(f"Visual servoing model ready: epoch {checkpoint.get('epoch')}, "
                        f"input {tuple(checkpoint['image_size'])}, "
                        f"metrics {checkpoint.get('metrics')}")
            return model, device, None

        self.model = None
        # A grasp is what asked for this, so the wait happens mid-motion with no other
        # explanation on screen; the bar is on a timer because load_sync reports nothing.
        # It ends quietly - the failure paths below raise their own popups, which say far
        # more than a completion notice would.
        async with FakeProgress(
            self.ob.send_ui,
            name="Visual Servoing Model",
            current_action="Loading visual servoing model...",
            done_action="Visual servoing model ready",
            failed_action="Could not load the visual servoing model",
            expected_s=5.0,
            interval_s=0.2,
            suppress_completion_popup=True,
        ) as progress:
            try:
                model, device, refusal = await asyncio.to_thread(load_sync)
            except Exception as e:
                logger.error(f'Could not load the visual servoing model: {e!r}')
                self.ob.send_ui(pop_message=telemetry.Popup(message=self._load_failure_message(e)))
                progress.fail()
                return

            if refusal:
                logger.warning(refusal)
                self.ob.send_ui(pop_message=telemetry.Popup(message=refusal))
                progress.fail(refusal)
                return
            self.model = model

    def _load_failure_message(self, error):
        """What to tell a person about a checkpoint that would not load.

        The three ways this actually fails have three different answers, and a traceback
        gives none of them: the hub repo does not exist yet, the local file is not there,
        or the install is missing a package the model needs.
        """
        from nf_robot.ml.visual_servoing.servo import (
            LOCAL_MODEL_PATH, SERVO_MODEL_FILENAME, SERVO_MODEL_REPOID)

        name = type(error).__name__
        if isinstance(error, ImportError):
            return (f"The visual servoing model could not be loaded: {error}. It needs the "
                    f"'transformers' package, which is not part of the standard host "
                    f"install; add it with 'pip install transformers'.")
        if isinstance(error, FileNotFoundError) or name == 'EntryNotFoundError':
            return (f"No visual servoing checkpoint at {LOCAL_MODEL_PATH}. Train one, or drop "
                    f"a downloaded {SERVO_MODEL_FILENAME} there, or run without "
                    f"--local_models to fetch it from the hub.")
        if name == 'RevisionNotFoundError':
            return (f"The pinned visual servoing checkpoint is not on {SERVO_MODEL_REPOID} "
                    f"any more. {REVISIONS_PATH} names the commit to download; it has to "
                    f"be one that still exists in that repo.")
        if name in ('RepositoryNotFoundError', 'GatedRepoError', 'HfHubHTTPError',
                    'LocalEntryNotFoundError'):
            local = pathlib.Path(LOCAL_MODEL_PATH)
            here = (f" A local copy is sitting at {LOCAL_MODEL_PATH}; restart with "
                    f"--local_models to use it.") if local.exists() else ""
            return (f"The visual servoing model is not available from {SERVO_MODEL_REPOID} "
                    f"on huggingface ({name}). It may not be published yet.{here}")
        return (f"The visual servoing model could not be loaded ({name}: {error}). "
                f"See the log for the full traceback.")

    # -- what the model says ----------------------------------------------

    async def predict(self):
        """One prediction from the newest gripper frame, or None if there isn't one.

        Everything it reads goes to the UI as GripCamPredictions on the way out, so the
        overlay on the gripper feed shows what the loops below are acting on. Every call
        site is here, which is why the send is too.
        """
        from nf_robot.ml.visual_servoing import servo

        gripper = self.ob.gripper_client
        frame = gripper.last_output_frame
        # Read beside the frame, not later: it is what anchors the wrist setpoint to the
        # moment this picture was taken. The demux thread can be one frame ahead of the
        # streaming thread that publishes last_output_frame, which at 60fps is 16ms of
        # slack against a quarter second of video latency.
        captured_at = gripper.last_frame_cap_time
        if frame is None:
            return None
        _, finger_angle, _ = self.ob.datastore.finger.getLast()
        state = {
            'laser_rangefinder': self.ob.datastore.range_record.getLast()[1],
            'finger_angle': finger_angle,
            'target_force': gripper.last_target_force,
        }
        prediction = await asyncio.to_thread(
            servo.predict_frame, self.model, frame, state, self.ob.torch_device(),
            gripper.get_spin(), self.ob.pe.grip_pose[1])
        prediction['captured_at'] = captured_at
        self.last_prediction = (time.time(), prediction)
        self.ob.send_ui(grip_cam_preditions=telemetry.GripCamPredictions(
            # the overlay draws the arrow from the center of the frame, so it wants a
            # displacement rather than a position. uv may fall outside 0..1 - that is the
            # target being off the edge, and an arrow leaving the frame is the right
            # picture of it.
            move_x=float(prediction['uv'][0] - 0.5),
            move_y=float(prediction['uv'][1] - 0.5),
            prob_target_in_view=prediction['present'],
            prob_holding=prediction['holding'],
            # the bar is drawn along (cos, sin) of this in image axes, which is the
            # convention the mined labels and their previews already use; folded into
            # [0, pi) because the grasp axis is pi-periodic and the field says so.
            grip_angle=float(prediction['grasp_axis_rad'] % np.pi),
        ))
        return prediction

    # -- what the robot does about it --------------------------------------

    @staticmethod
    def target_found(prediction):
        """Whether this frame's answer is worth steering at.

        Both heads have to agree: something graspable is in view, and the position head
        put real mass on one cell rather than spreading it over the canvas.
        """
        return (prediction['present'] >= PRESENT_THRESHOLD
                and prediction.get('score', 1.0) >= SCORE_THRESHOLD)

    async def drive_fingers(self, prediction):
        """Hold, close to the predicted grip force, then stop and let the loop wait for load.

        Returns the normalized finger speed sent.
        """
        now = time.time()
        commanded = float(self.ob.gripper_client.last_target_force)
        target = prediction['grasp_pressure'] + HOLD_FORCE_EXTRA

        if self.close_arrived:
            # Terminal: hold the force already commanded. Sending zero speed is what does
            # that - the firmware only changes desired_force while a speed is commanded,
            # so zero means "stay here", not "let go".
            await self.ob.gripper_client.send_commands({'set_finger_speed': 0.0})
            return 0.0

        if self.close_started_at is None:
            if prediction['close'] < CLOSE_PROB_THRESHOLD:
                await self.ob.gripper_client.send_commands({'set_finger_speed': 0.0})
                return 0.0
            self.close_started_at = now
            logger.info(f"Close head says go ({prediction['close']:.2f}); closing to "
                        f"{target:.3f} of grip force")

        # commanded > 0 is the gripper saying it is in force mode, which is to say the
        # fingers are on the object rather than still traveling toward it
        if commanded > 0.0 and commanded >= target - CLOSE_PRESSURE_TOLERANCE:
            self.close_arrived = True
            logger.info(f'Commanded force {commanded:.3f} reached the predicted '
                        f'{target:.3f}; holding there and waiting for the grip to load')
            await self.ob.gripper_client.send_commands({'set_finger_speed': 0.0})
            return 0.0

        ramp = min(1.0, (now - self.close_started_at) / CLOSE_RAMP_S) if CLOSE_RAMP_S else 1.0
        speed = self.profile.close_speed * ramp
        await self.ob.gripper_client.send_commands(
            {'set_finger_speed': speed * FINGER_SPEED_FULL_SCALE})
        return speed

    def wants_to_close(self, prediction):
        """Whether the model is asking for the fingers to close on this frame."""
        return prediction['close'] > CLOSE_PROB_THRESHOLD

    async def servo_wrist(self, prediction):
        """Turn the wrist toward the grasp axis predicted by the model.

        The command is an absolute setpoint measured from where the wrist was **when the
        frame was captured**, not an increment on where it is now.

        The gripper camera runs about a quarter of a second behind, so a
        prediction is an angle relative to a wrist position from a quarter second ago,
        while the wrist telemetry is more current. Compensation for this latency prevents
        wrist wobble/oscillation.

        Frame capture times and grip sensor record timestamps are both in the gripper's clock.
        so it crosses no clock boundary.

        The axis head is trained as a von Mises likelihood.
        This is a method for describing a predicted angle that is more suitable for learning. 
        
        A von Mises distribution is the circular version of a normal distribution: a peak at
        one angle, with a concentration (kappa) setting how sharp it is, and it wraps around so
        that angles either side of ±180° count as close together. The head outputs a 2D vector:
        its direction is the angle and its length is kappa, i.e. how sure the model is.

        Returns True if the wrist was actually commanded, so a caller can say which.
        """
        if prediction['axis_concentration'] < WRIST_MIN_KAPPA:
            return False
        captured_at = prediction.get('captured_at')
        if captured_at is None:
            return False
        record = self.ob.datastore.winch_line_record.getClosest(captured_at)
        if abs(record[0] - captured_at) > WRIST_ANCHOR_MAX_AGE_S:
            logger.debug(f'No wrist telemetry within {WRIST_ANCHOR_MAX_AGE_S}s of the frame '
                         f'({record[0] - captured_at:+.2f}s off); leaving the wrist alone')
            return False
        wrist_at_capture = record[1]
        offset = clamp(np.degrees(prediction['grasp_axis_rad']) * WRIST_GAIN,
                       -WRIST_MAX_STEP_DEG, WRIST_MAX_STEP_DEG)
        # Not the raw sum: the wrist has three revolutions of travel and the server clamps
        # anything past them, so an approach that has walked toward a limit would otherwise
        # go quiet, every correction clamping to the angle it already holds.
        goal = self.wrist_filter.update(wrist_at_capture + offset)
        goal = choose_wrist_setpoint(goal, wrist_at_capture)
        await self.ob.gripper_client.send_commands({'set_wrist_angle': goal})
        return True

    def descent_speed(self, range_to_target, lateral_speed):
        """How fast to descend right now, in m/s, from the range and what the lateral
        correction is already spending.

        The speed is proportional to the range left above the grasp profile's
        descent_end_range_m, so the descent slows itself as the floor comes up rather than
        braking on a schedule.

        The headroom term keeps the cap from eating the lateral correction when it is near
        the machine's limit. move_direction_speed enforces the limit by scaling the *whole*
        velocity vector, so a descent asked for beyond it does not simply get shortened -
        it shrinks the lateral correction summed with it in the same proportion, and the
        loop stops steering exactly when it is moving fastest.
        """
        p = self.profile
        speed = p.descent_gain * max(0.0, range_to_target - p.descent_end_range_m)
        headroom = float(np.sqrt(max(0.0, self.ob.speed_limit() ** 2 - lateral_speed ** 2)))
        return clamp(min(speed, headroom), p.descent_speed_min, p.descent_speed_max)

    # -- whether we have it -------------------------------------------------

    def force_settled(self):
        """Whether the felt force has held still lately, and the spread it held within.

        Peak-to-peak over the window rather than a slope: the value arrives already
        low-passed from the gripper, so what is left to catch is drift, and a band catches
        drift in either direction. The window is measured against host time the way the
        rangefinder's staleness check is, which means a gripper that stopped sending
        empties the window and reads as unsettled rather than as a perfectly steady force.
        Spread is None when there was not enough to judge.
        """
        recent = self.ob.datastore.finger.deepCopy(cutoff=time.time() - HOLD_FORCE_SETTLE_S)
        if len(recent) < HOLD_FORCE_SETTLE_MIN_SAMPLES:
            return False, None
        spread = float(recent[:, 2].max() - recent[:, 2].min())
        return spread <= HOLD_FORCE_SETTLE_BAND, spread

    def grip_loaded(self):
        """Whether the grip is carrying a load, by either of two independent tests.

        It is loaded if it is carrying the force it asked for (a ratio against the
        commanded force), or if it has simply come to rest at a real force, whatever was
        asked for. Either is enough: the first cannot fire when little or nothing was
        commanded, and the second cannot fire while the force is still moving.
        """
        commanded = float(self.ob.gripper_client.last_target_force)
        felt = float(self.ob.datastore.finger.getLast()[2])
        ratio = felt / commanded if commanded > 0 else 0.0

        tracking = (commanded >= HOLD_FORCE_MIN_COMMANDED
                    and ratio >= HOLD_FORCE_FRACTION)
        settled, spread = self.force_settled()
        resting = felt >= HOLD_FORCE_MIN_FELT and settled and commanded > HOLD_FORCE_MIN_COMMANDED
        return tracking or resting, commanded, felt, ratio, spread

    def holding_now(self, prediction):
        """This routine's own answer to "we have it, go up", and its evidence. A grip it
        cannot confirm, such as paper with no force to feel, gets _test_lift instead."""
        loaded, commanded, felt, ratio, spread = self.grip_loaded()
        probability = prediction['holding'] if prediction is not None else 0.0
        steadiness = 'too few samples' if spread is None else f'{spread:.3f}'
        evidence = (f'felt {felt:.3f} of {commanded:.3f} commanded ({ratio:.0%}, needs '
                    f'{HOLD_FORCE_FRACTION:.0%}), spread {steadiness} over {HOLD_FORCE_SETTLE_S}s '
                    f'(needs <{HOLD_FORCE_SETTLE_BAND:.3f} at felt >{HOLD_FORCE_MIN_FELT:.2f}), '
                    f'holding head {probability:.2f}')

        # The close has a defined end, and nothing before it counts as holding.
        if not self.close_arrived:
            return False, evidence + ', close still running'

        return loaded and probability > HOLD_PROB_THRESHOLD, evidence

    # -- the modes ---------------------------------------------------------

    async def run(self, mode=SERVO_MODE_GRASP, attempts=None, max_wander_m=PROFILE_WANDER):
        """Run one of SERVO_MODES. True only if a grasp ended with the object held.

        `attempts` overrides how many tries a grasp gets before it reports failure.
        `max_wander_m` keeps a grasp's gantry within that horizontal distance of where it
        started, for grasping beside things that must not be touched; a target beyond it is
        given up on rather than chased. None lets it wander anywhere, and PROFILE_WANDER
        takes the limit from the current grasp profile.

        The debugging modes run until the motion task is cancelled and return False, since
        nothing was grasped.
        """
        if mode not in SERVO_MODES:
            raise ValueError(f"unknown visual servo mode {mode!r}; expected one of {SERVO_MODES}")
        if self.model is None:
            logger.warning('No visual servoing model loaded; cannot run')
            return False
        try:
            if mode in (SERVO_MODE_OBSERVE, SERVO_MODE_CENTER):
                return await self._watch(steering=mode == SERVO_MODE_CENTER)
            if max_wander_m == PROFILE_WANDER:
                max_wander_m = self.profile.max_wander_m
            return await self._grasp(NUM_ATTEMPTS if attempts is None else attempts, max_wander_m)
        except asyncio.CancelledError:
            raise
        finally:
            self.ob.slow_stop_all_spools()

    async def _watch(self, steering):
        """Report what the model wants, and optionally steer sideways for it.

        A separate loop from the grasp below, so that "never descends and never touches
        the fingers" is a property of the code rather than of every branch in it: there is
        no descent and no finger command in here to reach. Both modes run until cancelled
        and judge nothing - no attempt limit, no giving up, no stopping the spools when
        the target is lost.
        """
        logger.info('Visual servo: %s. Cancel the motion task to stop.',
                    'centering laterally, never descending'
                    if steering else 'watching only, commanding nothing')
        self.filter.reset()
        self.wrist_filter.reset()
        self.center_offset = None
        next_log = 0.0
        while self.ob.run_command_loop:
            prediction = await self.predict()
            if prediction is None:
                logger.debug('No frame available from gripper')
                await asyncio.sleep(LOOP_DELAY)
                continue

            error_xy = self.filter.error(prediction)
            error = float(np.linalg.norm(error_xy))
            turned = None
            if steering:
                confident = self.target_found(prediction)
                self.center_offset = (time.time(), error if confident else None)
                lateral = error_xy * self.profile.lateral_gain if confident else np.zeros(2)
                lateral_speed = float(np.linalg.norm(lateral))
                if lateral_speed > LATERAL_SPEED_MAX:
                    lateral = lateral * (LATERAL_SPEED_MAX / lateral_speed)
                # downward_bias zeroed, unlike everywhere else. The bias exists to stop a
                # lateral move drifting upward against slack lines, but here it would mean
                # a "purely lateral" command sinking a few percent of its speed every
                # pass, which over a long centering session is a descent by another name.
                await self.ob.move_direction_speed([lateral[0], lateral[1], 0.0],
                                                   downward_bias=0.0)
                turned = await self.servo_wrist(prediction)

            if time.time() > next_log:
                # the overlay carries the detail; this is just proof of life for a
                # headless run, so it is throttled well below the loop rate
                next_log = time.time() + WATCH_LOG_S
                logger.info(
                    f"servo {'center' if steering else 'watch'} "
                    f"{self._describe(prediction)} offset {np.round(error_xy, 3)}m "
                    f"({error*100:.1f}cm)"
                    + ("" if turned is None else
                       f" wrist {'turning' if turned else 'held (unsure)'}"))
            await asyncio.sleep(LOOP_DELAY)
        return False

    def _describe(self, prediction):
        """The model's answer as one line, for the logs."""
        return (f"uv {np.round(prediction['uv'], 3)} range {prediction['range_m']:.3f}m "
                f"present {prediction['present']:.2f} score {prediction.get('score', float('nan')):.2f} "
                f"holding {prediction['holding']:.2f} "
                f"finger {prediction['finger']:+.2f} "
                f"axis {np.degrees(prediction['grasp_axis_rad']):+.0f}deg "
                f"k{prediction['axis_concentration']:.1f} "
                f"lat {self.ob.gripper_client.video_latency(float('nan')):.02f}s")

    async def _grasp(self, attempts, max_wander_m=None):
        """Try to pick up whatever the model sees below, up to `attempts` times."""
        tried, held, evidence, reason = 0, False, 'no attempt made', 'no attempt made'
        self.last_grasp = None
        origin_xy = np.array(self.ob.pe.gant_pos[:2], dtype=float)
        while not held and tried < attempts and self.ob.run_command_loop:
            tried += 1
            # A retry opens all the way: whatever the last close missed, it gets the
            # widest jaws this time.
            opening = OPEN if tried == 1 else FULLY_OPEN
            logger.debug(f'Open fingers to {opening}')
            asyncio.create_task(
                self.ob.gripper_client.send_commands({'set_finger_angle': opening}))

            reason, held, evidence, asked_to_close = await self._approach(origin_xy, max_wander_m)
            self.ob.slow_stop_all_spools()
            logger.info(f'Visual servo approach ended: {reason}')

            if held:
                # The model closed the fingers while still steering, the close reached its
                # predicted force, the grip loaded and the holding head agreed. Nothing
                # left to do but lift.
                logger.info(f'Grip loaded during the approach: {evidence}')

            elif reason in ('nothing seen', 'rangefinder reading went stale'):
                # Nothing to close on: either target_found stayed false for
                # NOTHING_SEEN_TIMEOUT_S while high up (the approach climbed for a wider
                # view), or the rangefinder stopped reporting. The fingers never closed.
                continue

            elif reason == WANDER_REASON:
                # Every attempt starts from about the same place and would see the same
                # target out of reach, so this ends the grasp rather than spending a try.
                await self._recover(evidence)
                break

            elif reason == 'stuck' and not asked_to_close:
                # The gantry stopped making progress, and the model is not asking to
                # close. There's not telling why it's stuck, but often the positioning is
                # still good enough to attempt a grasp. let the model decide whether to try.
                logger.info('Stuck and the model is not asking to close; not grasping')
                continue

            else:
                # Model was driving and
                # the close head stayed over threshold for CLOSE_CONFIRM_FRAMES,
                # or the rangefinder reading inside RANGE_ITEM, 
                # or the approach timed out. Hold the gantry still and
                # let the model finish the close.
                held, evidence = await self._close_until_held()
                if not held:
                    # The close ran out of time or travel without the force tests
                    # passing: a thin item with the fingers shut and nothing to feel, or a
                    # grip still short of its setpoint. Lift a little and ask the holding
                    # head.
                    held, evidence = await self._test_lift(evidence)

            if not held:
                # Every test said empty, including the test lift if there was one. Open,
                # go back up with a random sideways hop, and spend another attempt.
                await self._recover(evidence)
                continue

            # Held, by the approach, the close, or the test lift.
            await self._lift()
            self.last_grasp = dict(held=True, reason=reason, evidence=evidence, attempts=tried)
            return True

        logger.info(f'Gave up on visual servo grasp after {tried} attempt(s): {evidence}')
        self.last_grasp = dict(held=False, reason=reason, evidence=evidence, attempts=tried)
        return False

    async def _approach(self, origin_xy=None, max_wander_m=None):
        """Fly to the object and close on it, returning why the approach ended.

        Returns (reason, held, evidence, asked_to_close). `held` is the grasp completing
        mid-flight, which is the normal way a good attempt ends: the model has the
        fingers, so the grip can be made while this loop is still steering toward it - and
        success switches off the very signal the loop would otherwise wait for, since an
        operator stops commanding squeeze once the grip is made. So the goal state is
        tested every pass rather than only after the approach ends.
        """
        self.filter.reset()
        self.wrist_filter.reset()
        self.reset_close()
        nothing_seen_since = None
        close_countdown = CLOSE_CONFIRM_FRAMES
        approach_timeout = time.time() + APPROACH_TIMEOUT_S
        reason, evidence, asked_to_close = 'approach timed out', 'no frames', False
        still_since = time.time()
        still_at = np.array(self.ob.pe.gant_pos, dtype=float)
        beyond_since = None

        while time.time() < approach_timeout and self.ob.run_command_loop:
            # Stuck: the gantry has not gone anywhere for a while. Whatever the reason - a
            # line snagged, the gripper resting on something, a descent that has run out
            # of rangefinder to close - continuing to command a velocity into it achieves
            # nothing, and the approach timeout is a long time to spend finding that out.
            if float(np.linalg.norm(self.ob.pe.gant_pos - still_at)) > STUCK_DISTANCE_M:
                still_at = np.array(self.ob.pe.gant_pos, dtype=float)
                still_since = time.time()
            elif time.time() - still_since > STUCK_TIMEOUT_S:
                return 'stuck', False, evidence, asked_to_close

            range_ts, range_to_target = self.ob.datastore.range_record.getLast()
            if time.time() - range_ts > RANGE_MAX_AGE_S:
                # the range is both an input to the model and the descent's only sense of
                # how far there is left to go; flying on a stale one is how the fingers
                # end up driven into the floor
                return 'rangefinder reading went stale', False, evidence, asked_to_close

            # Check if gripper is tilting and range is short.
            # If so we need to go up and straighten out, because we can't move laterally
            # with the fingers touching the floor.
            tilt_deg = self.ob.gripper_client.last_angle_from_vertical
            tilt_age = time.time() - self.ob.gripper_client.angle_from_vertical_ts
            if (tilt_deg is not None and tilt_age < TILT_MAX_AGE_S
                    and tilt_deg > TILT_STUCK_DEG and range_to_target < TILT_STUCK_RANGE_M
                    and not asked_to_close):
                logger.info(f'Pole leaning {tilt_deg:.0f}deg at range '
                            f'{range_to_target:.3f}m; backing off to straighten up')
                await self._straighten_up()
                # the lift is smaller than STUCK_DISTANCE_M, so the stuck detector would
                # count the settle against an approach that just moved on purpose
                still_at = np.array(self.ob.pe.gant_pos, dtype=float)
                still_since = time.time()
                continue

            if range_to_target < RANGE_ITEM:
                gripper_height = self.ob.pe.grip_pose[1][2]
                return (f'reached target at height {gripper_height:.3f}m '
                        f'range {range_to_target:.3f}m'), False, evidence, asked_to_close

            prediction = await self.predict()
            if prediction is None:
                logger.debug('No frame available from gripper')
                await asyncio.sleep(LOOP_DELAY)
                continue

            if not self.target_found(prediction) and range_to_target > COMMIT_RANGE_M:
                # High up and unsure anything graspable is down there. Climb rather than
                # chase whatever the position head picked out of an empty floor - every
                # other head is conditional on this one - since backing off widens the view
                # and is the move most likely to bring the object into it. Re-commanded
                # every pass, because an input velocity that stops being refreshed expires.
                if nothing_seen_since is None:
                    nothing_seen_since = time.time()
                if time.time() - nothing_seen_since > NOTHING_SEEN_TIMEOUT_S:
                    return 'nothing seen', False, evidence, asked_to_close
                await self.ob.move_direction_speed([0.0, 0.0, NOTHING_SEEN_RISE_SPEED])
                await asyncio.sleep(LOOP_DELAY)
                continue
            nothing_seen_since = None

            # horizontal part of the offset from the jaws to the target, in the room
            # frame: exactly the error that must go to zero for the jaws to be over it,
            # filtered over a swing period so the descent steers at the object rather
            # than at the pendulum
            error_xy = self.filter.error(prediction)
            error = float(np.linalg.norm(error_xy))
            tolerance = max(CENTER_TOL_MIN_M, CENTER_TOL_FRACTION * range_to_target)

            lateral = error_xy * self.profile.lateral_gain
            lateral_speed = float(np.linalg.norm(lateral))
            if lateral_speed > LATERAL_SPEED_MAX:
                lateral = lateral * (LATERAL_SPEED_MAX / lateral_speed)
                lateral_speed = LATERAL_SPEED_MAX
            if max_wander_m is not None:
                lateral, beyond = limit_wander(lateral, error_xy, self.ob.pe.gant_pos[:2],
                                               origin_xy, max_wander_m, tolerance)
                lateral_speed = float(np.linalg.norm(lateral))
                if not beyond:
                    beyond_since = None
                elif beyond_since is None:
                    beyond_since = time.time()
                elif time.time() - beyond_since > WANDER_GIVE_UP_S:
                    return WANDER_REASON, False, evidence, asked_to_close
            descent = (self.descent_speed(range_to_target, lateral_speed)
                       * centered_fraction(error, tolerance, self.profile.center_taper_end))
            await self.ob.move_direction_speed([lateral[0], lateral[1], -descent])

            if range_to_target > WRIST_LOCK_RANGE_M:
                await self.servo_wrist(prediction)

            last_finger = await self.drive_fingers(prediction)
            asked_to_close = self.wants_to_close(prediction)

            held, evidence = self.holding_now(prediction)
            if held:
                return 'grip loaded', True, evidence, asked_to_close

            # The close threshold's remaining job is to stop the gantry: once the model is
            # closing, driving on is how the object gets pushed out of the jaws.
            if asked_to_close:
                close_countdown -= 1
                if close_countdown <= 0:
                    return 'model asked to close', False, evidence, asked_to_close
            else:
                close_countdown = CLOSE_CONFIRM_FRAMES

            await asyncio.sleep(LOOP_DELAY)

        return reason, False, evidence, asked_to_close

    async def _straighten_up(self):
        """Lift clear of whatever the fingers are planted on and let the pole hang again.

        The lift eases in: a step change in line speed against a propped pole is itself a
        shove, and the swing it starts is what the settle below would then have to wait out.
        """
        risen, started = 0.0, time.time()
        while risen < TILT_RECOVER_RISE_M:
            speed = NOTHING_SEEN_RISE_SPEED * min(
                1.0, (time.time() - started) / TILT_RECOVER_EASE_S)
            await self.ob.move_direction_speed([0.0, 0.0, speed])
            await asyncio.sleep(LOOP_DELAY)
            # the ramp is driven by elapsed time, so the climb always reaches full speed
            # and this distance always converges
            risen += speed * LOOP_DELAY
        self.ob.slow_stop_all_spools()
        # swing cancellation works the spools from the gripper's IMU, so settling is a wait
        await asyncio.sleep(TILT_RECOVER_SETTLE_S)

    async def _close_until_held(self):
        """Hold the gantry still, let the model work the fingers, and wait for a grip.

        Reached when the approach ended without the grip already being made - the model
        stopped short of it, or the descent ran out of range first. The gantry is stopped
        by the caller, so the only thing moving here is the fingers, and the only thing
        moving them is the model: these frames, jaws around the object and filling the
        view, are exactly the ones its finger label was mined from.
        """
        logger.info('Close gripper')
        end_time = time.time() + PRESSURE_SENSE_WAIT
        held, evidence = False, 'no frames'
        angle = self.ob.datastore.finger.getLast()[1]
        while time.time() < end_time and angle < CLOSED - FINGERS_SHUT_MARGIN_DEG:
            prediction = await self.predict()
            if prediction is not None:
                await self.drive_fingers(prediction)
            held, evidence = self.holding_now(prediction)
            if held:
                break
            await asyncio.sleep(LOOP_DELAY)
            angle = self.ob.datastore.finger.getLast()[1]
        # finger speed commands expire after 200ms, so this is only tidiness - but it
        # keeps a failed close from leaving one more command in flight behind it
        await self.ob.gripper_client.send_commands({'set_finger_speed': 0})
        logger.info(f'Close ended {"held" if held else "empty"}: {evidence}, '
                    f'finger angle {angle:.1f}')
        return held, evidence

    async def _test_lift(self, evidence):
        """Rise a little with the fingers as they are and let the holding head decide if
        the grasp succeeded.

        Returns (held, evidence). Zero finger speed holds whatever the close reached, so
        the grip is unchanged on the way up. Judged on the end of the rise, by which point
        an object that was not really held has stayed on the floor or fallen away.

        The rise can shift the object in the jaws, and the force loop then works to get
        back to its setpoint. If the felt force is still moving at the top, wait there for
        it to settle and judge after that, taking a grip that loads meanwhile as held -
        unless the fingers are shut at the stop, where the loop has nothing left to do.
        """
        logger.info(f'Close did not confirm a grip ({evidence}); test lifting')
        seen = []  # (time, holding head)
        started = time.time()
        while time.time() - started < TEST_LIFT_S and self.ob.run_command_loop:
            await self.ob.move_direction_speed([0.0, 0.0, TEST_LIFT_SPEED])
            prediction = await self.predict()
            if prediction is not None:
                seen.append((time.time(), prediction['holding']))
            await asyncio.sleep(LOOP_DELAY)

        shut = self.ob.datastore.finger.getLast()[1] >= CLOSED - FINGERS_SHUT_MARGIN_DEG
        if not shut and not self.force_settled()[0]:
            logger.info('Grip force moving after the test lift; waiting for it to settle')
            self.ob.slow_stop_all_spools()
            deadline = time.time() + TEST_LIFT_SETTLE_WAIT_S
            settled_at = None
            while time.time() < deadline and self.ob.run_command_loop:
                prediction = await self.predict()
                if prediction is not None:
                    seen.append((time.time(), prediction['holding']))
                    if self.grip_loaded()[0] and prediction['holding'] > HOLD_PROB_THRESHOLD:
                        return True, (f'{evidence}, grip loaded after the test lift, holding '
                                      f'head {prediction["holding"]:.2f}')
                if settled_at is None and self.force_settled()[0]:
                    settled_at = time.time()
                if settled_at is not None and time.time() - settled_at >= TEST_LIFT_JUDGE_S:
                    break
                await asyncio.sleep(LOOP_DELAY)
            if settled_at is None:
                logger.info(f'Grip force still moving {TEST_LIFT_SETTLE_WAIT_S}s after the '
                            f'test lift; judging anyway')

        recent = [p for t, p in seen if t >= time.time() - TEST_LIFT_JUDGE_S]
        if not recent:
            return False, evidence + ', test lift saw no frames'
        probability = float(np.median(recent))
        held = probability > HOLD_PROB_THRESHOLD
        logger.info(f'Test lift {"held" if held else "empty"}: holding head {probability:.2f} '
                    f'over {len(recent)} frames')
        return held, f'{evidence}, test lift holding head {probability:.2f}'

    async def _lift(self):
        """Carry the object up and away from the floor."""
        logger.info('Successful grasp')
        p = self.profile
        # slowly at first, until the fingers are clear of the floor and the pole is
        # vertical, which keeps unwanted swinging to a minimum
        await self.ob.move_direction_speed(np.array([0, 0, p.lift_slow_speed]))
        await asyncio.sleep(p.lift_slow_s)
        # and then all at once
        await self.ob.move_direction_speed(np.array([0, 0, p.lift_fast_speed]))
        await asyncio.sleep(p.lift_fast_s)
        logger.info('Stop moving')
        self.ob.slow_stop_all_spools()

    async def _recover(self, evidence):
        """Back off after a failed attempt, into a position to try again from.

        The sideways part of the hop is deliberately random: the next attempt looks at
        whatever is below, so coming back to exactly the same place is how a routine
        retries a view that has already failed once.
        """
        logger.info(f'No hold ({evidence}); opening and going back up high enough to get '
                    f'a view of the object')
        await self.ob.move_direction_speed([0, 0, 0.06])
        await asyncio.sleep(1.0)
        asyncio.create_task(self.ob.gripper_client.send_commands({'set_finger_angle': OPEN}))
        direction = np.concatenate([np.random.uniform(-0.025, 0.025, (2)), [0.14]])
        await self.ob.move_direction_speed(direction)
        await asyncio.sleep(2.2)
        self.ob.slow_stop_all_spools()

    # -- scoring a checkpoint ----------------------------------------------

    async def score(self, settle_s=2.0, radius_m=0.4):
        """Grasp whatever is below, drop it, repeat, and keep score until cancelled.

        Each pass is one call allowed a single attempt, so a failure here is one grab that
        missed.

        Nothing re-targets between passes - the routine takes whatever is under the
        gripper - so this measures the servo loop and not the room-level targeting.

        After each drop the gantry moves to a random point within `radius_m` of where the
        run began and the wrist to a random angle within a half turn of where it is.

        It drops about a half meter up. This results in bouncing
        which further increases randomness. Don't run the test on fragile items.
        """
        origin = np.array(self.ob.pe.gant_pos, dtype=float)
        logger.info(f'servoloop starting from {np.round(origin, 3)}; repositioning within '
                    f'{radius_m}m of it after every drop')
        attempts = successes = 0
        success_time, failure_time = [], []
        started_at = time.time()

        def tally():
            rate = successes / attempts if attempts else 0.0
            line = (f'servoloop {successes}/{attempts} ({rate:.0%}) in '
                    f'{(time.time() - started_at) / 60:.1f} min')
            if success_time:
                line += f' | success {np.mean(success_time):.1f}s avg'
            if failure_time:
                line += f' | failure {np.mean(failure_time):.1f}s avg'
            return line

        try:
            while self.ob.run_command_loop:
                began = time.time()
                success = await self.run(mode=SERVO_MODE_GRASP, attempts=1)
                elapsed = time.time() - began

                attempts += 1
                if success:
                    successes += 1
                    success_time.append(elapsed)
                else:
                    failure_time.append(elapsed)
                logger.info(f'servoloop attempt {attempts}: '
                            f'{"SUCCESS" if success else "failure"} in {elapsed:.1f}s | '
                            f'{tally()}')

                if success:
                    if not await self._release_payload():
                        # Refusing to keep going beats logging failures that are really
                        # this one condition repeating: every later attempt would return
                        # False without ever moving.
                        logger.error('servoloop stopping: could not release the payload')
                        break
                    await self._reposition_near(origin, radius_m)
                    # A random wrist angle too, so the axis head sees the object at a new
                    # orientation every attempt. The grasp axis is pi-periodic, so a window
                    # 180 degrees wide already holds every orientation once - drawing from
                    # the whole range would only add long spins. The window is centered on
                    # where the wrist is and slid inward near a limit, but never so far that
                    # it stops containing the current angle, so the turn is at most 180.
                    wrist_now = self.ob.datastore.winch_line_record.getLast()[1]
                    window_low = clamp(
                        wrist_now - 90.0,
                        min(WRIST_RANGE_DEG[0] + WRIST_LIMIT_MARGIN_DEG, wrist_now),
                        max(WRIST_RANGE_DEG[1] - WRIST_LIMIT_MARGIN_DEG, wrist_now) - 180.0)
                    wrist_target = float(np.random.uniform(window_low, window_low + 180.0))
                    logger.info(f'servoloop wrist to {wrist_target:.0f} deg')
                    await self.ob.settle_wrist(wrist_target)
                # after the hop, not before it: the settle is for the swing the hop leaves
                await asyncio.sleep(settle_s)
        except asyncio.CancelledError:
            raise
        finally:
            logger.info(f'servoloop final: {tally()}')
            self.ob.slow_stop_all_spools()

    async def _release_payload(self, timeout=6.0):
        """Open the fingers and wait for the payload to be gone. True if it went.

        pe.holding is driven by finger pressure with hysteresis, so opening the hand is
        what clears it. This routine decides "held" its own way (see holding_now), but for
        letting go the shared flag is the right one to watch: it is pressure going away,
        which is exactly what a release is.
        """
        await self.ob.gripper_client.send_commands({'set_finger_angle': OPEN})
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not self.ob.pe.holding:
                return True
            await asyncio.sleep(0.1)
        logger.warning(f'Payload still registering as held {timeout}s after opening the '
                       f'fingers; the next attempt will refuse to start')
        return False

    async def _reposition_near(self, origin, radius, max_drop=0.1, timeout=30.0):
        """Fly the gantry to a random point within `radius` meters of `origin`.

        Returns the point actually flown to, or None if the draw kept landing outside the
        work area, in which case nothing moves.
        """
        origin = np.asarray(origin, dtype=float)
        for _ in range(REPOSITION_DRAW_TRIES):
            direction = np.random.normal(size=3)
            direction /= np.linalg.norm(direction) + 1e-9
            # cube root, so the samples fill the volume evenly instead of crowding the center
            offset = direction * radius * np.random.random() ** (1 / 3)
            target = origin + offset
            target[2] = max(target[2], origin[2] - max_drop)
            if self.ob.pe.point_inside_work_area(target):
                break
        else:
            logger.warning('Could not draw a reposition inside the work area; staying put')
            return None

        logger.info(f'servoloop repositioning to {np.round(target, 3)} '
                    f'({np.linalg.norm(target - origin):.2f}m from the start point)')
        try:
            # auto_altitude off: it climbs to a traversal height and back down, which is
            # the right move across a room and absurd for a hop of tens of centimeters
            await asyncio.wait_for(self.ob.seek_goal(target, auto_altitude=False), timeout)
        except asyncio.TimeoutError:
            logger.warning(f'Reposition did not arrive within {timeout}s; carrying on')
        finally:
            await self.ob.clear_goal()
        return target

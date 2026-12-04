"""
Runs Dream-1 on Stringman through Dream's "your own IK" route
(route B of https://platform.dreamlabs.ai/api-documentation/control-loop/#two-ways-to-run-your-arm).

Stringman runs as the model's right arm; see stringman_kinematics.py for the frames and the hand.

With the base model (dreamlabs/dream-1-beta), every tick sends:
    video.overhead      anchor_camera_0
    video.wrist_r       gripper_camera
    video.wrist_l       black
    state.right_eef_xyz, state.right_eef_rot6, state.right_grip (and right_gripper)   the hand
    state.right_arm     six zeros: Stringman has no joints the model knows
    state.left_*        the parked pose, grip 1
    prompt              the task, naming only the right arm
and the policy is told robot "other_embodiment", so the model answers hand poses only.

With a fine-tune of Stringman (a checkpoint "dream-1-ft:..."), the observation is the fine-tuning
body's (stringman_kinematics.FINETUNE_EMBODIMENT): the six end-effector parts, and three real
cameras, overhead (anchor_camera_0), wrist_l (anchor_camera_1) and wrist_r (gripper_camera).

Either way the reply's per_key holds 48 rows of action.right_eef_xyz, action.right_eef_rot6 and
action.right_grip: absolute TCP targets in the base frame. StringmanIK follows them with a
feed-forward + proportional controller on the measured pose, as room-frame gantry velocity, wrist
speed and finger speed (control.CombinedMove).

Nothing moves unless --live is given.

    python -m nf_robot.ml.dream_one.stringman_adapter --uri ws://localhost:4245 \
        --prompt "with the right arm, pick up the sock and put it in the hamper"
"""

import argparse
import base64
import math
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from nf_robot.ml.dream_one.stringman_kinematics import (
    BaseFrame, FINETUNE_VIDEO, FINGER_CLOSED_DEG, FINGER_OPEN_DEG, TCP_BELOW_GRIPPER_POSE_M, TCP_OFFSET,
    grip_from_finger, heading_from_rot6, parked_left, spin_for_jaw_heading, tcp_pose, wrap,
)

CONTACT_PRESSURE = 0.2     # finger_pressure above which the fingers are holding something

# --- Playback and control ---
ROW_HZ = 20                # rows played per second, as Dream's own loop plays them
FINETUNE_ROW_HZ = 30       # a fine-tune's rows are one frame apart in its 30 fps dataset
# A gap with no row played longer than this (an outage, not the hold between slow calls) ramps in again
RESUME_AFTER_S = 8.0
CAMERA_SIZE = (320, 176)   # width x height the model sees
GRIPPER_FEED, ANCHOR_0_FEED, ANCHOR_1_FEED = 0, 1, 2
STALE_FRAME_S = 0.25       # hold when a camera's newest frame is older than this

KP_POS = 1.5               # 1/s, position error to velocity
MAX_SPEED = 0.25           # m/s, cap on the commanded gantry speed
RAMP_S = 2.0               # after each new session the speed cap rises from RAMP_START_SPEED over this long
RAMP_START_SPEED = 0.05
KP_WRIST = 2.0             # 1/s, heading error to wrist speed
MAX_WRIST_DEG_S = 90.0     # the observer clamps to 120
WRIST_MIN_DEG, WRIST_MAX_DEG = 20.0, 1060.0  # stay inside the wrist's [0, 1080] travel
KP_FINGER = 3.0            # 1/s, grip error to finger speed
MAX_FINGER_DEG_S = 90.0    # the observer clamps to 90
WORKSPACE_MARGIN_M = 0.3   # keep the gripper this far inside the anchors' polygon
DEFAULT_MAX_Z = 1.0        # m, highest the gripper pose is sent (cap travel altitude)


@dataclass
class StringmanState:
    """What StringmanIK needs from telemetry."""
    gripper_pos: np.ndarray  # room frame, metres (telemetry gripper_pose.position)
    spin: float              # radians, the gripper camera's rotation relative to the room
    wrist_deg: float         # wrist angle, degrees, [0, 1080]
    finger_deg: float        # finger angle, -90 open to 90 closed
    pressure: float          # finger pressure, [0, 1]


@dataclass
class Move:
    """One command for Stringman: what control.CombinedMove carries."""
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))  # room frame, m/s
    wrist_speed: float = 0.0   # degrees per second
    finger_speed: float = 0.0  # degrees per second, positive closes


class Workspace:
    """Where the gripper may be sent: inside the line attachment polygon, between floor and max_z."""

    def __init__(self, corners_xy, z_lo, z_hi, margin=WORKSPACE_MARGIN_M):
        corners = np.asarray(corners_xy, dtype=np.float32)
        centroid = corners.mean(axis=0)
        order = np.argsort(np.arctan2(corners[:, 1] - centroid[1], corners[:, 0] - centroid[0]))
        self.polygon = corners[order].reshape(-1, 1, 2)
        self.margin = margin
        self.z_lo, self.z_hi = z_lo, z_hi

    def inside_xy(self, p):
        return cv2.pointPolygonTest(self.polygon, (float(p[0]), float(p[1])), True) >= self.margin

    @classmethod
    def from_telemetry(cls, anchor_poses, eyelets, max_z):
        """The observer's own work area: arpeggio anchors' direct-line eyelets and their indirect
        eyelets, or the four pilot anchors."""
        if eyelets:
            from nf_robot.common.pose_functions import compose_poses
            import nf_robot.common.definitions as model_constants
            corners = [compose_poses([pose, model_constants.arp_anchor_right_eyelet])[1] for pose in anchor_poses]
            corners += list(eyelets)
        else:
            corners = [position for _, position in anchor_poses]
        if len(corners) < 3:
            raise SystemExit(f"need at least 3 line attachment points for the work area, got {len(corners)}")
        # the gripper pose's lowest is where the fingertips touch the floor
        return cls(np.asarray(corners)[:, :2], TCP_BELOW_GRIPPER_POSE_M, max_z)


class StringmanIK:
    """Inverse kinematics for Stringman: a TCP target row -> a Move that drives toward it."""

    def __init__(self, frame: BaseFrame, workspace: Workspace):
        self.frame = frame
        self.workspace = workspace

    def forward(self, state: StringmanState):
        """The TCP pose in the base frame: (xyz [3], rot6 [6], grip)."""
        xyz, rot6, grip = tcp_pose(self.frame, state.gripper_pos, state.spin, state.finger_deg)
        return xyz, rot6, float(grip)

    def follow(self, state: StringmanState, xyz, rot6, grip, next_xyz=None, max_speed=MAX_SPEED):
        """The Move that drives Stringman toward one target row.

        @param state Stringman now.
        @param xyz, rot6, grip The row due now: TCP target in the base frame, and the grip.
        @param next_xyz The row after it, for the feed-forward velocity; None at the chunk's end.
        @param max_speed Cap on the gantry speed, m/s.
        """
        ws = self.workspace
        target = self.frame.to_room(xyz) - TCP_OFFSET
        if not ws.inside_xy(target):
            target[:2] = state.gripper_pos[:2]  # never aim out of the work area: hold horizontally
        target[2] = np.clip(target[2], ws.z_lo, ws.z_hi)
        velocity = KP_POS * (target - state.gripper_pos)
        if next_xyz is not None and ws.inside_xy(target):
            # the rows are absolute targets 1/ROW_HZ apart as played
            velocity += (self.frame.to_room(next_xyz) - self.frame.to_room(xyz)) * ROW_HZ
        speed = float(np.linalg.norm(velocity))
        if speed > max_speed:
            velocity *= max_speed / speed
        if (state.gripper_pos[2] <= ws.z_lo and velocity[2] < 0) or \
                (state.gripper_pos[2] >= ws.z_hi and velocity[2] > 0):
            velocity[2] = 0.0

        wrist_speed = 0.0
        heading_base = heading_from_rot6(rot6)
        if heading_base is not None:
            spin_target = spin_for_jaw_heading(heading_base + self.frame.yaw)
            # spin follows the wrist angle one for one (arp_gripper_client.get_spin)
            delta = math.degrees(wrap(spin_target - state.spin))
            goal = state.wrist_deg + delta
            if goal < WRIST_MIN_DEG:
                delta += 360.0
            elif goal > WRIST_MAX_DEG:
                delta -= 360.0
            wrist_speed = float(np.clip(KP_WRIST * delta, -MAX_WRIST_DEG_S, MAX_WRIST_DEG_S))

        # positive finger speed closes; grip error > 0 means close more
        error = float(grip_from_finger(state.finger_deg)) - float(grip)
        finger_speed = KP_FINGER * error * abs(FINGER_CLOSED_DEG - FINGER_OPEN_DEG)
        if state.pressure > CONTACT_PRESSURE and finger_speed > 0:
            # In contact the finger speed becomes the rate the grip force rises: hold it instead.
            finger_speed = 0.0
        finger_speed = float(np.clip(finger_speed, -MAX_FINGER_DEG_S, MAX_FINGER_DEG_S))
        return Move(velocity=velocity, wrist_speed=wrist_speed, finger_speed=finger_speed)


def encode_frame(rgb):
    """One camera frame as the model takes it: 320x176, JPEG quality 85, base64, no prefix."""
    small = cv2.resize(rgb, CAMERA_SIZE, interpolation=cv2.INTER_AREA)
    # Stringman's decoder gives RGB; cv2.imencode takes BGR.
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(jpeg.tobytes()).decode("ascii")


BLACK_FRAME = encode_frame(np.zeros((CAMERA_SIZE[1], CAMERA_SIZE[0], 3), np.uint8))

# camera role -> feed, per checkpoint kind; None is a black frame
_FEED_OF_VIDEO_KEY = {
    "observation.images.gripper_camera": GRIPPER_FEED,
    "observation.images.anchor_camera_0": ANCHOR_0_FEED,
    "observation.images.anchor_camera_1": ANCHOR_1_FEED,
}
BASE_ROLES = {"overhead": ANCHOR_0_FEED, "wrist_r": GRIPPER_FEED, "wrist_l": None}
FINETUNE_ROLES = {role: _FEED_OF_VIDEO_KEY[key] for role, key in FINETUNE_VIDEO.items()}


class Planner:
    """Calls get_action() on its own thread, one call at a time (Dream's control-loop pattern)."""

    def __init__(self, client, dream):
        self.client = client
        self.dream = dream
        self.thread = None
        self.result = None
        self.lock = threading.Lock()

    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def request(self):
        t_obs = time.monotonic()  # row 0 is the target for the observation handed in just now

        def call():
            try:
                per_key = self.client.get_action()["per_key"]
                rows = (np.asarray(per_key["action.right_eef_xyz"], dtype=float).reshape(-1, 3),
                        np.asarray(per_key["action.right_eef_rot6"], dtype=float).reshape(-1, 6),
                        np.asarray(per_key["action.right_grip"], dtype=float).reshape(-1))
                result = (t_obs, rows)
            except self.dream.DreamError as error:
                result = error
            with self.lock:
                self.result = result

        self.thread = threading.Thread(target=call, daemon=True)
        self.thread.start()

    def take(self):
        with self.lock:
            result, self.result = self.result, None
        return result

    def wait(self):
        if self.thread is not None:
            self.thread.join()


class StringmanDream:
    """Stringman's side of the loop: telemetry and cameras in, CombinedMove out."""

    def __init__(self, uri, live, finetuned, overhead_anchor, max_z, remote_stream_token=None):
        from nf_robot.ml.lerobot.stringman import StringmanLeRobot, StringmanConfig
        self.robot = StringmanLeRobot(
            StringmanConfig(uri, remote_stream_token=remote_stream_token, camera_mode="all_original"),
            events={'episode_abandon': False, 'end_recording': False, 'start': False, 'stop': False})
        self.live = live
        self.finetuned = finetuned
        self.roles = FINETUNE_ROLES if finetuned else BASE_ROLES
        self.feeds = sorted({f for f in self.roles.values() if f is not None})
        self.overhead_anchor = overhead_anchor
        self.max_z = max_z
        self.ik = None

    def connect(self, timeout_s=20.0):
        """Connects, then waits for the anchor poses and a frame from every camera used."""
        self.robot.connect()
        if not self.robot.is_connected:
            raise SystemExit("could not connect to the observer")
        give_up = time.monotonic() + timeout_s
        while time.monotonic() < give_up:
            have_frames = all(self.robot.last_image_times[f] > 0 for f in self.feeds)
            if self.robot.anchor_poses and have_frames:
                break
            time.sleep(0.1)
        else:
            raise SystemExit("no anchor poses or camera frames from the observer")
        poses = self.robot.anchor_poses
        frame = BaseFrame.from_overhead_anchor(poses[self.overhead_anchor])
        workspace = Workspace.from_telemetry(poses, self.robot.anchor_eyelets, self.max_z)
        self.ik = StringmanIK(frame, workspace)
        print(f"base frame: origin {np.round(frame.origin, 3)} m, yaw {math.degrees(frame.yaw):.1f} deg")
        print(f"work area corners: {np.round(workspace.polygon.reshape(-1, 2), 2).tolist()}, "
              f"gripper z {workspace.z_lo:.3f} to {workspace.z_hi:.2f} m")

    def state(self):
        r = self.robot
        return StringmanState(gripper_pos=np.array(r.last_gripper_pos, dtype=float), spin=float(r.last_spin),
                              wrist_deg=float(r.last_wrist_angle), finger_deg=float(r.last_finger_angle),
                              pressure=float(r.last_pressure))

    def frames_fresh(self):
        now = time.monotonic()
        return all(now - self.robot.last_image_times[f] < STALE_FRAME_S for f in self.feeds)

    def observe(self, prompt):
        """(frames, observation) for DreamClient.set_observation."""
        r = self.robot
        frames = {}
        for role, feed in self.roles.items():
            if feed is None:
                frames[f"video.{role}"] = BLACK_FRAME
                continue
            with r.camera_locks[feed]:
                image = r.last_images[feed].copy()
            frames[f"video.{role}"] = encode_frame(image)
        xyz, rot6, grip = self.ik.forward(self.state())
        left_xyz, left_rot6, left_grip = parked_left()
        observation = {
            "prompt": prompt,
            "state.right_eef_xyz": xyz.tolist(),
            "state.right_eef_rot6": rot6.tolist(),
            "state.right_grip": [grip],
            "state.left_eef_xyz": left_xyz.tolist(),
            "state.left_eef_rot6": left_rot6.tolist(),
            "state.left_grip": [left_grip],
        }
        if not self.finetuned:
            # The base model's joint slots must be present; it ignores them on other_embodiment.
            observation.update({
                "state.right_arm": [0.0] * 6, "state.right_gripper": [grip],
                "state.left_arm": [0.0] * 6, "state.left_gripper": [left_grip],
            })
        return frames, observation

    def send(self, move: Move):
        """Sends one CombinedMove; does nothing when not live."""
        if not self.live:
            return
        from nf_robot.generated.nf import control, common
        batch = control.ControlBatchUpdate(robot_id="0", updates=[control.ControlItem(move=control.CombinedMove(
            direction=common.Vec3(x=float(move.velocity[0]), y=float(move.velocity[1]), z=float(move.velocity[2])),
            wrist_speed=float(move.wrist_speed),
            finger_speed=float(move.finger_speed),
            direction_is_in_gripper_frame=False,
        ))])
        if self.robot.websocket:
            self.robot.websocket.send(bytes(batch))

    def stop(self):
        """The gantry keeps the last velocity it was sent: stop it."""
        self.send(Move())

    def disconnect(self):
        try:
            self.stop()
        finally:
            self.robot.disconnect()


class VelocityEMA:
    """Exponential moving average of the gantry velocity, time constant tau_s; tau_s 0 passes it through."""

    def __init__(self, tau_s, workspace):
        self.tau_s = tau_s
        self.workspace = workspace
        self.value = np.zeros(3)

    def __call__(self, move: Move, gripper_pos, dt):
        if self.tau_s <= 0:
            return move
        self.value = self.value + (move.velocity - self.value) * (dt / (self.tau_s + dt))
        velocity = self.value.copy()
        # the average remembers motion toward a z limit the IK has since stopped
        ws = self.workspace
        if (gripper_pos[2] <= ws.z_lo and velocity[2] < 0) or (gripper_pos[2] >= ws.z_hi and velocity[2] > 0):
            velocity[2] = self.value[2] = 0.0
        return Move(velocity=velocity, wrist_speed=move.wrist_speed, finger_speed=move.finger_speed)

    def hold(self):
        """The gantry was told to stop: start again from rest."""
        self.value = np.zeros(3)


def run_episode(client, dream, stringman: StringmanDream, prompt, seconds, velocity_ema_s=0.0):
    """Plays Dream-1's chunks on Stringman for one task, ROW_HZ rows a second.

    @param velocity_ema_s Time constant of the EMA on the gantry velocity, seconds; 0 for none.
    """
    row_s = 1.0 / ROW_HZ
    planner = Planner(client, dream)
    plan = None  # (t_obs, rows, the row it took over at)
    retry_at = 0.0
    errors_in_a_row = 0
    # Both clocks start at the first chunk, not at launch: a model starting cold answers
    # pool_warming for up to an hour, and that wait should neither use up the episode nor the ramp.
    session_start = None
    end = None
    next_tick = time.monotonic()
    last_print = 0.0
    last_row_at = 0.0  # when a row was last played
    ema = VelocityEMA(velocity_ema_s, stringman.ik.workspace)
    while end is None or time.monotonic() < end:
        fresh = stringman.frames_fresh()
        if fresh:
            client.set_observation(*stringman.observe(prompt))
        now = time.monotonic()

        result = planner.take()
        if isinstance(result, tuple):
            t_obs, rows = result
            plan, errors_in_a_row = (t_obs, rows, int((now - t_obs) / row_s)), 0
            timing = client.last_timing or {}
            late = plan[2] >= len(rows[0])
            print(f"chunk: round trip {now - t_obs:.2f} s (model {timing.get('serve_infer_ms')} ms, "
                  f"network {timing.get('network_ms')} ms, up {timing.get('up_mbps')} Mbps), "
                  f"starts at row {plan[2]} of {len(rows[0])}" + (": all past, skipped" if late else ""))
            if end is None:
                print("first chunk: the episode starts now")
                session_start, end = now, now + seconds
            elif now - last_row_at > RESUME_AFTER_S:
                print(f"no row played for {now - last_row_at:.0f} s: ramping in again")
                session_start = now
        elif isinstance(result, dream.DreamSessionExpired):
            plan, session_start = None, now  # drop the rows, ask again, ramp in
        elif isinstance(result, (dream.DreamServerError, dream.DreamTimeout, dream.DreamProtocolError)) and \
                getattr(result, "retryable", True):
            errors_in_a_row = errors_in_a_row + 1 if getattr(result, "reason", None) == "error" else 0
            if errors_in_a_row > 3:
                raise result
            wait = getattr(result, "retry_after_s", None) or 1.0
            print(f"{getattr(result, 'reason', None) or result}: asking again in {wait:.1f} s")
            retry_at = now + wait
        elif result is not None:
            raise result

        k, executed, remaining = None, 0, 0
        if plan is not None:
            t_obs, rows, start = plan
            k = int((now - t_obs) / row_s)  # the row due now; past rows are skipped
            if k < len(rows[0]):
                executed, remaining = k - start, len(rows[0]) - k
            else:
                k = None
        if fresh and now >= retry_at and not planner.busy() and client.refill_due(executed, remaining):
            planner.request()

        if k is not None and fresh:
            xyz, rot6, grip = (r[k] for r in rows)
            next_xyz = rows[0][k + 1] if k + 1 < len(rows[0]) else None
            ramp = min(1.0, (now - session_start) / RAMP_S)
            cap = RAMP_START_SPEED + ramp * (MAX_SPEED - RAMP_START_SPEED)
            state = stringman.state()
            move = ema(stringman.ik.follow(state, xyz, rot6, grip, next_xyz, max_speed=cap), state.gripper_pos, row_s)
            stringman.send(move)
            last_row_at = now
            if now - last_print > 1.0:
                last_print = now
                tag = "" if stringman.live else "(dry run, not sent) "
                print(f"{tag}row {k}: tcp target {np.round(xyz, 3)} grip {float(grip):.2f} -> "
                      f"vel {np.round(move.velocity, 3)} m/s wrist {move.wrist_speed:.0f} deg/s "
                      f"finger {move.finger_speed:.0f} deg/s")
        else:
            stringman.stop()  # no row due, or a stale camera: hold still
            ema.hold()

        next_tick += row_s
        time.sleep(max(0.0, next_tick - time.monotonic()))
    stringman.stop()
    planner.wait()


def log_round_trip(out, trip):
    """One line per get_action(), from the hook DebugView also uses: when it was sent, its timing,
    and the error Dream raised or returned, if any. Runs on the planner's thread; keep it short."""
    sent = time.strftime("%H:%M:%S", time.localtime(trip.sent_s)) + f".{int(trip.sent_s % 1 * 1000):03d}"
    t = trip.timing or {}
    timing = (f"rtt {t.get('rtt_ms')} ms, model {t.get('serve_infer_ms')} ms, network {t.get('network_ms')} ms, "
              f"up {t.get('up_mbps')} Mbps") if t else "no timing"
    e = trip.error
    if e is None:
        result = "ok"
    else:
        result = f"ERROR {type(e).__name__} code={getattr(e, 'code', None)} reason={getattr(e, 'reason', None)}: {e}"
    out.write(f"{sent}  {timing}  {result}\n")
    for line in trip.trained:
        out.write(f"{sent}  not as trained: {line}\n")


def main():
    global ROW_HZ
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uri", required=True, help="the observer's websocket, as the LeRobot scripts take it")
    parser.add_argument("--prompt", required=True, help="the task, naming only the right arm")
    parser.add_argument("--checkpoint", default="dreamlabs/dream-1-beta",
                        help="the base model, or a fine-tune of Stringman (dream-1-ft:...)")
    parser.add_argument("--seconds", type=float, default=60.0, help="length of the episode")
    parser.add_argument("--overhead-anchor", type=int, default=0,
                        help="index in the anchor poses of the anchor carrying anchor_camera_0")
    parser.add_argument("--max-z", type=float, default=DEFAULT_MAX_Z, help="highest gripper pose z sent, metres")
    parser.add_argument("--remote-stream-token", default=None)
    parser.add_argument("--row-hz", type=float, default=None,
                        help=f"rows played per second (default {ROW_HZ}, or {FINETUNE_ROW_HZ} for a fine-tune); a 48-row chunk lasts 48/row-hz s, which must outlast "
                             "the round trip or every row is past when it lands")
    parser.add_argument("--trip-log", default="dream_round_trips.log",
                        help="text file getting one line per call to Dream: its time, timing, and any error")
    parser.add_argument("--velocity-ema-s", type=float, default=0.0,
                        help="time constant, seconds, of an exponential moving average on the gantry velocity "
                             "the IK commands (0, the default, for none); try 0.3")
    parser.add_argument("--live", action="store_true",
                        help="send the moves to Stringman; without it nothing moves")
    args = parser.parse_args()

    finetuned = args.checkpoint.startswith("dream-1-ft:")
    # read by run_episode, the IK's feed-forward and the policy's pacing
    ROW_HZ = args.row_hz or (FINETUNE_ROW_HZ if finetuned else ROW_HZ)
    print(f"playing {ROW_HZ:g} rows a second")

    import dream

    stringman = StringmanDream(args.uri, args.live, finetuned, args.overhead_anchor, args.max_z,
                               args.remote_stream_token)
    stringman.connect()
    try:
        with dream.DreamClient() as client:
            config = {"checkpoint": args.checkpoint, "action_hz": ROW_HZ}
            if not finetuned:
                # Route B: no ik key; tell the base model this is not a YAM so it answers hand poses only.
                # A fine-tune reads the body it was trained on, which policy() loads and checks against.
                config["robot"] = "other_embodiment"
            client.policy(config)
            view = dream.DebugView(client)
            print("what the model sees:", view.url)
            trip_log = open(args.trip_log, "a", buffering=1)  # line-buffered: tail -f shows each call as it ends
            client.on_round_trip(lambda trip: log_round_trip(trip_log, trip))
            print("every call to Dream, in order:", args.trip_log)
            if not args.live:
                print("dry run: nothing is sent to Stringman (add --live once the page has been checked)")
            client.reset_episode()
            run_episode(client, dream, stringman, args.prompt, args.seconds, args.velocity_ema_s)
    finally:
        stringman.disconnect()


if __name__ == "__main__":
    main()

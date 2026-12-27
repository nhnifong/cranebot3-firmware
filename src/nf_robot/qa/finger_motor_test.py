"""Measure the noise, speed and clamping force of an Arpeggio gripper's finger motor.

Compares finger motors (STS3215, STS3250) on the same gripper. Needs only the gripper hat
and the finger motor. Run it on the gripper's Pi:

    python -m nf_robot.qa.finger_motor_test

Setup:         give the motor the finger ID if needed, then close slowly until a rise in
               motor load shows the fingers touching, which calibrates their travel. Done on
               every run.
Noise test:    from neutral, snap fully open and back to neutral at top speed.
Pressure test: close slowly until the motor can push no harder, hold briefly while you read
               the scale, then release. The script sets no limit on motor load here.

Every run writes its readings and motor telemetry to a JSON file.
"""

import argparse
import json
import os
import statistics
import subprocess
import time
from datetime import datetime

from nf_robot.qa.motor_power import check_motor_voltage
from nf_robot.robot.gripper_arp_server import FINGER, FINGER_TRAVEL_STEPS
from nf_robot.robot.simple_st3215 import SimpleSTS3215

STATE_FILE = '/opt/robot/arp_gripper_state.json'
MOTOR_MODELS = {777: 'STS3215', 2825: 'STS3250'}

MAX_TEMP_C = 65

# steps of the closing loop whose median load is taken as that of fingers moving freely.
# The first few are skipped because the motor is still reversing out of the opening move.
FREE_LOAD_STEPS = range(5, 15)
# (raw motor units) a free load above this means something is jammed
MAX_FREE_LOAD = 300
TOUCH_PASSES = 3 # consecutive loop steps the load must stay up to count as a touch
CALIBRATION_TIMEOUT_S = 25 # full travel takes about 15

NEUTRAL_FRACTION = 0.3 # of travel from closed
GENTLE_SPEED = 600 # steps/s
GENTLE_ACC = 20
MAX_ACC = 254
CLOSE_RATE = 200 # steps/s
TICK_S = 1/60
# The grip is at its maximum once, for this long, the fingers have not moved and the load has
# not risen even though the goal is well past them.
PLATEAU_S = 0.5
PLATEAU_STEPS = 5
PLATEAU_LOAD = 20
PRESSING_LEAD = 50 # steps from goal to fingers that means they are pressing on something
ARRIVE_TOLERANCE = 60 # steps

# The servo only accepts goals of 0 to 4095. Placing the closed position here fits full
# travel (about 3020 steps) above it and leaves room to squeeze below it.
CLOSED_TARGET = 900
MIDPOINT = 2048

REG_MODEL = 3
REG_EEPROM_MAX_TORQUE = 16
REG_POSITION_P_GAIN = 21
REG_TORQUE_LIMIT = 48


def read_registers(sts, addr, count):
    for attempt in range(3):
        try:
            with sts.lock:
                sts._write_packet(FINGER, 2, [addr, count])
                return sts._read_packet(count)
        except (TimeoutError, ValueError):
            if attempt == 2:
                raise
            time.sleep(0.01)


def read_word(sts, addr):
    d = read_registers(sts, addr, 2)
    return d[0] | d[1] << 8


def signed(word, sign_bit):
    """The servo reports sign and magnitude, not two's complement."""
    magnitude = word & ((1 << sign_bit) - 1)
    return -magnitude if word >> sign_bit & 1 else magnitude


def read_sample(sts, t0):
    # Present position (56) through present current (69-70)
    d = read_registers(sts, sts.ADDR_PRESENT_POSITION, 15)
    word = lambda i: d[i] | d[i + 1] << 8
    return {
        't': round(time.monotonic() - t0, 4),
        'position': signed(word(0), 15),
        'speed': signed(word(2), 15),
        'load': signed(word(4), 10), # 0.1% of full drive, positive when closing
        'voltage': d[6] / 10,
        'temp': d[7],
        'moving': d[10],
        'current_ma': signed(word(13), 15) * 6.5,
    }


def move_and_record(sts, target, speed, acc, timeout):
    """Move to target, sampling until the fingers stop there. Returns (samples, arrived)."""
    samples = []
    t0 = time.monotonic()
    sts.set_position(FINGER, target, speed=speed, acc=acc)
    while time.monotonic() - t0 < timeout:
        s = read_sample(sts, t0)
        samples.append(s)
        if not s['moving'] and abs(s['position'] - target) < ARRIVE_TOLERANCE:
            return samples, True
        time.sleep(0.005)
    return samples, False


def gentle_move(sts, target):
    samples, arrived = move_and_record(sts, target, GENTLE_SPEED, GENTLE_ACC, timeout=10)
    if not arrived:
        raise SystemExit(f"Fingers stopped at {samples[-1]['position']}, short of {target:.0f}. "
                         "Check for an obstruction.")


def setup_motor_id(sts):
    """Find the one connected servo and make sure it has the finger motor's ID."""
    servos = sts.scan(8)
    if not servos:
        raise SystemExit("No servos found. Check power and connections.")
    if len(servos) > 1:
        raise SystemExit(f"Found {len(servos)} servos {servos}. Connect only the finger motor.")
    if servos[0] != FINGER:
        input(f"The motor has ID {servos[0]}. Press Enter to change it to {FINGER}...")
        sts.change_id(servos[0], FINGER)
        time.sleep(0.1)
    if not sts.ping(FINGER):
        raise SystemExit("Finger motor did not respond to ping")


def recenter(sts):
    """Make the fingers' present position the encoder midpoint. Returns the new position."""
    sts.reset_encoder_to_midpoint(FINGER)
    time.sleep(0.1)
    return read_sample(sts, time.monotonic())['position']


def find_touch(sts, touch_load):
    """Close slowly until the load stays touch_load above that of fingers moving freely.
    Returns the encoder position there."""
    # open a little in case the fingers were already touching
    goal = recenter(sts) + 200
    sts.set_position(FINGER, goal, speed=GENTLE_SPEED)
    time.sleep(0.7)

    start = time.monotonic()
    free_loads = []
    free_load = None
    passes = step = 0
    while passes < TOUCH_PASSES:
        if time.monotonic() - start > CALIBRATION_TIMEOUT_S:
            raise SystemExit("Motor load never rose enough to show the fingers touching. "
                             "Try a lower --touch-load.")
        goal -= 10
        if goal < 0:
            goal = recenter(sts)
        # 10 steps at this speed take 50ms, so halfway through the fingers are still moving
        # and the load includes friction
        sts.set_position(FINGER, goal, speed=CLOSE_RATE)
        time.sleep(0.025)
        load = read_sample(sts, start)['load']
        time.sleep(0.025)
        if step in FREE_LOAD_STEPS:
            free_loads.append(load)
        elif free_loads:
            if free_load is None:
                free_load = statistics.median(free_loads)
                print(f"Load while closing freely: {free_load:.0f}")
                if free_load > MAX_FREE_LOAD:
                    raise SystemExit("That is too high for fingers moving freely. Check for a jam.")
            passes = passes + 1 if load >= free_load + touch_load else 0
        step += 1

    touch = read_sample(sts, start)['position']
    # stop pushing while the operator looks
    sts.set_position(FINGER, touch, speed=GENTLE_SPEED)
    print(f"Load rose to {load} at encoder position {touch}")
    return touch


def calibrate_fingers(sts, touch_load):
    """Find where the fingers touch, then place the encoder's zero so all of the travel
    fits its range. Returns the (closed, open) encoder positions."""
    print("Calibrating finger motor...")
    touch = find_touch(sts, touch_load)
    # Load alone cannot tell the fingers meeting from a stiff spot or an obstruction, and a
    # wrong closed position would drive them into the open stop at full speed.
    if input("Are the fingers touching each other? y/n ").strip().lower() != 'y':
        raise SystemExit("Calibration stopped. Clear any obstruction, or if the fingers stopped early "
                         "on their own, try a higher --touch-load.")
    gentle_move(sts, touch + MIDPOINT - CLOSED_TARGET)
    time.sleep(0.3)
    before = read_sample(sts, time.monotonic())['position']
    closed = touch + recenter(sts) - before
    opened = closed + FINGER_TRAVEL_STEPS
    print(f"Finger calibration: closed={closed:.0f} open={opened:.0f}")

    # Moving the encoder's zero invalidates any calibration the gripper server has saved.
    if os.path.isdir(os.path.dirname(STATE_FILE)):
        with open(STATE_FILE, 'w') as f:
            json.dump({'finger_closed_pos': closed, 'finger_open_pos': opened}, f)
    return closed, opened


def summarize_move(name, samples, arrived):
    result = {
        'arrived': arrived,
        'duration_s': samples[-1]['t'],
        'peak_speed': max(abs(s['speed']) for s in samples),
        'peak_load': max(abs(s['load']) for s in samples),
        'peak_current_ma': max(abs(s['current_ma']) for s in samples),
        'min_voltage': min(s['voltage'] for s in samples),
        'samples': samples,
    }
    print(f"  {name}: {result['duration_s']:.2f}s, peak speed {result['peak_speed']} steps/s, "
          f"peak load {result['peak_load']}, peak current {result['peak_current_ma']:.0f} mA")
    if not arrived:
        print(f"  WARNING: {name} did not reach its target, stopped at {samples[-1]['position']}")
    return result


def noise_test(sts, neutral, opened, speed):
    opening = move_and_record(sts, opened, speed, MAX_ACC, timeout=4)
    time.sleep(0.5)
    closing = move_and_record(sts, neutral, speed, MAX_ACC, timeout=4)
    return {
        'commanded_speed': speed,
        'opening': summarize_move('opening', *opening),
        'closing': summarize_move('return to neutral', *closing),
    }


def stalled(samples):
    """Whether the fingers have stopped and the load has stopped rising."""
    end = samples[-1]['t']
    if end < PLATEAU_S:
        return False
    recent = [s for s in samples if s['t'] >= end - PLATEAU_S]
    early = [s['load'] for s in recent if s['t'] < end - PLATEAU_S / 2]
    late = [s['load'] for s in recent if s['t'] >= end - PLATEAU_S / 2]
    positions = [s['position'] for s in recent]
    return (bool(early) and max(positions) - min(positions) <= PLATEAU_STEPS
            and max(late) <= max(early) + PLATEAU_LOAD)


def pressure_test(sts, neutral, hold_s):
    """Close until the motor can push no harder, then hold that for hold_s. The fingers are
    still pressing when this returns."""
    samples = []
    outcome = None
    hold_start = None
    goal = float(neutral)
    t0 = last = time.monotonic()

    while outcome is None:
        s = read_sample(sts, t0)
        samples.append(s)
        now = time.monotonic()

        if s['temp'] >= MAX_TEMP_C:
            outcome = f"aborted, motor reached {s['temp']}C"
        elif hold_start is not None:
            if now - hold_start >= hold_s:
                outcome = 'reached maximum grip'
        elif stalled(samples) and s['position'] - goal > PRESSING_LEAD:
            hold_start = now
            print(f"\n  >>> MAXIMUM GRIP, READ THE SCALE NOW (holding {hold_s:g}s) <<<")
        elif goal > 0:
            goal = max(0.0, goal - CLOSE_RATE * min(now - last, 0.1))
            sts.set_position(FINGER, goal)
        elif stalled(samples):
            outcome = 'ran out of travel without pressing on anything'
        last = now
        time.sleep(TICK_S)

    held = [s for s in samples if hold_start is not None and s['t'] >= hold_start - t0]
    result = {
        'outcome': outcome,
        'final_goal': goal,
        'peak_load': max(s['load'] for s in samples),
        'peak_current_ma': max(s['current_ma'] for s in samples),
        'samples': samples,
    }
    print(f"  {outcome}. Peak load {result['peak_load']}, peak current {result['peak_current_ma']:.0f} mA")
    if held:
        for key in ('load', 'current_ma', 'voltage', 'position'):
            result[f'hold_mean_{key}'] = sum(s[key] for s in held) / len(held)
        result['hold_min_load'] = min(s['load'] for s in held)
        print(f"  during hold: load {result['hold_mean_load']:.0f}, "
              f"current {result['hold_mean_current_ma']:.0f} mA, {result['hold_mean_voltage']:.1f} V")
        if result['hold_min_load'] < result['peak_load'] * 0.7:
            print(f"  NOTE: load fell to {result['hold_min_load']} during the hold. The servo's own overload "
                  "protection may have cut in, so use the scale's peak reading.")
    return result


def main():
    parser = argparse.ArgumentParser(description="Finger motor noise and clamping force test")
    parser.add_argument('--speed', type=int, default=6000,
                        help="noise test speed in steps/s. The default is above what either motor can "
                             "reach, so each runs flat out. Lower it to compare at matched speed.")
    parser.add_argument('--hold', type=float, default=3.0,
                        help="seconds to hold at maximum grip while the scale is read")
    parser.add_argument('--touch-load', type=int, default=200,
                        help="rise in motor load, above that of closing freely, that counts as the "
                             "fingers touching during calibration")
    parser.add_argument('--out-dir', default=os.path.expanduser('~'), help="where to write the results")
    args = parser.parse_args()
    if not 0 < args.speed <= 32767:
        parser.error("--speed must be between 1 and 32767")
    if not 0 < args.hold <= 10:
        parser.error("--hold must be between 0 and 10 seconds")
    if not 50 <= args.touch_load <= 400:
        parser.error("--touch-load must be between 50 and 400")
    if not os.path.isdir(args.out_dir):
        parser.error(f"{args.out_dir} is not a directory")

    # The cranebot service holds the servo bus, so it must be stopped first.
    print('Stopping cranebot service...')
    subprocess.run(["sudo", "systemctl", "stop", "cranebot.service"])

    sts = SimpleSTS3215()
    setup_motor_id(sts)
    check_motor_voltage(sts, FINGER)

    model = read_word(sts, REG_MODEL)
    name = MOTOR_MODELS.get(model, f'model{model}')
    idle = read_sample(sts, time.monotonic())
    results = {
        'time': datetime.now().isoformat(timespec='seconds'),
        'motor': name,
        'model_number': model,
        'idle_voltage': idle['voltage'],
        'start_temp': idle['temp'],
        'eeprom_max_torque': read_word(sts, REG_EEPROM_MAX_TORQUE),
        'torque_limit': read_word(sts, REG_TORQUE_LIMIT),
        'position_p_gain': read_registers(sts, REG_POSITION_P_GAIN, 1)[0],
    }
    print(f"Finger motor: {name}, {idle['voltage']:.1f} V, {idle['temp']}C, "
          f"torque limit {results['torque_limit']}, P gain {results['position_p_gain']}")
    if results['torque_limit'] < 1000:
        print("NOTE: the servo's own torque limit is below its maximum of 1000")

    try:
        input("\nClear the fingers, then press Enter to calibrate them. They will close slowly until they touch...")
        sts.torque_enable(FINGER, True)
        closed, opened = calibrate_fingers(sts, args.touch_load)
        results['touch_load'] = args.touch_load
        results['closed_pos'], results['open_pos'] = closed, opened
        neutral = closed + (opened - closed) * NEUTRAL_FRACTION
        gentle_move(sts, neutral)

        input("\nNOISE TEST: start your sound meter, then press Enter to snap open and back...")
        results['noise'] = noise_test(sts, neutral, opened, args.speed)
        results['noise']['sound_reading'] = input("  Sound meter reading with units (Enter to skip): ").strip()

        input("\nPRESSURE TEST: place the scale at the fingertip, then press Enter to close at maximum grip...")
        results['pressure'] = pressure_test(sts, neutral, args.hold)
        gentle_move(sts, neutral)
        results['pressure']['scale_reading'] = input("  Scale reading with units (Enter to skip): ").strip()
    finally:
        try:
            sts.torque_enable(FINGER, False)
        except (TimeoutError, ValueError) as e:
            print(f"WARNING: could not turn off finger torque ({e}). Disconnect power.")
        if 'noise' in results:
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            path = os.path.join(args.out_dir, f'finger_motor_test_{name}_{stamp}.json')
            with open(path, 'w') as f:
                json.dump(results, f, indent=1)
            print(f"\nResults saved to {path}")

    print("If this Pi runs the cranebot service, it is still stopped. Restart it with: sudo systemctl start cranebot.service")


if __name__ == "__main__":
    main()

# runs a self test on an assembled arpeggio gripper and prints a report on which systems are working correctly.

import time
import subprocess
import board
import busio
import json
import math
from adafruit_vl53l1x import VL53L1X # rangefinder
from adafruit_ads1x15 import ADS1015, AnalogIn, ads1x15 # analog2digital converter for pressure

from nf_robot.robot.simple_st3215 import SimpleSTS3215
from nf_robot.robot.gripper_i2c import VL53L1X_ADDR, ADS1015_ADDR, IMU_ADDRS, find_imu
from nf_robot.robot.gripper_arp_server import make_imu
from nf_robot.qa.camera_test import run_camera_test
from nf_robot.qa.motor_power import check_motor_voltage
from nf_robot.qa.set_hostname import set_component_hostname

FINGER_MOTOR_ID = 1
WRIST_MOTOR_ID = 2
# Expected I2C devices besides the IMU, which is one of IMU_ADDRS depending on the hat
EXPECTED_I2C_ADDRESSES = {VL53L1X_ADDR, ADS1015_ADDR}
STEPS_PER_REV = 4096
GEAR_RATIO = 10/45 # a finger lever makes this many revolutions per revolution of the drive gear
FINGER_TRAVEL_DEG = 59 # actually 60 but need small margin of space at wide open. 
FINGER_TRAVEL_STEPS = FINGER_TRAVEL_DEG / 360 / GEAR_RATIO * STEPS_PER_REV
WRIST_WIGGLE_STEPS = int(15 / 360 * STEPS_PER_REV)

def wait_for_new_servo(sts, known_ids, maxid):
    """Block until a servo outside known_ids answers a ping. Returns its ID."""
    old_timeout = sts.ser.timeout
    sts.ser.timeout = 0.05
    try:
        while True:
            for servo_id in range(maxid):
                if servo_id not in known_ids and sts.ping(servo_id):
                    print(f"Detected servo ID {servo_id}.")
                    # A servo that was just plugged in can miss packets while it powers up.
                    time.sleep(0.5)
                    return servo_id
            time.sleep(0.2)
    finally:
        sts.ser.timeout = old_timeout

def verify_i2c_bus(i2c):
    """Scan the I2C bus and confirm exactly the expected devices are present, plus one
    IMU of either supported type. Returns the set of addresses found.

    A hung scan (e.g. a reversed connector holding the bus) or a mismatch in
    addresses is reported clearly instead of failing deep inside a sensor read.
    """
    print("Scanning I2C bus...")
    while not i2c.try_lock():
        pass
    try:
        found = set(i2c.scan())
    finally:
        i2c.unlock()

    imu = find_imu(found)
    if imu is None:
        imu_str = " or ".join(f"0x{a:02x}" for a in sorted(IMU_ADDRS))
        raise SystemExit(f"I2C bus check failed. No IMU found (expected one of {imu_str}).")
    imu_type, imu_addr = imu
    print(f"Found {imu_type} IMU at 0x{imu_addr:02x}.")
    expected = EXPECTED_I2C_ADDRESSES | {imu_addr}

    missing = expected - found
    unexpected = found - expected
    if missing or unexpected:
        expected_str = ", ".join(f"0x{a:02x}" for a in sorted(expected))
        found_str = ", ".join(f"0x{a:02x}" for a in sorted(found)) or "none"
        msg = f"I2C bus check failed. Expected [{expected_str}], found [{found_str}]."
        if missing:
            msg += " Missing: " + ", ".join(f"0x{a:02x}" for a in sorted(missing)) + "."
        if unexpected:
            msg += " Unexpected: " + ", ".join(f"0x{a:02x}" for a in sorted(unexpected)) + "."
        msg += " Check I2C connectors (a reversed connector can hold the bus) and wiring."
        raise SystemExit(msg)
    print("I2C bus check passed.")
    return found


def verify_imu(i2c, addrs):
    """Read the IMU and confirm it reports gravity while the gripper sits still."""
    imu = make_imu(i2c, addrs)
    ax, ay, az = imu.acceleration
    g = math.sqrt(ax * ax + ay * ay + az * az)
    print(f"IMU acceleration = ({ax:.2f}, {ay:.2f}, {az:.2f}) m/s^2, magnitude {g:.2f}")
    assert 8.0 < g < 11.6, f"IMU reads {g:.2f} m/s^2 at rest, expected about 9.8. IMU may not be functioning."
    gx, gy, gz = imu.gyro
    print(f"IMU gyro = ({gx:.3f}, {gy:.3f}, {gz:.3f}) rad/s")
    print('IMU readings normal')


def main():
    # The cranebot service holds the camera and the servo bus, so it must be stopped first.
    print('Stopping cranebot service...')
    subprocess.run(["sudo", "systemctl", "stop", "cranebot.service"])

    # Give this Pi a hostname unique to its role so the gripper and the two
    # anchors in a setup don't all share one hostname.
    set_component_hostname("gripper")

    i2c = busio.I2C(board.SCL, board.SDA)
    addrs = verify_i2c_bus(i2c)
    input("Set the gripper down so it is still, then press Enter to check the IMU...")
    verify_imu(i2c, addrs)
    sts = SimpleSTS3215()

    def wiggle_motor(mid):
        sts.torque_enable(mid, True)
        pos = sts.get_position(mid)
        sts.set_position(mid, pos+200)
        time.sleep(0.5)
        sts.set_position(mid, pos)
        time.sleep(0.5)
        sts.torque_enable(mid, False)

    input("If setting up for the first time, plug only the finger motor into the board, otherwise leave motors as is.\nWhen ready to scan for motors, press Enter...")
    # set id of this motor to 2. let the finger motor id remain 1, the factory setting.

    # Perform a full scan (0-253) to ensure we don't accidentally broadcast to multiple motors
    # If we see ANY more than 1 motor, we abort to prevent ID collisions.
    print("Scanning for connected motors...")
    servos = sts.scan(8)
    if servos:
        # both motors share one supply, so either can report it
        check_motor_voltage(sts, servos[0])

    if len(servos) == 2 and (1 in servos and 2 in servos):
        # spin the wrist motor a small amount
        input(f"Found exactly two servos with IDs 1 and 2. Press enter to move servo 2 and note which it is")
        wiggle_motor(WRIST_MOTOR_ID)
        val = input("Did the fingers move? y/n ")
        if val != 'y':
            print('servo IDs correct.')
        else:
            input('Servo IDs are backwards will be swapped. press enter to confirm.')
            sts.change_id(WRIST_MOTOR_ID, 3)
            sts.change_id(FINGER_MOTOR_ID, WRIST_MOTOR_ID)
            sts.change_id(3, FINGER_MOTOR_ID)
    elif len(servos) == 0:
        print("Error: No servos found. Check connections.")
        quit()
    elif len(servos) > 1:
        print(f"Error: Found {len(servos)} servos ({servos}).")
        print("Changing ID with multiple servos connected will change ALL of them to the same ID.")
        print("If both have the same id, unplug one and rerun this script")
        quit()
    elif len(servos)==1:
        current_id = servos[0]
        input(f"Found exactly one servo with ID {current_id}. Press enter to move it and note which it is")
        wiggle_motor(current_id)
        val = input("Did the fingers move? y/n ")
        if val != 'y':
            if current_id == WRIST_MOTOR_ID:
                print(f"Servo is wrist and already set correctly to {WRIST_MOTOR_ID}.")
            else:
                sts.change_id(current_id, WRIST_MOTOR_ID)
            print("Plug in the Finger motor. Waiting to detect it...")
            wait_for_new_servo(sts, known_ids={WRIST_MOTOR_ID}, maxid=8)
            servos = sts.scan(8)
            assert(len(servos) == 2 and (1 in servos and 2 in servos))
        else:
            # this case is the one I intend to hit on a new setup where both motors have ID 1 and I plug the finger motor to the board, and then next the wrist motor into the back of the finger motor.
            # temporarily change the finger motor's id to 3
            sts.change_id(current_id, 3)
            print("Plug in the Wrist motor. Waiting to detect it...")
            wait_for_new_servo(sts, known_ids={3}, maxid=8)
            servos = sts.scan(8)
            assert(len(servos) == 2 and (3 in servos))
            # figure out the id of the other one
            slist = servos.copy()
            slist.remove(3)
            new_motor = slist[0]
            sts.change_id(new_motor, WRIST_MOTOR_ID)
            sts.change_id(3, FINGER_MOTOR_ID)


    time.sleep(0.1)
    assert sts.ping(FINGER_MOTOR_ID), "Finger motor did not respond to ping"
    assert sts.ping(WRIST_MOTOR_ID), "Wrist motor did not respond to ping"

    ads = ADS1015(i2c)
    pressure_sensor = AnalogIn(ads, ads1x15.Pin.A0)

    input("Press Enter to test the motors...")
    print("Wiggling wrist...")
    sts.torque_enable(WRIST_MOTOR_ID, True)
    wrist_pos = sts.get_position(WRIST_MOTOR_ID)
    for target in (wrist_pos + WRIST_WIGGLE_STEPS, wrist_pos - WRIST_WIGGLE_STEPS, wrist_pos):
        sts.set_position(WRIST_MOTOR_ID, target)
        time.sleep(0.5)
    sts.torque_enable(WRIST_MOTOR_ID, False)

    # Find the position at which the gripper fingers touch.
    print(f"Calibrating finger servo...")
    sts.reset_encoder_to_midpoint(FINGER_MOTOR_ID)

    pos = sts.get_position(FINGER_MOTOR_ID)
    # open a few degrees in case fingers were already touching.
    rel = 100
    sts.set_position(FINGER_MOTOR_ID, pos + rel)
    time.sleep(0.5)
    data = sts.get_feedback(FINGER_MOTOR_ID)

    # confirm no pressure on finger pad
    v = pressure_sensor.voltage
    MAX_V = 2.8 # seems to be what you get with the 110 ohm resistor in the divider
    thresh_v = MAX_V * 0.8
    assert v > thresh_v, f"Voltage too low on finger pad ({v}). Is pressure sensor connected?"

    # slowly close until the fingerpad voltage drops below 2V
    start = time.time()
    load = 0
    while v > thresh_v and time.time() < start+16:
        sts.set_position(FINGER_MOTOR_ID, pos + rel)
        rel -= 10
        time.sleep(0.05)
        v = pressure_sensor.voltage
        data = sts.get_feedback(FINGER_MOTOR_ID)
        load = data["load"]
        print(f'voltage={v}, load={load}')
        if load < 1000: # ignore load values over 1000, they're not real
            assert load<450, "motor load too high while no finger pressure detected"
    sts.set_speed(FINGER_MOTOR_ID, 0)

    finger_closed_pos = sts.get_position(FINGER_MOTOR_ID)
    print(f"Motor encoder position at finger touch = {finger_closed_pos}")
    finger_open_pos = finger_closed_pos + FINGER_TRAVEL_STEPS
    with open('/opt/robot/arp_gripper_state.json', 'w') as f:
        json.dump({
            'finger_closed_pos': finger_closed_pos,
            'finger_open_pos': finger_open_pos,
        }, f)

    # move back to a neutral position
    sts.set_position(FINGER_MOTOR_ID, int(finger_closed_pos+FINGER_TRAVEL_STEPS*0.3))
    time.sleep(0.75)
    sts.torque_enable(FINGER_MOTOR_ID, False)

    # confirm readings from Rangefinder.
    rangefinder = VL53L1X(i2c)
    rangefinder.distance_mode = 2 # LONG. results returned in centimeters.
    rangefinder.start_ranging()
    print('Please put your hand in front of the rangefinger...')
    count = 100
    # note that rangefinder distance is none when exceeding it's range
    while count>0 and rangefinder.distance is None or abs(rangefinder.distance) < 1:
        count-=1
        time.sleep(0.05)
    assert count!=0, "Timed out waiting for change in observed distance from rangefinder. Rangefinger may not be functioning."
    print('Rangefinder readings normal')

    print('All sensors working normally.')

    if input("Do you want to run the camera test? y/n").strip().lower() == 'y':
        run_camera_test()


if __name__ == "__main__":
    main()
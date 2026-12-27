"""Check that the gripper hat is supplying its servos with the right voltage."""

import statistics
import time

# (V) what the hat's motor buck is set to: 7.5 as built, 12 with the 12V solder jumper closed
NOMINAL_VOLTAGES = (7.5, 12.0)
TOLERANCE = 0.1 # fraction of nominal


def check_motor_voltage(sts, servo_id):
    """Exit unless the voltage an idle servo reports is near one the hat is meant to supply.
    Returns the voltage."""
    readings = []
    for _ in range(5):
        readings.append(sts.get_feedback(servo_id)['voltage'])
        time.sleep(0.02)
    voltage = statistics.median(readings)

    if any(abs(voltage - nominal) <= nominal * TOLERANCE for nominal in NOMINAL_VOLTAGES):
        print(f"Motor voltage normal ({voltage:.1f} V)")
        return voltage

    expected = " or ".join(f"{nominal:g}" for nominal in NOMINAL_VOLTAGES)
    msg = f"Motor voltage is {voltage:.1f} V, expected about {expected} V."
    if voltage < min(NOMINAL_VOLTAGES):
        # with its main input off, the hat passes USB power from the Pi on to the motors
        msg += (" Check that the gripper's main power is on and connected."
                " USB power alone is not enough to run the motors.")
    else:
        msg += " Disconnect power and check the hat's motor supply."
    raise SystemExit(msg)

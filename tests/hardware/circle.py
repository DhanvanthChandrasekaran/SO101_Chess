"""Run by hand (NOT collected by pytest): python tests/hardware/circle.py [--mock]

First powered test of the arm. It starts limp: move the gripper tip by hand to a spot in the air and press Enter.
It then plans a flat circle (circle_test in config/arm.yaml) around that spot, keeping the tilt and wrist roll you
held, and after another Enter turns the motors on, moves slowly onto the circle, goes round it and back to the
centre. Without --mock the REAL ARM MOVES. Ctrl-C stops it; the arm then holds still until you hold it and press
Enter, and goes limp (a second Ctrl-C: limp at once). Load thresholds and speeds are in config/arm.yaml.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import yaml
from lerobot.model.kinematics import RobotKinematics

# Run as a script from the repo root, so make the project folders importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from calibration.arm_board import wait_for_enter  # noqa: E402
from control import kinematics, motion  # noqa: E402
from control.arm import JOINTS, Arm, MockArm  # noqa: E402

SCREEN_REFRESH_S = 0.1


def show_tip_until_enter(arm, arm_settings: dict, arm_model_only: dict) -> bool:
    """Print the gripper tip position live until Enter. False if the user typed q."""
    typed = wait_for_enter()
    while "text" not in typed:
        tip, tilt = kinematics.gripper_position_for(arm.read_joint_angles(), arm_settings, arm_model_only)
        print(f"\rtip from base x {tip[0]:+.3f} y {tip[1]:+.3f} z {tip[2]:+.3f} m, tilt {tilt:5.1f} deg",
              end="", flush=True)
        time.sleep(SCREEN_REFRESH_S)
    print()
    return typed["text"] != "q"


def plan_circle(held: dict[str, float], arm_settings: dict, arm_model_only: dict) -> tuple[list, list]:
    """Joint poses from the held spot onto the circle, and round the circle and back. Raises ValueError if not doable."""
    centre, tilt = kinematics.gripper_position_for(held, arm_settings, arm_model_only)
    # Keep the wrist roll you held, so the first pose doesn't twist the wrist.
    settings_with_held_roll = dict(arm_settings, wrist_roll_deg=held["wrist_roll"])
    radius, step = arm_settings["circle_test"]["radius_m"], arm_settings["path_step_m"]

    pieces = max(1, math.ceil(radius / step))
    onto_circle = [centre + np.array([radius, 0.0, 0.0]) * i / pieces for i in range(1, pieces + 1)]
    poses_per_lap = max(8, math.ceil(2 * math.pi * radius / step))
    laps = arm_settings["circle_test"]["laps"]
    # The circle lies flat: it turns about the base's vertical (z) axis through the held spot.
    around = [centre + radius * np.array([math.cos(angle), math.sin(angle), 0.0])
              for angle in np.linspace(0.0, 2 * math.pi * laps, poses_per_lap * laps + 1)[1:]]
    back_to_centre = onto_circle[::-1][1:] + [centre]

    previous = {joint: held[joint] for joint in kinematics.BODY_JOINTS}
    poses = []
    for point in onto_circle + around + back_to_centre:
        joints = kinematics.joint_angles_for(point, tilt, previous, settings_with_held_roll, arm_model_only)
        if joints is None:
            raise ValueError(f"can't reach {np.round(point, 3)} m with tilt {tilt:.0f} deg: hold the tip somewhere "
                             "more comfortable for the arm")
        biggest_jump = max(abs(joints[joint] - previous[joint]) for joint in joints)
        if biggest_jump > arm_settings["max_joint_step_deg"]:
            raise ValueError(f"a joint would swing {biggest_jump:.0f} deg between two close poses near "
                             f"{np.round(point, 3)} m")
        poses.append(("go_to", joints))
        previous = joints
    return poses[:len(onto_circle)], poses[len(onto_circle):]


def main(command_line_args: list[str] | None = None) -> int:
    """Run the circle test described at the top of this file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mock", action="store_true", help="use the pretend arm")
    args = parser.parse_args(command_line_args)
    with open("config/arm.yaml") as f:
        arm_settings = yaml.safe_load(f)
    with open("config/hardware.yaml") as f:
        hardware_settings = yaml.safe_load(f)
    arm_model_only = {"arm_model": RobotKinematics(arm_settings["urdf_path"], arm_settings["target_frame"],
                                                   kinematics.BODY_JOINTS)}
    if args.mock:
        starting = dict(arm_settings["ik_fallback_guess_deg"], gripper=0.0)
        arm = MockArm(hardware_settings, arm_settings, starting)
    else:
        arm = Arm(hardware_settings, arm_settings)

    # Record the highest load seen on each joint (motion reads the loads every tick), for tuning the thresholds.
    highest_loads = dict.fromkeys(JOINTS, 0.0)
    read_loads = arm.read_motor_loads

    def read_and_remember_loads():
        loads = read_loads()
        for joint, load in loads.items():
            highest_loads[joint] = max(highest_loads[joint], load)
        return loads
    arm.read_motor_loads = read_and_remember_loads

    arm.connect(motors_on=False)
    motors_on = False
    try:
        print("The motors are OFF: hold the arm, it is limp. Move the gripper tip to the circle's centre, "
              "clear of the table.\nPress Enter when it's there (q + Enter to stop).")
        if not show_tip_until_enter(arm, arm_settings, arm_model_only):
            return 1
        held = arm.read_joint_angles()
        try:
            onto_circle, round_and_back = plan_circle(held, arm_settings, arm_model_only)
        except ValueError as error:
            print(f"Can't do the circle: {error}")
            return 1
        print(f"Planned: {arm_settings['circle_test']['laps']} laps of radius "
              f"{arm_settings['circle_test']['radius_m'] * 100:.1f} cm, {len(onto_circle) + len(round_and_back)} poses.")
        if input("Keep holding the arm. Press Enter to turn the motors on and start (q + Enter to stop): ").strip() == "q":
            return 1

        arm.turn_on_motors()
        motors_on = True
        print("Motors on. Let go of the arm. Moving slowly onto the circle...")
        # The first move after power-up goes slower than normal.
        slow_settings = {"arm": dict(arm_settings, max_speed_scale=arm_settings["power_up_speed_scale"])}
        motion.run_waypoints(arm, onto_circle, slow_settings)
        print("Going round...")
        motion.run_waypoints(arm, round_and_back, {"arm": arm_settings})
        print("Done, back at the centre.")
        return 0
    except KeyboardInterrupt:
        print("\nStopped.")
        return 1
    except RuntimeError as error:
        print(f"\nStopped: {error}")
        return 1
    finally:
        try:
            if motors_on:
                # The arm is already holding: after Ctrl-C at its last target (a tick away), after a block where it is.
                input("The arm is holding still. Hold it, then press Enter to turn the motors off "
                      "(Ctrl-C: off now). ")
        except KeyboardInterrupt:
            print()
        finally:
            arm.turn_off_motors()
            arm.disconnect()
            print("Motors off. Highest load seen (% of full torque): "
                  + ", ".join(f"{joint} {load:.0f}" for joint, load in highest_loads.items()))


if __name__ == "__main__":
    raise SystemExit(main())

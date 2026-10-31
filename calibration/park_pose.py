"""Record the arm's resting (park) pose by moving the limp follower arm there by hand.

Usage: python calibration/park_pose.py
The arm's motors stay switched OFF, so the arm goes limp: hold it when it starts. Move it to where it should
rest between moves: out of the camera's view of the board (shadow included), and a pose it can safely drop
to when the motors go limp. Press Enter there. Writes config/park_pose.yaml; rerun this script to change it.
Type q and Enter to stop without saving.
"""
import argparse
import os
import sys

import yaml
from lerobot.model.kinematics import RobotKinematics

# Run as a script from the repo root, so make the project folders importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calibration.arm_board import open_limp_follower, record_held_pose, save_yaml  # noqa: E402
from control import kinematics  # noqa: E402

PARK_POSE_FILE = "config/park_pose.yaml"


def main(command_line_args: list[str] | None = None) -> int:
    """Record the park pose described at the top of this file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(command_line_args)
    with open("config/arm.yaml") as f:
        arm_settings = yaml.safe_load(f)
    with open("config/hardware.yaml") as f:
        arm_connection = yaml.safe_load(f)["arm"]
    arm_model_only = {"arm_model": RobotKinematics(arm_settings["urdf_path"], arm_settings["target_frame"],
                                                   kinematics.BODY_JOINTS)}

    robot = open_limp_follower(arm_connection)
    print("The arm's motors are OFF: hold the arm, it is limp.")
    try:
        pose = record_held_pose(robot, "Move the arm to its resting pose: out of the camera's view of the board, "
                                "and where it can safely drop when the motors go limp.", arm_settings, arm_model_only)
    finally:
        robot.bus.disconnect(disable_torque=True)
    if pose is None:
        return 1
    save_yaml(pose, PARK_POSE_FILE, "calibration/park_pose.py")
    print("Joint angles (deg; gripper 0-100): " + ", ".join(f"{joint} {angle:+.1f}" for joint, angle in pose.items()))
    print("The saved square poses use this pose's wrist roll: now run python calibration/arm_board.py --refit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

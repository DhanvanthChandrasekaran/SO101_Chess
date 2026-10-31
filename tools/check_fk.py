"""Checks that the arm model (forward kinematics) measures real distances correctly, using a square of known size.

Usage: python tools/check_fk.py
Draw or print a square with sides of fk_check_square_m (config/arm.yaml, 13 cm) and lay it flat on the table the
arm is clamped to. The arm's motors stay switched OFF (it goes limp: hold it); nothing moves.
Touch the tip of the FIXED jaw (the one that doesn't move) to each corner in turn, going round the square
(either direction), and press Enter at each. It prints the four sides and two diagonals as the arm model measures
them against the real lengths, how flat and level the four touches are, and GOOD or NOT GOOD ENOUGH.
Run it again with the square near the base, far out, and to each side: errors can differ across the workspace.
Type q and Enter to stop.
"""
import argparse
import itertools
import math
import os
import sys

import numpy as np
import yaml
from lerobot.model.kinematics import RobotKinematics

# Run as a script from the repo root, so make the project folders importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calibration.arm_board import open_limp_follower, record_held_pose  # noqa: E402
from control import kinematics  # noqa: E402

CORNER_COUNT = 4


def score_corners(tips: np.ndarray, side: float, error_limit: float) -> float:
    """Print how well the four touched corners (in order round the square) match the real square; return the worst error (m)."""
    real_corners = np.array([[0.0, 0.0, 0.0], [side, 0.0, 0.0], [side, side, 0.0], [0.0, side, 0.0]])

    print("\nSides and diagonals, arm model vs real square:")
    distance_errors = []
    for first, second in itertools.combinations(range(CORNER_COUNT), 2):
        measured = np.linalg.norm(tips[first] - tips[second])
        real = np.linalg.norm(real_corners[first] - real_corners[second])
        kind = "diagonal" if second - first == 2 else "side"
        distance_errors.append(measured - real)
        print(f"  corner {first + 1}-{second + 1} ({kind}): {measured * 1000:6.1f} mm vs {real * 1000:6.1f} mm "
              f"({(measured - real) * 1000:+.1f})")

    # Place the real square where it fits the touches best; what's left over is the arm model's own error.
    square_to_robot = kinematics.fit_board(real_corners, tips)
    fitted = (square_to_robot[:3, :3] @ real_corners.T).T + square_to_robot[:3, 3]
    corner_errors = np.linalg.norm(tips - fitted, axis=1)
    print("\nError at each corner after placing the square where it fits best:")
    for index, error in enumerate(corner_errors):
        print(f"  corner {index + 1}: {error * 1000:5.1f} mm  (tip at x {tips[index][0]:+.3f} y {tips[index][1]:+.3f} "
              f"z {tips[index][2]:+.3f} m)")

    # The table is flat and the arm is clamped to it, so the touches should be level and near z = 0 (the base's underside).
    middle = tips.mean(axis=0)
    _, _, directions = np.linalg.svd(tips - middle)
    tilt = math.degrees(math.acos(min(1.0, abs(directions[2][2]))))
    print(f"\nHeight of the touches: {tips[:, 2].min() * 1000:+.1f} to {tips[:, 2].max() * 1000:+.1f} mm above the "
          f"robot's base (should be about 0 plus the paper), tilt {tilt:.1f} deg (should be about 0).")

    worst = max(max(abs(error) for error in distance_errors), float(corner_errors.max()))
    verdict = "GOOD" if worst <= error_limit else "NOT GOOD ENOUGH"
    print(f"\n{verdict}: largest error {worst * 1000:.1f} mm (limit calibration_max_error_m = {error_limit * 1000:.1f} mm).")
    print("If not good: all lengths too long or too short points at fixed_jaw_tip_m or the arm's link lengths; "
          "uneven errors or a tilt point at a joint's zero (run lerobot-calibrate again).")
    return worst


def main(command_line_args: list[str] | None = None) -> int:
    """Run the check described at the top of this file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(command_line_args)
    with open("config/arm.yaml") as f:
        arm_settings = yaml.safe_load(f)
    with open("config/hardware.yaml") as f:
        arm_connection = yaml.safe_load(f)["arm"]
    arm_model_only = {"arm_model": RobotKinematics(arm_settings["urdf_path"], arm_settings["target_frame"],
                                                   kinematics.BODY_JOINTS)}
    # Measure at the fixed jaw's tip: a point you can actually touch, unlike the gripping point (tcp_offset_m).
    jaw_tip_settings = dict(arm_settings, tcp_offset_m=arm_settings["fixed_jaw_tip_m"])
    side = arm_settings["fk_check_square_m"]

    robot = open_limp_follower(arm_connection)
    print(f"The arm's motors are OFF: hold the arm, it is limp. The live line shows the fixed jaw's tip.\n"
          f"Square: {side * 100:.1f} cm sides. Go round the corners in order (either direction).")
    tips = []
    try:
        for corner in range(1, CORNER_COUNT + 1):
            joint_angles = record_held_pose(robot, f"Touch the fixed jaw's tip to corner {corner} of the square.",
                                            jaw_tip_settings, arm_model_only)
            if joint_angles is None:
                return 1
            tip, _ = kinematics.gripper_position_for(joint_angles, jaw_tip_settings, arm_model_only)
            tips.append(tip)
    finally:
        robot.bus.disconnect(disable_torque=True)
    worst = score_corners(np.array(tips), side, arm_settings["calibration_max_error_m"])
    return 0 if worst <= arm_settings["calibration_max_error_m"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

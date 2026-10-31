"""Checks that the arm model (forward kinematics) measures real distances correctly, using the board as a ruler.

Usage: python tools/check_fk.py [--squares a1 h1 h8 a8 d4 e5 b6 g3]
The arm's motors stay switched OFF (it goes limp: hold it); nothing moves.
For each square, touch the tip of the FIXED jaw (the one that doesn't move) to the centre of the square, on the
board surface, and press Enter. The board's squares are exactly square_size_m apart and the board is flat, so
every distance between two touches is known. It prints how far the arm model's distances and heights are off.
The board's position doesn't matter, only the spacing. Type q and Enter to stop early (3+ touches still scored).
"""
import argparse
import itertools
import math
import os
import sys

import chess
import numpy as np
import yaml
from lerobot.model.kinematics import RobotKinematics

# Run as a script from the repo root, so make the project folders importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calibration.arm_board import fit_board, open_limp_follower, record_held_pose  # noqa: E402
from control import kinematics  # noqa: E402

DEFAULT_SQUARES = ["a1", "h1", "h8", "a8", "d4", "e5", "b6", "g3"]  # corners plus a spread inside
# Joints whose zero error can be told apart from where the board is (a shoulder_pan error just turns the board).
JOINTS_TO_CHECK = ["shoulder_lift", "elbow_flex", "wrist_flex"]
SEARCH_STEPS = 15
SMALL_CHANGE = 1e-4  # for working out how each unknown changes the errors


def rotation_from_vector(turn: np.ndarray) -> np.ndarray:
    """The rotation by |turn| radians about the direction of `turn`."""
    angle = np.linalg.norm(turn)
    if angle < 1e-12:
        return np.eye(3)
    axis = turn / angle
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


def estimate_joint_zero_errors(touched: list[tuple[str, dict]], board_points: np.ndarray, board_to_robot: np.ndarray,
                               jaw_tip_settings: dict, arm_model_only: dict) -> tuple[dict[str, float], float]:
    """Find the joint zero errors (degrees) and board placement that best explain the touches.

    Returns the errors and the largest leftover distance (m) once they are taken into account.
    """
    def leftover(unknowns):
        rotation = rotation_from_vector(unknowns[:3]) @ board_to_robot[:3, :3]
        shift = board_to_robot[:3, 3] + unknowns[3:6]
        differences = []
        for (_, joint_angles), board_point in zip(touched, board_points):
            corrected = dict(joint_angles)
            for joint, zero_error in zip(JOINTS_TO_CHECK, unknowns[6:]):
                corrected[joint] += zero_error
            tip, _ = kinematics.gripper_position_for(corrected, jaw_tip_settings, arm_model_only)
            differences.append(tip - (rotation @ board_point + shift))
        return np.concatenate(differences)

    # Repeatedly take the least-squares step (Gauss-Newton), working out the slopes by small changes.
    unknowns = np.zeros(6 + len(JOINTS_TO_CHECK))
    for _ in range(SEARCH_STEPS):
        now = leftover(unknowns)
        slopes = np.column_stack([(leftover(unknowns + SMALL_CHANGE * np.eye(len(unknowns))[i]) - now) / SMALL_CHANGE
                                  for i in range(len(unknowns))])
        unknowns -= np.linalg.lstsq(slopes, now, rcond=None)[0]
    largest_left = float(np.max(np.linalg.norm(leftover(unknowns).reshape(-1, 3), axis=1)))
    return dict(zip(JOINTS_TO_CHECK, (float(value) for value in unknowns[6:]))), largest_left


def score_touches(touched: list[tuple[str, dict]], arm_settings: dict, board_settings: dict,
                  arm_model_only: dict) -> float:
    """Print how well the touched points match the real board; return the largest error in metres."""
    jaw_tip_settings = dict(arm_settings, tcp_offset_m=arm_settings["fixed_jaw_tip_m"])
    names, board_points, robot_points, reaches = [], [], [], []
    for name, joint_angles in touched:
        tip, _ = kinematics.gripper_position_for(joint_angles, jaw_tip_settings, arm_model_only)
        centre = kinematics.square_center_on_board(chess.parse_square(name), board_settings)
        names.append(name)
        board_points.append([centre[0], centre[1], 0.0])
        robot_points.append(tip)
        reaches.append(math.hypot(tip[0], tip[1]))
    board_points, robot_points = np.array(board_points), np.array(robot_points)

    print("\nDistances between touches, arm model vs real board:")
    distance_errors = []
    for first, second in itertools.combinations(range(len(names)), 2):
        measured = np.linalg.norm(robot_points[first] - robot_points[second])
        real = np.linalg.norm(board_points[first] - board_points[second])
        distance_errors.append(measured - real)
        print(f"  {names[first]}-{names[second]}: {measured * 1000:6.1f} mm vs {real * 1000:6.1f} mm "
              f"({(measured - real) * 1000:+.1f})")

    # Place the real board where it fits the touches best; what's left over is the arm model's own error.
    board_to_robot = fit_board(board_points, robot_points)
    fitted = (board_to_robot[:3, :3] @ board_points.T).T + board_to_robot[:3, 3]
    errors_in_board_frame = (board_to_robot[:3, :3].T @ (robot_points - fitted).T).T
    print("\nError at each touch after placing the board where it fits best (sorted by reach, so a pattern shows):")
    for index in np.argsort(reaches):
        error = errors_in_board_frame[index]
        print(f"  {names[index]} (reach {reaches[index]:.3f} m): {np.linalg.norm(error) * 1000:5.1f} mm  "
              f"along files {error[0] * 1000:+.1f}, along ranks {error[1] * 1000:+.1f}, height {error[2] * 1000:+.1f}")

    heights = robot_points[:, 2]
    worst = float(np.max(np.linalg.norm(errors_in_board_frame, axis=1)))
    print(f"\nLargest distance error {max(abs(e) for e in distance_errors) * 1000:.1f} mm, "
          f"largest error after the fit {worst * 1000:.1f} mm.")
    print(f"Height of the touches above the robot's base: {heights.min():+.3f} to {heights.max():+.3f} m "
          f"(the board sits {math.degrees(math.acos(np.clip(board_to_robot[2, 2], -1, 1))):.1f} deg off level).")

    if len(names) >= 5:  # fewer touches can't separate joint errors from the board's placement
        zero_errors, largest_left = estimate_joint_zero_errors(touched, board_points, board_to_robot,
                                                               jaw_tip_settings, arm_model_only)
        print("\nJoint zero errors that would best explain this, as the amount to ADD to the arm's reading to get "
              "the true angle (rough, about +-1 deg; a steady 2+ deg is worth fixing with lerobot-calibrate):")
        for joint, zero_error in zero_errors.items():
            print(f"  {joint}: {zero_error:+.1f} deg")
        print(f"With those taken into account the largest error would be {largest_left * 1000:.1f} mm. If that is "
              "still large, the problem is not a joint zero (check fixed_jaw_tip_m, loose parts, or the touches).")
    return worst


def main(command_line_args: list[str] | None = None) -> int:
    """Run the check described at the top of this file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--squares", nargs="+", default=DEFAULT_SQUARES, help="squares to touch, spread out")
    args = parser.parse_args(command_line_args)
    for name in args.squares:
        if name not in chess.SQUARE_NAMES:
            parser.error(f"not a square: {name}")
    if len(args.squares) < 3:
        parser.error("touch at least 3 squares (not all on one line)")
    with open("config/arm.yaml") as f:
        arm_settings = yaml.safe_load(f)
    with open("config/board.yaml") as f:
        board_settings = yaml.safe_load(f)
    with open("config/hardware.yaml") as f:
        arm_connection = yaml.safe_load(f)["arm"]
    arm_model_only = {"arm_model": RobotKinematics(arm_settings["urdf_path"], arm_settings["target_frame"],
                                                   kinematics.BODY_JOINTS)}
    jaw_tip_settings = dict(arm_settings, tcp_offset_m=arm_settings["fixed_jaw_tip_m"])

    robot = open_limp_follower(arm_connection)
    print("The arm's motors are OFF: hold the arm, it is limp. The live line shows the fixed jaw's tip.")
    touched = []
    try:
        for name in args.squares:
            joint_angles = record_held_pose(robot, f"Touch the fixed jaw's tip to the centre of {name}, on the board.",
                                            jaw_tip_settings, arm_model_only)
            if joint_angles is None:
                break
            touched.append((name, joint_angles))
    finally:
        robot.bus.disconnect(disable_torque=True)
    if len(touched) < 3:
        print("Fewer than 3 touches: nothing to score.")
        return 1
    worst = score_touches(touched, arm_settings, board_settings, arm_model_only)
    verdict = "GOOD" if worst <= arm_settings["calibration_max_error_m"] else "NOT GOOD ENOUGH"
    print(f"\n{verdict}: largest error {worst * 1000:.1f} mm (limit calibration_max_error_m = "
          f"{arm_settings['calibration_max_error_m'] * 1000:.1f} mm).")
    return 0 if verdict == "GOOD" else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Run by hand (NOT collected by pytest): python tests/hardware/pick_place.py e2 e4 [--capture] [--mock]

Picks up the piece on the first square and puts it on the second. With --capture it first takes the piece on the
second square to the graveyard. --mock uses the pretend arm (nothing moves) and prints the joint path as it runs,
in real time, then a summary. Without --mock the REAL ARM MOVES (its driver comes in milestone 4).
Ctrl-C parks the arm and turns the motors off; a second Ctrl-C turns them off at once.
"""
import argparse
import os
import sys
import time

import chess
import numpy as np
import yaml

# Run as a script from the repo root, so make the project folders importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from control import kinematics, motion  # noqa: E402
from control.arm import Arm, MockArm  # noqa: E402

PRINT_EVERY_S = 0.25


class PrintingMockArm(MockArm):
    """The pretend arm, also printing where it is a few times a second and keeping every target it was sent."""

    def __init__(self, hardware_settings, arm_settings, starting_joint_angles, describe):
        super().__init__(hardware_settings, arm_settings, starting_joint_angles)
        self.describe = describe
        self.history = [(time.monotonic(), self.read_joint_angles())]
        self.last_print_time = 0.0

    def set_joint_targets(self, targets):
        sent = super().set_joint_targets(targets)
        now = time.monotonic()
        gripper_only = list(targets) == ["gripper"]
        if now - self.last_print_time >= PRINT_EVERY_S or gripper_only:
            self.last_print_time = now
            label = "  <- gripper" if gripper_only else ""
            print(f"{now - self.history[0][0]:6.2f} s  {self.describe(self.read_joint_angles())}{label}")
        self.history.append((now, self.read_joint_angles()))
        return sent


def main(command_line_args: list[str] | None = None) -> int:
    """Run the pick-and-place described at the top of this file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("start", help="square to pick from, e.g. e2")
    parser.add_argument("end", help="square to put it on, e.g. e4")
    parser.add_argument("--capture", action="store_true", help="first take the piece on END to the graveyard")
    parser.add_argument("--piece", default="pawn", help="the piece being moved (for its height)")
    parser.add_argument("--captured-piece", default="pawn", help="the piece taken with --capture")
    parser.add_argument("--mock", action="store_true", help="use the pretend arm")
    args = parser.parse_args(command_line_args)
    start, end = chess.parse_square(args.start), chess.parse_square(args.end)
    settings_by_file = {}
    for name in ("arm", "board", "hardware"):
        with open(f"config/{name}.yaml") as f:
            settings_by_file[name] = yaml.safe_load(f)
    arm_settings, board_settings = settings_by_file["arm"], settings_by_file["board"]
    arm_calibration = kinematics.load_arm_calibration("calibration/data", arm_settings, allow_rough_defaults=args.mock)
    settings = {"arm": arm_settings, "board": board_settings, "arm_calibration": arm_calibration}

    piece_heights = {start: board_settings["piece_height_m"][args.piece]}
    steps = [("move", start, end)]
    if args.capture:
        piece_heights[end] = board_settings["piece_height_m"][args.captured_piece]
        steps = [("remove", end)] + steps
    waypoints = motion.plan_waypoints(steps, piece_heights, settings)  # everything planned before anything moves
    robot_to_board = np.linalg.inv(arm_calibration["board_to_robot_transform"])

    def describe(joint_angles):
        tip, tilt = kinematics.gripper_position_for(joint_angles, arm_settings, arm_calibration)
        on_board = (robot_to_board @ np.append(tip, 1.0))[:3]
        angles = " ".join(f"{joint_angles[joint]:+7.1f}" for joint in kinematics.BODY_JOINTS)
        return (f"joints {angles}  gripper {joint_angles['gripper']:5.1f} | tip on board x {on_board[0]:+.3f} "
                f"y {on_board[1]:+.3f} height {on_board[2]:+.3f} m, tilt {tilt:4.1f}")

    print(f"Steps {steps}: {len(waypoints)} waypoints planned.")
    print("joint order: " + " ".join(kinematics.BODY_JOINTS))
    if args.mock:
        arm = PrintingMockArm(settings_by_file["hardware"], arm_settings, arm_calibration["park_pose"], describe)
    else:
        arm = Arm(settings_by_file["hardware"], arm_settings)
    arm.connect()
    try:
        motion.run_waypoints(arm, waypoints, settings)
        motion.park(arm, settings)
    except KeyboardInterrupt:
        print("\nStopped: parking, then motors off (Ctrl-C again to turn them off now).")
        try:
            motion.park(arm, settings)
        except KeyboardInterrupt:
            pass
        return 1
    finally:
        arm.turn_off_motors()
        arm.disconnect()

    if args.mock:
        print_summary(arm.history, arm_settings, arm_calibration, robot_to_board)
    return 0


def print_summary(history: list, arm_settings: dict, arm_calibration: dict, robot_to_board: np.ndarray) -> None:
    """How long it took, the biggest joint step per tick against the speed limit, and the lowest the tip went."""
    tick_limit = arm_settings["max_joint_speed_deg_s"] * arm_settings["max_speed_scale"] / arm_settings["control_hz"]
    biggest_step = max(abs(after[joint] - before[joint]) for (_, before), (_, after) in zip(history, history[1:])
                       for joint in kinematics.BODY_JOINTS)
    heights = []
    for _, joint_angles in history:
        tip, _ = kinematics.gripper_position_for(joint_angles, arm_settings, arm_calibration)
        heights.append((robot_to_board @ np.append(tip, 1.0))[2])
    print(f"\nTook {history[-1][0] - history[0][0]:.1f} s, {len(history) - 1} targets sent.")
    print(f"Biggest joint step per tick {biggest_step:.2f} deg (speed limit allows {tick_limit:.2f}).")
    print(f"Lowest tip height {min(heights):+.3f} m above the board (min_z_m {arm_settings['min_z_m']}).")


if __name__ == "__main__":
    raise SystemExit(main())

"""Run by hand (NOT collected by pytest): python tests/hardware/pick_place.py e2 e4 [--capture] [--mock]
                                         python tests/hardware/pick_place.py --hover a1 h1 h8 a8 d4 e5 [--mock]

Picks up the piece on the first square and puts it on the second. With --capture it first takes the piece on the
second square to the graveyard. Prints the plan in words, parks slowly, runs it, parks, and prints how long it took.
--hover (no pieces needed) instead goes down to hover_check_height_m above each square in turn and waits for Enter,
so you can check the gripper tip is over the centre.
Without --mock the REAL ARM MOVES. --mock is a dry run on the pretend arm (to see the move, use tools/show_path.py
instead). Ctrl-C parks the arm and turns the motors off; a second Ctrl-C turns them off at once.
"""
import argparse
import os
import sys
import time

import chess
import yaml

# Run as a script from the repo root, so make the project folders importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from control import kinematics, motion  # noqa: E402
from control.arm import Arm, MockArm  # noqa: E402
from tools.show_path import describe_plan, load_park_pose  # noqa: E402


class RecordingMockArm(MockArm):
    """The pretend arm, also keeping every target it was sent (with the time) for the summary."""

    def __init__(self, hardware_settings, arm_settings, starting_joint_angles):
        super().__init__(hardware_settings, arm_settings, starting_joint_angles)
        self.history = [(time.monotonic(), self.read_joint_angles())]

    def set_joint_targets(self, targets):
        sent = super().set_joint_targets(targets)
        self.history.append((time.monotonic(), self.read_joint_angles()))
        return sent


def hover_legs(squares: list[int], settings: dict) -> list[list[tuple]]:
    """For each square, the waypoints from the previous spot to above it and down to hover_check_height_m."""
    arm_settings = settings["arm"]
    path = {"waypoints": [], "joints": None, "position": None,
            "last_joints": motion.body_joints(settings["arm_calibration"]["park_pose"])}
    legs = []
    for square in squares:
        start_of_leg = len(path["waypoints"])
        x_y = kinematics.square_center_on_board(square, settings["board"])
        if path["position"] is not None:
            motion.go_along(path, path["position"][:2], arm_settings["travel_height_m"], settings, off_board=False)
        motion.go_along(path, x_y, arm_settings["travel_height_m"], settings, off_board=False)
        motion.go_along(path, x_y, arm_settings["hover_check_height_m"], settings, off_board=False)
        legs.append(path["waypoints"][start_of_leg:])
    return legs


def main(command_line_args: list[str] | None = None) -> int:
    """Run the pick-and-place described at the top of this file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("squares", nargs="+", help="START END, e.g. e2 e4 (with --hover: the squares to visit)")
    parser.add_argument("--hover", action="store_true", help="only hover over each square, to check the positions")
    parser.add_argument("--capture", action="store_true", help="first take the piece on END to the graveyard")
    parser.add_argument("--piece", default="pawn", help="the piece being moved (for its height)")
    parser.add_argument("--captured-piece", default="pawn", help="the piece taken with --capture")
    parser.add_argument("--mock", action="store_true", help="use the pretend arm")
    args = parser.parse_args(command_line_args)
    if not args.hover and len(args.squares) != 2:
        parser.error("give two squares, START and END")
    squares = [chess.parse_square(name) for name in args.squares]
    settings_by_file = {}
    for name in ("arm", "board", "hardware"):
        with open(f"config/{name}.yaml") as f:
            settings_by_file[name] = yaml.safe_load(f)
    arm_settings, board_settings = settings_by_file["arm"], settings_by_file["board"]
    arm_calibration = kinematics.load_arm_calibration("calibration/data", arm_settings, board_settings,
                                                      load_park_pose(), allow_rough_defaults=args.mock)
    settings = {"arm": arm_settings, "board": board_settings, "arm_calibration": arm_calibration}

    # Everything is planned before anything moves.
    if args.hover:
        legs = hover_legs(squares, settings)
        waypoints = [waypoint for leg in legs for waypoint in leg]
    else:
        start, end = squares
        piece_heights = {start: board_settings["piece_height_m"][args.piece]}
        steps = [("move", start, end)]
        if args.capture:
            piece_heights[end] = board_settings["piece_height_m"][args.captured_piece]
            steps = [("remove", end)] + steps
        waypoints = motion.plan_waypoints(steps, piece_heights, settings)
    print(f"Plan ({len(waypoints)} waypoints):")
    for number, line in enumerate(describe_plan(waypoints, settings), start=1):
        print(f"  {number:2d}. {line}")

    if args.mock:
        arm = RecordingMockArm(settings_by_file["hardware"], arm_settings, arm_calibration["park_pose"])
    else:
        arm = Arm(settings_by_file["hardware"], arm_settings)
    arm.connect()
    try:
        # The arm may be anywhere when the motors come on, so first go to the park pose, slowly: every plan
        # starts from there.
        print("Parking slowly first...")
        motion.park(arm, {**settings, "arm": dict(arm_settings, max_speed_scale=arm_settings["power_up_speed_scale"])})
        print("Running..." + (" (pretend arm, real speed)" if args.mock else ""))
        if args.hover:
            for name, leg in zip(args.squares, legs):
                motion.run_waypoints(arm, leg, settings)
                input(f"Over {name}: is the tip above the centre? Press Enter for the next square. ")
        else:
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
        history = arm.history
        fastest = max(abs(after[joint] - before[joint]) for (_, before), (_, after) in zip(history, history[1:])
                      for joint in kinematics.BODY_JOINTS) * arm_settings["control_hz"]
        limit = arm_settings["max_joint_speed_deg_s"] * arm_settings["max_speed_scale"]
        print(f"Done in {history[-1][0] - history[0][0]:.1f} s, parked. Fastest joint {fastest:.0f} deg/s "
              f"(limit {limit:.0f}).")
    else:
        print("Done, parked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

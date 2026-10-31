"""Run by hand (NOT collected by pytest): python tests/hardware/pick_place.py e2 e4 [--capture] [--mock]
                                         python tests/hardware/pick_place.py --hover a1 h1 h8 a8 d4 e5 [--mock]
                                         python tests/hardware/pick_place.py --corners [--mock]
                                         python tests/hardware/pick_place.py --every-other-square [--mock]

Picks up the piece on the first square and puts it on the second. With --capture it first takes the piece on the
second square to the graveyard. Prints the plan in words, parks slowly, runs it, parks, and prints how long it took.
--hover (no pieces needed) instead goes down to hover_check_height_m above each square in turn and waits for Enter,
so you can check the gripper tip is over the centre.
--corners (no pieces needed) goes back to the four corner poses recorded by calibration/arm_board.py, shifted straight
up so the jaw tip is hover_check_height_m above each spot it touched, and waits for Enter at each. The arm keeps the
shape you held it in; between corners it lifts to travel_height_m, or as high as it can reach there.
--every-other-square (no pieces needed) goes hover_check_height_m above the centre of every other square (a1, c1, ...,
row by row), pausing hover_check_pause_s at each. Each square's pose is blended from the four recorded corner poses,
the same way the board's squares are blended from its corners. It moves in straight lines at that height; a row the
arm can't do that high (near its base) is flown lower, in path_step_m steps, and it says so.
Without --mock the REAL ARM MOVES. --mock is a dry run on the pretend arm (to see the move, use tools/show_path.py
instead). Ctrl-C, or the arm not arriving, parks the arm and turns the motors off; a second Ctrl-C turns them off
at once.
"""
import argparse
import math
import os
import sys
import time

import chess
import numpy as np
import yaml

# Run as a script from the repo root, so make the project folders importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from control import kinematics, motion  # noqa: E402
from calibration.arm_board import CORNERS  # noqa: E402
from control.arm import Arm, MockArm  # noqa: E402
from tools.show_path import describe_plan, load_park_pose  # noqa: E402


AIM_ROUNDS = 3  # --every-other-square: aiming rounds per pose; each shrinks the jaw tip's miss many times over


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
        x_y = kinematics.grip_spot_on_board(square, settings["board"], settings["arm"])
        if path["position"] is not None:
            motion.go_along(path, path["position"][:2], arm_settings["travel_height_m"], settings, off_board=False)
        motion.go_along(path, x_y, arm_settings["travel_height_m"], settings, off_board=False)
        motion.go_along(path, x_y, arm_settings["hover_check_height_m"], settings, off_board=False)
        legs.append(path["waypoints"][start_of_leg:])
    return legs


def corner_legs(arm_board_file: str, settings: dict) -> list[tuple[str, list[tuple]]]:
    """For each recorded corner: (name, waypoints up from the previous corner, across, and down to just above it).

    The gripper starts from the pose recorded at the corner and is moved straight up in steps of path_step_m,
    each search starting from the last, so the arm keeps the shape you held it in. Between corners it
    lifts to travel_height_m, or as high as it can reach there. Raises ValueError if it can't lift at all.
    """
    arm_settings, arm_model = settings["arm"], settings["arm_calibration"]["arm_model"]
    with open(arm_board_file) as f:
        samples = [sample for sample in yaml.safe_load(f)["samples"] if sample["spot"] != "graveyard"]
    legs, previous_travel_pose = [], None
    for sample in samples:
        held = np.array([sample["joint_angles"][joint] for joint in kinematics.BODY_JOINTS])
        held_frame = arm_model.forward_kinematics(held)
        # Climb from the touch path_step_m at a time up to travel_height_m, each search starting from the last.
        step = arm_settings["path_step_m"]
        heights = [step * i for i in range(1, int(arm_settings["travel_height_m"] / step + 1e-9) + 1)]
        joints, poses = held, []
        for height in heights:
            target = held_frame.copy()
            target[2, 3] += height  # the whole gripper moves straight up, so the jaw tip does too
            # Steer only the position: near full stretch (h8, a8) the arm can't also keep the exact orientation
            # while it rises, and trying makes the search jump. Starting from the held pose, the tilt drifts little.
            found = arm_model.inverse_kinematics(joints, target, position_weight=1.0, orientation_weight=0.0,
                                                 max_iters=arm_settings["ik_max_iters"])
            missed_by = np.linalg.norm(arm_model.forward_kinematics(found)[:3, 3] - target[:3, 3])
            # A big joint change for a small lift means the arm would switch to another shape: stop there.
            if missed_by > arm_settings["ik_pos_tol_m"] or np.abs(found - joints).max() > arm_settings["max_joint_step_deg"]:
                break
            joints = found
            poses.append((height, ("go_to", dict(zip(kinematics.BODY_JOINTS, map(float, found))))))
        # Stop at hover_check_height_m, or as high as the arm got if that's lower.
        stop_poses = [pose for height, pose in poses if height <= arm_settings["hover_check_height_m"] + 1e-9]
        if not stop_poses:
            raise ValueError(f"can't lift even {step * 100:.0f} cm above the {sample['spot']} corner")
        stop_height = poses[len(stop_poses) - 1][0]
        lift = poses[-1][0]
        print(f"{sample['spot']} corner: stops {stop_height * 100:.0f} cm above it, lifts to {lift * 100:.0f} cm "
              "between corners")
        travel_pose = poses[-1][1]
        # Up from the previous corner first, so the arm never sweeps low across the board; then down in steps.
        going_down = [pose for height, pose in reversed(poses) if height >= stop_height - 1e-9]
        leg = ([previous_travel_pose] if previous_travel_pose else []) + going_down
        legs.append((sample["spot"], leg))
        previous_travel_pose = travel_pose
    return legs


def blend_corners(along_files: float, along_ranks: float, corner_values: list[np.ndarray]) -> np.ndarray:
    """Mix four values recorded at a1, h1, h8, a8, weighting each by how close the spot is to that corner.

    `along_files` is 0 at a1 and 1 at h1; `along_ranks` is 0 at a1 and 1 at a8 (as in kinematics.board_point_to_robot).
    """
    a1, h1, h8, a8 = corner_values
    return ((1 - along_files) * (1 - along_ranks) * a1 + along_files * (1 - along_ranks) * h1
            + along_files * along_ranks * h8 + (1 - along_files) * along_ranks * a8)


def every_other_square_legs(arm_board_file: str, settings: dict) -> list[tuple[str, list[tuple]]]:
    """For every other square, row by row: (name, waypoints from the previous square to above its centre).

    The tip spot and the joint angles recorded at the four corners are each blended for the square, and the search
    starts from the blended joint angles, so the arm keeps the shape you held at the corners. Each row is flown at
    hover_check_height_m, or lower in path_step_m steps if the arm can't do the whole row that high (near its base
    the wrist runs out of bend). Raises ValueError if a row can't be done even at the lowest step.
    """
    arm_settings, board_settings = settings["arm"], settings["board"]
    arm_model = settings["arm_calibration"]["arm_model"]
    jaw_tip = np.array(arm_settings["fixed_jaw_tip_m"])
    with open(arm_board_file) as f:
        samples = {sample["spot"]: sample["joint_angles"] for sample in yaml.safe_load(f)["samples"]}
    corner_joints = [np.array([samples[name][joint] for joint in kinematics.BODY_JOINTS]) for name in CORNERS]
    corner_frames = [arm_model.forward_kinematics(joints) for joints in corner_joints]
    corner_tips = [frame[:3, 3] + frame[:3, :3] @ jaw_tip for frame in corner_frames]
    playing_area = 8 * board_settings["square_size_m"]

    def pose_over(spot):
        """Joints with the jaw tip spot[2] above board spot (spot[0], spot[1]), or None if the arm can't get there."""
        along_files, along_ranks = spot[0] / playing_area, spot[1] / playing_area
        joints = blend_corners(along_files, along_ranks, corner_joints)
        wanted_tip = blend_corners(along_files, along_ranks, corner_tips) + [0.0, 0.0, spot[2]]
        # The search steers the gripper frame, not the jaw tip; a few rounds of "aim, see where the tip lands,
        # shift the aim by the miss" take care of the small offset between them.
        for _ in range(AIM_ROUNDS):
            frame = arm_model.forward_kinematics(joints)
            target = frame.copy()
            target[:3, 3] += wanted_tip - (frame[:3, 3] + frame[:3, :3] @ jaw_tip)
            # Position only, starting from the blended corner pose (see corner_legs for why).
            joints = arm_model.inverse_kinematics(joints, target, position_weight=1.0, orientation_weight=0.0,
                                                  max_iters=arm_settings["ik_max_iters"])
        frame = arm_model.forward_kinematics(joints)
        missed_by = np.linalg.norm(frame[:3, 3] + frame[:3, :3] @ jaw_tip - wanted_tip)
        return joints if missed_by <= arm_settings["ik_pos_tol_m"] else None

    def plan_stretch(start, end, previous_joints):
        """Poses every path_step_m along the straight line from spot `start` to spot `end` (x, y, height; start
        None = from the park pose, one direct move). None if a spot can't be reached or a joint would jump."""
        if start is None:
            spots = [end]
        else:
            pieces = max(1, math.ceil(np.linalg.norm(end - start) / arm_settings["path_step_m"]))
            spots = [start + (end - start) * i / pieces for i in range(1, pieces + 1)]
        poses = []
        for spot in spots:
            joints = pose_over(spot)
            if joints is None:
                return None
            if previous_joints is not None and np.abs(joints - previous_joints).max() > arm_settings["max_joint_step_deg"]:
                return None  # the arm would switch to another shape
            poses.append(joints)
            previous_joints = joints
        return poses

    legs, previous_spot, previous_joints = [], None, None
    for rank in range(8):
        files = [file for file in range(8) if (file + rank) % 2 == 0]
        row = [chess.square(file, rank) for file in (files if rank % 2 == 0 else files[::-1])]  # snake
        height = arm_settings["hover_check_height_m"]
        while True:
            row_legs, spot, joints = [], previous_spot, previous_joints
            for square in row:
                square_spot = np.array([*kinematics.grip_spot_on_board(square, board_settings, arm_settings), height])
                poses = plan_stretch(spot, square_spot, joints)
                if poses is None:
                    break
                row_legs.append((chess.square_name(square), [("go_to", dict(zip(kinematics.BODY_JOINTS, map(float, pose))))
                                                             for pose in poses]))
                spot, joints = square_spot, poses[-1]
            if len(row_legs) == len(row):
                break
            height -= arm_settings["path_step_m"]
            if height < arm_settings["min_z_m"]:
                raise ValueError(f"can't fly over rank {rank + 1} even at the lowest height")
        if height < arm_settings["hover_check_height_m"] - 1e-9:
            print(f"rank {rank + 1}: only {height * 100:.0f} cm up (the arm can't do the whole row higher)")
        legs += row_legs
        previous_spot, previous_joints = spot, joints
    return legs


def main(command_line_args: list[str] | None = None) -> int:
    """Run the pick-and-place described at the top of this file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("squares", nargs="*", help="START END, e.g. e2 e4 (with --hover: the squares to visit)")
    parser.add_argument("--hover", action="store_true", help="only hover over each square, to check the positions")
    parser.add_argument("--corners", action="store_true", help="go just above the four recorded board corners")
    parser.add_argument("--every-other-square", action="store_true",
                        help="hover over every other square, blended from the recorded corner poses")
    parser.add_argument("--capture", action="store_true", help="first take the piece on END to the graveyard")
    parser.add_argument("--piece", default="pawn", help="the piece being moved (for its height)")
    parser.add_argument("--captured-piece", default="pawn", help="the piece taken with --capture")
    parser.add_argument("--mock", action="store_true", help="use the pretend arm")
    args = parser.parse_args(command_line_args)
    if (args.corners or args.every_other_square) and args.squares:
        parser.error("--corners and --every-other-square take no squares")
    if args.hover and not args.squares:
        parser.error("give the squares to hover over")
    if not (args.hover or args.corners or args.every_other_square) and len(args.squares) != 2:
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
    names, legs = None, None
    try:
        if args.corners or args.every_other_square:
            make_legs = corner_legs if args.corners else every_other_square_legs
            named_legs = make_legs("calibration/data/arm_board.yaml", settings)
            names, legs = [name for name, _ in named_legs], [leg for _, leg in named_legs]
            waypoints = [waypoint for leg in legs for waypoint in leg]
        elif args.hover:
            names, legs = args.squares, hover_legs(squares, settings)
            waypoints = [waypoint for leg in legs for waypoint in leg]
        else:
            start, end = squares
            piece_heights = {start: board_settings["piece_height_m"][args.piece]}
            steps = [("move", start, end)]
            if args.capture:
                piece_heights[end] = board_settings["piece_height_m"][args.captured_piece]
                steps = [("remove", end)] + steps
            waypoints = motion.plan_waypoints(steps, piece_heights, settings)
    except ValueError as problem:
        print(f"Can't plan this: {problem}")
        return 1
    print(f"Plan ({len(waypoints)} waypoints):")
    if args.every_other_square:
        print(f"  {settings['arm']['hover_check_height_m'] * 100:.0f} cm (lower where said above) above the centre of "
              + ", ".join(names))
    elif args.corners:
        for name in names:
            print(f"  up, over to the {name} corner, down until the jaw tip is "
                  f"{settings['arm']['hover_check_height_m'] * 100:.0f} cm above where it touched")
    else:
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
        if args.every_other_square:
            for name, leg in zip(names, legs):
                motion.run_waypoints(arm, leg, settings)
                print(f"over {name}")
                time.sleep(arm_settings["hover_check_pause_s"])
        elif args.hover or args.corners:
            target = "the corner" if args.corners else "the centre"
            for name, leg in zip(names, legs):
                motion.run_waypoints(arm, leg, settings)
                input(f"Over {name}: is the tip above {target}? Press Enter for the next one. ")
        else:
            motion.run_waypoints(arm, waypoints, settings)
        motion.park(arm, settings)
    except (KeyboardInterrupt, RuntimeError) as reason:
        print(f"\nStopped{': ' + str(reason) if isinstance(reason, RuntimeError) else ''}. Parking, then motors off "
              "(Ctrl-C again to turn them off now).")
        try:
            motion.park(arm, settings)
        except KeyboardInterrupt:
            pass
        except RuntimeError as problem:
            # Parking failed too: don't let the arm drop without warning.
            try:
                input(f"Couldn't park ({problem}). Hold the arm, then press Enter to turn the motors off. ")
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

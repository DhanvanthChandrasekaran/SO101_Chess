"""Move the limp follower arm by hand to the board's four corners and the graveyard, so it learns where they are.

Usage: python calibration/arm_board.py [--output-folder DIR]
       python calibration/arm_board.py --refit
The arm's motors stay switched OFF the whole time, so the arm goes limp: hold it when it starts.
Touch the fixed jaw's tip to the outer corners of the playing area (the corner of the squares, on the board surface)
in the order a1, h1, h8, a8, then to the graveyard spot (where captured pieces should land), pressing Enter at each.
Every square is then found by dividing the edges between the corners into 8. Writes calibration/data/arm_board.yaml,
then square_poses.yaml: the arm's joint angles at every height a move uses over each square and the graveyard (needs
config/park_pose.yaml: the jaws are turned as in the park pose).
--refit: recompute both from the saved joint angles with the current config (no arm needed). Run it after changing
heights, piece heights or tcp_offset_m in config/, or after a new park pose.
Type q and Enter to stop.
"""
import argparse
import math
import os
import sys
import threading
import time

import chess
import numpy as np
import yaml
from lerobot.model.kinematics import RobotKinematics

# Run as a script from the repo root, so make the project folders importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from control import kinematics  # noqa: E402

CORNERS = ["a1", "h1", "h8", "a8"]  # in order round the board
GRAVEYARD = "graveyard"
PARK_POSE_FILE = "config/park_pose.yaml"
SCREEN_REFRESH_S = 0.1


def open_limp_follower(arm_connection: dict):
    """Connect to the follower's motors only and switch their torque off. Never switches it back on.

    lerobot's own robot.connect() turns the torque on at the end, and the arm could jump to an old target.
    """
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    robot = SO101Follower(SO101FollowerConfig(port=arm_connection["port"], id=arm_connection["id"]))
    robot.bus.connect()
    robot.bus.disable_torque()
    if not robot.bus.is_calibrated:
        robot.bus.disconnect(disable_torque=True)
        raise SystemExit(f"the motors don't match lerobot's calibration '{arm_connection['id']}': run lerobot-calibrate")
    return robot


def read_joint_angles(robot) -> dict[str, float]:
    """All 6 joints right now, in lerobot degrees (gripper 0-100)."""
    return {joint: float(angle) for joint, angle in robot.bus.sync_read("Present_Position").items()}


def wait_for_enter() -> dict:
    """Start waiting for the user to press Enter in the background; the result dict gets the typed text."""
    typed = {}

    def wait():
        typed["text"] = input().strip().lower()
    threading.Thread(target=wait, daemon=True).start()
    return typed


def record_held_pose(robot, instruction: str, arm_settings: dict, arm_model_only: dict) -> dict[str, float] | None:
    """Show the gripper tip live until Enter, then return the joint angles averaged while held still. None on q."""
    print(f"\n{instruction}\nPress Enter when it's in place (q + Enter to stop).")
    typed = wait_for_enter()
    while "text" not in typed:
        tip, tilt = kinematics.gripper_position_for(read_joint_angles(robot), arm_settings, arm_model_only)
        print(f"\rtip from base x {tip[0]:+.3f} y {tip[1]:+.3f} z {tip[2]:+.3f} m, tilt {tilt:5.1f} deg",
              end="", flush=True)
        time.sleep(SCREEN_REFRESH_S)
    print()
    if typed["text"] == "q":
        return None

    # Average a short burst of readings so a tiny wobble of the hand doesn't matter.
    readings = []
    end_time = time.monotonic() + arm_settings["calibration_sample_s"]
    while time.monotonic() < end_time:
        readings.append(read_joint_angles(robot))
    return {joint: float(np.mean([reading[joint] for reading in readings])) for joint in readings[0]}


def make_arm_board(samples: list[dict], arm_settings: dict, board_settings: dict, arm_model_only: dict) -> dict:
    """Work out the touched points from the samples, print how good they look, and return arm_board.yaml's contents."""
    jaw_tip_settings = dict(arm_settings, tcp_offset_m=arm_settings["fixed_jaw_tip_m"])
    tips = {sample["spot"]: kinematics.gripper_position_for(sample["joint_angles"], jaw_tip_settings, arm_model_only)[0]
            for sample in samples}
    corners = np.array([tips[name] for name in CORNERS])
    playing_area = 8 * board_settings["square_size_m"]
    error_limit = arm_settings["calibration_max_error_m"]

    def report(label: str, measured: float, expected: float) -> None:
        warning = "  <-- off by more than calibration_max_error_m" if abs(measured - expected) > error_limit else ""
        print(f"  {label}: {measured * 1000:6.1f} mm vs {expected * 1000:6.1f} mm "
              f"({(measured - expected) * 1000:+.1f}){warning}")

    print("\nBoard edges and diagonals, measured vs real:")
    for index, name in enumerate(CORNERS):
        next_name = CORNERS[(index + 1) % 4]
        report(f"{name}-{next_name} edge", np.linalg.norm(tips[name] - tips[next_name]), playing_area)
    report("a1-h8 diagonal", np.linalg.norm(tips["a1"] - tips["h8"]), playing_area * math.sqrt(2))
    report("h1-a8 diagonal", np.linalg.norm(tips["h1"] - tips["a8"]), playing_area * math.sqrt(2))

    # The board is flat, so the four corners should lie on one plane.
    middle = corners.mean(axis=0)
    _, _, directions = np.linalg.svd(corners - middle)
    board_up = directions[2] if directions[2][2] > 0 else -directions[2]
    print("\nHow far each corner is from the flat plane through all four (should be about 0):")
    for name, corner in zip(CORNERS, corners):
        print(f"  {name}: {(corner - middle) @ board_up * 1000:+.1f} mm")
    print(f"The board is tilted {math.degrees(math.acos(min(1.0, board_up[2]))):.1f} deg from the arm's level.")

    corners_on_board = playing_area * np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    arm_calibration = {"board_corners_from_robot": corners, "playing_area_m": playing_area,
                       "board_to_robot_transform": kinematics.fit_board(corners_on_board, corners)}
    graveyard = kinematics.robot_point_to_board(tips[GRAVEYARD], arm_calibration)
    print(f"\nGraveyard: {graveyard[0] * 100:.1f} cm along the files and {graveyard[1] * 100:.1f} cm along the ranks "
          f"from the a1 corner, {graveyard[2] * 100:+.1f} cm from the board's surface height.")
    return {"corners_from_robot": corners.tolist(), "graveyard_from_robot": tips[GRAVEYARD].tolist(),
            "playing_area_m": float(playing_area), "samples": samples}


def make_square_poses(arm_settings: dict, board_settings: dict, arm_calibration: dict) -> dict:
    """Joint angles at every height a move uses over each square and the graveyard, and how high each spot reaches.

    Uses kinematics.joint_angles_over in one climb per spot, each height starting from the one below, so a spot's
    poses form one smooth lift. Saves only the heights each spot reaches,
    and prints the spots that are carried lower or can't reach some grip or release heights.
    """
    piece_heights = {name: height for name, height in board_settings["piece_height_m"].items() if height is not None}
    grip_heights = {name: arm_settings["grip_height_frac"] * height for name, height in piece_heights.items()}
    # Same carry height as motion.plan_waypoints: clear a standing piece's top with this one hanging below the jaws.
    carry_heights = {name: max(arm_settings["travel_height_m"], height + arm_settings["hover_height_m"])
                     for name, height in piece_heights.items()}
    graveyard_x, graveyard_y, graveyard_height = arm_calibration["graveyard_on_board"]
    spots = {chess.square_name(square): kinematics.grip_spot_on_board(square, board_settings, arm_settings)
             for square in chess.SQUARES}
    spots[GRAVEYARD] = (graveyard_x, graveyard_y)

    saved, capped, missing = {}, [], []
    for name, board_x_y in spots.items():
        if name == GRAVEYARD:
            low_heights = [graveyard_height + arm_settings["graveyard_release_height_m"]]
        else:
            low_heights = sorted(set(list(grip_heights.values())
                                     + [grip + arm_settings["place_drop_m"] for grip in grip_heights.values()]))
        wanted_heights = set(low_heights) | set(carry_heights.values())
        ceiling, poses_by_height = climb(board_x_y, min(low_heights), max(carry_heights.values()), arm_settings,
                                         arm_calibration, wanted_heights)
        ceiling = 0.0 if ceiling is None else ceiling
        if ceiling < max(carry_heights.values()) - 1e-9:
            capped.append(f"{name} {ceiling * 100:.1f} cm")
        too_high = [height for height in low_heights if height > ceiling + 1e-9]
        if too_high:
            missing.append(f"{name} ({', '.join(f'{height * 100:.1f}' for height in too_high)} cm)")
        # Only heights the arm reaches here; a move needing another one can't be planned (main asks the human).
        heights = sorted(set([round(height, 6) for height in low_heights if height <= ceiling + 1e-9]
                             + [round(min(carry, ceiling), 6) for carry in carry_heights.values() if ceiling > 0]))
        poses = []
        for height in heights:
            joints = poses_by_height.get(height)
            if joints is None:  # a carry capped at the ceiling: the climb stopped there
                joints = poses_by_height.get(round(ceiling, 6))
            if joints is not None:
                poses.append({"height_m": float(height), "joint_angles": joints})
        saved[name] = {"board_x_y": [float(value) for value in board_x_y], "ceiling_m": float(ceiling), "poses": poses}
    if capped:
        print(f"Carried lower than the normal {max(carry_heights.values()) * 100:.0f} cm (the arm can't reach higher "
              f"there): {', '.join(capped)}")
    if missing:
        print("Grip or release heights the arm can't reach (moves needing them are left to the human): "
              + ", ".join(missing))
    made_with = kinematics.square_poses_made_with(arm_settings, board_settings, arm_calibration["park_pose"])
    return {"made_with": made_with, "spots": saved}


def climb(board_x_y: tuple[float, float], lowest: float, highest: float, arm_settings: dict,
          arm_calibration: dict, wanted_heights: set = frozenset()) -> tuple[float | None, dict]:
    """Go up from `lowest` to `highest` in path_step_m steps (also stopping at `wanted_heights`), each step starting
    from the pose below, until a joint would change more than max_joint_step_deg (the arm switching shape).
    Returns the highest height reached (None if `lowest` itself can't be reached) and {height rounded to 1 um:
    joint angles} for every height passed."""
    in_range = [height for height in wanted_heights if lowest <= height <= highest]
    heights = sorted(set(round(float(height), 6) for height in
                         list(np.arange(lowest, highest, arm_settings["path_step_m"])) + [highest] + in_range))
    reached, previous, poses_by_height = None, None, {}
    for height in heights:
        joints = kinematics.joint_angles_over(board_x_y, float(height), previous, arm_settings, arm_calibration)
        if joints is None:
            break
        if previous is not None and max(abs(joints[joint] - previous[joint]) for joint in joints) > \
                arm_settings["max_joint_step_deg"]:
            break
        reached, previous = float(height), joints
        poses_by_height[height] = joints
    return reached, poses_by_height


def write_square_poses(output_folder: str, arm_settings: dict, board_settings: dict) -> None:
    """Load the board just saved and write square_poses.yaml next to it."""
    if not os.path.exists(PARK_POSE_FILE):
        print(f"{PARK_POSE_FILE} is missing, so square_poses.yaml wasn't made: run calibration/park_pose.py, "
              "then calibration/arm_board.py --refit")
        return
    with open(PARK_POSE_FILE) as f:
        park_pose = yaml.safe_load(f)
    arm_calibration = kinematics.load_arm_calibration(output_folder, arm_settings, board_settings, park_pose,
                                                      allow_rough_defaults=False)
    print("Working out the arm's pose over every square (takes a minute)...")
    save_yaml(make_square_poses(arm_settings, board_settings, arm_calibration),
              os.path.join(output_folder, "square_poses.yaml"), "calibration/arm_board.py")


def save_yaml(contents: dict, path: str, written_by: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# Written by {written_by}. Do not edit by hand; rerun the script.\n")
        yaml.safe_dump(contents, f, sort_keys=False)
    print(f"Saved {path}")


def main(command_line_args: list[str] | None = None) -> int:
    """Run the calibration described at the top of this file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refit", action="store_true", help="recompute from the saved joint angles (no arm)")
    parser.add_argument("--output-folder", default="calibration/data")
    args = parser.parse_args(command_line_args)
    with open("config/arm.yaml") as f:
        arm_settings = yaml.safe_load(f)
    with open("config/board.yaml") as f:
        board_settings = yaml.safe_load(f)
    with open("config/hardware.yaml") as f:
        arm_connection = yaml.safe_load(f)["arm"]
    arm_model_only = {"arm_model": RobotKinematics(arm_settings["urdf_path"], arm_settings["target_frame"],
                                                   kinematics.BODY_JOINTS)}
    board_file = os.path.join(args.output_folder, "arm_board.yaml")

    if args.refit:
        if not os.path.exists(board_file):
            parser.error(f"{board_file} is missing: record the corners first")
        with open(board_file) as f:
            samples = yaml.safe_load(f)["samples"]
        save_yaml(make_arm_board(samples, arm_settings, board_settings, arm_model_only), board_file,
                  "calibration/arm_board.py")
        write_square_poses(args.output_folder, arm_settings, board_settings)
        return 0

    jaw_tip_settings = dict(arm_settings, tcp_offset_m=arm_settings["fixed_jaw_tip_m"])
    robot = open_limp_follower(arm_connection)
    print("The arm's motors are OFF: hold the arm, it is limp. The live line shows the fixed jaw's tip.")
    samples = []
    try:
        for name in CORNERS + [GRAVEYARD]:
            if name == GRAVEYARD:
                instruction = ("Touch the fixed jaw's tip to the graveyard spot: where captured pieces should land "
                               "(the table or a tray beside the board), within the arm's reach.")
            else:
                instruction = (f"Touch the fixed jaw's tip to the outer corner of {name}: the corner of the squares "
                               "(not of the wooden frame), on the board surface.")
            pose = record_held_pose(robot, instruction, jaw_tip_settings, arm_model_only)
            if pose is None:
                return 1
            samples.append({"spot": name, "joint_angles": pose})
    finally:
        robot.bus.disconnect(disable_torque=True)
    save_yaml(make_arm_board(samples, arm_settings, board_settings, arm_model_only), board_file,
              "calibration/arm_board.py")
    write_square_poses(args.output_folder, arm_settings, board_settings)
    print("Next: PYTHONPATH= pytest checks that the arm can reach every square and the graveyard.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Move the limp follower arm by hand to the board's four corners and the graveyard, so it learns where they are.

Usage: python calibration/arm_board.py [--output-folder DIR]
       python calibration/arm_board.py --refit
The arm's motors stay switched OFF the whole time, so the arm goes limp: hold it when it starts.
Touch the fixed jaw's tip to the outer corners of the playing area (the corner of the squares, on the board surface)
in the order a1, h1, h8, a8, then to the graveyard spot (where captured pieces should land), pressing Enter at each.
Every square is then found by dividing the edges between the corners into 8. Writes calibration/data/arm_board.yaml.
--refit: recompute arm_board.yaml from its saved joint angles with the current config (no arm needed).
Type q and Enter to stop.
"""
import argparse
import math
import os
import sys
import threading
import time

import numpy as np
import yaml
from lerobot.model.kinematics import RobotKinematics

# Run as a script from the repo root, so make the project folders importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from control import kinematics  # noqa: E402

CORNERS = ["a1", "h1", "h8", "a8"]  # in order round the board
GRAVEYARD = "graveyard"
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
    print("Next: PYTHONPATH= pytest checks that the arm can reach every square and the graveyard.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Converts "put the gripper here" into arm joint angles and back, using lerobot's arm model of the SO101."""
import math
import os

import numpy as np
import yaml
from lerobot.model.kinematics import RobotKinematics

BODY_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
PAN_LINK = "shoulder_link"  # URDF link whose origin lies on the vertical pan axis
# Rough board placement for --mock (docs/INTERFACES.md §2.7): board +x = base -y, board +y = base +x.
BOARD_FACING_ROBOT = np.array([[0.0, 1.0, 0.0],
                               [-1.0, 0.0, 0.0],
                               [0.0, 0.0, 1.0]])
CORNER_NAMES = ["a1", "h1", "h8", "a8"]  # order of the corners everywhere: round the board from a1
AIM_ROUNDS = 3  # joint_angles_over: rounds of "aim, see where the tip lands, shift the aim"; each shrinks the miss a lot
CONVERT_BACK_ROUNDS = 5
SAME_SPOT_M = 1e-6  # stored_pose: a spot or height this close to a saved one counts as the same
# arm.yaml settings the saved square poses (calibration/data/square_poses.yaml) depend on
SQUARE_POSE_SETTINGS = ["tcp_offset_m", "grip_offset_m", "grip_height_frac", "place_drop_m", "hover_height_m", "travel_height_m",
                        "graveyard_release_height_m", "path_step_m", "max_joint_step_deg", "ik_pos_tol_m",
                        "ik_max_iters", "joint_limits_deg"]  # correction rounds in robot_point_to_board; each one shrinks the error many times over


def load_arm_calibration(calibration_folder: str, arm_settings: dict, board_settings: dict,
                         park_pose: dict | None, allow_rough_defaults: bool) -> dict:
    """Load the arm model, where the board's four corners are from the robot, the graveyard and the park pose.

    `park_pose` is the contents of config/park_pose.yaml, or None if it doesn't exist yet. If a calibration is
    missing, rough defaults from the settings are used only when `allow_rough_defaults` is True (the --mock mode);
    otherwise raises FileNotFoundError.
    """
    urdf_path = arm_settings["urdf_path"]
    if not urdf_path or not os.path.exists(urdf_path):
        raise FileNotFoundError(f"arm model (URDF) not found: {urdf_path}")
    arm_model = RobotKinematics(urdf_path, arm_settings["target_frame"], BODY_JOINTS)
    rough_defaults = arm_settings.get("nominal") or {}
    playing_area = 8 * board_settings["square_size_m"]
    corners_on_board = playing_area * np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])

    board_file = os.path.join(calibration_folder, "arm_board.yaml")
    graveyard_from_robot, corner_joint_angles, graveyard_joint_angles = None, None, None
    if os.path.exists(board_file):
        with open(board_file) as f:
            arm_board = yaml.safe_load(f)
        corners_from_robot = np.array(arm_board["corners_from_robot"], dtype=np.float64)
        graveyard_from_robot = np.array(arm_board["graveyard_from_robot"], dtype=np.float64)
        held = {sample["spot"]: sample["joint_angles"] for sample in arm_board.get("samples", [])}
        if all(name in held for name in CORNER_NAMES):
            corner_joint_angles = [{joint: float(held[name][joint]) for joint in BODY_JOINTS} for name in CORNER_NAMES]
        if "graveyard" in held:
            graveyard_joint_angles = {joint: float(held["graveyard"][joint]) for joint in BODY_JOINTS}
    else:
        board_origin = rough_defaults.get("board_origin_base_m")
        if not allow_rough_defaults or board_origin is None or None in board_origin:
            raise FileNotFoundError(f"{board_file} is missing: run calibration/arm_board.py")
        corners_from_robot = (BOARD_FACING_ROBOT @ corners_on_board.T).T + np.array(board_origin)

    if park_pose is None:
        park_pose = rough_defaults.get("park_pose_deg")
        if not allow_rough_defaults or park_pose is None:
            raise FileNotFoundError("config/park_pose.yaml is missing: run calibration/park_pose.py")
    park_pose = {joint: float(angle) for joint, angle in park_pose.items()}

    arm_calibration = {"arm_model": arm_model, "board_corners_from_robot": corners_from_robot,
                       "playing_area_m": playing_area,
                       "board_to_robot_transform": fit_board(corners_on_board, corners_from_robot),
                       "park_pose": park_pose, "corner_joint_angles": corner_joint_angles,
                       "graveyard_joint_angles": graveyard_joint_angles, "square_poses": None}
    poses_file = os.path.join(calibration_folder, "square_poses.yaml")
    if os.path.exists(poses_file):
        with open(poses_file) as f:
            arm_calibration["square_poses"] = yaml.safe_load(f)
    if graveyard_from_robot is not None:
        graveyard = robot_point_to_board(graveyard_from_robot, arm_calibration)
    else:
        graveyard = rough_defaults.get("graveyard_on_board_m")
        if graveyard is None or None in graveyard:
            raise FileNotFoundError(f"{board_file} is missing: run calibration/arm_board.py")
    arm_calibration["graveyard_on_board"] = tuple(float(value) for value in graveyard)
    return arm_calibration


def square_center_on_board(square: int, board_settings: dict) -> tuple[float, float]:
    """Return the (x, y) centre of a square in metres, measured from the outer corner of a1.

    Raises ValueError if the square number isn't 0-63.
    """
    if not 0 <= square <= 63:
        raise ValueError(f"square must be 0-63, got {square}")
    file_index, rank_index = square % 8, square // 8
    size = board_settings["square_size_m"]
    return ((file_index + 0.5) * size, (rank_index + 0.5) * size)


def grip_spot_on_board(square: int, board_settings: dict, arm_settings: dict) -> tuple[float, float]:
    """Return where the arm grips and lets go on a square: its centre shifted by grip_offset_m (x toward the h-file,
    y toward rank 8), in metres from the outer corner of a1. Raises ValueError if the square number isn't 0-63."""
    centre_x, centre_y = square_center_on_board(square, board_settings)
    offset_x, offset_y = arm_settings["grip_offset_m"]
    return (centre_x + offset_x, centre_y + offset_y)


def board_point_to_robot(board_x_y: tuple[float, float], height_above_board: float,
                         arm_calibration: dict) -> np.ndarray:
    """Convert a spot on the board (metres) plus a height into a point measured from the robot's base.

    The spot is blended from the four touched corners, as if each edge were divided evenly.
    """
    a1, h1, h8, a8 = arm_calibration["board_corners_from_robot"]
    # How far along the files (0 at a1, 1 at h1) and along the ranks (0 at a1, 1 at a8). Outside 0..1 the
    # same blend carries on past the board's edge, e.g. to the graveyard.
    along_files = board_x_y[0] / arm_calibration["playing_area_m"]
    along_ranks = board_x_y[1] / arm_calibration["playing_area_m"]
    on_surface = ((1 - along_files) * (1 - along_ranks) * a1 + along_files * (1 - along_ranks) * h1
                  + along_files * along_ranks * h8 + (1 - along_files) * along_ranks * a8)
    board_up = arm_calibration["board_to_robot_transform"][:3, 2]
    return on_surface + height_above_board * board_up


def robot_point_to_board(point_from_robot: np.ndarray, arm_calibration: dict) -> np.ndarray:
    """The reverse of board_point_to_robot: a point from the robot's base as (x, y, height above the board)."""
    board_to_robot = arm_calibration["board_to_robot_transform"]
    rotation = board_to_robot[:3, :3]
    # The best-fit board placement gives a close first guess; the leftover is the board not being perfectly
    # square, which a few rounds of "see where the guess lands and shift it by the miss" remove.
    guess = rotation.T @ (np.asarray(point_from_robot) - board_to_robot[:3, 3])
    for _ in range(CONVERT_BACK_ROUNDS):
        landed = board_point_to_robot((guess[0], guess[1]), guess[2], arm_calibration)
        guess = guess + rotation.T @ (np.asarray(point_from_robot) - landed)
    return guess


def fit_board(board_points: np.ndarray, robot_points: np.ndarray) -> np.ndarray:
    """The rotation plus shift (no stretching) that best moves the board points onto the measured robot points."""
    board_middle, robot_middle = board_points.mean(axis=0), robot_points.mean(axis=0)
    spread = (board_points - board_middle).T @ (robot_points - robot_middle)
    left, _, right = np.linalg.svd(spread)
    # Flip the last axis if needed so the result is a true rotation, not a mirror image.
    mirror_fix = np.diag([1.0, 1.0, np.sign(np.linalg.det(right.T @ left.T))])
    rotation = right.T @ mirror_fix @ left.T
    board_to_robot = np.eye(4)
    board_to_robot[:3, :3] = rotation
    board_to_robot[:3, 3] = robot_middle - rotation @ board_middle
    return board_to_robot


def joint_angles_over(board_x_y: tuple[float, float], height_above_board: float,
                      starting_guess: dict[str, float] | None, arm_settings: dict,
                      arm_calibration: dict) -> dict[str, float] | None:
    """Joint angles (degrees) that put the gripping point this high above a board spot, using the corner poses
    recorded by calibration/arm_board.py.

    The search starts from `starting_guess` (the arm's previous shape; then from the four held corner poses blended
    for this spot, then from the recorded graveyard pose), with the wrist roll of the park pose, and only steers the
    position, so the arm keeps the shape you held it in. Returns None if it can't get there; raises ValueError
    without recorded corner poses.
    """
    corner_poses = arm_calibration.get("corner_joint_angles")
    if not corner_poses:
        raise ValueError("no corner poses recorded: run calibration/arm_board.py")
    arm_model = arm_calibration["arm_model"]
    roll_index = BODY_JOINTS.index("wrist_roll")
    roll = arm_calibration["park_pose"]["wrist_roll"]  # jaws turned as in the home (park) pose
    tcp_offset = np.array(arm_settings["tcp_offset_m"])
    wanted = board_point_to_robot(board_x_y, height_above_board, arm_calibration)

    along_files = board_x_y[0] / arm_calibration["playing_area_m"]
    along_ranks = board_x_y[1] / arm_calibration["playing_area_m"]
    a1, h1, h8, a8 = [np.array([pose[joint] for joint in BODY_JOINTS]) for pose in corner_poses]
    blended = ((1 - along_files) * (1 - along_ranks) * a1 + along_files * (1 - along_ranks) * h1
               + along_files * along_ranks * h8 + (1 - along_files) * along_ranks * a8)
    # Position only leaves many arm shapes that reach the point. Starting from the previous shape first keeps
    # neighbouring points on neighbouring shapes; starting from the blend each time made the arm lurch near the base.
    guesses = []
    if starting_guess is not None:
        guesses.append(np.array([starting_guess[joint] for joint in BODY_JOINTS], dtype=np.float64))
    guesses.append(blended)
    if arm_calibration.get("graveyard_joint_angles") is not None:
        guesses.append(np.array([arm_calibration["graveyard_joint_angles"][joint] for joint in BODY_JOINTS],
                                dtype=np.float64))

    for guess in guesses:
        joints = guess.copy()
        for _ in range(AIM_ROUNDS):
            joints[roll_index] = roll
            frame = arm_model.forward_kinematics(joints)
            # The search steers the URDF's gripper frame, not the gripping point: aim it so that the point lands.
            target = frame.copy()
            target[:3, 3] += wanted - (frame[:3, 3] + frame[:3, :3] @ tcp_offset)
            # Position only: near full stretch the arm can't also hold an exact orientation, and trying makes the
            # search jump. Starting from the blended held pose keeps the tilt close to how you held it.
            joints = arm_model.inverse_kinematics(joints, target, position_weight=1.0, orientation_weight=0.0,
                                                  max_iters=arm_settings["ik_max_iters"])
        joints[roll_index] = roll
        frame = arm_model.forward_kinematics(joints)
        if np.linalg.norm(frame[:3, 3] + frame[:3, :3] @ tcp_offset - wanted) > arm_settings["ik_pos_tol_m"]:
            continue
        joint_angles = {joint: float(angle) for joint, angle in zip(BODY_JOINTS, joints)}
        if within_limits(joint_angles, arm_settings):
            return joint_angles
    return None


def stored_pose(board_x_y: tuple[float, float], height_above_board: float,
                arm_calibration: dict) -> dict[str, float] | None:
    """The joint angles saved in square_poses.yaml for exactly this spot and height, or None if there are none."""
    spot = saved_spot_at(board_x_y, arm_calibration)
    if spot is None:
        return None
    for pose in spot["poses"]:
        if abs(pose["height_m"] - height_above_board) < SAME_SPOT_M:
            return dict(pose["joint_angles"])
    return None


def highest_reach_at(board_x_y: tuple[float, float], arm_calibration: dict) -> float | None:
    """How high the arm can reach above this saved spot (square centre or graveyard), or None if it isn't saved."""
    spot = saved_spot_at(board_x_y, arm_calibration)
    return None if spot is None else spot["ceiling_m"]


def saved_spot_at(board_x_y: tuple[float, float], arm_calibration: dict) -> dict | None:
    """The square_poses.yaml entry for this board spot, or None."""
    square_poses = arm_calibration.get("square_poses")
    if not square_poses:
        return None
    for spot in square_poses["spots"].values():
        if math.dist(spot["board_x_y"], board_x_y) < SAME_SPOT_M:
            return spot
    return None


def square_poses_made_with(arm_settings: dict, board_settings: dict, park_pose: dict) -> dict:
    """The settings the saved square poses depend on, to check a saved file against the current config."""
    made_with = {key: arm_settings[key] for key in SQUARE_POSE_SETTINGS}
    made_with["piece_height_m"] = dict(board_settings["piece_height_m"])
    made_with["square_size_m"] = board_settings["square_size_m"]
    made_with["park_wrist_roll_deg"] = round(float(park_pose["wrist_roll"]), 6)
    return made_with


def within_limits(joint_angles: dict[str, float], arm_settings: dict) -> bool:
    """True if no joint is past its joint_limits_deg (a null limit means none)."""
    for joint, (lowest, highest) in arm_settings["joint_limits_deg"].items():
        if joint not in joint_angles:
            continue
        if (lowest is not None and joint_angles[joint] < lowest) or (highest is not None and joint_angles[joint] > highest):
            return False
    return True


def gripper_tilt_for(point_from_robot: np.ndarray, arm_settings: dict) -> float:
    """How far the gripper should tilt down (degrees from level) to reach this point: steeper close, flatter far."""
    schedule = [arm_settings[key] for key in ("reach_near_m", "reach_far_m", "pitch_near_deg", "pitch_far_deg")]
    if None in schedule:
        raise ValueError("arm.yaml: reach_near_m, reach_far_m, pitch_near_deg and pitch_far_deg must be set")
    reach_near, reach_far, pitch_near, pitch_far = schedule
    reach = math.hypot(point_from_robot[0], point_from_robot[1])
    # np.interp holds the end values outside the near..far range.
    return float(np.interp(reach, [reach_near, reach_far], [pitch_near, pitch_far]))


def joint_angles_for(point_from_robot: np.ndarray, gripper_tilt: float, starting_guess: dict[str, float],
                     arm_settings: dict, arm_calibration: dict) -> dict[str, float] | None:
    """Find joint angles (degrees) that put the gripper tip at this point with this tilt.

    `starting_guess` is where the search starts, usually the arm's current angles.
    Returns None if the arm can't reach it or a joint would go past its limit.
    """
    arm_model = arm_calibration["arm_model"]
    point = np.asarray(point_from_robot, dtype=np.float64)
    tool_rotation = tool_rotation_for(point, gripper_tilt, arm_settings["wrist_roll_deg"],
                                      arm_settings["tcp_offset_m"], arm_model)
    if tool_rotation is None:
        return None
    # IK steers the URDF's gripper frame, which sits tcp_offset_m away from the tip we care about.
    target_pose = np.eye(4)
    target_pose[:3, :3] = tool_rotation
    target_pose[:3, 3] = point - tool_rotation @ np.array(arm_settings["tcp_offset_m"])

    guess = np.array([starting_guess[joint] for joint in BODY_JOINTS], dtype=np.float64)
    solution = arm_model.inverse_kinematics(guess, target_pose, position_weight=1.0,
                                            orientation_weight=arm_settings["ik_orientation_weight"],
                                            max_iters=arm_settings["ik_max_iters"])
    joint_angles = {joint: float(angle) for joint, angle in zip(BODY_JOINTS, solution)}

    # The solver always returns something; only accept it if running it forward lands on the target.
    reached_point, reached_tilt = gripper_position_for(joint_angles, arm_settings, arm_calibration)
    if np.linalg.norm(reached_point - point) > arm_settings["ik_pos_tol_m"]:
        return None
    if abs(reached_tilt - gripper_tilt) > arm_settings["ik_pitch_tol_deg"]:
        return None
    return joint_angles if within_limits(joint_angles, arm_settings) else None


def tool_rotation_for(point: np.ndarray, gripper_tilt: float, wrist_roll: float, tcp_offset: list[float],
                      arm_model: RobotKinematics) -> np.ndarray | None:
    """The gripper orientation that faces the point from the pan axis, tilted down by `gripper_tilt`, with this wrist roll.

    None if the point is so close to the pan axis that no direction of the arm reaches it.
    """
    if wrist_roll is None:
        raise ValueError("arm.yaml: wrist_roll_deg must be set")
    # With every joint at 0 except the wrist roll, the jaws point straight out along +x and level.
    level_pose = arm_model.forward_kinematics(np.array([0.0, 0.0, 0.0, 0.0, wrist_roll]))
    pan_axis = arm_model.robot.get_T_world_frame(PAN_LINK)[:3, 3]
    # The arm swings in a vertical plane through the pan axis, but a rolled wrist can put the tip a little
    # to one side of that plane. Turn the plane so that the tip, not the plane, lands on the point.
    tip_when_level = level_pose[:3, 3] + level_pose[:3, :3] @ np.array(tcp_offset)
    sideways_offset = tip_when_level[1] - pan_axis[1]
    distance_from_pan_axis = math.hypot(point[0] - pan_axis[0], point[1] - pan_axis[1])
    if distance_from_pan_axis <= abs(sideways_offset):
        return None  # no direction of the arm puts the tip here
    yaw = (math.atan2(point[1] - pan_axis[1], point[0] - pan_axis[0])
           - math.asin(sideways_offset / distance_from_pan_axis))
    tilt = math.radians(gripper_tilt)
    # Turning about +y by a positive angle points +x downward, so this tilts the jaws down.
    tilt_down = np.array([[math.cos(tilt), 0.0, math.sin(tilt)],
                          [0.0, 1.0, 0.0],
                          [-math.sin(tilt), 0.0, math.cos(tilt)]])
    turn_to_yaw = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                            [math.sin(yaw), math.cos(yaw), 0.0],
                            [0.0, 0.0, 1.0]])
    return turn_to_yaw @ tilt_down @ level_pose[:3, :3]


def gripper_position_for(joint_angles: dict[str, float], arm_settings: dict,
                         arm_calibration: dict) -> tuple[np.ndarray, float]:
    """The reverse: where the gripper tip ends up (metres from the base) and its tilt, for these joint angles."""
    angles = np.array([joint_angles[joint] for joint in BODY_JOINTS], dtype=np.float64)
    frame_pose = arm_calibration["arm_model"].forward_kinematics(angles)
    rotation = frame_pose[:3, :3]
    tip = frame_pose[:3, 3] + rotation @ np.array(arm_settings["tcp_offset_m"])
    pointing_direction = rotation[:, 2]  # the gripper frame's +z points out of the jaws
    tilt = math.degrees(math.asin(float(np.clip(-pointing_direction[2], -1.0, 1.0))))
    return tip, tilt

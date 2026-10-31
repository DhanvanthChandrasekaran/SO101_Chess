"""pytest: the arm model reaches every square and gives back the same point when run in reverse."""
import os

import chess
import numpy as np
import pytest
import yaml

pytest.importorskip("placo")
from control import kinematics  # noqa: E402

CALIBRATION_FOLDER = "calibration/data"
PARK_POSE_FILE = "config/park_pose.yaml"
TEST_WRIST_ROLL = 90.0  # used where arm.yaml's wrist_roll_deg may still be unset


@pytest.fixture(scope="module")
def arm_settings():
    with open("config/arm.yaml") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def board_settings():
    with open("config/board.yaml") as f:
        return yaml.safe_load(f)


def write_arm_board(folder, corners, graveyard):
    """An arm_board.yaml as calibration/arm_board.py writes it (no samples needed to load it)."""
    with open(folder / "arm_board.yaml", "w") as f:
        yaml.safe_dump({"corners_from_robot": [list(corner) for corner in corners],
                        "graveyard_from_robot": list(graveyard), "playing_area_m": 0.265, "samples": []}, f)


@pytest.fixture
def made_up_calibration(tmp_path, arm_settings, board_settings):
    """A calibration folder with the board 8 cm in front of the base, centred, and a simple park pose."""
    write_arm_board(tmp_path, [[0.08, 0.1325, 0.0], [0.08, -0.1325, 0.0], [0.345, -0.1325, 0.0], [0.345, 0.1325, 0.0]],
                    [0.13, -0.18, -0.01])
    park_pose = {"shoulder_pan": 0.0, "shoulder_lift": -30.0, "elbow_flex": 30.0, "wrist_flex": 60.0,
                 "wrist_roll": TEST_WRIST_ROLL, "gripper": 0.0}
    return kinematics.load_arm_calibration(str(tmp_path), arm_settings, board_settings, park_pose,
                                           allow_rough_defaults=False)


def test_square_centres(board_settings):
    size = board_settings["square_size_m"]
    assert kinematics.square_center_on_board(chess.A1, board_settings) == pytest.approx((size / 2, size / 2))
    assert kinematics.square_center_on_board(chess.E2, board_settings) == pytest.approx((0.1490625, 0.0496875))
    assert kinematics.square_center_on_board(chess.H8, board_settings) == pytest.approx((7.5 * size, 7.5 * size))
    for not_a_square in (-1, 64):
        with pytest.raises(ValueError):
            kinematics.square_center_on_board(not_a_square, board_settings)


def test_tilt_is_steep_near_and_flat_far(arm_settings):
    settings = dict(arm_settings, reach_near_m=0.1, reach_far_m=0.3, pitch_near_deg=80.0, pitch_far_deg=40.0)
    assert kinematics.gripper_tilt_for(np.array([0.05, 0.0, 0.0]), settings) == pytest.approx(80.0)
    assert kinematics.gripper_tilt_for(np.array([0.0, 0.2, 0.0]), settings) == pytest.approx(60.0)
    assert kinematics.gripper_tilt_for(np.array([0.5, 0.0, 0.0]), settings) == pytest.approx(40.0)
    with pytest.raises(ValueError):
        kinematics.gripper_tilt_for(np.array([0.2, 0.0, 0.0]), dict(settings, pitch_far_deg=None))


def poses_over_the_board(settings, calibration, how_many):
    """Random arm poses whose tip is over the board area, jaws tilted down and pointing away from the base."""
    random_numbers = np.random.default_rng(seed=1)
    poses = []
    while len(poses) < how_many:
        pose = {"shoulder_pan": random_numbers.uniform(-60, 60), "shoulder_lift": random_numbers.uniform(-100, 100),
                "elbow_flex": random_numbers.uniform(-97, 97), "wrist_flex": random_numbers.uniform(-95, 95),
                "wrist_roll": TEST_WRIST_ROLL}
        point, tilt = kinematics.gripper_position_for(pose, settings, calibration)
        frame_pose = calibration["arm_model"].forward_kinematics(np.array([pose[j] for j in kinematics.BODY_JOINTS]))
        pointing_outward = frame_pose[:2, 2] @ point[:2] > 0
        over_board = 0.08 < point[0] < 0.42 and abs(point[1]) < 0.2 and 0.01 < point[2] < 0.15
        if over_board and 20 < tilt < 89 and pointing_outward:
            poses.append(pose)
    return poses


def test_joint_angles_round_trip(arm_settings, made_up_calibration):
    """Poses made by running the arm model forward must be found again by the reverse search."""
    settings = dict(arm_settings, wrist_roll_deg=TEST_WRIST_ROLL)
    for pose in poses_over_the_board(settings, made_up_calibration, how_many=50):
        point, tilt = kinematics.gripper_position_for(pose, settings, made_up_calibration)
        found = kinematics.joint_angles_for(point, tilt, made_up_calibration["park_pose"], settings,
                                            made_up_calibration)
        assert found is not None, f"no solution for {pose}"
        found_point, found_tilt = kinematics.gripper_position_for(found, settings, made_up_calibration)
        assert np.linalg.norm(found_point - point) <= settings["ik_pos_tol_m"]
        assert abs(found_tilt - tilt) <= settings["ik_pitch_tol_deg"]


def test_out_of_reach_gives_none(arm_settings, made_up_calibration):
    settings = dict(arm_settings, wrist_roll_deg=TEST_WRIST_ROLL)
    one_metre_away = np.array([1.0, 0.0, 0.05])
    assert kinematics.joint_angles_for(one_metre_away, 30.0, made_up_calibration["park_pose"], settings,
                                       made_up_calibration) is None


def test_joint_limit_from_config_gives_none(arm_settings, made_up_calibration):
    settings = dict(arm_settings, wrist_roll_deg=TEST_WRIST_ROLL)
    pose = {"shoulder_pan": 20.0, "shoulder_lift": 0.0, "elbow_flex": 30.0, "wrist_flex": 60.0,
            "wrist_roll": TEST_WRIST_ROLL}
    point, tilt = kinematics.gripper_position_for(pose, settings, made_up_calibration)
    assert kinematics.joint_angles_for(point, tilt, pose, settings, made_up_calibration) is not None
    pan_limited = dict(settings, joint_limits_deg={"shoulder_pan": [-10.0, 10.0]})
    assert kinematics.joint_angles_for(point, tilt, pose, pan_limited, made_up_calibration) is None


def test_missing_joint_raises_key_error(arm_settings, made_up_calibration):
    with pytest.raises(KeyError):
        kinematics.gripper_position_for({"shoulder_pan": 0.0}, arm_settings, made_up_calibration)


def test_missing_calibration(tmp_path, arm_settings, board_settings):
    park_pose = {"shoulder_pan": 0.0}
    with pytest.raises(FileNotFoundError):  # no arm_board.yaml
        kinematics.load_arm_calibration(str(tmp_path), arm_settings, board_settings, park_pose,
                                        allow_rough_defaults=False)
    no_defaults = dict(arm_settings, nominal={"board_origin_base_m": [None, None, 0.0], "park_pose_deg": None,
                                              "graveyard_on_board_m": [0.31, 0.05, 0.0]})
    with pytest.raises(FileNotFoundError):
        kinematics.load_arm_calibration(str(tmp_path), no_defaults, board_settings, park_pose,
                                        allow_rough_defaults=True)
    write_arm_board(tmp_path, [[0.08, 0.1325, 0.0], [0.08, -0.1325, 0.0], [0.345, -0.1325, 0.0], [0.345, 0.1325, 0.0]],
                    [0.13, -0.18, 0.0])
    with pytest.raises(FileNotFoundError):  # no park pose
        kinematics.load_arm_calibration(str(tmp_path), arm_settings, board_settings, None, allow_rough_defaults=False)


def test_rough_defaults_face_the_robot(tmp_path, arm_settings, board_settings):
    """With --mock defaults, a1 is front-left of the robot and h1 front-right (docs/INTERFACES.md §2.7)."""
    park_pose = {"shoulder_pan": 0.0, "shoulder_lift": 0.0, "elbow_flex": 0.0, "wrist_flex": 0.0,
                 "wrist_roll": 0.0, "gripper": 0.0}
    defaults = dict(arm_settings, nominal={"board_origin_base_m": [0.08, 0.1325, 0.0], "park_pose_deg": park_pose,
                                           "graveyard_on_board_m": [0.31, 0.05, 0.0]})
    calibration = kinematics.load_arm_calibration(str(tmp_path), defaults, board_settings, None,
                                                  allow_rough_defaults=True)
    a1_corner = kinematics.board_point_to_robot((0.0, 0.0), 0.0, calibration)
    h1_corner = kinematics.board_point_to_robot((0.265, 0.0), 0.0, calibration)
    a8_corner = kinematics.board_point_to_robot((0.0, 0.265), 0.0, calibration)
    assert a1_corner == pytest.approx([0.08, 0.1325, 0.0])
    assert h1_corner == pytest.approx([0.08, -0.1325, 0.0])
    assert a8_corner == pytest.approx([0.345, 0.1325, 0.0])
    assert calibration["park_pose"] == park_pose
    assert calibration["graveyard_on_board"] == pytest.approx((0.31, 0.05, 0.0))


@pytest.fixture
def skewed_calibration(tmp_path, arm_settings, board_settings):
    """A board touched a little out of square and tilted: h8 is 6 mm off to the side and 4 mm higher."""
    corners = [[0.10, 0.13, 0.010], [0.11, -0.135, 0.012], [0.372, -0.141, 0.016], [0.36, 0.125, 0.008]]
    write_arm_board(tmp_path, corners, [0.15, -0.20, -0.005])
    return kinematics.load_arm_calibration(str(tmp_path), arm_settings, board_settings, {"shoulder_pan": 0.0},
                                           allow_rough_defaults=False)


def test_touched_corners_are_hit_exactly(skewed_calibration):
    for corner, board_x_y in zip(skewed_calibration["board_corners_from_robot"],
                                 [(0.0, 0.0), (0.265, 0.0), (0.265, 0.265), (0.0, 0.265)]):
        assert kinematics.board_point_to_robot(board_x_y, 0.0, skewed_calibration) == pytest.approx(corner)


def test_square_centres_divide_the_edges_evenly(skewed_calibration, board_settings):
    a1, h1, h8, a8 = skewed_calibration["board_corners_from_robot"]
    # e1's centre lies on the line between the a1-a8 edge and the h1-h8 edge, 4.5/8 of the way along the files,
    # and 0.5/8 of the way up the ranks.
    near_edge = a1 + 4.5 / 8 * (h1 - a1)
    far_edge = a8 + 4.5 / 8 * (h8 - a8)
    expected_e1 = near_edge + 0.5 / 8 * (far_edge - near_edge)
    e1 = kinematics.board_point_to_robot(kinematics.square_center_on_board(chess.E1, board_settings), 0.0,
                                         skewed_calibration)
    assert e1 == pytest.approx(expected_e1)
    # The very middle of the board is the average of the four corners.
    assert kinematics.board_point_to_robot((0.1325, 0.1325), 0.0, skewed_calibration) == pytest.approx(
        (a1 + h1 + h8 + a8) / 4)


def test_height_is_measured_upward_from_the_board(skewed_calibration):
    on_board = kinematics.board_point_to_robot((0.1, 0.1), 0.0, skewed_calibration)
    above = kinematics.board_point_to_robot((0.1, 0.1), 0.05, skewed_calibration)
    assert np.linalg.norm(above - on_board) == pytest.approx(0.05)
    assert (above - on_board)[2] > 0.049  # the board is nearly level, so "up from the board" is nearly straight up


def test_robot_point_to_board_undoes_board_point_to_robot(skewed_calibration):
    for board_point in [(0.0165, 0.0165, 0.02), (0.2, 0.05, 0.1), (0.3, -0.04, -0.01)]:
        point = kinematics.board_point_to_robot(board_point[:2], board_point[2], skewed_calibration)
        assert kinematics.robot_point_to_board(point, skewed_calibration) == pytest.approx(board_point, abs=1e-6)
    # The touched graveyard spot comes back as itself.
    x, y, height = skewed_calibration["graveyard_on_board"]
    assert kinematics.board_point_to_robot((x, y), height, skewed_calibration) == pytest.approx([0.15, -0.20, -0.005])


def test_joint_angles_over_reaches_the_spot_with_the_park_roll(tmp_path, arm_settings, board_settings):
    """Blended from made-up "held" corner poses: the gripping point lands on the spot, with the park pose's roll."""
    # A board 17 cm in front of the base, where the simulation reaches every square.
    write_arm_board(tmp_path, [[0.17, 0.1325, 0.0], [0.17, -0.1325, 0.0], [0.435, -0.1325, 0.0], [0.435, 0.1325, 0.0]],
                    [0.2, -0.18, -0.01])
    park_pose = {"shoulder_pan": 0.0, "shoulder_lift": -30.0, "elbow_flex": 30.0, "wrist_flex": 60.0,
                 "wrist_roll": TEST_WRIST_ROLL, "gripper": 0.0}
    made_up_calibration = kinematics.load_arm_calibration(str(tmp_path), arm_settings, board_settings, park_pose,
                                                          allow_rough_defaults=False)
    settings = dict(arm_settings, wrist_roll_deg=TEST_WRIST_ROLL, reach_near_m=0.187, reach_far_m=0.434,
                    pitch_near_deg=70.0, pitch_far_deg=30.0)
    corner_poses = []
    for corner in made_up_calibration["board_corners_from_robot"]:
        point = corner + [0.0, 0.0, 0.02]
        pose = (kinematics.joint_angles_for(point, kinematics.gripper_tilt_for(point, settings), park_pose, settings,
                                            made_up_calibration)
                or kinematics.joint_angles_for(point, kinematics.gripper_tilt_for(point, settings),
                                               settings["ik_fallback_guess_deg"], settings, made_up_calibration))
        assert pose is not None
        corner_poses.append(pose)
    calibration = dict(made_up_calibration, corner_joint_angles=corner_poses)
    for square in (chess.A1, chess.E4, chess.H8, chess.D5):
        board_x_y = kinematics.square_center_on_board(square, board_settings)
        found = kinematics.joint_angles_over(board_x_y, 0.03, None, arm_settings, calibration)
        assert found is not None, chess.square_name(square)
        assert found["wrist_roll"] == pytest.approx(calibration["park_pose"]["wrist_roll"])
        tip, _ = kinematics.gripper_position_for(found, arm_settings, calibration)
        wanted = kinematics.board_point_to_robot(board_x_y, 0.03, calibration)
        assert np.linalg.norm(tip - wanted) <= arm_settings["ik_pos_tol_m"]
    with pytest.raises(ValueError):  # no corner poses recorded
        kinematics.joint_angles_over((0.1, 0.1), 0.03, None, arm_settings,
                                     dict(made_up_calibration, corner_joint_angles=None))


def test_stored_pose_and_highest_reach_look_up_exact_spots(made_up_calibration, arm_settings, board_settings):
    e4 = kinematics.square_center_on_board(chess.E4, board_settings)
    joints = {joint: 1.0 for joint in kinematics.BODY_JOINTS}
    calibration = dict(made_up_calibration, square_poses={"made_with": {}, "spots": {
        "e4": {"board_x_y": list(e4), "ceiling_m": 0.06, "poses": [{"height_m": 0.02, "joint_angles": joints}]}}})
    assert kinematics.stored_pose(e4, 0.02, calibration) == joints
    assert kinematics.stored_pose(e4, 0.03, calibration) is None
    assert kinematics.stored_pose((e4[0] + 0.001, e4[1]), 0.02, calibration) is None
    assert kinematics.highest_reach_at(e4, calibration) == 0.06
    assert kinematics.highest_reach_at((0.0, 0.0), calibration) is None
    assert kinematics.stored_pose(e4, 0.02, made_up_calibration) is None  # no square_poses.yaml


def test_square_poses_made_with_changes_with_the_settings(arm_settings, board_settings):
    park = {"wrist_roll": 96.0}
    before = kinematics.square_poses_made_with(arm_settings, board_settings, park)
    assert before == kinematics.square_poses_made_with(dict(arm_settings), dict(board_settings), dict(park))
    assert before != kinematics.square_poses_made_with(dict(arm_settings, travel_height_m=0.2), board_settings, park)
    assert before != kinematics.square_poses_made_with(arm_settings, board_settings, {"wrist_roll": 90.0})


def test_every_square_and_graveyard_reachable(arm_settings, board_settings):
    """The real setup: every square at the heights the arm uses, plus the graveyard. Lists what can't be reached.

    Uses calibration/data/arm_board.yaml and config/park_pose.yaml, or the rough ones in arm.yaml (nominal) until
    they exist. With square_poses.yaml, each spot is checked only up to the height it says the arm reaches there.
    """
    schedule = ("reach_near_m", "reach_far_m", "pitch_near_deg", "pitch_far_deg", "wrist_roll_deg")
    unset = [key for key in schedule if arm_settings[key] is None]
    if unset:
        pytest.skip(f"arm.yaml still unset: {', '.join(unset)}")
    park_pose = None
    if os.path.exists(PARK_POSE_FILE):
        with open(PARK_POSE_FILE) as f:
            park_pose = yaml.safe_load(f)
    calibration = kinematics.load_arm_calibration(CALIBRATION_FOLDER, arm_settings, board_settings, park_pose,
                                                  allow_rough_defaults=True)
    where = "arm_board.yaml" if os.path.exists(os.path.join(CALIBRATION_FOLDER, "arm_board.yaml")) else "nominal"

    known_heights = [height for height in board_settings["piece_height_m"].values() if height is not None]
    heights = {"grip": arm_settings["grip_height_frac"] * min(known_heights),
               "hover": max(known_heights) + arm_settings["hover_height_m"]}
    if arm_settings["travel_height_m"] is not None:
        heights["travel"] = arm_settings["travel_height_m"]
    # Where motion grips: the square centre plus grip_offset_m (also where square_poses.yaml saves each spot).
    spots = {chess.square_name(square): kinematics.grip_spot_on_board(square, board_settings, arm_settings)
             for square in chess.SQUARES}
    graveyard_x, graveyard_y, graveyard_height = calibration["graveyard_on_board"]
    spots["graveyard"] = (graveyard_x, graveyard_y)

    unreachable = []
    for name, board_x_y in spots.items():
        for height_name, height in heights.items():
            if name == "graveyard" and height_name == "grip":
                height = graveyard_height + arm_settings["graveyard_release_height_m"]  # where captures are let go
            ceiling = kinematics.highest_reach_at(board_x_y, calibration)
            if ceiling is not None:
                # square_poses.yaml says the arm can't go higher here (near its base): motion caps the carry there
                # and leaves moves that can't clear the piece to the human. Check up to that height.
                height = min(height, ceiling)
            point = kinematics.board_point_to_robot(board_x_y, height, calibration)
            tilt = kinematics.gripper_tilt_for(point, arm_settings)
            # The same way motion.pose_at reaches it: from the recorded corner poses if there are any, otherwise
            # the tilt schedule from the park pose, then the fallback pose.
            if calibration["corner_joint_angles"]:
                found = kinematics.joint_angles_over(board_x_y, height, None, arm_settings, calibration)
            else:
                found = (kinematics.joint_angles_for(point, tilt, calibration["park_pose"], arm_settings, calibration)
                         or kinematics.joint_angles_for(point, tilt, arm_settings["ik_fallback_guess_deg"],
                                                        arm_settings, calibration))
            if found is None:
                unreachable.append(f"{name} ({height_name})")
    assert not unreachable, f"board from {where}: can't reach {len(unreachable)}: {', '.join(unreachable)}"

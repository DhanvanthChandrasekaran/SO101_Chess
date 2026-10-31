"""Plans and runs the arm's path for each step of a move: pick up, carry, put down, and park out of the way."""
import logging
import math
import time

import chess
import numpy as np

from control import kinematics

logger = logging.getLogger(__name__)


class StopRequested(RuntimeError):
    """Raised by run_waypoints and park when their stop_requested event is set; the arm holds where it is."""


def plan_waypoints(steps: list[tuple], piece_heights: dict[int, float], settings: dict) -> list[tuple]:
    """Turn the steps from get_robot_move, like ("move", e2, e4), into the arm poses and gripper open/close needed to do them.

    Everything is planned before the arm moves. Raises ValueError if any pose is off the board area,
    too low, or out of reach.
    """
    arm_settings, board_settings = settings["arm"], settings["board"]
    for key in ("travel_height_m",):
        if arm_settings[key] is None:
            raise ValueError(f"arm.yaml: {key} must be set")
    arm_calibration = settings["arm_calibration"]
    if arm_calibration.get("corner_joint_angles"):
        # The real arm: the saved poses must match the current settings, or the arm would go somewhere stale.
        current = kinematics.square_poses_made_with(arm_settings, board_settings, arm_calibration["park_pose"])
        if not arm_calibration.get("square_poses") or arm_calibration["square_poses"]["made_with"] != current:
            raise ValueError("calibration/data/square_poses.yaml is missing or made with other settings: "
                             "run python calibration/arm_board.py --refit")
    path = {"waypoints": [], "joints": None, "position": None, "gripper_open": False,
            "last_joints": body_joints(arm_calibration["park_pose"])}

    def carry_at(board_x_y, wanted):
        """The carry height over this spot: as wanted, or lower where the arm can't reach that high."""
        ceiling = kinematics.highest_reach_at(board_x_y, arm_calibration)
        return wanted if ceiling is None else min(wanted, ceiling)

    for step in steps:
        if step[0] == "move":
            _, start, end = step
            destination, drop_height = kinematics.grip_spot_on_board(end, board_settings, arm_settings), None
        elif step[0] == "remove":
            _, start = step
            graveyard_x, graveyard_y, graveyard_height = settings["arm_calibration"]["graveyard_on_board"]
            destination = (graveyard_x, graveyard_y)
            # Let go a little above the spot that was touched there (usually the table, lower than the board).
            drop_height = graveyard_height + arm_settings["graveyard_release_height_m"]
        else:
            raise ValueError(f"unknown step {step}")
        if piece_heights.get(start) is None:
            raise ValueError(f"no piece height for square {start}")
        height = piece_heights[start]
        grip_height = arm_settings["grip_height_frac"] * height
        # Carry high enough to clear the top of a standing piece with this one hanging below the jaws.
        carry_height = max(arm_settings["travel_height_m"], height + arm_settings["hover_height_m"])
        start_x_y = kinematics.grip_spot_on_board(start, board_settings, arm_settings)

        # Near the base the arm can't lift as high; a sideways stretch is a straight line between the two heights.
        carry_from, carry_to = carry_at(start_x_y, carry_height), carry_at(destination, carry_height)
        if carry_from < height + arm_settings["min_clearance_m"]:
            # The open jaws must arrive above the piece's top, or they would hit it on the way in.
            raise ValueError(f"the arm can only reach {carry_from * 100:.1f} cm above {chess.square_name(start)}, "
                             f"not above the {height * 100:.1f} cm piece there")

        if not path["gripper_open"]:  # it is still open after the previous put-down
            path["waypoints"].append(("gripper", "open"))
        go_along(path, start_x_y, carry_from, settings, off_board=False)
        go_along(path, start_x_y, grip_height, settings, off_board=False)
        path["waypoints"].append(("gripper", "close"))
        path["gripper_open"] = False
        go_along(path, start_x_y, carry_from, settings, off_board=False)
        go_along(path, destination, carry_to, settings, off_board=drop_height is not None)
        release_height = grip_height + arm_settings["place_drop_m"] if drop_height is None else drop_height
        go_along(path, destination, release_height, settings, off_board=drop_height is not None)
        path["waypoints"].append(("gripper", "open"))
        path["gripper_open"] = True
        go_along(path, destination, carry_to, settings, off_board=drop_height is not None)
    return path["waypoints"]


def go_along(path: dict, board_x_y: tuple[float, float], height: float, settings: dict, off_board: bool) -> None:
    """Add poses along a straight line from where the path is now to this spot, path_step_m apart.

    `off_board` allows the line to leave the board area (going to the graveyard); so does starting from off the board.
    """
    arm_settings = settings["arm"]
    target = np.array([board_x_y[0], board_x_y[1], height])
    if path["position"] is not None and not on_board_area(path["position"], settings):
        off_board = True  # coming back from the graveyard
    if path["position"] is None:
        # From the park pose: one direct move to the first spot (the park pose is recorded high and clear).
        points = [target]
    else:
        length = np.linalg.norm(target - path["position"])
        pieces = max(1, math.ceil(length / arm_settings["path_step_m"]))
        points = [path["position"] + (target - path["position"]) * (i / pieces) for i in range(1, pieces + 1)]
    for point in points:
        # Only the first pose after parking comes from square_poses.yaml; every later one is solved from the pose
        # before it, so the whole move is one smooth arm motion (two saved poses can be different arm shapes).
        joints = pose_at(point, path["last_joints"], settings, off_board, use_saved=path["joints"] is None)
        if path["joints"] is not None:
            # Neighbouring poses are close together, so a big jump means the arm flipped to another way of reaching.
            biggest_jump = max(abs(joints[joint] - path["joints"][joint]) for joint in joints)
            if biggest_jump > arm_settings["max_joint_step_deg"]:
                raise ValueError(f"the arm would swing {biggest_jump:.0f} deg between two close poses near "
                                 f"board point {np.round(point, 3)}")
        path["waypoints"].append(("go_to", joints))
        path["joints"] = path["last_joints"] = joints
        path["position"] = point
    # Wait at the end of every straight stretch, so the arm really is above the piece before it goes down
    # (otherwise a lagging arm cuts the corner diagonally into the pieces).
    path["waypoints"].append(("arrive", None))


def pose_at(board_point: np.ndarray, starting_guess: dict[str, float], settings: dict, off_board: bool,
            use_saved: bool = False) -> dict[str, float]:
    """Joint angles for the gripper tip at (x, y, height) on the board, found starting from `starting_guess`
    (or taken from square_poses.yaml if `use_saved` and the spot is saved). Raises ValueError if not allowed or
    not reachable."""
    arm_settings = settings["arm"]
    if board_point[2] < arm_settings["min_z_m"]:
        raise ValueError(f"board point {np.round(board_point, 3)} is below min_z_m")
    if not off_board and not on_board_area(board_point, settings):
        raise ValueError(f"board point {np.round(board_point, 3)} is outside the board area")
    if settings["arm_calibration"].get("corner_joint_angles"):
        # The real arm: solved from the previous pose, or from the corner poses held in calibration/arm_board.py
        # (docs/INTERFACES.md §2.9); the first pose of a move may come straight from square_poses.yaml.
        saved = kinematics.stored_pose((board_point[0], board_point[1]), board_point[2], settings["arm_calibration"])
        if use_saved and saved is not None:
            return saved
        joints = kinematics.joint_angles_over((board_point[0], board_point[1]), board_point[2], starting_guess,
                                              arm_settings, settings["arm_calibration"])
        if joints is None:
            raise ValueError(f"board point {np.round(board_point, 3)} is out of the arm's reach")
        return joints
    point_from_robot = kinematics.board_point_to_robot((board_point[0], board_point[1]), board_point[2],
                                                       settings["arm_calibration"])
    tilt = kinematics.gripper_tilt_for(point_from_robot, arm_settings)
    joints = kinematics.joint_angles_for(point_from_robot, tilt, starting_guess, arm_settings,
                                         settings["arm_calibration"])
    if joints is None:
        # The search can get stuck when it starts from an awkward pose; retry from a plain "reaching over the board"
        # pose. If that lands on a different way of reaching, the joint-jump check in go_along catches it.
        joints = kinematics.joint_angles_for(point_from_robot, tilt, arm_settings["ik_fallback_guess_deg"],
                                             arm_settings, settings["arm_calibration"])
    if joints is None:
        raise ValueError(f"board point {np.round(board_point, 3)} is out of the arm's reach")
    return joints


def on_board_area(board_point: np.ndarray, settings: dict) -> bool:
    """True if (x, y) is over the playing area, give or take workspace_margin_m."""
    margin = settings["arm"]["workspace_margin_m"]
    far_edge = 8 * settings["board"]["square_size_m"] + margin
    return -margin <= board_point[0] <= far_edge and -margin <= board_point[1] <= far_edge


def body_joints(joint_angles: dict[str, float]) -> dict[str, float]:
    """Only the 5 joints that move the arm (no gripper)."""
    return {joint: joint_angles[joint] for joint in kinematics.BODY_JOINTS}


def run_waypoints(arm, waypoints: list[tuple], settings: dict, stop_requested=None) -> None:
    """Move the arm through the waypoints slowly and smoothly. Raises RuntimeError if the arm doesn't get there.

    `stop_requested` (a threading.Event, optional): once set, it stops within one tick and raises StopRequested.
    """
    arm_settings = settings["arm"]
    for key in ("max_joint_speed_deg_s", "gripper_open", "gripper_close", "gripper_close_speed_per_s"):
        if arm_settings[key] is None:
            raise ValueError(f"arm.yaml: {key} must be set")
    arm.set_gripper_strength(arm_settings["gripper_torque"])
    for index, (kind, target) in enumerate(waypoints):
        if kind == "go_to":
            move_joints(arm, target, arm_settings, stop_requested)
            # Stop and check only where it matters (before the gripper acts, and at the end), so the arm
            # streams smoothly through the in-between poses instead of halting at each.
            next_kind = waypoints[index + 1][0] if index + 1 < len(waypoints) else None
            if next_kind != "go_to":
                wait_until_reached(arm, target, arm_settings, stop_requested)
        elif kind == "arrive":
            last_target = next(target for kind, target in reversed(waypoints[:index]) if kind == "go_to")
            wait_until_reached(arm, last_target, arm_settings, stop_requested)
        elif kind == "gripper":
            if target == "close":
                close_gripper_slowly(arm, arm_settings, stop_requested)
            else:
                arm.set_joint_targets({"gripper": arm_settings["gripper_open"]})
            time.sleep(arm_settings["gripper_wait_s"])
        else:
            raise ValueError(f"unknown waypoint {kind}")


def close_gripper_slowly(arm, arm_settings: dict, stop_requested=None) -> None:
    """Close the gripper at gripper_close_speed_per_s (gripper units, 0-100, per second), so it settles gently on the piece."""
    # move_joints moves any joints at a given speed; for the gripper that speed is in its 0-100 units, not degrees.
    gripper_speed = dict(arm_settings, max_joint_speed_deg_s=arm_settings["gripper_close_speed_per_s"], max_speed_scale=1.0)
    move_joints(arm, {"gripper": arm_settings["gripper_close"]}, gripper_speed, stop_requested)


def move_joints(arm, target: dict[str, float], arm_settings: dict, stop_requested=None) -> None:
    """Send small steps from the arm's current angles to the target, so no joint goes faster than the speed limit.

    Moves slower (and warns) while any arm joint is working harder than load_slow_down_pct.
    """
    speed = arm_settings["max_joint_speed_deg_s"] * arm_settings["max_speed_scale"]
    tick = 1.0 / arm_settings["control_hz"]
    start = arm.read_joint_angles()
    farthest = max(abs(target[joint] - start[joint]) for joint in target)
    share_per_tick = 1.0 if farthest == 0 else min(1.0, speed * tick / farthest)
    share, slowed_down = 0.0, False
    while share < 1.0:
        check_stop(stop_requested)
        loads = arm.read_motor_loads()
        # The gripper is left out: it strains on purpose while it holds a piece.
        hardest_joint = max(kinematics.BODY_JOINTS, key=lambda joint: loads[joint])
        straining = loads[hardest_joint] > arm_settings["load_slow_down_pct"]
        if straining and not slowed_down:
            logger.warning("%s working hard (%.0f%% of full torque): slowing down", hardest_joint,
                           loads[hardest_joint])
        elif slowed_down and not straining:
            logger.warning("load back to normal: full speed again")
        slowed_down = straining
        share = min(1.0, share + share_per_tick * (arm_settings["slow_down_factor"] if straining else 1.0))
        arm.set_joint_targets({joint: start[joint] + share * (target[joint] - start[joint]) for joint in target})
        time.sleep(tick)  # short sleeps keep Ctrl-C quick


def wait_until_reached(arm, target: dict[str, float], arm_settings: dict, stop_requested=None) -> None:
    """Wait until every joint is within settle_tol_deg of the target, still sending steps toward it at the speed limit.
    RuntimeError after step_timeout_s."""
    deadline = time.monotonic() + arm_settings["step_timeout_s"]
    largest_step = arm_settings["max_joint_speed_deg_s"] * arm_settings["max_speed_scale"] / arm_settings["control_hz"]
    while True:
        check_stop(stop_requested)
        now = arm.read_joint_angles()
        furthest_joint = max(target, key=lambda joint: abs(now[joint] - target[joint]))
        worst = abs(now[furthest_joint] - target[furthest_joint])
        if worst <= arm_settings["settle_tol_deg"]:
            return
        # Keep pushing: the arm only accepts a target a few degrees from where it is (max_step_per_command_deg),
        # so if it fell behind, the last target it got may be short of this one. Just watching would leave it there.
        arm.set_joint_targets({joint: now[joint] + float(np.clip(target[joint] - now[joint], -largest_step, largest_step))
                               for joint in target})
        if time.monotonic() > deadline:
            raise RuntimeError(f"the arm didn't reach its target: {furthest_joint} still {worst:.1f} deg off "
                               f"(settle_tol_deg {arm_settings['settle_tol_deg']})")
        time.sleep(1.0 / arm_settings["control_hz"])


def check_stop(stop_requested) -> None:
    """Raise StopRequested if the stop_requested event (or None) is set."""
    if stop_requested is not None and stop_requested.is_set():
        raise StopRequested("stop requested")


def park(arm, settings: dict, stop_requested=None) -> None:
    """Move the arm to its recorded resting pose, out of the camera's view."""
    arm_settings = settings["arm"]
    arm_calibration = settings["arm_calibration"]
    current = arm.read_joint_angles()
    # Lift straight up to travel height first, so the arm doesn't sweep through the pieces.
    tip, _ = kinematics.gripper_position_for(current, arm_settings, arm_calibration)
    board_x, board_y, height = kinematics.robot_point_to_board(tip, arm_calibration)
    if arm_settings["travel_height_m"] is not None and height < arm_settings["travel_height_m"]:
        lifted = np.array([board_x, board_y, arm_settings["travel_height_m"]])
        try:
            move_joints(arm, pose_at(lifted, body_joints(current), settings, off_board=True), arm_settings,
                        stop_requested)
        except ValueError:
            pass  # can't lift straight up from here: go to the park pose directly
    park_pose = arm_calibration["park_pose"]
    move_joints(arm, park_pose, arm_settings, stop_requested)
    wait_until_reached(arm, park_pose, arm_settings, stop_requested)

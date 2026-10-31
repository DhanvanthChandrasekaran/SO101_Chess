"""Shows a planned move as a 3D animation in the browser: the SO101 model picking up and putting down a piece.

Usage: python tools/show_path.py e2 e4 [--capture] [--piece king] [--captured-piece pawn]
Opens http://127.0.0.1:7000/static/ (if no tab opens, paste that address into a browser). Nothing physical moves.
It plans the move exactly as the game would (motion.plan_waypoints) and plays it with the same speed limits as the
real arm (motion.run_waypoints, on the pretend arm), so it runs in real time. Drag to turn the view, scroll to zoom.
Shown: the board (a1 dark, nearest the robot on its left), the graveyard spot (red), the pieces as cylinders, and
the planned path of the gripper tip (yellow). With no arm calibration yet it uses the rough board position in
config/arm.yaml (nominal). The gripper opening is only approximate (which end of 0-100 is open isn't known yet).
"""
import argparse
import math
import os
import sys

import chess
import meshcat.geometry as geometry
import numpy as np
import pinocchio
import yaml
from pinocchio.visualize import MeshcatVisualizer

# Run as a script from the repo root, so make the project folders importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from control import kinematics, motion  # noqa: E402
from control.arm import MockArm  # noqa: E402

LIGHT_SQUARE, DARK_SQUARE, GRAVEYARD_COLOUR = 0xf0d9b5, 0x8b5a2b, 0xcc2222
PIECE_COLOURS = {"moved": 0x2255cc, "captured": 0x22aa44}
PATH_COLOUR = 0xffcc00
PARK_POSE_FILE = "config/park_pose.yaml"
BOARD_THICKNESS_M = 0.004  # only for the picture
PIECE_RADIUS_M = 0.01      # the real pieces have a 2 cm base
PICK_UP_DISTANCE_M = 0.02  # a closing gripper picks up a piece whose centre is this close to the tip
CYLINDER_UPRIGHT = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)  # meshcat cylinders lie along y


class AnimatedMockArm(MockArm):
    """The pretend arm, also drawing itself in the 3D view every time it gets new targets."""

    def __init__(self, hardware_settings, arm_settings, starting_joint_angles, view):
        super().__init__(hardware_settings, arm_settings, starting_joint_angles)
        self.view = view
        self.view.draw(self.read_joint_angles())

    def set_joint_targets(self, targets):
        sent = super().set_joint_targets(targets)
        if list(targets) == ["gripper"]:
            self.view.gripper_changed(self.read_joint_angles(), closing=targets["gripper"] == self.view.gripper_close)
        self.view.draw(self.read_joint_angles())
        return sent


class View:
    """The 3D scene: arm, board, graveyard, pieces and path."""

    def __init__(self, settings: dict):
        self.settings = settings
        self.arm_settings, self.board_settings = settings["arm"], settings["board"]
        self.arm_calibration = settings["arm_calibration"]
        self.gripper_close = self.arm_settings["gripper_close"]
        urdf = self.arm_settings["urdf_path"]
        model, collision_model, visual_model = pinocchio.buildModelsFromUrdf(urdf, package_dirs=[os.path.dirname(urdf)])
        self.model = model
        self.visualizer = MeshcatVisualizer(model, collision_model, visual_model)
        self.visualizer.initViewer(open=True)
        self.visualizer.loadViewerModel(rootNodeName="so101")
        self.scene = self.visualizer.viewer
        self.pieces = {}  # name -> {"height", "x_y", "carried"}

    def board_pose(self, x: float, y: float, height: float) -> np.ndarray:
        """A 4x4 pose in the robot's frame for a spot on the board, lined up with the board."""
        pose = self.arm_calibration["board_to_robot_transform"].copy()
        pose[:3, 3] = kinematics.board_point_to_robot((x, y), height, self.arm_calibration)
        return pose

    def draw_board(self) -> None:
        size = self.board_settings["square_size_m"]
        for square in chess.SQUARES:
            x, y = kinematics.square_center_on_board(square, self.board_settings)
            colour = DARK_SQUARE if (chess.square_file(square) + chess.square_rank(square)) % 2 == 0 else LIGHT_SQUARE
            node = self.scene[f"board/{chess.square_name(square)}"]
            node.set_object(geometry.Box([size, size, BOARD_THICKNESS_M]), geometry.MeshLambertMaterial(color=colour))
            node.set_transform(self.board_pose(x, y, -BOARD_THICKNESS_M / 2))
        graveyard_x, graveyard_y, graveyard_height = self.arm_calibration["graveyard_on_board"]
        node = self.scene["graveyard"]
        node.set_object(geometry.Box([size, size, BOARD_THICKNESS_M]), geometry.MeshLambertMaterial(color=GRAVEYARD_COLOUR))
        node.set_transform(self.board_pose(graveyard_x, graveyard_y, graveyard_height - BOARD_THICKNESS_M / 2))

    def draw_path(self, waypoints: list[tuple]) -> None:
        tips = [kinematics.gripper_position_for(joints, self.arm_settings, self.settings["arm_calibration"])[0]
                for kind, joints in waypoints if kind == "go_to"]
        self.scene["path"].set_object(geometry.Line(geometry.PointsGeometry(np.array(tips).T),
                                                    geometry.LineBasicMaterial(color=PATH_COLOUR)))

    def place_piece(self, name: str, square: int, height: float) -> None:
        self.pieces[name] = {"height": height, "x_y": kinematics.square_center_on_board(square, self.board_settings),
                             "carried": False}
        self.scene[f"pieces/{name}"].set_object(geometry.Cylinder(height, PIECE_RADIUS_M),
                                                geometry.MeshLambertMaterial(color=PIECE_COLOURS[name]))
        self.draw_piece(name, base_height=0.0)

    def draw_piece(self, name: str, base_height: float) -> None:
        piece = self.pieces[name]
        pose = self.board_pose(piece["x_y"][0], piece["x_y"][1], base_height + piece["height"] / 2) @ CYLINDER_UPRIGHT
        self.scene[f"pieces/{name}"].set_transform(pose)

    def tip_on_board(self, joint_angles: dict) -> np.ndarray:
        tip, _ = kinematics.gripper_position_for(joint_angles, self.arm_settings, self.settings["arm_calibration"])
        return kinematics.robot_point_to_board(tip, self.arm_calibration)

    def gripper_changed(self, joint_angles: dict, closing: bool) -> None:
        """Closing picks up the piece right at the tip; opening lets the carried piece go (it lands on the board)."""
        tip = self.tip_on_board(joint_angles)
        for name, piece in self.pieces.items():
            if closing and math.dist(piece["x_y"], tip[:2]) < PICK_UP_DISTANCE_M:
                piece["carried"] = True
            elif not closing and piece["carried"]:
                piece["carried"] = False
                piece["x_y"] = (tip[0], tip[1])
                self.draw_piece(name, base_height=0.0)

    def draw(self, joint_angles: dict) -> None:
        """Show the arm at these angles, and move any carried piece with the jaws."""
        angles = np.zeros(self.model.nq)
        for joint in kinematics.BODY_JOINTS:
            angles[self.model.joints[self.model.getJointId(joint)].idx_q] = math.radians(joint_angles[joint])
        # Approximate: lerobot's gripper 0-100 spread over the URDF's gripper range.
        gripper_index = self.model.joints[self.model.getJointId("gripper")].idx_q
        lowest, highest = self.model.lowerPositionLimit[gripper_index], self.model.upperPositionLimit[gripper_index]
        angles[gripper_index] = lowest + (highest - lowest) * joint_angles["gripper"] / 100.0
        self.visualizer.display(angles)
        tip = self.tip_on_board(joint_angles)
        for name, piece in self.pieces.items():
            if piece["carried"]:
                piece["x_y"] = (tip[0], tip[1])
                self.draw_piece(name, base_height=tip[2] - self.arm_settings["grip_height_frac"] * piece["height"])


def spot_name(board_point: np.ndarray, settings: dict) -> str:
    """Plain name of where a board point is: a square like 'e2', 'the graveyard', or 'off the board'."""
    size = settings["board"]["square_size_m"]
    file_index, rank_index = math.floor(board_point[0] / size), math.floor(board_point[1] / size)
    if 0 <= file_index <= 7 and 0 <= rank_index <= 7:
        return chess.square_name(chess.square(file_index, rank_index))
    if math.dist(board_point[:2], settings["arm_calibration"]["graveyard_on_board"][:2]) < size:
        return "the graveyard"
    return "off the board"


def describe_plan(waypoints: list[tuple], settings: dict) -> list[str]:
    """The waypoints in words, one line per straight stretch or gripper action, e.g. 'go down to 2.0 cm on e2'."""
    lines, previous = [], None
    for index, (kind, target) in enumerate(waypoints):
        if kind == "gripper":
            lines.append(f"{target} the gripper")
            continue
        if kind == "arrive":  # a wait, not a pose; the stretch before it has already been described
            continue
        tip, _ = kinematics.gripper_position_for(target, settings["arm"], settings["arm_calibration"])
        point = kinematics.robot_point_to_board(tip, settings["arm_calibration"])
        next_kind = waypoints[index + 1][0] if index + 1 < len(waypoints) else None
        # A stretch ends where the gripper acts next, or where the motion changes between sideways, down and up.
        if next_kind == "go_to" and previous is not None:
            next_tip, _ = kinematics.gripper_position_for(waypoints[index + 1][1], settings["arm"],
                                                          settings["arm_calibration"])
            next_point = kinematics.robot_point_to_board(next_tip, settings["arm_calibration"])
            if direction(previous, point) == direction(point, next_point):
                previous = point
                continue
        where, height_cm = spot_name(point, settings), point[2] * 100
        if previous is None:
            lines.append(f"go above {where}, {height_cm:.1f} cm up")
        elif direction(previous, point) == "sideways":
            lines.append(f"carry to above {where}, {height_cm:.1f} cm up")
        else:
            lines.append(f"go {direction(previous, point)} to {height_cm:.1f} cm on {where}")
        previous = point
    return lines


def direction(from_point: np.ndarray, to_point: np.ndarray) -> str:
    """'up', 'down' or 'sideways': whichever the move between two board points mostly is."""
    rise = to_point[2] - from_point[2]
    if abs(rise) <= np.linalg.norm(to_point[:2] - from_point[:2]):
        return "sideways"
    return "up" if rise > 0 else "down"


def load_park_pose() -> dict | None:
    """The park pose from config/park_pose.yaml (written by calibration/park_pose.py), or None if not recorded yet."""
    if not os.path.exists(PARK_POSE_FILE):
        return None
    with open(PARK_POSE_FILE) as f:
        return yaml.safe_load(f)


def main(command_line_args: list[str] | None = None) -> int:
    """Show the move described at the top of this file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("start", help="square to pick from, e.g. e2")
    parser.add_argument("end", help="square to put it on, e.g. e4")
    parser.add_argument("--capture", action="store_true", help="first take the piece on END to the graveyard")
    parser.add_argument("--piece", default="pawn", help="the piece being moved (for its height)")
    parser.add_argument("--captured-piece", default="pawn", help="the piece taken with --capture")
    args = parser.parse_args(command_line_args)
    start, end = chess.parse_square(args.start), chess.parse_square(args.end)
    settings_by_file = {}
    for name in ("arm", "board", "hardware"):
        with open(f"config/{name}.yaml") as f:
            settings_by_file[name] = yaml.safe_load(f)
    arm_settings, board_settings = settings_by_file["arm"], settings_by_file["board"]
    park_pose = load_park_pose()
    arm_calibration = kinematics.load_arm_calibration("calibration/data", arm_settings, board_settings, park_pose,
                                                      allow_rough_defaults=True)
    settings = {"arm": arm_settings, "board": board_settings, "arm_calibration": arm_calibration}

    heights = board_settings["piece_height_m"]
    piece_heights = {start: heights[args.piece]}
    steps = [("move", start, end)]
    if args.capture:
        piece_heights[end] = heights[args.captured_piece]
        steps = [("remove", end)] + steps
    try:
        waypoints = motion.plan_waypoints(steps, piece_heights, settings)
    except ValueError as problem:
        print(f"Can't plan this move: {problem}")
        return 1

    print(f"Plan ({len(waypoints)} waypoints):")
    for number, line in enumerate(describe_plan(waypoints, settings), start=1):
        print(f"  {number:2d}. {line}")
    view = View(settings)
    view.draw_board()
    view.draw_path(waypoints)
    while True:
        view.place_piece("moved", start, piece_heights[start])
        if args.capture:
            view.place_piece("captured", end, piece_heights[end])
        arm = AnimatedMockArm(settings_by_file["hardware"], arm_settings, arm_calibration["park_pose"], view)
        print(f"Playing {args.start} -> {args.end}{' with capture' if args.capture else ''} "
              f"({len(waypoints)} waypoints, real speed)...")
        motion.run_waypoints(arm, waypoints, settings)
        motion.park(arm, settings)
        if input("Done. Enter to replay, q + Enter to quit: ").strip().lower() == "q":
            return 0


if __name__ == "__main__":
    raise SystemExit(main())

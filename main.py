"""Runs a chess game: watch the human's move, ask Stockfish for a reply, move the arm, check the board.

Usage: python main.py [--mock] [--images DIR]
The window shows the game and the live camera view (green = piece seen, red box = differs from the game). Press
space in the window when your move is done. Every move is printed, shown, and logged with its photos in
data/logs/<time>/. Moves the arm doesn't make (castling, en passant, promotion, or pieces it can't reach) are shown
for you to make on its behalf. --mock: pretend arm. --images DIR: saved photos instead of the camera, the next one
at each look (for replaying a recorded game). Ctrl-C or closing the window stops: the arm parks, then goes limp.
"""
import argparse
import glob
import os
import threading
import time

import chess
import cv2
import matplotlib.pyplot as plt
import yaml

from chess_logic import engine
from chess_logic.move_resolver import expected_board_state, find_human_move, get_robot_move
from control import kinematics, motion
from control.arm import Arm, MockArm
from tools.collect_states import draw_position, load_calibration, mark_wrong_squares
from tools.show_path import load_park_pose
from tools.vision_live import draw_board_grid, look_at_board
from tools.watch_moves import ask_which_move, describe_played_move, square_names
from vision import camera, occupancy

CALIBRATION_FOLDER = "calibration/data"


class Table:
    """The camera, the window and the log: looks at the board, keeps showing it, and waits for the human."""

    def __init__(self, images_folder: str | None, settings_by_file: dict, log_folder: str):
        vision_settings = settings_by_file["vision"]
        if vision_settings.get("threshold") is None:
            raise SystemExit("set threshold in config/vision.yaml first (tools/vision_live.py slider)")
        self.vision_settings = vision_settings
        self.calibration = load_calibration(CALIBRATION_FOLDER, vision_settings)
        self.camera_settings = settings_by_file["hardware"]["camera"]
        self.photos, self.photo_index, self.live_camera = None, 0, None
        if images_folder:
            self.photos = sorted(glob.glob(os.path.join(images_folder, "*.jpg"))
                                 + glob.glob(os.path.join(images_folder, "*.png")))
            if not self.photos:
                raise SystemExit(f"no .jpg or .png photos in {images_folder}")
        else:
            self.live_camera = camera.open_camera(self.camera_settings)
        self.figure, (self.diagram_axes, self.camera_axes) = plt.subplots(1, 2, figsize=(15, 7.5))
        self.space_pressed = False
        self.figure.canvas.mpl_connect("key_press_event", self.on_key)
        plt.ion()
        self.message, self.robot_last_move, self.human_last_move = "", "-", "-"
        self.last_photo, self.last_seen = None, None  # the photo and occupancy of the last confirmed position
        self.log_folder, self.log = log_folder, []
        os.makedirs(log_folder, exist_ok=True)

    def on_key(self, event) -> None:
        if event.key == " ":
            self.space_pressed = True

    def look(self, new: bool = True):
        """Photo the board and run the vision. Returns (photo, occupied 8x8 grid, top-down view).

        With --images, `new` moves on to the next saved photo; the live camera always takes a fresh one.
        """
        if self.photos is None:
            photo = camera.take_photo(self.live_camera, self.camera_settings["flush_frames"])
        else:
            if new and self.photo_index < len(self.photos) - 1:
                self.photo_index += 1
            photo = cv2.imread(self.photos[self.photo_index])
        _, top_down, scores, caps = look_at_board(photo, *self.calibration)
        return photo, occupancy.occupied_squares(scores, caps, self.vision_settings), top_down

    def show(self, board: chess.Board) -> None:
        """Redraw the window with a fresh camera view. Raises KeyboardInterrupt if the window was closed."""
        if not plt.fignum_exists(self.figure.number):
            raise KeyboardInterrupt("window closed")
        _, seen, top_down = self.look(new=False)
        picture = mark_wrong_squares(draw_board_grid(top_down, seen), seen != expected_board_state(board))
        draw_position(self.diagram_axes, board, self.message)
        self.camera_axes.clear()
        self.camera_axes.imshow(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
        self.camera_axes.axis("off")
        self.camera_axes.set_title("live: green = piece seen, red box = differs from the game. Space = move done")
        self.figure.suptitle(f"Robot: {self.robot_last_move}    You: {self.human_last_move}", fontsize=14)
        plt.pause(0.01)

    def say(self, text: str) -> None:
        """Print a message and show it above the board diagram."""
        print(text)
        self.message = text

    def wait_for_space(self, board: chess.Board) -> None:
        self.space_pressed = False
        while not self.space_pressed:
            self.show(board)

    def run_in_background(self, board: chess.Board, job) -> Exception | None:
        """Run job() (arm motion) in a thread while the window keeps showing the camera. Returns its error, if any."""
        result = {}

        def work():
            try:
                job()
            except Exception as error:  # handed back to the main thread, which decides what to do
                result["error"] = error
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()
        while self.worker.is_alive():
            self.show(board)
        return result.get("error")

    def record(self, move: chess.Move, san: str, colour: str, made_by: str, before_photo, after_photo) -> None:
        """Log one move with its before and after photos in the log folder."""
        number = len(self.log) + 1
        for when, photo in (("before", before_photo), ("after", after_photo)):
            if photo is not None:
                cv2.imwrite(os.path.join(self.log_folder, f"{number:03d}_{when}.jpg"), photo,
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.log.append({"number": number, "colour": colour, "move": move.uci(), "san": san, "made_by": made_by})
        with open(os.path.join(self.log_folder, "moves.yaml"), "w") as f:  # rewritten each move: nothing lost
            yaml.safe_dump(self.log, f, sort_keys=False)

    def close(self) -> None:
        if self.live_camera is not None:
            self.live_camera.release()


def check_board(table: Table, board: chess.Board, new_photo: bool = True) -> None:
    """Wait until the camera sees exactly the pieces of `board`: look, look again, then ask the human to fix it."""
    expected = expected_board_state(board)
    photo, seen, _ = table.look(new=new_photo)
    if (seen != expected).any():
        time.sleep(0.5)  # a hand or the arm's shadow may just have been in the way: look once more
        photo, seen, _ = table.look(new=False)
    while (seen != expected).any():
        missing, extra = expected & ~seen, seen & ~expected
        table.say(f"The board doesn't match the game: no piece seen on {square_names(missing)}; unexpected piece on "
                  f"{square_names(extra)}. Make the board match the diagram, then press space.")
        table.wait_for_space(board)
        photo, seen, _ = table.look(new=True)
    table.last_photo, table.last_seen = photo, seen


def robot_turn(table: Table, board: chess.Board, stockfish, arm, settings: dict, settings_by_file: dict,
               stop: threading.Event) -> None:
    """Get Stockfish's move, announce it, have the arm (or the human) make it, and check the board."""
    move = engine.best_move(stockfish, board, settings_by_file["game"]["engine"])
    colour, san, words = ("white" if board.turn else "black"), board.san(move), describe_played_move(board, move)
    reason, waypoints = None, None
    if board.is_castling(move) or board.is_en_passant(move) or move.promotion is not None:
        reason = "it's a special move"  # the human makes these (docs/INTERFACES.md §2.13)
    else:
        heights = settings["board"]["piece_height_m"]
        piece_heights = {square: heights[chess.piece_name(piece.piece_type)]
                         for square, piece in board.piece_map().items()}
        try:
            waypoints = motion.plan_waypoints(get_robot_move(board, move), piece_heights, settings)
        except ValueError as problem:
            reason = f"the arm can't do it ({problem})"
    before_photo = table.last_photo
    table.say(f"Robot plays {san} ({move.uci()}): {words}")
    table.robot_last_move = f"{san} ({move.uci()})"
    board.push(move)

    made_by = "arm"
    if waypoints is None:
        made_by = "human, for the robot"
        extra = (" Replace the pawn with a queen (a captured queen, or any stand-in piece if none is off the board)."
                 if move.promotion else "")
        table.say(f"Please make my move for me, {reason}: {words}.{extra} Press space when done.")
        table.wait_for_space(board)
    else:
        def move_then_park():
            try:
                motion.run_waypoints(arm, waypoints, settings, stop)
            except motion.StopRequested:
                raise
            except RuntimeError:
                motion.park(arm, settings, stop)  # don't leave the arm over the board
                raise
            motion.park(arm, settings, stop)
        error = table.run_in_background(board, move_then_park)
        if isinstance(error, motion.StopRequested):
            raise KeyboardInterrupt("stop requested")
        if error is not None:
            made_by = "arm, finished by the human"
            table.say(f"The arm had a problem ({error}). Please finish my move ({words}) so the board matches the "
                      "diagram, then press space.")
            table.wait_for_space(board)
    check_board(table, board)
    table.record(move, san, colour, made_by, before_photo, table.last_photo)


def human_turn(table: Table, board: chess.Board) -> None:
    """Wait for the human's move, work out which move it was from the camera, and announce it."""
    colour = "white" if board.turn else "black"
    table.say(f"Your move ({colour}). Press space in the window when you're done.")
    while True:
        table.wait_for_space(board)
        photo, seen, _ = table.look(new=True)
        candidates = find_human_move(board, table.last_seen, seen)
        if not candidates:
            changed = seen != table.last_seen
            table.say(f"No legal move fits what I see (squares that changed: {square_names(changed)}). "
                      "Fix the board, then press space.")
            continue
        move = candidates[0] if len(candidates) == 1 else ask_which_move(board, candidates)
        san, words = board.san(move), describe_played_move(board, move)
        table.say(f"You played {san} ({move.uci()}): {words}")
        table.human_last_move = f"{san} ({move.uci()})"
        before_photo = table.last_photo
        board.push(move)
        table.last_photo, table.last_seen = photo, seen
        table.record(move, san, colour, "human", before_photo, photo)
        return


def main(command_line_args: list[str] | None = None) -> int:
    """Play one game. --mock uses the pretend arm; --images DIR reads saved photos instead of the camera.

    Returns 0 when the game ends normally and 1 if it was stopped.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mock", action="store_true", help="use the pretend arm")
    parser.add_argument("--images", help="folder of saved photos to use instead of the camera")
    args = parser.parse_args(command_line_args)
    settings_by_file = {}
    for name in ("arm", "board", "hardware", "vision", "game"):
        with open(f"config/{name}.yaml") as f:
            settings_by_file[name] = yaml.safe_load(f)
    game_settings = settings_by_file["game"]
    if game_settings["robot_color"] != "white" or not game_settings["robot_moves_first"]:
        raise NotImplementedError("only robot_color: white with robot_moves_first: true is supported for now")
    arm_settings, board_settings = settings_by_file["arm"], settings_by_file["board"]
    arm_calibration = kinematics.load_arm_calibration(CALIBRATION_FOLDER, arm_settings, board_settings,
                                                      load_park_pose(), allow_rough_defaults=args.mock)
    settings = {"arm": arm_settings, "board": board_settings, "arm_calibration": arm_calibration}
    board = chess.Board(game_settings["start_fen"]) if game_settings.get("start_fen") else chess.Board()

    table = Table(args.images, settings_by_file, os.path.join("data/logs", time.strftime("%Y%m%d-%H%M%S")))
    stockfish = engine.open_engine(game_settings["engine"])
    if args.mock:
        arm = MockArm(settings_by_file["hardware"], arm_settings, arm_calibration["park_pose"])
    else:
        arm = Arm(settings_by_file["hardware"], arm_settings)
    stop = threading.Event()
    stopped = False
    try:
        arm.connect()
        # The arm may be anywhere when the motors come on: park it slowly, out of the camera's view.
        table.say("Parking the arm...")
        slow = {**settings, "arm": dict(arm_settings, max_speed_scale=arm_settings["power_up_speed_scale"])}
        error = table.run_in_background(board, lambda: motion.park(arm, slow, stop))
        if error is not None:
            raise error
        table.say("Set up the starting position (keep hands out of view), then press space.")
        table.wait_for_space(board)
        check_board(table, board, new_photo=False)
        while not board.is_game_over():
            if board.turn == chess.WHITE:  # the robot plays white (config/game.yaml)
                robot_turn(table, board, stockfish, arm, settings, settings_by_file, stop)
            else:
                human_turn(table, board)
        table.say(f"Game over: {board.result()} ({board.outcome().termination.name.lower().replace('_', ' ')})")
        table.show(board)
        print(f"Moves and photos saved in {table.log_folder}")
    except KeyboardInterrupt:
        stopped = True
        print("\nStopping: parking the arm, then motors off (Ctrl-C again to turn them off now).")
        stop.set()
        worker = getattr(table, "worker", None)
        if worker is not None:
            worker.join()
        stop.clear()
        try:
            motion.park(arm, settings)
        except (KeyboardInterrupt, RuntimeError, ValueError):
            pass
    finally:
        arm.turn_off_motors()
        arm.disconnect()
        engine.close_engine(stockfish)
        table.close()
    return 1 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())

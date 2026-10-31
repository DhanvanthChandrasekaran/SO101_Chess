# Interfaces
Source of truth for what data moves between modules. Written/updated BEFORE code changes.
Status: v3 (plain-language names, CLAUDE.md rule 13).

## 1. Data flow (one line per hop)
Only `main.py` calls across modules. `motion.py` is the one module that calls others (`kinematics`, `arm`), as CLAUDE.md allows.

```
startup
  main -> camera.load_lens_calibration(path)                          -> lens_calibration dict
  main -> board_view.load_board_calibration(path)                     -> board_calibration dict
  main -> kinematics.load_arm_calibration(folder, arm_settings, board_settings, park_pose, mock) -> arm_calibration dict
  main -> engine.open_engine(engine_cfg)                              -> stockfish (chess.engine.SimpleEngine)
  main -> camera.open_camera(camera_settings)                         -> camera (cv2.VideoCapture)
  main -> Arm(hardware_settings, arm_settings) | MockArm(...)  .connect()
  main -> motion.park(arm, settings)

look at the board (after every move, human or robot)
  main -> camera.take_photo(camera, old_frames_to_skip)              -> photo          (H,W,3) uint8 BGR
  main -> camera.undistort(photo, lens_calibration)                  -> straight photo (H,W,3) uint8 BGR
  main -> board_view.top_down_view(straight_photo, board_calibration) -> top_down      (N,N,3) uint8 BGR
  main -> occupancy.square_difference_scores(top_down, empty_board_top_down, vision_settings) -> scores (8,8) float32
  main -> occupancy.cap_scores(top_down, empty_board_top_down, vision_settings) -> cap scores (8,8) float32 (None if cap_detection is off)
  main -> occupancy.occupied_squares(scores, cap_scores, vision_settings) -> occupied     (8,8) bool

human turn (after spacebar)
  main -> move_resolver.find_human_move(board, before, after)        -> list[chess.Move]  (0, 1 or many; many -> ambiguity prompt)

robot turn
  main -> engine.best_move(stockfish, board, engine_cfg)             -> chess.Move
  if move is special (§2.13): main prints it, the human makes it on the board, presses spacebar -> go to check
  else:
  main -> move_resolver.get_robot_move(board, move)                  -> steps     list of ("move", start, end) / ("remove", square)
  main -> motion.plan_waypoints(steps, piece_heights, settings)      -> waypoints list of ("go_to", joint angles) / ("arrive", None) / ("gripper", "open"|"close")
          motion -> kinematics.square_center_on_board / board_point_to_robot / gripper_tilt_for / joint_angles_for
  main -> motion.run_waypoints(arm, waypoints, settings)             -> None
          motion -> arm.read_joint_angles() / arm.read_motor_loads() / arm.set_joint_targets() / arm.set_gripper_strength()
  main -> motion.park(arm, settings)                                 -> None   (arm out of camera view)

check (after robot move, and at startup)
  main -> move_resolver.expected_board_state(board)                  -> (8,8) bool; main compares with `occupied`

stop (Ctrl-C anywhere)
  main -> motion.park(arm, settings) -> arm.turn_off_motors() -> arm.disconnect()   (second Ctrl-C: turn_off_motors at once)
```

## 2. Conventions (defined once, used everywhere)

### 2.1 Game orientation
- **Robot plays white and moves first** (`config/game.yaml: robot_color: white`). For now, any other value raises `NotImplementedError` at startup.
- Robot sits at the rank-1 edge, centered. Human sits opposite, at the rank-8 edge.
- **Physical frame = "robot-white" frame.** Every physical calibration (corner clicks, teleop squares) uses square names as if the robot plays white. To support black later, `main` rotates the 8x8 grid 180° (`sq ^ 63`) between chess squares and physical squares. Nothing else changes. See `docs/OPTIONAL_IMPROVEMENTS.md`.

### 2.2 Squares
- A square is a python-chess number 0-63: `square = rank_index*8 + file_index`, with `file_index` 0=a..7=h and `rank_index` 0=rank 1..7=rank 8. So a1=0, h1=7, e2=12, e4=28, a8=56, h8=63.
- Square names appear only in user-facing text and the CLI (`chess.square_name`, `chess.parse_square`).

### 2.3 Occupancy grid
- `np.ndarray`, shape `(8, 8)`, dtype `bool`, indexed `occupied[rank_index, file_index]`. `occupied[0, 0]` is a1 and `occupied[7, 7]` is h8.
- Therefore `occupied.reshape(64)[square]` is the occupancy of python-chess square `square`.
- `True` = occupied. Difference scores (`float32`, same layout) are higher when the square is more likely occupied.
- This is **not** image layout. To display it with rank 8 on top, use `np.flipud(occupied)`.

### 2.4 Image pixel frame (raw and undistorted)
- `np.ndarray (H, W, 3) uint8` in BGR (OpenCV) order, indexed `[v, u]`. `u` runs right and `v` runs down, origin at the top-left pixel, units px.
- Raw and undistorted frames have the same size `(H, W)` = camera resolution from `config/hardware.yaml`.

### 2.5 Top-down board image
- `np.ndarray (N, N, 3) uint8` BGR, where `N = 8 * pixels_per_square`. `pixels_per_square` is stored in `calibration/data/board.yaml`, copied there from `config/vision.yaml: px_per_square` when the calibration was made.
- It covers exactly the 8x8 playing area, with no border. **a1 is at the bottom-left and h8 at the top-right**, so the image looks like the board seen from the robot's (white's) side.
- The center of square (file_idx f, rank_idx r) is at `u = (f + 0.5)*p` and `v = (7 - r + 0.5)*p`, with `p = pixels_per_square`.
- It is a homography of the **board plane** (z = 0). Tall pieces lean outward, so the occupancy check samples only a centered patch at each square center.

### 2.6 Board plane frame (meters)
- Origin at the **outer corner of a1** of the 26.5 cm playing area. +x runs along rank 1 toward the h-file, +y along the a-file toward rank 8, +z points up, and z = 0 is the board surface.
- Square center: `x = (f + 0.5)*s`, `y = (r + 0.5)*s`, with `s = square_size_m` = 0.265/8 = 0.033125 m. Example: e2 is at (0.1490625, 0.0496875).
- Off-board spots (graveyard, spare pieces) are also given in this frame, e.g. `x < 0` or `y < 0`.
- "Height" always means height above the board surface at that spot (the surface found from the four touched corners, §2.7). Off the board it is the board surface extended outward, so the table beside the board has a negative height.

### 2.7 Robot base frame (meters)
- This is the **world frame of lerobot `RobotKinematics`**, which is the `base` link of the SO101 URDF `so101_new_calib.urdf`. A copy lives in the repo at `control/urdf/` (from SO-ARM100 `Simulation/SO101`, commit a758567, with its meshes and Apache-2.0 license). Kinematics uses lerobot's IK/FK (placo). A custom IK is in `docs/OPTIONAL_IMPROVEMENTS.md`.
- Axes (read from FK of the URDF): origin at the bottom of the base, **+x points straight out from the arm when `shoulder_pan` = 0, +y to the robot's left, +z up**. Positive `shoulder_pan` swings the arm toward −y (to its right). The pan axis is vertical, at x = 0.0388 m, y = 0. With all joints at 0 the `gripper_frame_link` is at (0.391, 0, 0.227).
- With the robot playing white, **a1 is front-left of the robot (y > 0) and h1 is front-right (y < 0)**. So board +x is roughly base −y, and board +y is roughly base +x.
- **Where the board is.** `calibration/arm_board.py` records the four outer corners of the playing area (a1, h1, h8, a8) in the base frame, touched with the fixed jaw's tip. A board point `(x, y)` becomes `u = x / W`, `v = y / W` (`W` = 8 × `square_size_m`), and its spot on the surface is the blend `(1−u)(1−v)·a1 + u(1−v)·h1 + u·v·h8 + (1−u)·v·a8`: each edge divided into 8, square centres at the middles. This absorbs a board that is turned, tilted, or not quite square to the arm. A height is added along the board's upward direction. Outside 0..1 (the graveyard) the same formula extends the board outward.
- `board_to_robot_transform` (4x4, float64) is the rotation plus shift that best fits the four corners. It is used only for the board's directions (the upward direction above, drawing, and the first guess when converting back).

### 2.8 Joint angles
- Joint dicts at every boundary are `dict[str, float]` with bare lerobot names: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`. `arm.py` adds and strips the `.pos` suffix.
- The 5 body joints are in **lerobot SO101 degrees** (`use_degrees=True`). 0° is the middle of the range recorded by `lerobot-calibrate` (calibration id `HAM_follower_001`).
- `so101_new_calib.urdf` is built for this convention (URDF joint zero = lerobot 0°). So **lerobot degrees go straight into `RobotKinematics`** with no zero offsets. Any leftover mismatch shows up as residuals in `arm_board.py` and is absorbed by the per-square offsets. Check it on the bench (see REMINDERS).
- `gripper` is lerobot `RANGE_0_100`. Which end is open is TODO, to be checked on the bench. It is never passed to IK.

### 2.9 Tool pitch
- **With recorded corner poses (the real arm, approved 2026-10-31):** the pitch is not scheduled. `kinematics.joint_angles_over` blends, for the board spot, both the corner touch points and the joint angles you held at the four corners (`arm_board.py` samples), solves for the gripping point's position only, with `wrist_roll` set to the park pose's roll (jaws as in the home pose). Position only leaves many arm shapes per point, so the search starts from the arm's previous shape when there is one (along a path, or the height below in a climb) and from the blended corner joint angles otherwise: neighbouring points then get neighbouring shapes (approved 2026-10-31; starting from the blend every time made the arm lurch up to 41° between points 2 cm apart near the base). The arm keeps the shape you held at the corners; the pitch follows from that. The tilt schedule below is used only without recorded corners (`--mock` with the `nominal` board).
- Degrees from horizontal: positive points downward, 90 = straight down.
- It is not solved for. It follows a config schedule linear in horizontal reach `ρ = hypot(x, y)` in the base frame: `pitch_near_deg` at `ρ_near_m` and `pitch_far_deg` at `ρ_far_m`, clamped outside that range. With both values equal, this becomes a constant.
- `wrist_roll` is a fixed config constant (`wrist_roll_deg`).
- Inside `kinematics.joint_angles_for`, the desired 4x4 TCP pose is built from the position, the yaw of the point seen from the pan axis, `atan2(y, x − 0.0388)` (the 5-DOF arm can't choose its yaw), the pitch, and the fixed roll. lerobot's IK then solves it with orientation weight `ik_orientation_weight`. The result is accepted only if FK reproduces it within `ik_pos_tol_m` and `ik_pitch_tol_deg`.

### 2.10 Other units
- Lengths are in meters. Times are in seconds. Angles at boundaries are in degrees.
- The gripper torque limit is in raw Feetech torque-limit units, 0-1000 (1000 = full torque). lerobot's default for the gripper is 500.
- Motor load is in percent of the motor's full torque, 0-100, without a sign (from the Feetech `Present_Load` register, 0.1 % units).

### 2.11 Steps and waypoints
- Step (chess_logic -> control, from `get_robot_move`): `("move", start_square, end_square)` or `("remove", square)`. Squares are python-chess ints.
- Waypoint (made by `motion.plan_waypoints`, public for debugging): `("go_to", dict[str, float])` (5 body joints, degrees), `("arrive", None)` (wait until the arm has reached the last `go_to`; added at the end of every straight stretch, approved 2026-10-31: without it a lagging arm cut the corner from the hover point diagonally into the pieces), or `("gripper", "open" | "close")`.

### 2.12 Settings dicts
`main` loads each YAML once and passes plain dicts in. Modules never read `config/` themselves. A parameter named `<x>_settings` is the dict from `config/<x>.yaml` (`camera_settings` is the `camera:` part of `hardware.yaml`; `engine_cfg` is the `engine:` part of `game.yaml`).
Files: `hardware.yaml` (camera, arm port and id), `arm.yaml` (kinematics, tool, motion, gripper, safety), `board.yaml` (board, pieces), `park_pose.yaml` (written by `calibration/park_pose.py`), `vision.yaml` (lens calibration settings, top-down view and occupancy tuning), `game.yaml` (colour, first move, start FEN, Stockfish).
`settings` (motion) = `{"arm": arm.yaml dict, "board": board.yaml dict, "arm_calibration": dict from load_arm_calibration}`.

### 2.13 Who moves the robot's pieces
- The **arm** executes the robot's normal moves: quiet moves and ordinary captures (captured piece to the graveyard, then the move).
- **Special moves are made physically by the human** when prompted: castling, en passant and promotion. `main` decides with python-chess: `board.is_castling(m) or board.is_en_passant(m) or m.promotion is not None`. It prints the move (SAN and UCI; for promotion, "replace the pawn with a queen", adding "a captured queen, or any stand-in piece if none is off the board", since there is only one set), waits for spacebar, then runs the normal verify step against `expected_board_state`.
- `get_robot_move` still returns full steps for special moves (unchanged contract and tests), so handing them to the arm later only changes `main`. See `docs/OPTIONAL_IMPROVEMENTS.md`.

## 3. Function contracts

### vision/camera.py
| | |
|---|---|
| `open_camera(camera_settings: dict) -> cv2.VideoCapture` | Opens `camera_settings["device"]` (a `/dev/v4l/by-id/...` path) at `width`x`height`, then locks exposure and white balance to the config values with `v4l2-ctl` (manual exposure, auto white balance off). If `exposure` is `hold_auto`, it instead runs the camera's auto exposure for `auto_settle_seconds` while taking frames, then switches to manual without writing an exposure value, so the camera keeps (freezes) what auto chose. Used in bright sun, where auto goes faster than the manual minimum (50 = 1/200 s). **Raises `RuntimeError`** if the camera can't be opened, the resolution is refused, `exposure` or `white_balance` is still null in config, or `v4l2-ctl` fails. |
| `take_photo(camera: cv2.VideoCapture, old_frames_to_skip: int) -> np.ndarray` | Reads and discards `old_frames_to_skip` buffered frames (`hardware.yaml: flush_frames`), then returns a fresh `(H,W,3) uint8 BGR` photo. **Raises `RuntimeError`** if the read fails. |
| `load_lens_calibration(path: str) -> dict` | Returns `{"camera_matrix": (3,3) float64, "distortion": (4,) or (5,) float64, "lens_model": "fisheye" or "pinhole", "image_size": (W, H) int}`. **Raises `FileNotFoundError`**. |
| `undistort(photo: np.ndarray, lens_calibration: dict) -> np.ndarray` | Takes a raw photo and returns an undistorted one with the same shape and dtype (`balance`/`alpha` = 0, so pixels outside the original are black). **Raises `ValueError`** if the photo size != `lens_calibration["image_size"]`. |

Example: `undistort(take_photo(camera, 3), lens_calibration)` gives `(1944, 2592, 3) uint8`.
Offline: use `cv2.imread("data/images/x.png")` instead of `take_photo`.

### vision/board_view.py
| | |
|---|---|
| `load_board_calibration(path: str) -> dict` | Returns `{"photo_to_top_down": (3,3) float64 homography (undistorted px -> top-down px), "pixels_per_square": int, "corner_pixels": (4,2) float64 [a1, h1, h8, a8] outer corners in undistorted px}`. **Raises `FileNotFoundError`**. |
| `top_down_view(photo: np.ndarray, board_calibration: dict) -> np.ndarray` | Takes an undistorted `(H,W,3) uint8` photo and returns the top-down `(N,N,3) uint8` image (§2.5). Never fails for a valid array. |

Example: with `pixels_per_square = 50`, `top_down_view(straight_photo, board_calibration).shape == (400, 400, 3)`, and the e2 center is at `[v=325, u=225]`.

### vision/occupancy.py
| | |
|---|---|
| `square_difference_scores(top_down: np.ndarray, empty_board_top_down: np.ndarray, vision_settings: dict) -> np.ndarray` | Compares a centered patch (`patch_frac` of the square side) of each square in `top_down` against the same patch of the empty-board reference (same shape), after scaling each colour channel of `top_down` so its median over the board matches the reference's (outdoor light drifts after the reference is taken). Returns `(8,8) float32`, ≥ 0, layout §2.3. **Raises `ValueError`** on shape mismatch. |
| `cap_pixels(top_down: np.ndarray, empty_board_top_down: np.ndarray, vision_settings: dict) -> np.ndarray` | `(N,N) bool`, True where a pixel looks like a painted piece top: orange (`cap_colours.orange`: OpenCV hue ≤ `hue_max`, saturation ≥ `saturation_min`, brightness ≥ `value_min`) or white (`cap_colours.white`: saturation ≤ `saturation_max`, brightness ≥ `value_min` **and** at least `spot_brighter_min` brighter than its surroundings within a disk `spot_size_frac` of a square wide, a morphological top-hat: a small bright spot, so cream light squares don't count even when the sun brightens them). `empty_board_top_down` is only checked for size. **Raises `ValueError`** on shape mismatch. |
| `cap_scores(top_down: np.ndarray, empty_board_top_down: np.ndarray, vision_settings: dict) -> np.ndarray` | Percent (0–100) of each square's centred patch (`cap_patch_frac` of the side, bigger than `patch_frac` because tall pieces lean outward) that is `cap_pixels`. `(8,8) float32`, layout §2.3. **Raises `ValueError`** on shape mismatch. |
| `occupied_squares(difference_scores: np.ndarray, cap_scores: np.ndarray \| None, vision_settings: dict) -> np.ndarray` | `(8,8) bool`: True where `difference_scores > threshold`, **or** (when `cap_scores` is given) `cap_scores >= cap_threshold`. Pass `None` (what callers do when `cap_detection` is false) for the old difference-only behaviour. **Raises `ValueError`** while `threshold` (or, with cap scores, `cap_threshold`) is null in config. |

Example: for the start position, `occupied_squares(...)` has rows 0, 1, 6 and 7 all True.
The difference score compares against an empty-board reference image, so it doesn't rely on piece colour. Approved 2026-10-31: the painted tops (white on the dark-wood side, orange on the light-wood side) are a second "something is here" cue (`cap_detection: true` in `config/vision.yaml`; false = difference only). Vision still returns only occupied/empty, never which side; piece colours come from python-chess. On the start-position photo at the venue: difference alone 30/32, caps alone 30/32 (different misses), both 32/32 with no empty square marked. Git tag `before-cap-colours` is the state before this. The scoring internals are an implementation detail.

### chess_logic/engine.py
| | |
|---|---|
| `open_engine(engine_cfg: dict) -> chess.engine.SimpleEngine` | Starts the binary at `engine_cfg["path"]` and sets `Skill Level` (0-20). **Raises `FileNotFoundError`** if the binary is missing, and `chess.engine.EngineError` if it fails to start. |
| `best_move(stockfish, board: chess.Board, engine_cfg: dict) -> chess.Move` | Thinks for `think_time_s` (time limit only). Does not modify `board`. **Raises `engine.GameOverError`** (subclass of `ValueError`) if `board.is_game_over()` (no draw claims: threefold/50-move do not count). If the engine crashes or fails, its `chess.engine.EngineError` / `EngineTerminatedError` **propagates** (no restart); `main` stops explicitly. |
| `close_engine(stockfish) -> None` | Quits the engine. Safe to call twice. |

Example: `best_move(stockfish, chess.Board(), cfg)` might return `Move.from_uci("e2e4")`.

### chess_logic/move_resolver.py
| | |
|---|---|
| `expected_board_state(board: chess.Board) -> np.ndarray` | `(8,8) bool`: True where python-chess has a piece. Never fails. |
| `find_human_move(board: chess.Board, before: np.ndarray, after: np.ndarray) -> list[chess.Move]` | Finds the human's move. `board` is the position before the move (unchanged). `before` and `after` are perceived `(8,8) bool`. Returns every legal move `m` for which the squares changed by `m` (from `expected_board_state`) equal `before ^ after`. Promotions to the same square are merged into the **queen** promotion. **Never raises.** `[]` means no match, 1 element means resolved, and more than one means ambiguous (a capture shows only its from-square emptying); `main` then shows the ambiguity prompt (see main.py below). |
| `get_robot_move(board: chess.Board, move: chess.Move) -> list[tuple]` | `board` is the position **before** `move` (unchanged). Returns steps (§2.11), with removals first. **Raises `ValueError`** if `move` is illegal. |

Comparing changed squares (`before ^ after`) instead of the whole grid means that a square vision consistently misreads doesn't break matching.

`find_human_move` example: with a white queen on d1 that can take on d7 or g4, occupancy shows only that d1 emptied, so it returns both `[Move.from_uci("d1d7"), Move.from_uci("d1g4")]`.

`get_robot_move` examples:
- Quiet move e2e4: `[("move", 12, 28)]`
- Capture e4xd5: `[("remove", 35), ("move", 28, 35)]`
- White castling O-O: `[("move", 4, 6), ("move", 7, 5)]` (king first, then rook)
- En passant e5xd6: `[("remove", 35), ("move", 36, 43)]`
- Promotion e7e8=Q: `[("move", 52, 60)]`.
- Castling, en passant and promotion are special moves (§2.13): today `main` has the human make them and does not send these steps to `motion`.

### control/kinematics.py (settings dicts + `lerobot.model.kinematics.RobotKinematics`)
| | |
|---|---|
| `load_arm_calibration(calibration_folder: str, arm_settings: dict, board_settings: dict, park_pose: dict \| None, allow_rough_defaults: bool) -> dict` | Returns `{"arm_model": RobotKinematics (built from arm_settings["urdf_path"], relative to the repo root, and target_frame, on the 5 body joints), "board_corners_from_robot": (4,3) float64 [a1, h1, h8, a8] outer corners on the board surface, base m, "playing_area_m": float (8 × square_size_m), "board_to_robot_transform": (4,4) float64 (§2.7), "graveyard_on_board": (x, y, height) board m (height of the touched spot, usually < 0), "park_pose": dict[str, float] deg, "corner_joint_angles": list of 4 dict[str, float] deg [a1, h1, h8, a8] as held in `arm_board.py`, or None with the nominal board, "graveyard_joint_angles": dict[str, float] deg or None, "square_poses": the contents of `square_poses.yaml` (§4) or None if it doesn't exist}`. Reads `arm_board.yaml` (§4) from `calibration_folder`. `park_pose` is the dict from `config/park_pose.yaml`, or `None` if that file doesn't exist yet. If either is missing: with `allow_rough_defaults` (only `--mock`) it uses `arm_settings["nominal"]` instead (`board_origin_base_m`: the a1 outer corner in the base frame, with the board facing the robot as in §2.7, i.e. board +x = base −y and board +y = base +x; `graveyard_on_board_m`; `park_pose_deg`: all 6 joints); otherwise, or if that nominal value is still null, it **raises `FileNotFoundError`**. A missing URDF always raises `FileNotFoundError`. If placo is missing, lerobot's `ImportError` propagates. |
| `square_center_on_board(square: int, board_settings: dict) -> tuple[float, float]` | Square center in the board frame, in meters (§2.6). **Raises `ValueError`** if `square` is not 0-63. |
| `board_point_to_robot(board_x_y: tuple[float, float], height_above_board: float, arm_calibration: dict) -> np.ndarray` | Board-frame `(x, y)` plus a height above the board gives `(3,) float64` in the robot base frame, blended from the four corners (§2.7). Never fails. |
| `robot_point_to_board(point_from_robot: np.ndarray, arm_calibration: dict) -> np.ndarray` | The reverse: `(3,)` base m gives `(x, y, height above the board)` board m, `(3,) float64`. Found by a few correction rounds starting from `board_to_robot_transform`; exact to well under 0.1 mm for any board that is close to square. Never fails. |
| `fit_board(board_points: np.ndarray, robot_points: np.ndarray) -> np.ndarray` | `(N,3)` and `(N,3)` matching points (N ≥ 3, not all on one line) give the `(4,4)` rotation plus shift (no stretching) that best moves the first onto the second. Used for `board_to_robot_transform` and by `tools/check_fk.py`. |
| `joint_angles_over(board_x_y: tuple[float, float], height_above_board: float, starting_guess: dict[str, float] \| None, arm_settings: dict, arm_calibration: dict) -> dict[str, float] \| None` | The 5 body joints (deg) that put the gripping point (TCP, `tcp_offset_m`) at `board_point_to_robot(board_x_y, height_above_board)`, the way §2.9 describes for recorded corner poses: starting from `starting_guess` (the arm's previous shape; then from the corner poses blended for this spot, then from the recorded graveyard pose), `wrist_roll` fixed to the park pose's, position only. **Returns `None`** if no start reaches within `ik_pos_tol_m`, or a joint is outside `joint_limits_deg`. **Raises `ValueError`** if `arm_calibration` has no recorded corner poses. |
| `grip_spot_on_board(square: int, board_settings: dict, arm_settings: dict) -> tuple[float, float]` | `square_center_on_board` shifted by `arm_settings["grip_offset_m"]` ([x toward the h-file (robot's right), y toward rank 8], m): where the arm grips and lets go. **Raises `ValueError`** if `square` isn't 0–63. |
| `stored_pose(board_x_y: tuple[float, float], height_above_board: float, arm_calibration: dict) -> dict[str, float] \| None` | The joint angles saved in `square_poses.yaml` for exactly this spot (a square centre or the graveyard, within 0.001 mm) and height (within 0.001 mm), or `None` if there is none. |
| `highest_reach_at(board_x_y: tuple[float, float], arm_calibration: dict) -> float \| None` | The spot's `ceiling_m` from `square_poses.yaml` (the highest height the arm reaches there while keeping the held shape), or `None` if the spot isn't in the file. |
| `square_poses_made_with(arm_settings: dict, board_settings: dict, park_pose: dict) -> dict` | The settings the saved poses depend on (heights, tolerances, offsets, piece heights, square size, joint limits, park wrist roll), as a plain dict, so a saved file can be checked against the current config. |
| `gripper_tilt_for(point_from_robot: np.ndarray, arm_settings: dict) -> float` | Degrees from horizontal (§2.9). **Raises `ValueError`** while the tilt schedule in `arm.yaml` is null (`joint_angles_for` does the same for a null `wrist_roll_deg`). |
| `joint_angles_for(point_from_robot: np.ndarray, gripper_tilt: float, starting_guess: dict[str, float], arm_settings: dict, arm_calibration: dict) -> dict[str, float] \| None` | TCP position (base frame, m) plus tilt gives the 5 body joints in degrees (§2.8). `starting_guess` is where the iterative solver starts: the current joints, or the previous waypoint. **Returns `None`** if the reverse check (`gripper_position_for`) fails (unreachable) or any joint is outside `joint_limits_deg` (a null limit means only the URDF limit applies). |
| `gripper_position_for(joint_angles: dict[str, float], arm_settings: dict, arm_calibration: dict) -> tuple[np.ndarray, float]` | 5 body joints in degrees give the TCP `(3,) float64` in base m (target frame plus `tcp_offset_m`) and the tilt in degrees. Missing keys **raise `KeyError`**. |

Example: `point = board_point_to_robot(square_center_on_board(12, board_settings), 0.02, arm_calibration)`, then `gripper_position_for(joint_angles_for(point, gripper_tilt_for(point, arm_settings), arm_calibration["park_pose"], arm_settings, arm_calibration), arm_settings, arm_calibration)` gives back `≈ (point, tilt)` to within `ik_pos_tol_m` and `ik_pitch_tol_deg`.

### control/arm.py (custom classes crossing a boundary: approved)
`Arm(hardware_settings: dict, arm_settings: dict)` wraps lerobot `SO101Follower`, but only its motor bus: it never calls lerobot's `connect()`, which turns the torque on with whatever goal the motors last had (the arm could jump). `MockArm(hardware_settings, arm_settings, starting_joint_angles: dict[str, float])` has the same methods, so the two can be swapped. Both clamp with `joint_limits_deg` (a null limit clamps nothing; the motors' own calibrated range still applies) and the gripper to 0-100.
| | |
|---|---|
| `connect(motors_on: bool = True) -> None` | Opens the bus and checks the motors match lerobot's calibration file (`hardware.yaml: arm.id`). With the torque off it sets every motor's goal to where it already is, writes lerobot's motor settings (PID, position mode, gripper protection; lerobot briefly turns the torque on here, harmless with the goals where the motors are) and the gentler `motor_acceleration`, and leaves the torque off. Then `turn_on_motors()` if `motors_on`. **Raises `ConnectionError`** if the port is missing (from lerobot), **`RuntimeError`** if the calibration doesn't match (run `lerobot-calibrate`) or from `turn_on_motors`. `MockArm` never fails. |
| `turn_on_motors() -> None` | Sets every goal to where the motor is now, then turns the torque on, waits `power_up_check_s` and checks no joint moved more than `max_jump_on_power_up_deg`. **Raises `RuntimeError`** (after turning the motors off again) if one did. |
| `read_joint_angles() -> dict[str, float]` | All 6 joints (§2.8). Works with the motors off too. |
| `read_motor_loads() -> dict[str, float]` | How hard each of the 6 motors is working right now, in percent of full torque (§2.10). `MockArm` returns 0 for all. |
| `set_joint_targets(targets: dict[str, float]) -> dict[str, float]` | Takes any subset of the 6 joints. Each value is **clamped** to `joint_limits_deg` / gripper 0-100, and (body joints only) to at most `max_step_per_command_deg` from where the joint is now. **Gives way:** a body joint working above `load_give_way_pct` gets its goal set to where it already is, so it stops pushing, and a warning is logged. If some joint keeps that up for `blocked_time_s`, every joint's goal is set to where it is and it **raises `RuntimeError`** naming the joint. The gripper is not checked (it is meant to stall on a piece). Returns the dict actually sent. Never blocks for motion; `motion` interpolates. |
| `set_gripper_strength(torque_limit: int) -> None` | Writes the gripper's working torque limit (0-1000; the RAM `Torque_Limit` register, not the stored `Max_Torque_Limit`, so calling it every move doesn't wear out the motor's memory). When the gripper is commanded closed, it stalls on the piece at this force instead of needing a per-piece position. |
| `turn_off_motors() -> None` | Disables torque on all motors. Never raises (errors are logged). |
| `disconnect() -> None` | Turns the motors off and closes the port. Safe to call twice. |

### control/motion.py
| | |
|---|---|
| `plan_waypoints(steps: list[tuple], piece_heights: dict[int, float], settings: dict) -> list[tuple]` | `steps` come from `get_robot_move`. `piece_heights[square]` is the height (m) of the piece standing on `square` **before** the move, for every square a step picks from. Returns waypoints (§2.11) covering the whole move: all spots on a square are its `grip_spot_on_board` (centre + `grip_offset_m`); each straight stretch ends with `("arrive", None)`; for each pick, open, go above the piece at the carry height (`max(travel_height_m, height + hover_height_m)`), descend to `grip_height_frac*height`, close, lift to the carry height; then above the destination, descend to grip height + `place_drop_m`, open, lift. A `remove` goes to `arm_calibration["graveyard_on_board"]` and lets go `graveyard_release_height_m` above the spot touched there instead (all captures share one spot, and the table there is lower than the board). Each straight stretch is split into poses `path_step_m` apart, so the joint-space motion between them stays close to the line. With recorded corner poses it **requires** `square_poses.yaml` made with the current settings (`square_poses_made_with`; else **`ValueError`**: rerun `arm_board.py --refit`). The carry height at each square or the graveyard is then capped at that spot's `highest_reach_at` (near the base the arm can't lift as high; a sideways stretch is a straight line between the two capped heights), and only the first pose after the park pose comes from `stored_pose`; every later pose (square centres included) is solved live from the pose before it, so a whole move is one smooth arm motion (approved 2026-10-31: two saved poses can be different arm shapes, which made the arm swing up to 50° at the end of a descent). Each pose comes from `kinematics.joint_angles_over` when the corner poses are recorded (§2.9; the previous pose is its first starting guess); otherwise (nominal board) from the tilt schedule and `joint_angles_for`, starting from the previous pose (the first from the park pose), and once more from `ik_fallback_guess_deg` if that fails. Plans everything before anything moves. **Raises `ValueError`** if any target is outside the board workspace (+ `workspace_margin_m`; stretches to and from the graveyard allowed), below `min_z_m`, unreachable by `joint_angles_for`, if a joint would jump more than `max_joint_step_deg` between neighbouring poses (the arm flipping to another way of reaching), if a picked square has no height, if the (capped) carry height over a picked square is less than the piece's height plus `min_clearance_m` (the open jaws would hit it on the way in), or while a needed config value is null. |
| `run_waypoints(arm, waypoints: list[tuple], settings: dict, stop_requested: threading.Event \| None = None) -> None` | Interpolates in joint space from `arm.read_joint_angles()` toward each waypoint, at `max_joint_speed_deg_s * max_speed_scale` and `control_hz`. Small ticks keep Ctrl-C responsive. While any body joint's `arm.read_motor_loads()` is above `load_slow_down_pct`, it moves at `slow_down_factor` of that speed and logs a warning (and a note when it speeds up again). `("gripper", "open")` sends `gripper_open`; `("gripper", "close")` moves the gripper to `gripper_close` gradually at `gripper_close_speed_per_s` (gripper units per second) (arm.yaml); then it waits `gripper_wait_s`. It streams through consecutive `go_to` waypoints and stops to check before a gripper action, at each `("arrive", None)` (the end of every straight stretch: above the piece before descending, after lifting, above the destination) and at the end. If `stop_requested` is set (e.g. by `main` on Ctrl-C while the arm runs in a background thread), it stops sending targets within one tick and **raises `motion.StopRequested`** (a `RuntimeError`); the arm then holds where it is. While waiting there it keeps sending steps toward the target at the speed limit (the arm driver only accepts targets `max_step_per_command_deg` from where a joint is, so a lagging arm would otherwise stop short). **Raises `RuntimeError`** if the arm is not within `settle_tol_deg` there after `step_timeout_s`; **`ValueError`** while `max_joint_speed_deg_s`, `gripper_open`, `gripper_close` or `gripper_close_speed_per_s` is null. |
| `park(arm, settings: dict, stop_requested: threading.Event \| None = None) -> None` | Lifts straight up to `travel_height_m` if the tip is lower (skipped if that can't be reached), then moves to `arm_calibration["park_pose"]` (all 6 joints) the same way `run_waypoints` does, including `stop_requested`. |

Example: `plan_waypoints([("move", 12, 28)], {12: 0.028}, settings)` gives 26 waypoints with the nominal setup: `("gripper", "open")`, a `("go_to", {...})` above e2 at the carry height, the in-between poses down to the grip, `("gripper", "close")`, and so on.

### main.py (not imported by anyone)
`main(command_line_args: list[str] | None = None) -> int`, with flags `--mock` and `--images DIR` (offline frames). Exit code 0 means the game ended normally, 1 means stopped.
- A matplotlib window stays open the whole game and refreshes continuously (also while the arm moves, which runs in a background thread with `motion`'s `stop_requested`): the board diagram with the current message, the live top-down camera view (green = piece seen, red box = differs from the game), and "Robot: <last move>  You: <last move>" on top. Space in the window = the human's move is done. Every robot move ("Robot plays e4 (e2e4): white pawn e2 -> e4") and every detected human move ("You played …") is printed and shown.
- A robot move the arm doesn't make (special move, or `plan_waypoints` raising `ValueError`, e.g. a piece it can't clear near its base) is shown for the human to make on the robot's behalf, then checked like any other. If the arm fails mid-move (`RuntimeError`), it parks and the human is asked to finish the move.
- After each robot move: compare the camera with `expected_board_state`; on a mismatch look once more, then show the missing/unexpected squares and wait for the human to fix the board and press space (no blind arm retry; user decision 2026-10-31).
- Log: `data/logs/<YYYYmmdd-HHMMSS>/moves.yaml` (number, colour, move, san, made_by) and `NNN_before.jpg` / `NNN_after.jpg` per move.
**Ambiguity prompt** (`find_human_move` returns more than one move). `main` builds it from python-chess (colour, piece name, squares):
```
I couldn't tell which capture you made.
Your black queen on d8 moved. It could have gone to:
  1. d8 → d2   capturing white pawn on d2
  2. d8 → h4   capturing white knight on h4
Type the move (e.g. d8h4) or just the destination square (e.g. h4):
```
Non-capture candidates have no "capturing" part. It accepts the full UCI move, the destination square, or the list number. Anything else prints "That isn't one of the options above" and asks again.

`piece_heights` is built in `main` from python-chess: `{square: board_settings["piece_height_m"][chess.piece_name(piece.piece_type)] for square, piece in board.piece_map().items()}`.

## 4. Calibration artifacts (`calibration/data/`, generated only)
| Script | Writes | Format | Read by |
|---|---|---|---|
| `calibration/camera_intrinsics.py` | `camera_intrinsics.yaml` | `camera_matrix` 3x3, `distortion` list, `lens_model`, `image_size [W, H]` | `camera.load_lens_calibration` |
| `calibration/board_corners.py` (click a1, h1, h8, a8 outer corners on the undistorted image of the **empty** board) | `board.yaml` | `photo_to_top_down` 3x3, `pixels_per_square`, `corner_pixels` 4x2 | `board_view.load_board_calibration` |
| same | `empty_board.png` | top-down `(N,N,3)` BGR PNG of the empty board | `main` (`cv2.imread`), passed to `occupancy.square_difference_scores` |
| `calibration/arm_board.py` (follower limp; you touch the fixed jaw's tip to the a1, h1, h8, a8 outer corners of the playing area, then to the graveyard spot) | `arm_board.yaml` | `corners_from_robot` 4x3 [a1, h1, h8, a8] base m; `graveyard_from_robot` [x, y, z] base m; `playing_area_m` (8 × `square_size_m` when it was made); `samples` list of `{spot, joint_angles}` | `kinematics.load_arm_calibration` |
| same (and `--refit`), after `arm_board.yaml`; needs `config/park_pose.yaml` | `square_poses.yaml` | `made_with` (= `kinematics.square_poses_made_with`); `spots`: for each square name and `graveyard`: `board_x_y` [x, y] m (the square's `grip_spot_on_board`), `ceiling_m` (highest height reached by climbing from the lowest needed height in `path_step_m` steps without a joint jump over `max_joint_step_deg`), `poses` list of `{height_m, joint_angles}` (5 body joints, deg) at every height a move uses there: grip and release for each piece type, carry for each piece type (capped at `ceiling_m`); for the graveyard its release height and the carries. Made with `kinematics.joint_angles_over` in one continuous climb per spot (each height in `path_step_m` steps, plus the needed heights, starting from the height below), so a spot's poses form one smooth lift. | `kinematics.load_arm_calibration` (then `stored_pose`, `highest_reach_at`) |
| `calibration/park_pose.py` (follower limp, moved by hand to a safe pose out of camera view) | **`config/park_pose.yaml`** (the user's choice: it lives in `config/`, but only this script writes it) | `{joint: deg}` for all 6 joints | callers load it and pass it to `kinematics.load_arm_calibration` |

How `arm_board.py` works. It opens only the follower's motor bus and **turns the torque off and never on**. You move the limp arm by hand; it shows the fixed jaw's tip (`fixed_jaw_tip_m`) live from the base, and Enter records the joint angles averaged over `calibration_sample_s`. Touch order: a1, h1, h8, a8 (the outer corners of the 26.5 cm playing area, on the board surface), then the graveyard spot (where captured pieces should land; on the table or a tray). It prints the four edges against `playing_area_m`, the two diagonals, how far each corner is from the flat plane through the four (should be about 0), the board's tilt, where the graveyard is in board terms, and a warning for anything off by more than `calibration_max_error_m`. Then it saves.
- `--refit` recomputes `arm_board.yaml` from the saved joint angles with the current `fixed_jaw_tip_m` (no arm needed).
- `--output-folder DIR` (default `calibration/data`), like the vision scripts. Port and calibration id come from `hardware.yaml: arm`. It refuses to run if the motors' calibration doesn't match lerobot's calibration file.

`park_pose.py` works the same way (limp, Enter records all 6 joints) and writes `config/park_pose.yaml`. The saved square poses use the park pose's wrist roll, so after a new park pose run `arm_board.py --refit` (it says so). The park pose must be out of the camera's view of the board and safe to drop to when the motors go limp.

`calibration/camera_exposure.py` (interactive, needs the camera) writes into `config/` (as do `tools/vision_live.py`'s threshold button and `calibration/park_pose.py`): its Save button replaces only the `exposure:` and `white_balance:` values in `config/hardware.yaml` and prints the change. It shows the live picture with sliders for both values, the share of blown-out and crushed pixels, and an Auto button that lets the camera choose and then locks what it chose. It reads the allowed ranges from `v4l2-ctl --list-ctrls` and prints any other automatic camera settings it finds.

Command-line options of the two vision calibration scripts (both default to writing `calibration/data/`; `--output-folder` sends the files elsewhere, e.g. a trial folder under `data/images/`):
- `camera_intrinsics.py --images DIR [--inner-corners COLS ROWS] [--square-mm MM] [--output-folder DIR]`. The checkerboard defaults and `lens_model` come from `config/vision.yaml`.
- `camera_intrinsics.py --capture DIR [--inner-corners COLS ROWS]` (needs the camera) takes the checkerboard photos automatically: it saves a full-size raw photo whenever the whole board is found, has been held still, and differs from every photo saved so far by position or tilt (corner distance) or by looking nearer or farther (size change). Settings in `vision.yaml: checkerboard.capture`. The window shows the outlines of the saved photos so the gaps are easy to see. It stops at `target_photos` or when the window is closed.
- `camera_intrinsics.py --make-checkerboard OUT.png --screen-px WIDTH HEIGHT [--inner-corners COLS ROWS]` only writes a checkerboard picture sized for a screen (no calibration). Show it full screen at 100% zoom on a laptop or phone, measure one square with a ruler, and put that in `vision.yaml: checkerboard.square_mm`.
- `board_corners.py [--photo RAW_PHOTO] [--lens LENS_YAML] [--no-lens] [--corners U V U V U V U V | --keep-corners] [--output-folder DIR]`. `--keep-corners` reuses the corners in the existing `board.yaml` and only retakes `empty_board.png` (after an exposure, white balance or lighting change; the board and camera must not have moved). It still shows the preview and asks before saving. `--no-lens` uses the photo as it is, without undistorting (for trying the clicks before the lens is calibrated); the result only fits raw photos, so with `--no-lens` it refuses to write to `calibration/data/` and needs `--output-folder`. Without `--photo` it takes one photo with the camera. Without `--corners` it opens a matplotlib window to click a1, h1, h8, a8 on the undistorted photo, then shows the top-down view with a1 labelled and saves only after you confirm. `--corners` gives the four undistorted pixel positions directly (no window).

The lerobot motor calibration (`~/.cache/huggingface/lerobot/calibration/robots/so_follower/HAM_follower_001.json`) is owned by lerobot and only referenced through `hardware.yaml: arm.id`.
The URDF is a copy kept in `control/urdf/` (§2.7), referenced through `arm.yaml: urdf_path`. It is a copied third-party file, not generated, so `calibration/data/` rules don't apply; replace it only by copying a newer version.

## 5. How to test each boundary
| Boundary | Check |
|---|---|
| `camera.take_photo/undistort` | `tools/vision_live.py --save DIR` writes the undistorted frame: straight board edges should look straight. |
| `board_view.top_down_view` | `tools/vision_live.py` draws the 8x8 grid on the top-down image: grid lines should fall on the square edges, with a1 at the bottom-left. |
| `occupancy.*` | `tools/vision_live.py --images data/images/` shows a score heatmap and occupancy for saved start/mid-game photos. Visual check. The first samples are `data/test_images/` (hand-held, 1280x720, start position, white at the bottom, **mirrored left to right**, no empty-board photo). |
| `engine.*` | pytest smoke test (skipped if the binary is missing): `best_move` on the start position returns a legal move. |
| `move_resolver.*` | `tests/test_chess_logic.py`: quiet, capture, castling both sides, en passant, promotion → queen, ambiguous slider capture (>1), noise (`[]`), and `get_robot_move` for each. |
| `kinematics.*` | `tests/test_kinematics.py`: `joint_angles_for` → `gripper_position_for` round-trip on all 64 squares and the graveyard, `square_center_on_board` corners, the corner blend (corners exact, a skewed board, `robot_point_to_board` undoing `board_point_to_robot`), the tilt schedule, `None` for unreachable targets. Skipped (`pytest.importorskip("placo")`) if placo is missing. The all-squares test uses the real `config/` and `calibration/data/arm_board.yaml`, or the `nominal` board position until that file exists; it checks grip, hover and travel heights, is skipped while the tilt values are null, and on failure lists the unreachable spots. |
| `arm` / `motion` | `python tools/show_path.py START END [--capture] [--piece NAME] [--captured-piece NAME]` (no hardware) prints the plan in words ("go above e2, 10.0 cm up", "go down to 2.0 cm on e2", "close the gripper", ...) and plays it as a 3D animation in the browser (meshcat, http://127.0.0.1:7000/static/): the SO101 model moving at real speed through `motion.run_waypoints` on a `MockArm`, the board, the graveyard, the pieces as cylinders (picked up when the gripper closes at them, left where it opens), and the planned tip path. Enter replays. `tests/hardware/pick_place.py START END [--capture] [--piece NAME] [--captured-piece NAME] [--mock]` is the milestone-4 hardware test: same plan in words, then on the real arm (or the pretend one with `--mock`) it first parks at `power_up_speed_scale`, runs it, parks, and prints the time taken and the fastest joint speed against the limit. Ctrl-C, or an arm error such as not arriving (`RuntimeError`), parks then turns the motors off; if parking fails too, it asks you to hold the arm and press Enter first. `pick_place.py --hover SQUARE [SQUARE ...]` (no pieces needed) instead goes above each square and down to `hover_check_height_m`, waits for Enter so you can check the tip is over the centre, and moves on. `pick_place.py --corners` goes back to the four corner poses recorded in `arm_board.yaml`, raised straight up (position-only solve from the recorded joints, climbing in `path_step_m` steps) until the fixed jaw's tip is `hover_check_height_m` above each touched spot, or as high as it gets if lower; between corners it lifts to `travel_height_m` or as high as it can reach there. `pick_place.py --every-other-square` flies `hover_check_height_m` above the centre of every other square (a1, c1, …, snaking row by row), pausing `hover_check_pause_s` at each; each spot and its starting joint angles are blended from the four recorded corner poses, solved for position only, and a row the arm can't do that high is flown lower in `path_step_m` steps (printed). `python main.py --mock` logs the steps. |
| `main` | `python main.py --mock --images data/images/game1/` replays a recorded game. |

`tools/collect_states.py` (labelled photo sets for milestone 2; photos in `data/images/states/<set>/`, gitignored):
- `collect_states.py empty|random|game FOLDER [--count N] [--seed S]` needs the camera and calibration. A window shows the position to set up (diagram; the game shows the move to make) next to the live top-down view, where red boxes mark squares the vision currently disagrees with. Space saves the raw photo as `NNN.jpg` and moves on; closing the window stops (everything saved so far is kept). It refuses a FOLDER that already has a `labels.yaml`.
- `collect_states.py check FOLDER` (no camera) runs the vision on every saved photo and prints the wrong squares per photo at the current `threshold`, the highest empty-square score, the lowest occupied-square score and the midpoint between them; for a game set it also checks that `find_human_move` returns each recorded move (several candidates count as found if the real move is among them).
- `labels.yaml`: `{"kind": "empty"|"random"|"game", "photos": [{"file": "000.jpg", "fen": <python-chess board_fen, the position on the board in the photo>}, ...]}`; a game set adds `"start_fen"` (full FEN) and `"moves"` (UCI strings), where photo i+1 is the board after `moves[i]`.

`tools/watch_moves.py FOLDER [--calibration-folder DIR]` (needs the camera and a set `threshold`): live test of the human-move loop without Stockfish or the arm. You play both colours from the starting position; after each move you press space and it prints the move it recognised (`find_human_move`). Several candidates: it lists them and you type one (UCI, destination square or list number), as in the game. No match: it shows which squares it saw change and waits for you to fix the board and press space again. The first space checks the starting position. It saves every accepted photo and move as a `game` set in FOLDER (same `labels.yaml` format), so `collect_states.py check FOLDER` works on it.

`tests/hardware/circle.py [--mock]` (moves the arm!; run by hand, not collected by pytest): first powered test of `Arm` and `motion`, needing no board calibration. It connects with the motors off; you move the limp arm to a spot (tip position and tilt shown live) and press Enter. It plans, with `kinematics.joint_angles_for`, a flat circle (normal = the base's z axis) of `circle_test.radius_m` around that spot, keeping the held tilt and wrist roll, and refuses if a point is unreachable or a joint would jump more than `max_joint_step_deg`. After another Enter it turns the motors on, moves from the centre to the circle at `power_up_speed_scale`, does `circle_test.laps` laps at `max_speed_scale` and returns to the centre. At the end, on Ctrl-C or on an `Arm` `RuntimeError`, the arm holds still until you hold it and press Enter, then goes limp (a second Ctrl-C: limp at once). It prints the highest load seen per joint, for tuning the load thresholds.

`tools/check_fk.py` (needs the follower; torque off, nothing moves): checks the arm model (FK) against a square of side `arm.yaml: fk_check_square_m` (13 cm) lying flat on the table. You touch the fixed jaw's tip (`arm.yaml: fixed_jaw_tip_m`) to the four corners in order round the square (either direction) and press Enter at each. It prints the four sides and two diagonals measured against the real lengths, each corner's error after placing the square where it fits best, the touches' height above the base (should be about 0) and tilt (should be about 0), and ends with GOOD or NOT GOOD ENOUGH against `calibration_max_error_m` (exit code 0 or 1). It writes nothing. Run it with the square at several places in the workspace.

`tools/vision_live.py` options: no `--images` = live camera (refreshes until the window is closed); `--images DIR` = each saved photo in turn; `--calibration-folder DIR` (default `calibration/data/`; reads `camera_intrinsics.yaml`, `board.yaml`, `empty_board.png`); `--no-lens` (skip undistorting, to pair with `board_corners.py --no-lens`); `--save DIR` (with `--images`: write `<name>_straight.jpg` and `<name>_view.png` to DIR instead of opening a window; live: pressing `s` saves the raw photo to DIR, which is also how the checkerboard and board photos are taken). `board.yaml` is optional, so `--no-lens --save DIR` works before any calibration. It shows three panels: the straightened photo with the board outline, the top-down view with the 8x8 grid and occupied squares marked, and the 8x8 score heatmap (rank 8 on top). Without `empty_board.png` it shows only the first two. A **threshold slider** under the panels sets the occupied/empty line live (green rings on the top-down view, green boxes on the heatmap); it starts at the saved `threshold`, or mid-range if that is null. Its **Save threshold** button replaces only the `threshold:` line in `config/vision.yaml` (the second script allowed to write into `config/`, like `camera_exposure.py`). With `--images --save DIR` there is no window and the saved `threshold` is used.

## 6. Decisions log
- Approved: `Arm` and `MockArm` are custom classes crossing a boundary.
- Approved: variable tool pitch (§2.9). CLAUDE.md is updated.
- Approved: configs split into `vision.yaml` and `game.yaml`.
- Approved: lerobot `RobotKinematics` for IK/FK, custom IK deferred. This needs `placo` (pending your install decision).
- `find_human_move` returns a list (ambiguous slider captures). Approved: the human is shown the candidate moves and types one. Auto-resolving with per-square change scores was removed from the contract (signature, `occupancy.change_scores`, config keys); it is in OPTIONAL_IMPROVEMENTS.md and needs a contract change to add back.
- Occupancy is compared against an empty-board reference photo.
- Approved: chess_logic contracts (engine, move_resolver).
- Approved: `engine.GameOverError(ValueError)` crosses the boundary, so `main` can catch game over separately and show the result. Engine failures propagate; restart-once is in OPTIONAL_IMPROVEMENTS.
- Approved: `move_resolver` functions renamed for readability: `expected_occupancy` → `expected_board_state`, `match_move` → `find_human_move`, `ops_for` → `get_robot_move`. Behaviour unchanged.
- Approved: the robot's special moves (castling, en passant, promotion) are made by the human when prompted; the arm does quiet moves and captures (§2.13). `get_robot_move` is unchanged.
- Workspace violations raise in `plan_waypoints`. `Arm.set_joint_targets` still clamps joints as the last line of defense.
- Approved: plain-language names (CLAUDE.md rule 13) for vision, control and main: e.g. `grab` → `take_photo`, `warp` → `top_down_view`, `ik`/`fk` → `joint_angles_for`/`gripper_position_for`, `plan_ops`/`execute` → `plan_waypoints`/`run_waypoints`, `ctx` → `settings`, `acal` → `arm_calibration`. Motion's outputs are called waypoints, so "steps" means only `get_robot_move`'s output. Types and behaviour unchanged.
- Approved: exposure and white balance are locked with `v4l2-ctl` (OpenCV's V4L2 exposure properties are unreliable). `open_camera` refuses to run on auto values.
- Approved: `exposure: hold_auto` freezes the camera's own auto exposure once at `open_camera` (in sun the manual range is too slow: any written value, even the minimum 50, blows out). The frozen value can differ per run, so retake `empty_board.png` with `--keep-corners` at the start of each session.
- Approved: `calibration/camera_exposure.py` writes `exposure` and `white_balance` straight into `config/hardware.yaml` (option A), so `open_camera` and its contract stay unchanged.
- Approved: `tools/vision_live.py` has a threshold slider whose Save button writes `threshold` into `config/vision.yaml`. It gives a first guess; the final value is checked on the `collect_states.py` photos.
- Approved: matplotlib (not OpenCV windows, since the env has `opencv-python-headless`) for the corner clicks and `tools/vision_live.py`.
- Synthetic vision data (`tools/make_synthetic.py`) was tried and dropped (user, 2026-10-31): vision is developed on real photos only.
- Approved: the lens checkerboard is shown on a laptop or phone screen (no printer), from `camera_intrinsics.py --make-checkerboard`.
- Deferred items with reminders are in `docs/REMINDERS.md`.
- Approved (2026-10-31): the SO101 URDF and its meshes are copied into `control/urdf/` so the repo is self-contained (§2.7).
- Approved (2026-10-31): `calibration/arm_board.py` is hand-guided with the follower limp (torque off, never on) instead of teleop; default squares a1, h1, h8, a8; a rotation-plus-shift fit gives the board plane and all squares. Samples keep the joint angles so `--refit` works without the arm. `nominal` gains `park_pose_deg` and a fixed board direction. `run_waypoints` maps "open"/"close" to `gripper_open`/`gripper_close`.
- Approved 2026-10-31 (user, milestone 5 start): `arm_board.py` exports `square_poses.yaml` (joint angles at every height a move uses, per square and graveyard, plus each spot's ceiling); motion requires it fresh on the real arm, takes the poses at square centres from it, and caps carry heights at each spot's ceiling (the board stays close to the base, so ranks 1-2 carry lower; pieces there may be brushed). `run_waypoints`/`park` get an optional `stop_requested` event (`motion.StopRequested`). `main.py` may import drawing helpers from `tools/` (`watch_moves.py`, `vision_live.py`). After a robot move that doesn't match, `main` looks again, then stops and asks the human (no blind arm retry).
- Approved 2026-10-31 (user: "use these locations itself as the places to reach pieces", "gripper orientation the same as in home position"): with recorded corner poses, motion reaches every spot by `kinematics.joint_angles_over` (corner touch points and held joint angles blended, wrist roll of the park pose, position-only solve for the TCP) instead of the tilt schedule (§2.9). `load_arm_calibration` also returns `corner_joint_angles` and `graveyard_joint_angles`. CLAUDE.md's "do not solve for tool pitch; read it from config" no longer holds on the real arm: ask the user to update it.
- Approved 2026-10-31 (new milestone 4 plan, user): the board's position comes from touching the four outer corners of the playing area with the fixed jaw's tip, and every square from blending those corners (each edge divided into 8). This replaces the pawn-on-square fit and the per-square corrections. The graveyard spot is touched too (`graveyard_xy_m` leaves `board.yaml`). The park pose has its own script, `calibration/park_pose.py`, and lives in `config/park_pose.yaml` (user's choice); `load_arm_calibration` gains `board_settings` and `park_pose` arguments. New: `robot_point_to_board`, `fit_board` moved into kinematics, `pick_place.py --hover`.
- Approved 2026-10-31 (milestone 4 start): `Arm` never uses lerobot's `connect()`; goals are set to the present position before any torque-on, with a jump check (`connect(motors_on)`, `turn_on_motors`). `Arm.set_joint_targets` caps each step and gives way on high load (raises `RuntimeError` if blocked); `read_motor_loads` is new; `motion` slows down on high load. Joint limits stay null: only the motors' calibrated ranges apply. New test `tests/hardware/circle.py`.
- Approved 2026-10-31 (milestone 3 closed by the user): motion plans in-between poses every `path_step_m`, retries IK from `ik_fallback_guess_deg`, fails on a joint jump over `max_joint_step_deg`, carries at `max(travel, height + hover)`, and releases captures at `graveyard_release_height_m`; `run_waypoints` checks arrival only before gripper actions and at the end. The all-squares test uses `nominal` until `arm_board.yaml` exists.

# SO101 Chess: How the Repository Is Built and How It Works

A guided tour of the code, the data files and the way a game runs. It is meant for someone who has never seen the project. It describes the repository as it is now. If this page and the code disagree, trust the code. For exact function signatures, trust `docs/INTERFACES.md`.

---

## 1. What this project does

A **LeRobot SO101 robot arm plays chess against a human**. The robot plays white and moves first.

The loop is the same every turn:

1. A **camera** above the board takes a photo.
2. The software works out **which of the 64 squares have a piece on them**. It does not tell piece types or colours. It only decides "occupied or empty".
3. When it is the human's turn, they move a piece and press the **spacebar**. The software compares the occupied squares before and after, and works out which legal chess move the human made.
4. **Stockfish** (a chess engine) picks the robot's reply.
5. The reply is turned into **arm movements**: pick up the piece, carry it, put it down. A captured piece is first taken to a "graveyard" spot beside the board.
6. The camera **checks** that the board now matches what the chess rules say it should look like.

The design is **deterministic and modular**. There is no machine learning, no neural network and no end-to-end robot policy. Each stage is ordinary code that can be tested or run on its own.

### Things the robot does *not* do

- It does not recognise pieces. Chess knowledge comes entirely from the `python-chess` library, which tracks the game.
- It does not detect that the human has finished moving. The human presses the spacebar.
- It does not make **castling, en passant or promotion** moves itself. It announces them and asks the human to make them on its behalf. The code for the arm to do them exists in `get_robot_move`, but `main.py` does not use it for these moves yet.
- It only plays **white** and moves first. Other settings raise `NotImplementedError`.

---

## 2. The physical setup (facts the code relies on)

| Part | Facts that matter to the code |
|---|---|
| Arm | SO101 follower: 5 joints plus a gripper, clamped to the table. The "leader" arm is only used for teleoperation calibration. |
| Gripper | Stock jaws. Its opening points sideways. The tool centre point (TCP) is the middle of the open jaw tips. |
| Camera | IMX335, USB, about 106° diagonal field of view, so there is heavy fisheye distortion. It hangs about 60 cm above the board. Exposure and white balance are locked. |
| Board | 30 × 30 cm in total. The playing area is 26.5 × 26.5 cm, so each square is 3.3125 cm. The board is fixed to the table. |
| Pieces | Wooden, 2 cm base, up to 5 cm tall. Only one standard set exists, so there are no spare queens. The piece colour is close to the board colour, so vision must not rely on colour. The tops are painted (white on the dark set, orange on the light set) and used as an extra "something is here" cue. |
| Seating | The robot sits at the rank-1 edge. The human sits opposite, at rank 8. |
| Computer | A laptop. It has an NVIDIA GPU, but the core pipeline does not need it. |

---

## 3. Repository layout

```
SO101_Chess/
├── main.py                 The only file that connects the modules. Runs a whole game.
├── CLAUDE.md               Project rules and working agreements.
├── requirements.txt        python-chess, pytest, matplotlib (the rest comes from the conda env).
├── config/                 Settings you can tune at the bench (YAML).
│   ├── arm.yaml            Arm geometry, heights, speeds, safety limits.
│   ├── board.yaml          Square size and piece heights.
│   ├── game.yaml           Robot colour, start position, Stockfish settings.
│   ├── hardware.yaml       Camera device/exposure and arm serial port.
│   ├── vision.yaml         Lens/board-view/occupancy tuning and thresholds.
│   └── park_pose.yaml      Resting arm pose. Written by calibration/park_pose.py.
├── vision/                 Photo → "which squares are occupied".
│   ├── camera.py           Open camera, take photos, remove fisheye bend.
│   ├── board_view.py       Photo → flat top-down picture of the board.
│   └── occupancy.py        Top-down picture → 8×8 grid of True/False.
├── chess_logic/            Pure chess; knows nothing of cameras or motors.
│   ├── engine.py           Stockfish wrapper.
│   └── move_resolver.py    Human move detection; robot move → arm steps.
├── control/                Chess steps → arm motion.
│   ├── kinematics.py       Board position ↔ robot position ↔ joint angles.
│   ├── motion.py           Path planning and running it on the arm.
│   ├── arm.py              Real arm driver (Arm) and pretend arm (MockArm).
│   └── urdf/               3D model of the SO101 (URDF + STL meshes, third-party copy).
├── calibration/            One-off set-up scripts.
│   ├── camera_exposure.py, camera_intrinsics.py, board_corners.py,
│   │   arm_board.py, park_pose.py
│   └── data/               Generated results. Never edit by hand.
├── tools/                  Debugging and data-collection helpers.
├── tests/                  pytest tests plus by-hand hardware tests.
├── data/                   Local photos and logs (git-ignored).
└── docs/                   INTERFACES.md, REMINDERS.md, OPTIONAL_IMPROVEMENTS.md, this file.
```

About 5,000 lines of Python, YAML and Markdown in total. Most files are under 350 lines.

---

## 4. The big picture

```
 main.py wires every stage together. Data flows downward:

 camera
   │ photo
   ▼
 vision/camera.py        undistort the fisheye photo
   ▼
 vision/board_view.py    flatten to a top-down picture of the board
   ▼
 vision/occupancy.py     8x8 grid: which squares hold a piece
   ▼
 chess_logic/move_resolver.find_human_move    which legal move did the human make?
   ▼                                          (the python-chess Board is updated)
 chess_logic/engine.py   Stockfish picks the robot's reply
   ▼
 chess_logic/move_resolver.get_robot_move     steps: ("move", a, b) / ("remove", sq)
   ▼
 control/motion.py       plans waypoints (uses control/kinematics.py for joint angles)
   ▼
 control/arm.py          Arm or MockArm sends commands to the motors
   ▼
 check_board in main.py  camera must agree with the chess rules, or the human fixes it
```

### Dependency rules

Only `main.py` connects the packages. Modules may import each other only as listed:

| Module | May import |
|---|---|
| `vision/camera.py` | calibration files and config values passed in |
| `vision/board_view.py`, `vision/occupancy.py` | numpy/OpenCV only |
| `chess_logic/*` | `python-chess` (and numpy for `move_resolver`) only |
| `control/kinematics.py` | `lerobot.model.kinematics` |
| `control/motion.py` | `kinematics` (and receives an arm object) |
| `control/arm.py` | `lerobot` |

`vision/` and `control/` never import each other. `chess_logic/` knows nothing about hardware. Because of this, each part can be developed offline: vision from saved photos, control with `MockArm`, chess logic with plain tests.

(In practice, `main.py` also reuses some small display helpers from `tools/`, for example `tools/vision_live.py` and `tools/collect_states.py`. This is allowed because `main.py` is the wiring file.)

### Settings are passed in, not read

`main.py` loads every YAML file once and hands plain dictionaries to the functions that need them (`camera_settings`, `vision_settings`, `arm_settings`, and so on). Modules never open `config/` themselves. Tunable numbers (heights, speeds, thresholds, offsets) live in `config/*.yaml` or `calibration/data/`, not in the code.

---

## 5. Coordinate frames and conventions

Several coordinate systems exist. Mixing them up is the easiest way to break this project, so they are defined once in `docs/INTERFACES.md` §2. Here is the short version.

| Name | Description |
|---|---|
| **Square number** | An integer 0–63 as in python-chess: `square = rank_index * 8 + file_index`. a1 = 0, h1 = 7, e2 = 12, e4 = 28, a8 = 56, h8 = 63. Names like "e4" appear only in messages shown to people. |
| **Occupancy grid** | A numpy array of shape (8, 8), type bool, indexed `grid[rank_index, file_index]`. Row 0 is **rank 1** (the robot's side). `grid.reshape(64)[square]` gives the same square. This is not image layout; to draw it with rank 8 on top, flip it. |
| **Photo pixels** | `(height, width, 3)` uint8 BGR image, indexed `[v, u]`; `u` goes right, `v` goes down. The camera runs at 2592 × 1944. |
| **Top-down board image** | A square picture of exactly the 8×8 playing area (no border), `8 × pixels_per_square` pixels on a side (400 px at 50 px per square). **a1 is at the bottom-left**, as seen from the robot's side. Square (file f, rank r) has its centre at `u = (f+0.5)·p`, `v = (7−r+0.5)·p`. |
| **Board plane (metres)** | Origin at the **outer corner of a1**. +x runs along rank 1 toward the h-file; +y runs along the a-file toward rank 8; +z is up. z = 0 is the board surface. Square centre = `((f+0.5)·s, (r+0.5)·s)`, with `s = 0.033125`. The graveyard is also given in this frame. |
| **Robot base frame (metres)** | The world frame of the SO101 model: origin at the bottom of the base, +x straight out when `shoulder_pan` = 0, +y to the robot's left, +z up. |
| **Joint angles** | Degrees (lerobot convention). The gripper is a number 0–100 (0 = closed). |

Other units: lengths in metres, times in seconds, motor load as a percent (0–100) of full torque.

**Steps** (chess → control): `("move", start_square, end_square)` or `("remove", square)`.
**Waypoints** (made by `motion.plan_waypoints`): `("go_to", {joint: degrees})` or `("gripper", "open" | "close")`.

---

## 6. The vision pipeline (`vision/`)

Goal: from one photo, produce an 8×8 grid saying which squares hold a piece.

### 6.1 `camera.py`: getting a good photo

- `open_camera(camera_settings)` opens the camera through V4L2 (the Linux video driver) at the configured size and format (MJPG). It uses `v4l2-ctl` to **lock exposure and white balance**. This matters because the later step compares each photo with a photo of the empty board, and brightness drift would look like pieces.
  - If `exposure` is a number, that fixed value is used.
  - If it is `hold_auto` (the current setting, for bright sun), the camera runs auto-exposure for a few seconds and then freezes whatever it chose.
- `take_photo(camera, old_frames_to_skip)` throws away a few buffered frames first, so the photo is current, then returns one BGR image.
- `load_lens_calibration` reads the lens measurements, and `undistort` removes the fisheye bend using a lookup table that is built once and cached.

### 6.2 `board_view.py`: a flat view of the board

`top_down_view(photo, board_calibration)` applies a **homography** (a 3×3 perspective transform) saved by `calibration/board_corners.py`. This turns the undistorted photo into the top-down board image described in §5. The transform is correct for the board *surface*, so tall pieces appear to lean outward (parallax). That is why occupancy only looks at a small patch at the middle of each square.

### 6.3 `occupancy.py`: occupied or empty

Pieces and board are similar browns, so the code never looks for "wood colour". It uses two independent cues and combines them with a logical OR.

1. **Difference from the empty board** (`square_difference_scores`)
   - The empty-board photo (`calibration/data/empty_board.png`) was taken during calibration.
   - The current picture is first brightness-matched to it: each colour channel is scaled so its median equals the empty board's median. This keeps the check working when sunlight changes after calibration.
   - For each pixel it measures the colour distance to the empty board, then averages it over a patch in the middle of each square (`patch_frac`, 40 % of the square side).
   - A score above `threshold` (60 in the current config) means occupied.
2. **Painted piece tops** (`cap_pixels`, `cap_scores`), on when `cap_detection: true`
   - The picture is converted to HSV colour space.
   - A pixel counts as an **orange top** if its hue, saturation and brightness fall in the configured ranges.
   - A pixel counts as a **white top** if it is low-saturation, bright, *and* a small bright spot compared with its surroundings (a "top-hat" filter). The last condition is there because the light board squares are also nearly white, but they are bigger than a piece top.
   - `cap_scores` is the percentage of a larger patch (80 % of the square) that looks like a top. At or above `cap_threshold` (1.5 %) the square is occupied.

`occupied_squares(scores, cap_scores, vision_settings)` returns the final (8, 8) bool grid. It raises `ValueError` if a needed threshold is unset.

### 6.4 Tuning

`tools/vision_live.py` shows the camera with each square marked and two sliders for the thresholds. "Save thresholds" writes them to `config/vision.yaml`.

---

## 7. Chess logic (`chess_logic/`)

This package is pure Python with no hardware.

### 7.1 `engine.py`: Stockfish

- `open_engine(engine_cfg)` starts the Stockfish program (`/usr/games/stockfish`) over the UCI protocol and sets `Skill Level` (0–20; currently 5). It raises `FileNotFoundError` if Stockfish is missing.
- `best_move(stockfish, board, engine_cfg)` thinks for `think_time_s` (0.5 s) and returns a `chess.Move`. It raises `GameOverError` if the game has ended.
- `close_engine` shuts it down and is safe to call twice.

### 7.2 `move_resolver.py`

- **`expected_board_state(board)`** returns the (8, 8) grid of where the rules say pieces should be. `main.py` compares this with what the camera sees.
- **`find_human_move(board, before, after)`** works out the human's move:
  1. Compute which squares changed between the "before" and "after" camera grids.
  2. For every legal move, try it on a copy of the board and compute which squares *that move* would change.
  3. Keep every legal move whose changed squares match the camera's exactly.
  
  The result is a list. One item means the move is found. Several items means it is ambiguous (for example, one piece that could capture two different pieces changes the same single square either way), so `main.py` asks the human which one. An empty list means nothing fits (camera error or a knocked-over piece). Promotions are assumed to be queens because the camera cannot tell piece types.
- **`get_robot_move(board, move)`** turns a chess move into arm steps:
  - Normal move → `[("move", start, end)]`
  - Capture → `[("remove", end), ("move", start, end)]` (clear the target first)
  - En passant → `[("remove", square_beside_start), ("move", start, end)]`. It is checked *before* normal captures because python-chess also counts en passant as a capture, and the captured pawn is not on the end square.
  - Castling → king move, then rook move. The destinations are computed directly, because python-chess also accepts castling written as "king onto its own rook".
  - Raises `ValueError` for an illegal move.

---

## 8. Robot control (`control/`)

### 8.1 `kinematics.py`: from "where" to "which joint angles"

It uses lerobot's `RobotKinematics`, which runs the placo solver on the SO101 URDF model in `control/urdf/`.

**Loading** (`load_arm_calibration`) gathers everything the arm needs to know:

- the arm model;
- where the four board corners are as seen from the robot's base (`arm_board.yaml`);
- a best-fit rigid transform between the board frame and the robot frame (`fit_board`, using an SVD fit);
- the graveyard position;
- the park pose;
- the saved per-square poses (`square_poses.yaml`).

With `--mock`, if a calibration file is missing, rough "nominal" values from `arm.yaml` are used. The real arm refuses to run without calibration (`FileNotFoundError`).

**Converting positions**:

- `square_center_on_board` and `grip_spot_on_board` give a square's centre, and the spot where the arm grips it. The grip spot is the centre shifted by `grip_offset_m`, currently 4 mm toward the h-file.
- `board_point_to_robot` converts a board position and height to the robot's frame. It blends the four touched corners bilinearly, so a slightly non-square or tilted board is handled. `robot_point_to_board` is the reverse, using a few correction rounds.

**Finding joint angles** (inverse kinematics, IK). There are two routes:

- **Real arm** (when four corner poses were recorded): `joint_angles_over` aims for a position only. It starts from the arm's previous pose, so neighbouring points get neighbouring arm shapes and the arm does not suddenly flip. If that fails, it falls back to blended corner poses and then to the graveyard pose. The result is accepted only if running it forward lands within `ik_pos_tol_m` (2 mm) of the target and inside the joint limits. The tool tilt follows the way the arm was held at the corners during calibration.
- **Mock or simulation path**: `gripper_tilt_for` reads the **tilt schedule** from config (steep, 70°, near the base to shallow, 30°, at the far edge, linear in reach). `tool_rotation_for` builds the matching orientation, and `joint_angles_for` solves it. Tool pitch is read from config, never solved for.

`gripper_position_for` is forward kinematics: joint angles → where the tip is and its tilt. Both IK functions use it as a safety check. `stored_pose`, `highest_reach_at` and `square_poses_made_with` read the precomputed poses and decide whether they are still valid.

### 8.2 `motion.py`: planning and running a move

**Planning** (`plan_waypoints(steps, piece_heights, settings)`) is done completely before the arm moves. For each step it produces this sequence:

1. Open the gripper if it is not open.
2. Fly to a **carry height** above the start square: the larger of `travel_height_m` and the piece's height plus `hover_height_m`. It is reduced where the arm cannot reach that high near its base. If even that would not clear the piece top by `min_clearance_m`, planning fails.
3. Go straight down to the **grip height**, `grip_height_frac` (30 %) of the piece's height.
4. Close the gripper.
5. Lift to carry height.
6. Travel to the destination: the target square, or the **graveyard** for a `"remove"` step.
7. Lower to just above contact (`place_drop_m`), or to a fixed release height over the graveyard.
8. Open the gripper and lift again.

`go_along` adds in-between poses in straight lines, spaced `path_step_m` (1 cm) apart. After each pose it checks that no joint jumped more than `max_joint_step_deg` from the last pose. A big jump means the arm would flip into a different way of reaching the same point, so planning fails with `ValueError`. `pose_at` also enforces the minimum height and keeps targets inside the board area (plus a small margin), except for the graveyard trips.

On the real arm, the first pose after parking is taken from `square_poses.yaml`. If that file is missing or was made with different settings, planning refuses to continue and tells you to re-run `python calibration/arm_board.py --refit`.

**Running** (`run_waypoints`) streams the waypoints to the arm:

- `move_joints` sends small steps at 50 Hz, so no joint goes faster than `max_joint_speed_deg_s × max_speed_scale`. It slows to a quarter speed when any arm joint's motor load goes above `load_slow_down_pct`.
- `wait_until_reached` stops at the end of a run of poses and before the gripper acts. It waits until every joint is within `settle_tol_deg` (5°) of the target, re-sending the target, and raises `RuntimeError` after `step_timeout_s`.
- `close_gripper_slowly` closes the gripper at a limited speed so it settles gently on the piece.
- A `threading.Event` called `stop_requested` is checked every tick; setting it raises `StopRequested`.

**Parking** (`park`) first lifts the tool straight up to travel height, if it can, then moves to the saved park pose. This keeps the arm out of the camera's view.

### 8.3 `arm.py`: the hardware driver and its safety layers

`Arm` wraps lerobot's `SO101Follower` and talks to the motors. Safety features:

- **Power-up:** every motor's goal is first set to its current position, so old goals can't make it lunge. After torque is turned on the arm waits `power_up_check_s` and, if any joint moved more than `max_jump_on_power_up_deg`, torque is switched off and a `RuntimeError` is raised.
- **Per-command limit:** `set_joint_targets` clips each target to the joint's limits and to at most `max_step_per_command_deg` from the present position.
- **Load protection:** above `load_give_way_pct` a joint is told to hold still. If that lasts `blocked_time_s`, the arm holds position and raises `RuntimeError`. The gripper is exempt, because it is meant to strain against a piece.
- **Gentler acceleration:** `motor_acceleration` is lower than lerobot's default.
- `turn_off_motors` never raises, so it is safe to call on every exit path.

`MockArm` has the same methods but simply remembers the last targets, with zero motor load. Everything runs on it without hardware (`--mock`).

---

## 9. `main.py`: running a game

### 9.1 Startup

1. Parse arguments: `--mock` (pretend arm) and `--images DIR` (replay saved photos instead of using the camera).
2. Load the five YAML config files. Refuse to play unless the robot is white and moves first.
3. Load the arm calibration and the park pose. Create the chess board, the `Table` helper, Stockfish, and the `Arm` (or `MockArm`).
4. Connect the arm. **Park it slowly** (`power_up_speed_scale`), out of the camera's view.
5. Tell the human to set up the starting position. When they press space, run `check_board` to confirm the camera sees exactly the 32 expected pieces.

### 9.2 The `Table` class

`Table` holds the camera (or the list of saved photos), a matplotlib window, and the log folder. It:

- runs the vision on request (`look`): photo → undistort → top-down view → scores → occupancy grid;
- redraws the window (`show`) with a diagram of the game on the left and the live camera on the right. Green marks a piece seen, and red boxes mark squares that differ from the game;
- waits for the spacebar (`wait_for_space`);
- runs arm motion in a background thread (`run_in_background`) while the window keeps updating;
- logs each move (`record`).

### 9.3 The game loop

```
while the game is not over:
    if it is white's turn:  robot_turn(...)
    else:                   human_turn(...)
```

**`human_turn`**

1. Show "Your move" and wait for the spacebar.
2. Take a photo and compute the occupancy grid.
3. `find_human_move(board, last_seen, seen)`:
   - **no candidates** → say which squares changed, ask the human to fix the board, wait for space, and try again;
   - **one candidate** → accept it;
   - **several candidates** → ask the human which one.
4. Announce the move in words, push it onto the python-chess board, remember the new photo as the confirmed state, and log it.

**`robot_turn`**

1. Ask Stockfish for a move.
2. If it is castling, en passant or a promotion, the human must make it, so a message is shown. Otherwise `get_robot_move` and `plan_waypoints` build the arm plan. If planning raises `ValueError` (unreachable, collision risk, and so on), the move also falls back to the human.
3. Announce the move and push it onto the python-chess board.
4. If the arm is doing it, run the plan in a background thread, then `park`. If the arm fails (`RuntimeError`), it parks and asks the human to finish the move.
5. Call `check_board` and log the move with its photos.

### 9.4 Verification and error handling

After every robot move (and at startup), `check_board` compares what the camera sees with `expected_board_state(board)`:

1. **Match:** continue.
2. **Mismatch:** wait half a second and look again. A hand or the arm's shadow may just have been in the way.
3. **Still a mismatch:** show which squares are missing a piece and which have an unexpected one. The loop waits for the human to fix the board and press space, then looks again. This repeats until the board is right.

The program never silently continues on a board it cannot verify.

> Note: `CLAUDE.md` describes an error policy that includes retrying the *robot's move* once. The code today re-reads the camera once and then asks the human. It does not repeat the arm move automatically.

### 9.5 Stopping and cleanup

**Ctrl-C or closing the window** sets a stop event. The arm motion thread stops within one control tick, the arm is parked (a second Ctrl-C skips this), the motors are turned off, the arm disconnects, Stockfish is closed, and the camera is released. `main` returns 0 if the game finished and 1 if it was stopped.

### 9.6 Logs

Each run writes to `data/logs/<timestamp>/`: `NNN_before.jpg` and `NNN_after.jpg` photos around each move, and `moves.yaml`, a list with the move number, colour, UCI and SAN notation, and who made the move (`human`, `arm`, `human, for the robot` or `arm, finished by the human`). It is rewritten after each move, so a crash loses nothing.

---

## 10. Calibration (`calibration/`)

Calibration scripts are run by hand, once, and again whenever something physically changes. They write to `calibration/data/`, except the exposure script, which edits `config/hardware.yaml`, and `park_pose.py`, which writes `config/park_pose.yaml`. **Never edit files in `calibration/data/` by hand; re-run the script.**

| Script | What you do | What it produces |
|---|---|---|
| `camera_exposure.py` | Use sliders to choose exposure and white balance under the final lighting. | `exposure` and `white_balance` in `config/hardware.yaml`. |
| `camera_intrinsics.py` | Show a checkerboard to the camera in many positions (`--capture` takes the photos automatically). It then fits the fisheye lens. | `camera_intrinsics.yaml` (camera matrix, distortion, lens model, image size). |
| `board_corners.py` | Click the four outer corners (a1, h1, h8, a8) on a photo of the **empty** board. `--keep-corners` retakes only the empty-board photo after a lighting change. | `board.yaml` (homography, pixels per square, corner pixels) and `empty_board.png`. |
| `park_pose.py` | With the arm limp, move it by hand to a safe rest pose out of the camera's view and press Enter. | `config/park_pose.yaml`. |
| `arm_board.py` | With the arm limp, touch the fixed jaw tip to the four outer corners of the playing area and to the graveyard spot. `--refit` recomputes from saved data. | `arm_board.yaml` (corner and graveyard positions plus joint angles) and `square_poses.yaml` (precomputed joint angles for every square and height). |

Notes:

- The arm is **limp** (torque off) during `arm_board.py` and `park_pose.py`. You hold it, so nothing moves by itself.
- After changing heights, piece heights, `tcp_offset_m` or the park pose, run `python calibration/arm_board.py --refit`. `square_poses.yaml` records which settings it was made with, and `plan_waypoints` rejects a stale file.
- A suitable order for a fresh setup is: `camera_exposure` → `camera_intrinsics` → `board_corners` → `park_pose` → `arm_board`.

---

## 11. Configuration files (`config/`)

| File | What is in it |
|---|---|
| `game.yaml` | `robot_color` (only `white`), `robot_moves_first` (only `true`), `start_fen` (null = normal start), `engine` (path, `think_time_s`, `skill_level`). |
| `hardware.yaml` | `camera`: device path, resolution (2592×1944), format, flushed frames, exposure mode, white balance. `arm`: serial port and lerobot calibration id. |
| `board.yaml` | `square_size_m` (0.033125) and `piece_height_m` for each piece type (some are still marked TODO). |
| `vision.yaml` | `px_per_square`, `patch_frac`, `threshold`, painted-top detection (`cap_detection`, `cap_patch_frac`, `cap_threshold`, `cap_colours`), and the lens/checkerboard settings. |
| `arm.yaml` | URDF path, tool offset, grip offset, IK tolerances, joint limits, tilt schedule, heights (hover, travel, grip fraction), gripper values, speeds, motor-safety thresholds, calibration/test settings, and a `nominal` block used only by `--mock`. |
| `park_pose.yaml` | The six joint values of the rest pose. Written by `calibration/park_pose.py`. |

Many numbers in `arm.yaml` are annotated `PLACEHOLDER` or `TODO`. Those are values the team has not confirmed on the real arm yet. They are deliberately visible rather than invented.

---

## 12. Tools (`tools/`)

| Tool | Purpose | Needs hardware? |
|---|---|---|
| `vision_live.py` | Live (or saved-photo) view of occupancy with threshold sliders. | Camera (or saved photos) |
| `watch_moves.py` | You play both colours; it names each move from the camera. | Camera |
| `collect_states.py` | Collect labelled board photos (`empty`, `random`, `game`) and `check` how well vision does on them. | Camera to collect; none to check |
| `show_path.py` | 3D browser animation of a planned move on the SO101 model. | None |
| `check_fk.py` | Touch a known-size square with the limp arm to confirm the arm model measures distances correctly. | Arm (limp) |

---

## 13. Tests

| Where | What | How to run |
|---|---|---|
| `tests/test_chess_logic.py` (16 tests) | Human move detection, robot steps (captures, en passant, castling), ambiguous and failed matches, Stockfish. | `PYTHONPATH= pytest` |
| `tests/test_kinematics.py` (16 tests) | Every square is reachable, and inverse then forward kinematics returns the same point. | `PYTHONPATH= pytest` |
| `tests/hardware/pick_place.py` | Real pick-and-place, plus `--hover`, `--corners` and `--every-other-square` position checks. | By hand only. **Moves the real arm.** |
| `tests/hardware/circle.py` | First powered test: the tip traces a small circle. | By hand only. **Moves the real arm** (`--mock` for a dry run). |

`PYTHONPATH=` is empty on purpose, because a ROS install otherwise puts incompatible packages on the path. Vision and control are checked visually and on hardware, not with unit tests. The hardware scripts are not collected by pytest.

---

## 14. Safety design (summary)

- **Mock first.** Everything defaults to `MockArm` in tests and tools. The real arm only moves when you run a script that says so.
- **Speed.** `max_speed_scale` and `power_up_speed_scale` keep speeds low. The first move after power-up is slower still.
- **Limits.** Targets are clamped to joint limits and to the board workspace. Heights have a floor (`min_z_m`). Each command may move a joint only a few degrees, and planning rejects sudden joint jumps.
- **Load sensing.** The arm slows down, then stops pushing, then holds still when motors strain.
- **Power-up check.** If the arm jumps when torque turns on, the motors are turned off.
- **Fast abort.** Ctrl-C stops motion, parks the arm, and turns torque off. A second Ctrl-C turns torque off at once.
- **Verified board.** The game does not continue until the camera and the chess rules agree.

---

## 15. How the project is documented and governed

| File | Role |
|---|---|
| `CLAUDE.md` | Project rules: objective, hardware facts, architecture, working rules (plan first, minimal files, no magic numbers, plain-language code, commit format) and the build order. |
| `docs/INTERFACES.md` | **Source of truth** for everything that crosses a module boundary: frames, conventions, function signatures, types, shapes, units, failure behaviour, calibration file formats, and a decision log. Change it first, then the code. |
| `docs/REMINDERS.md` | Open questions per subsystem, and the five milestones: chess brain → robot can see → arm in simulation → arm on hardware → full game. |
| `docs/OPTIONAL_IMPROVEMENTS.md` | Deferred ideas, each with the place it would plug in: robot plays black, the arm castling or promoting, auto-detecting the human's move, multiple graveyard slots, analytic IK, and others. |
| `docs/REPO_OVERVIEW.md` | This file. |

Code style: full descriptive names, short plain-language docstrings and comments that explain *why*. Git commits get an area prefix (`vision:`, `control:` and so on) and a body saying what changed, why, and how it was verified.

---

## 16. Quick-start cheat sheet

```bash
conda activate lerobot                       # always first

PYTHONPATH= pytest                           # run the unit tests
python main.py --mock                        # full game, pretend arm, live camera
python main.py --mock --images data/images/states/play   # replay saved photos
python main.py                               # real game, real arm (it will move!)

python tools/vision_live.py                  # check/tune vision
python tools/watch_moves.py data/images/states/play
python tools/show_path.py e2 e4              # preview an arm path in the browser

python calibration/camera_exposure.py        # set-up scripts
python calibration/camera_intrinsics.py --capture FOLDER
python calibration/board_corners.py
python calibration/park_pose.py
python calibration/arm_board.py
python calibration/arm_board.py --refit      # after changing heights or offsets
```

Quote paths in shell commands: the repository folder is `~/Projects/HAM ARC/SO101_Chess` and contains a space.

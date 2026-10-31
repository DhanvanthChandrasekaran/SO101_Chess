# CLAUDE.md: SO101_Chess

## Objective
A LeRobot SO101 arm plays chess autonomously against a human, in a 2-day build.
Pipeline: camera -> board occupancy -> (human move identified) -> Stockfish reply -> arm executes the move -> camera verifies.
Deterministic, modular. NOT end-to-end learning, NOT a VLA.

## Hardware and physical facts (treat as constraints)
- Arm: SO101 follower (5 DOF + gripper), clamped to the table. Leader arm is used only for teleop calibration.
- Gripper: stock jaws, opening is **sideways** when angled. TCP = end/middle of the open jaws. Tool pitch (from horizontal) **varies with reach**: steep near the base, shallower at the far edge. It follows a linear schedule in reach set in `config/arm.yaml` (`pitch_near_deg`/`pitch_far_deg`). Do not solve for tool pitch; read it from config.
- Camera: IMX335, USB, ~106 deg diagonal FOV (heavy barrel distortion, undistort first), mounted overhead ~60 cm above board center, exposure/white balance locked.
- Board: 30x30 cm total, 26.5x26.5 cm playing area (3.3125 cm squares), fixed to the table. Robot plays white for now, sitting at the rank-1 edge; the human sits opposite. Pieces: wood, 2 cm base diameter, up to 5 cm tall. **Only one standard set** (per colour: 8 pawns, 2 knights, 2 bishops, 2 rooks, 1 queen, 1 king), so there are no spare queens: a promotion uses a captured queen if one is off the board, otherwise any stand-in piece (vision only sees occupancy). Pieces and board are similar brown/tan colors, so vision must NOT rely on the wood colour. The tops are painted (white on the dark set, orange on the light set) and are used as an extra "something is here" cue (`cap_detection` in `config/vision.yaml`). Vision answers only "occupied or empty" per square.
- Parallax: tall pieces shift in the image. Sample a small patch at each square center, in the board-plane-warped image.
- Opponent: a human. They press a key (spacebar) when their move is done. No auto-detection.
- Robot's special moves (castling, en passant, promotion) are made physically by the human when prompted; the arm does only quiet moves and normal captures. See `docs/INTERFACES.md` §2.13.
- Compute: laptop with NVIDIA GPU (not needed for the core pipeline).

## Architecture and dependency rules
Only `main.py` wires modules together. Modules must not import each other except as listed.

| Module | Job | May import |
|---|---|---|
| `vision/camera.py` | frames, locked exposure, undistort | calibration data files, config |
| `vision/board_view.py` | image -> top-down board image | camera output type, calibration data |
| `vision/occupancy.py` | top-down board -> 8x8 bool grid | board_view output type |
| `chess_logic/engine.py` | Stockfish wrapper: board -> best move | python-chess only |
| `chess_logic/move_resolver.py` | `find_human_move` (occupancy before/after -> human's legal move(s)), `get_robot_move` (move -> list of move/remove steps: captures, castling, en passant) | python-chess, numpy only |
| `control/kinematics.py` | square/xyz -> joint angles via lerobot `RobotKinematics` (placo + SO101 URDF) | config, `lerobot.model.kinematics` |
| `control/motion.py` | steps -> waypoints/trajectory -> arm calls | kinematics, arm |
| `control/arm.py` | hardware driver + `MockArm` | lerobot |
| `calibration/*` | one-off scripts that write to `calibration/data/` | anything they need |
| `tools/`, `tests/` | debugging and tests | anything |

`vision/` must never import `control/`, and vice versa. `chess_logic/` knows nothing about cameras or motors.

## The interface contract (most important rule)
`docs/INTERFACES.md` is the source of truth for everything that crosses a file boundary.
- For every boundary give: function signature, input/output **type, shape, dtype, units, coordinate frame, value range**, one concrete example, and what happens on failure (return None vs raise, and which exception).
- Define the coordinate frames and conventions once at the top (image pixels, top-down board image, board plane in meters, robot base frame; square indexing; occupancy array layout, including which index is rank 1 and which side the robot plays; joint angle units).
- **Change the interface doc first, get my approval, then change code.** Never silently change a signature.
- Prefer plain types: python-chess `Move`/`Board`, python-chess square ints (0-63), numpy arrays, floats, tuples, dicts. No custom classes across module boundaries unless I approve.
- Steps format between chess_logic and control: `("move", start_square, end_square)` or `("remove", square)`.

## Working rules
1. **Plan before coding.** For any non-trivial task, propose the plan and the files you will touch, wait for my approval, then implement.
2. **Minimal files.** The directory structure is final. Do not add files or folders without asking. Do not split a file unless it is clearly too large (~300+ lines) and tell me why first.
3. **Small steps, each verifiable.** After each step, say how I can check it (a test, a script, a saved image).
4. **Hardware safety.** Never run anything that moves the real arm unless I explicitly say so in that message. Default everything to `MockArm`. Keep speeds low (`max_speed_scale` in config), enforce joint limits, and clamp targets to the board workspace. Add a fast abort path (Ctrl-C returns the arm to a safe pose / disables torque).
5. **No magic numbers.** Anything tunable at the bench (heights, speeds, thresholds, offsets) lives in `config/*.yaml` or `calibration/data/`. Code reads it, never hardcodes it.
6. **Generated vs hand-edited.** Never hand-edit files in `calibration/data/`; regenerate them with the calibration scripts.
7. **Tests.** pytest only for `chess_logic` and `kinematics` (pure logic). Cover castling, en passant, captures, ambiguous or failed matches, and IK round-trip with forward kinematics. Vision and control are validated visually and on hardware, not with unit tests. `tests/hardware/pick_place.py` is run by hand and must not be collected by pytest.
8. **Offline-first.** Vision must be developable from saved images in `data/images/`. Control must be developable with `MockArm`. Do not make anything require the physical setup to import or test.
9. **Logging.** `main.py` logs every move with the before/after frames to `data/logs/<timestamp>/`.
10. **Environment.** Use the existing conda env `lerobot` (`conda activate lerobot`). Never create a venv or a new conda env, and never install into base. The env already provides lerobot, numpy, opencv and pyyaml. Do not `pip install` opencv-python or anything that could replace those packages. Ask before adding any new package, and before installing, check what is already present (`pip list`). Stockfish is a system binary. LeRobot comes from my local clone, not vendored.
11. **Git.** You may `git add` and `git commit` at the end of each verified step. Every commit message has:
    - **Subject:** imperative, ≤ 72 chars, prefixed with the area, e.g. `chess_logic: add GameOverError for finished games`. Areas: `vision`, `chess_logic`, `control`, `calibration`, `main`, `tools`, `tests`, `config`, `docs`, `repo`.
    - **Blank line, then a body** (wrap at ~72 chars) with: *what* changed (files/functions), *why* (the decision or problem, and which milestone), and *how it was verified* (the exact test command and its result, or "docs only"). Mention any contract (INTERFACES.md) or config change explicitly.
    - Any attribution trailers last. No subject-only commits, and no "wip"/"fix"/"update" subjects.
    - Stage files by name (never `git add -A`/`.`) so unrelated local changes stay out.

    Never `git push`, force-push, rewrite history, or change the remote unless I explicitly ask. Never commit `data/images/` or `data/logs/` (gitignored) or secrets. The repo path contains a space (`~/Projects/HAM ARC/SO101_Chess`), so always quote paths in shell commands.
12. **Ask, don't guess.** If a physical value, frame convention, or hardware behavior is unknown, ask me and mark it TODO in the config. Do not invent numbers.
13. **Plain-language code.** Names, docstrings and comments must make sense to someone who knows neither this project nor chess-programming or numpy jargon.
    - Names are full, descriptive words: `squares_seen_changing`, `possible_moves`, `start`/`end`, `stockfish`; not `seen`, `occ`, `frm`, `eng`, `ops`, `m`.
    - Docstrings say in plain sentences what goes in, what comes out and when it fails, e.g. "Return an 8x8 grid of True/False: True where a piece should be. Row 0 is rank 1." Not shorthand like "(8,8) bool [rank, file]" or "before ^ after". Keep them short (1-3 lines plus a line on inputs/failure if needed).
    - Prefer plain operators and steps over clever ones (`!=` instead of `^` for "changed"; a named variable instead of a nested expression).
    - Add a short comment wherever the *why* isn't obvious (e.g. why en passant is checked before captures).
    - Parameter names in `docs/INTERFACES.md` follow the same rule. The precise types, shapes and frames stay in INTERFACES.md, not in docstrings.

## Error handling policy (in `main.py`)
After each robot move, compare the observed occupancy with what python-chess expects.
1. Match: continue.
2. Mismatch: re-read occupancy, retry the move once.
3. Still mismatch: stop, print the expected vs observed squares, ask the human to fix the board, wait for a keypress.
Failures must be explicit. Never silently continue on an unverified board.

## Don't
- Don't train models or add learned components unless I ask.
- Don't classify piece type or color in vision (the painted tops only say "occupied"). Game state, including piece colours, always comes from python-chess.
- Don't hardcode square coordinates in motion code; they come from the board-to-robot calibration plus per-square offsets.
- Don't change `config/` values to make a test pass without telling me.
- Don't write long docstrings or extra abstractions. Keep code short and readable.

## Commands
- Env: `conda activate lerobot` (always, before anything else)
- Install (once): `pip install -r requirements.txt`, which only adds python-chess, pytest and matplotlib (for the vision windows). Stockfish is installed separately. This is an app run from the repo root, not an installable package: do not add a `[project]` table, `setup.py`, or `pip install -e .`.
- Tests: `PYTHONPATH= pytest` (until ROS PYTHONPATH is fixed, see `docs/REMINDERS.md`)
- Play: `python main.py` (add `--mock` to use `MockArm`)
- Debug vision: `python tools/vision_live.py`
- Live move-recognition test (camera, no arm): `python tools/watch_moves.py data/images/states/play`
- Camera exposure/white balance (needs the camera): `python calibration/camera_exposure.py`
- Hardware pick/place test (moves the arm!): `python tests/hardware/pick_place.py e2 e4`

## Docs
- `docs/INTERFACES.md`: the contract.
- `docs/REMINDERS.md`: open questions and reminders per subsystem. **Read the relevant section before starting a subsystem and raise its items with me.**
- `docs/OPTIONAL_IMPROVEMENTS.md`: deferred ideas; do not implement unless I ask.

## Build order
Follow the 5 milestones in `docs/REMINDERS.md` (chess brain, robot can see, arm in simulation, arm on hardware, full game). Don't start a milestone until the previous one's check passes (2 and 3 can be done in either order).

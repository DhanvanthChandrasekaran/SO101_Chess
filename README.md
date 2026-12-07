# SO101 Chess

A LeRobot **SO101 arm that plays chess against a human**. An overhead camera
watches the board, Stockfish picks the reply, and the arm moves the piece.

<p align="center">
  <img src="docs/media/live_game_demo.gif" alt="The SO101 arm playing a game of chess against people at a demo table" width="640">
  <br>
  <em>Playing against visitors at a live demo (1.5× speed, <a href="docs/media/live_game_demo.mp4">full-quality video</a>).</em>
</p>

The pipeline is **deterministic and modular**. It uses no machine learning,
no VLA and no end-to-end policy. Each stage is ordinary code that you can run
and test on its own.

```
camera ─► board occupancy ─► human move identified ─► Stockfish reply ─► arm moves the piece ─► camera checks the board
```

---

## How it works

1. **See.** A fisheye USB camera about 60 cm above the board takes a photo.
   The photo is undistorted and warped into a flat top-down view of the board.
2. **Occupied or empty?** Every square is marked occupied or empty. Two cues
   are used: the difference from a photo of the empty board, and the painted
   piece tops (orange or white). Pieces and board are both brown wood, so
   the wood colour itself is never used. Vision never identifies pieces.
   The game state comes from `python-chess`.
3. **Find the human's move.** The human moves and presses **space**. The
   squares that changed are compared with every legal move. If a single move
   matches, it is accepted. If several match, the human is asked which one.
   If none match, the human is asked to fix the board.
4. **Think.** Stockfish picks white's reply.
5. **Move.** The reply becomes arm steps (`move` / `remove`). Each step is
   planned as straight-line paths in the board frame and solved with
   inverse kinematics (lerobot `RobotKinematics`, placo, SO101 URDF). Then it
   runs slowly on the arm. Captured pieces go to a "graveyard" spot next to the board.
6. **Verify.** The camera has to agree with what the chess rules expect. If
   it doesn't, the game stops and asks the human to fix the board.

<p align="center">
  <img src="docs/media/pick_and_place_closeup.gif" alt="Close-up of the SO101 arm picking up a piece and placing it on another square" width="560">
  <br>
  <em>Close-up of a pick and place: hover, descend, grip, carry, release (2× speed, <a href="docs/media/pick_and_place_closeup.mp4">full-quality video</a>).</em>
</p>

<!-- VIDEO: vision view (camera, top-down board, occupied squares) -->
<!-- VIDEO: a capture (piece removed to the graveyard, then the move) -->

### What the robot does not do (yet)

- It plays **white** only, and moves first.
- **Castling, en passant and promotion** are announced, and the human makes
  them for the robot. The arm does quiet moves and normal captures.
- The human signals the end of their move with the spacebar. The move is not
  detected automatically.

---

## Hardware

| Part | Details |
|---|---|
| Arm | LeRobot **SO101** follower (5 DOF + gripper), clamped to the table. The leader arm is used only for calibration/teleop. |
| Camera | IMX335 USB camera, about 106° diagonal FOV, mounted overhead about 60 cm above the board centre. Exposure and white balance are locked. |
| Board | 30 × 30 cm, with a 26.5 × 26.5 cm playing area (3.3125 cm squares), fixed to the table. The robot sits at the rank-1 edge. |
| Pieces | Wooden, 2 cm base, up to 5 cm tall. Tops painted white (dark set) and orange (light set). |
| Computer | Linux laptop. The GPU is not needed. |

<!-- PHOTO: the full setup (arm, board, overhead camera) -->

---

## Getting started

### Requirements

- A conda env with [LeRobot](https://github.com/huggingface/lerobot)
  installed, including its kinematics extra (placo). numpy, OpenCV and PyYAML
  come with it.
- Stockfish installed as a system binary, e.g. `sudo apt install stockfish`.
  The path is set in `config/game.yaml`.
- `v4l2-ctl` (from `v4l-utils`) to lock the camera exposure.

```bash
conda activate lerobot
pip install -r requirements.txt   # python-chess, pytest, matplotlib
```

> If ROS is sourced in your shell, its `PYTHONPATH` breaks pytest and some
> imports. Run commands with `PYTHONPATH=` cleared, as shown below.

### Try it without hardware

```bash
PYTHONPATH= pytest                                        # chess logic + kinematics tests
python tools/show_path.py e2 e4                           # 3D browser preview of a planned arm move
python main.py --mock --images data/images/states/play    # replay saved photos with a pretend arm
```

### Calibrate (once per physical setup)

Run these in order. They write to `calibration/data/` (never edit those
files by hand) or to `config/`.

```bash
python calibration/camera_exposure.py             # lock exposure/white balance under your lighting
python calibration/camera_intrinsics.py --capture FOLDER   # fisheye lens model from a checkerboard
python calibration/board_corners.py               # click the 4 board corners on an empty-board photo
python calibration/park_pose.py                   # hand-place the limp arm in a rest pose
python calibration/arm_board.py                   # touch the limp arm to the board corners + graveyard
```

After changing heights, piece heights or offsets in `config/arm.yaml`, run
`python calibration/arm_board.py --refit`.

### Play

```bash
python main.py --mock   # live camera, pretend arm
python main.py          # live camera, real arm (the arm WILL move)
```

Set up the starting position, then press **space**. After each of your moves,
press **space** again. **Ctrl-C** (or closing the window) stops the arm,
parks it and turns the motors off.

Each game is logged to `data/logs/<timestamp>/`. The log has before/after
photos for every move and a `moves.yaml`.


---

## Repository layout

```
main.py              Runs a full game. The only file that connects the modules.
vision/              camera.py (photo, undistort) → board_view.py (top-down) → occupancy.py (8×8 grid)
chess_logic/         engine.py (Stockfish) and move_resolver.py (human move detection, robot move → arm steps)
control/             kinematics.py (IK/FK), motion.py (path planning + running it), arm.py (Arm + MockArm), urdf/
calibration/         One-off setup scripts. Their results go in calibration/data/.
config/              Tunable settings (YAML): arm, board, game, hardware, vision, park pose.
tools/               Debugging helpers: vision_live, watch_moves, collect_states, show_path, check_fk.
tests/               pytest tests, plus hardware/ scripts that are run by hand only.
docs/                INTERFACES.md (the contract), REMINDERS.md, OPTIONAL_IMPROVEMENTS.md, REPO_OVERVIEW.md
```

`vision/` and `control/` never import each other, and `chess_logic/` knows
nothing about cameras or motors. As a result, vision can be developed from
saved photos, control with `MockArm`, and chess logic with plain unit tests.

---

## Useful tools

| Command | What it does |
|---|---|
| `python tools/vision_live.py` | Live occupancy view with threshold sliders. |
| `python tools/watch_moves.py data/images/states/play` | You play both sides, and it names each move from the camera. |
| `python tools/show_path.py e2 e4` | Animates a planned arm move on the SO101 model in the browser. |
| `python tests/hardware/pick_place.py e2 e4` | Real pick-and-place test. **Moves the arm.** |

---

## Safety

- Everything defaults to `MockArm`. The real arm moves only when you run
  `main.py` or a `tests/hardware/` script without `--mock`.
- Speeds are capped (`max_speed_scale`). Targets are clamped to joint limits
  and the board workspace. Planning rejects sudden joint flips.
- The arm slows down and then stops when a motor strains. If the arm jumps
  when torque turns on, the motors are switched off.
- **Ctrl-C** parks the arm and turns torque off. A second Ctrl-C turns torque off immediately.

---

## Documentation

- [`docs/REPO_OVERVIEW.md`](docs/REPO_OVERVIEW.md): a detailed tour of the code and how a game runs.
- [`docs/INTERFACES.md`](docs/INTERFACES.md): coordinate frames, conventions and every function signature that crosses a module boundary.
- [`docs/REMINDERS.md`](docs/REMINDERS.md): milestones and open questions.
- [`docs/OPTIONAL_IMPROVEMENTS.md`](docs/OPTIONAL_IMPROVEMENTS.md): ideas for later (robot plays black, arm castling/promotion, …).

## Acknowledgements

- [LeRobot](https://github.com/huggingface/lerobot) for the SO101 arm, driver and kinematics.
- [Stockfish](https://stockfishchess.org/) and [python-chess](https://python-chess.readthedocs.io/).
- The SO101 URDF in `control/urdf/` is a third-party copy (see its `LICENSE`).

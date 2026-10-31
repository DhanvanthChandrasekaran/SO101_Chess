# Reminders per subsystem
Open questions and checks that were deferred until the subsystem is built.
**When starting a subsystem, read its section and raise every unchecked item with the user before coding.** Tick items off (`[x]`) once they're resolved.

## Milestones (agreed 2026-10-29; work in order, each ends with a check that must pass)
Order: 1, then 2 and 3 in either order (independent), then 4, then 5.

| # | Milestone | Files | Done when |
|---|---|---|---|
| 1 | **Chess brain**: work out the human's move from before/after occupancy; Stockfish reply; reply turned into move/remove steps for the arm | `chess_logic/*`, `tests/test_chess_logic.py` | `pytest` green: quiet, capture, both castles, en passant, promotion, ambiguous capture, misread/noise; engine smoke test |
| 2 | ✅ **Robot can see** (done 2026-10-31, see notes below the table): labelled-photo collection script (random positions + move-by-move game + empty board), intrinsics/undistort, corner clicks + top-down view, occupancy, live overlay | `tools/collect_states.py`, `tools/watch_moves.py` (approved new files), `vision/*`, `calibration/camera_intrinsics.py`, `calibration/board_corners.py`, `tools/vision_live.py` | 100% of squares correct on all collected photos; the recorded game's moves are all recovered by `find_human_move` (ambiguous captures may return several candidates); live overlay looks right; a live `tools/watch_moves.py` game of ~20 moves (both colours, incl. a capture, castling and en passant) names every move correctly |
| 3 | ✅ **Arm in simulation** (done 2026-10-31, see notes below the table): lerobot IK on the URDF, pick/place sequences, MockArm. `calibration/arm_board.py` is built here too (it only reads the limp arm, never drives it), so the reach test uses the real board position | `control/kinematics.py`, `control/motion.py`, `control/arm.py` (MockArm), `tests/test_kinematics.py`, `calibration/arm_board.py`, `tests/hardware/pick_place.py` (`--mock` only), `tools/check_fk.py`, `tools/show_path.py` (approved new files) | valid IK for all 64 squares + graveyard (or a list of unreachable ones, so the board can be moved); `tools/show_path.py` shows e2-e4 and a capture done correctly in the 3D view (changed from "pick_place.py --mock prints a trajectory", which wasn't readable) |
| 4 | **Arm on hardware**: real driver, safety (limits, slow speed, gives way on high load, Ctrl-C parks then goes limp), board position from touching its four corners, park pose, real pick/place (plan below the table) | `control/arm.py` (Arm), `calibration/arm_board.py`, `calibration/park_pose.py` and `tests/hardware/circle.py` (approved new files), `tests/hardware/pick_place.py` | 20/20 moves without drops, plus a capture to the graveyard (special moves are done by the human, INTERFACES §2.13) |
| 5 | **Full game**: `main.py` loop with verify/retry/ask-human and logging; first `--mock --images` replay of the recorded game, then real | `main.py` | replay passes (including a forced mismatch → retry → ask human, a recorded ambiguous capture → ambiguity prompt → typed answer, and a robot special move made by the human); one full real game |

**Milestone 4 plan (user, 2026-10-31; replaces the earlier one).** Motors off for 1-3, on from 4.
1. (Optional) `python tools/check_fk.py`: GOOD means the arm model can be trusted for the corner touch.
2. `python calibration/park_pose.py`: limp arm to its resting pose, Enter. Writes `config/park_pose.yaml`.
3. `python calibration/arm_board.py`: touch the fixed jaw's tip to the outer corners a1, h1, h8, a8 of the playing area, then the graveyard spot. Edges ≈ 265 mm, diagonals ≈ 374.8 mm, corners flat. Writes `calibration/data/arm_board.yaml`. Then `PYTHONPATH= pytest` (every square and the graveyard reachable) and `python tools/show_path.py e2 e4`.
4. `python tests/hardware/pick_place.py --hover a1 h1 h8 a8 d4 e5`: the tip sits over each centre at 2 cm.
5. Find `gripper_open`/`gripper_close` (which end is open).
6. `python tests/hardware/pick_place.py e2 e4` with real pieces, then the other pieces and a capture: 20/20 plus a capture.

**Milestone 3 closed 2026-10-31 (user: "the mock simulation looks good") with these checks:** `PYTHONPATH= pytest` 39 passed, including all 64 squares and the graveyard reachable at grip, hover and travel heights on the placeholder (nominal) board; `tools/show_path.py` e2 e4 and e5 d7 --capture --piece king watched by the user in the 3D view; 300 random capture+move plans without a failure. Everything rests on the PLACEHOLDER config values listed below: replace them in milestone 4 and rerun pytest and `show_path.py` before the real arm moves.

**Milestone 2 closed 2026-10-31 (user decision) with these checks:** lens calibration (31 photos, 0.188 px); empty set 5/5 photos all squares right; game set 22/22 photos all squares right and 21/21 photographed moves recovered by `find_human_move` at threshold 41 (empty max 32.8, piece min 49.2); `watch_moves.py` verified live by the user (2 moves recorded, both right). **Not done:** the random-position set (~25, same-colour pieces on same-colour squares) and a long live `watch_moves.py` game with capture, castling and en passant. If milestone 5 misreads pieces, do those first.

## Environment (anytime)
- [x] **ROS breaks pytest.** (Fixed 2026-10-29: `PYTHONPATH` is cleared in the `lerobot` env.) `~/.bashrc` line 134 runs `source /opt/ros/humble/setup.bash`, which exports `PYTHONPATH=/opt/ros/humble/...` (Python 3.10 packages). The `lerobot` env is Python 3.12, but Python still searches those ROS folders. pytest then auto-loads the ROS `launch_testing` plugin, which crashes (`No module named 'lark'`). Lerobot imports can pick up ROS packages too.
  Fix (user's choice): run `conda env config vars set PYTHONPATH= -n lerobot`, then `conda deactivate && conda activate lerobot`. This clears PYTHONPATH only while `lerobot` is active, and ROS still works in other shells. Until then, use `PYTHONPATH= pytest`.
- [x] **placo install decision** (Installed by the user 2026-10-29: placo 0.9.15, pin 3.4.0; numpy/opencv unchanged.) (for lerobot IK). Command: `pip install "placo>=0.9.6,<0.9.16" "cmeel-urdfdom>=4,<5" "cmeel-tinyxml2<11"` (the pins lerobot uses for its `kinematics` extra). A dry run on 2026-10-29 showed 35 new packages (placo 0.9.15, pin/Pinocchio 3.4.0, cmeel-boost, eigenpy, meshcat, ipython, ...), and none of numpy, opencv or torch is replaced.
- [ ] **Is `data/test_images/` committed?** It's about 430 KB and not gitignored. `data/images/` and `data/logs/` are gitignored.

## chess_logic/move_resolver.py and main.py (milestones 1 and 5)
- [x] **Ambiguous human captures (decided).** When the human captures, occupancy only shows the from-square emptying, so a queen that could take on two squares looks the same either way. `find_human_move` returns every candidate and `main` shows the friendly ambiguity prompt (INTERFACES.md, main.py section). Milestone 1 test: an ambiguous slider capture returns all candidates. Auto-resolving by change scores is removed (OPTIONAL_IMPROVEMENTS.md).
- [x] Human promotion is assumed to be a queen (vision can't tell). Only one set exists (one queen per colour): a promotion uses a captured queen or any stand-in piece; vision only sees occupancy, so either works. The robot's special moves (castling, en passant, promotion) are made by the human when prompted (INTERFACES §2.13).

## vision/camera.py (milestone 2)
- [x] Device found: `/dev/v4l/by-id/usb-Xitech_USB_Camera_20250606105-video-index0`. MJPG modes up to 2592x1944 at 30 fps; YUYV is slow at high resolution.
- [x] 2592x1944 is the full field of view (about 20 fps). 1920x1080 is a crop, so don't use it. Only one app can stream at a time, so close Cheese first.
- [x] **The printed board labels are rotated 180° from our convention.** In the mounted setup (white at the robot's side), the printed "h8" corner is our a1. Ignore the printed letters: a1 = the dark square nearest the robot, on its left (bottom-left of the camera image). Confirmed by the user; `data/images/probe/probe_2592x1944.jpg` shows the dark a1 at the bottom-left with the robot at the bottom.
- [x] Exposure and white balance: locked with `v4l2-ctl` (decided). Pick the values with `python calibration/camera_exposure.py` under the final lighting (Auto, adjust, Save); it writes them into `hardware.yaml`. Check the other automatic settings it lists (gain, autofocus) and raise them. Done: exposure 1080, white balance 4610 (no gain control on this camera).

## calibration/camera_intrinsics.py
- [x] Checkerboard shown on a screen (no printer): `python calibration/camera_intrinsics.py --make-checkerboard checkerboard.png --screen-px W H`, opened full screen at 100% zoom. Measure across all squares with a ruler, divide by the number of squares, and set `vision.yaml: checkerboard.square_mm` (TODO). Prefer the laptop (bigger board in the photo). Turn brightness up and tilt to avoid glare; don't let the screen sleep. Lens model: fisheye (decided). Done 2026-10-31: 31 photos, square 21.428 mm, corner error 0.188 px.
- [x] Taking the checkerboard photos: `python calibration/camera_intrinsics.py --capture data/images/checkerboard/` (automatic). Pressing `s` in `tools/vision_live.py --no-lens --save DIR` also works.

## calibration/board_corners.py and vision/board_view.py
- [x] Click order is a1, h1, h8, a8 (outer corners of the playing area), so image orientation doesn't matter. The user assumed a1 is at the bottom-left of the camera image; this is only for sanity-checking the clicks. Done: in the final mount the robot side is at the TOP of the camera image; a1 confirmed by the user.
- [x] The **empty-board reference photo** (user is getting these): same camera pose, light and exposure as play, and the arm parked out of view. Done (retaken with --keep-corners after the exposure change).
- **Retake the empty-board reference after any exposure, white balance or lighting change** (`python calibration/board_corners.py --keep-corners`), then find the threshold again with the slider. If the board or camera moved, run it without `--keep-corners` and click again.
- [x] The test images are mirrored left to right (printed letters read backwards; checked 2026-10-29). Flip them before using them as ground truth. In `data/test_images/` the a-h letters read normally along the bottom with white at the bottom, but double-check before using them as ground truth.

## vision/occupancy.py
- [x] Collect the labelled sets with `tools/collect_states.py` (empty ~5, one game), then `collect_states.py check` on each: the milestone-2 done-when check. **Random set (~25) skipped for now (user, 2026-10-31)**: it is the main test of same-colour pieces on same-colour squares; do it if the game or `watch_moves.py` shows misses. Done: empty (5) and game (21 of 28 moves photographed) all correct.
- [x] **Threshold 41**: from `collect_states.py check` on the 21-move game set: highest empty score 32.8, lowest piece 49.2 (white queen on light d1); 41 is the middle and recognises 21/21 moves (50 missed d1). The slider had suggested 30-60. Before that it was 34.3 with a tiny range: the gap between empty and occupied scores was very small (pieces and squares look alike even by eye). The user is recolouring the piece tops; re-find the threshold afterwards (slider, then `collect_states.py check`). If the gap stays small: side lighting, camera contrast/saturation, or edge/texture scoring (test on saved photos first).
- [x] Threshold tuning on saved images. Watch for: the folding-board hinge seam between the d and e files, glare on light squares, dark pieces on dark squares (all visible in the test images). Done for the game and empty sets (seam and glare caused no errors); dark-on-dark and light-on-light were not tested systematically (random set skipped).
- [ ] The arm (orange) is in view at the bottom of Test Image 2. The park pose must keep the arm and its shadow off the board during captures.

**Milestone 3 placeholders (2026-10-31, user: "assume a drop-off spot and continue; calibrations in milestone 4").** These config values are marked PLACEHOLDER and only make the simulation run; replace them in milestone 4 before the real arm moves: `arm.yaml` `pitch_near_deg` 70 / `pitch_far_deg` 30 / `reach_near_m` 0.187 / `reach_far_m` 0.434, `wrist_roll_deg` 90, `travel_height_m` 0.10, `gripper_open` 50 / `gripper_close` 0, `max_joint_speed_deg_s` 60, `nominal.board_origin_base_m` [0.17, 0.1325, 0] (board edge ~9 cm in front of the base) and `nominal.park_pose_deg` (arm upright); `board.yaml` `graveyard_xy_m` [0.31, 0.05]. Sim reach finding: with the board edge 8-13 cm from the base origin, the near rank can't be reached at travel/hover height (the arm can't point steeply down while high near its base); at 15 cm one square fails, at 17-19 cm all 64 plus the graveyard are reachable with tilt 70->30 deg. a8/h8 are then near full stretch (reach 0.43 m), so check sag there on the real arm. Update (new milestone 4 plan): the graveyard is touched in `arm_board.py` (the rough one moved to `arm.yaml: nominal.graveyard_on_board_m`), the board position comes from the corner touch, and the park pose from `park_pose.py`.

## control/kinematics.py (milestone 3)
- [x] Download `so101_new_calib.urdf` (SO-ARM100 repo, `Simulation/SO101/`), set `arm.yaml: urdf_path`, and document its base-frame axes in INTERFACES.md §2.7. Done 2026-10-31: copied with its meshes into `control/urdf/`.
- [ ] Check that lerobot 0° matches URDF zero on the real arm: run `python tools/check_fk.py` (corners of a 13 cm square on the table, at several places). If it's off, either add per-joint offsets or recalibrate with `lerobot-calibrate`. Do this before `arm_board.py`.
- [ ] `tcp_offset_m`: from `gripper_frame_link` to the end/middle of the open jaws. Proposed from the meshes: `[-0.008, 0.0, 0.004]` (`gripper_frame_link` sits at the fixed jaw's tip; +z points out of the jaws; the moving jaw is on the −x side; a gripped piece rests against the fixed jaw, so its centre is about one radius toward −x). Check with a ruler while holding a pawn in the jaws.
- [ ] **Reach**: the far corners (a8/h8) may be at the limit. The user will move the board closer if needed. Run the IK test on all 64 squares first.
- [ ] Pitch schedule values (`pitch_near_deg`, `pitch_far_deg`, `reach_near_m`, `reach_far_m`) and `wrist_roll_deg`. The corner-touch `arm_board.py` no longer suggests them: keep the placeholders unless pytest's reach test fails on the real board or the hover check shows the jaws not opening sideways

## control/arm.py (milestones 3-4)
- [ ] Gripper 0-100: which end is open; `gripper_open`/`gripper_close` values.
- [ ] Gripper force: closing past the piece with `gripper_torque` (Max_Torque_Limit). lerobot also sets `Overload_Torque=25%` on the gripper, so check the grip doesn't weaken during a long stall (a carried king slipping).
- [x] Joint limits per joint: left null (user, 2026-10-31), so only the motors' calibrated range limits the arm.
- [x] Follower recalibrated by the user (2026-10-31, still `HAM_follower_001`). Don't remind again.
- [ ] First powered run: `python tests/hardware/circle.py`. Tune the guessed safety values in `arm.yaml` (Motor safety block: `motor_acceleration`, `max_step_per_command_deg`, `load_slow_down_pct`, `load_give_way_pct`) from the highest loads it prints; holding against gravity at full stretch may already load `shoulder_lift` a lot.
- [ ] Check on the bench that `set_gripper_strength` (RAM `Torque_Limit`) really changes the grip force, and whether turning the torque on resets it.

## control/motion.py
- [ ] **`travel_height_m` must clear a king while carrying a king**: carried piece bottom = travel z − grip z. With grip at 0.7 × 4.9 cm ≈ 3.4 cm, travel needs > 4.9 + 3.4 + margin ≈ 9-10 cm. `hover_height_m: 0.07` is "above the piece top", so it's fine.
- [ ] `max_joint_speed_deg_s`. The graveyard spot is now touched in `arm_board.py`; `travel_height_m` 0.10 is kept from the king arithmetic above.
- [ ] Piece heights for knight, bishop, rook and queen (`board.yaml`).

## calibration/arm_board.py and park_pose.py (milestone 4)
- [ ] **Ranks 1-2 can't be carried over at travel height (2026-10-31).** Reaching from the blended corner poses (park roll), rank 3 and up go to 10 cm; e2/d2 only ~4 cm and e1 ~2 cm before the arm would switch to a leaning-back shape (31 deg swing, refused by planning). The board is too close to the base: move it 4-5 cm farther out and redo `arm_board.py`, or accept lower carry heights there.
- [ ] CLAUDE.md says "Do not solve for tool pitch; read it from config": on the real arm the pitch now follows from the blended held corner poses (INTERFACES §2.9). Ask the user to update CLAUDE.md.
- [ ] `gripper_open` 50 / `gripper_close` 0: the corner touches were recorded with the gripper closed at ~0.5, so 0 looks like the closed end. Confirm on the first pawn test.
- [ ] **Home position (user, 2026-10-31):** a pose the arm returns to (after a move, and on request). For now it is the park pose (`calibration/park_pose.py`, `config/park_pose.yaml`); a separate ready pose isn't built.
- [ ] Record the park pose: out of the camera's view of the board (shadow too), and safe to drop to when torque is disabled.
- [ ] Touch the four outer corners of the playing area (the squares, not the wooden frame) and the graveyard spot. If the middle of the board is off in the hover check, more touched points (d4, e5) blended in is in OPTIONAL_IMPROVEMENTS.md.
- [ ] CLAUDE.md still says square coordinates come from "the board-to-robot calibration plus per-square offsets"; with the corner blend there are no per-square offsets. Ask the user whether to update that line.

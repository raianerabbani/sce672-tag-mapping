# SCE-672 Phase 5: Three-Tag Mapping Using Bearing and Range

Kalman filter estimator for mapping three collinear AprilTags (`36h11`, IDs 1–3, 7.8 cm) on a DJI RoboMaster EP Core using relative camera bearings, manual ruler initial range, and wheel odometry.

## Files
- `kf.py` — 4-state Kalman filter (`init_filter`, single-function `kf_step` for K11–K24, `summarize_state`, `run_trial`).
- `tests/test_worked_example.py` — reproduces the Phase 5 worked example and checks the Mahalanobis gate.
- `robot.py` — RoboMaster EP Core camera, AprilTag detector, wheel odometry, and straight-line drive.
- `calibrate.py` — standalone bearing (`--mode bearing`), travel (`--mode travel`), and tag visibility check (`--mode check`).
- `run_trials.py` — collects one trial with a live OpenCV HUD.
- `run_all.py` — interactive runner for calibration, five trials, and analysis.
- `analysis.py` — offline estimator replay, error summary, and plots.

## Usage
```bash
PYTHONPATH=. pytest -v
python3 analysis.py
```

On the robot (Wi-Fi AP):
```bash
python3 run_all.py
```

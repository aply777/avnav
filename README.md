# avnav — Modular Autonomous Perception, Navigation & Closed-Loop Control

`avnav` is a modular autonomous driving perception, planning, and control library evaluated in closed-loop **Webots** urban and highway environments.

The codebase enforces a strict **simulator-independent architecture**: nothing under `avnav/core/` may import Webots, CARLA, or any simulator SDK—a boundary verified automatically in CI via AST import-guard unit tests (`tests/test_import_guard.py`). All cross-module communication passes through typed data contracts (`avnav/core/common/types.py`) with pinned metric units and ISO 8855 vehicle-frame conventions.

---

## Key Capabilities

- **Visual Perception & Planar Depth Ranging**
  - **Lane Segmentation & Robust Geometry**: Pretrained `SegFormer` semantic segmentation paired with row-wise boundary evidence filtering, median lane-width validation, trimmed polynomial fitting, and a classical CV (`HSV + Canny + Hough + IPM`) fallback behind the same interface.
  - **Unified Multi-Class Detection & Ranging**: Fine-tuned `YOLO` / `Faster R-CNN` detectors for vehicles, pedestrians, cones, traffic lights, and speed-limit/STOP signs, fused with aligned planar depth median sampling (`distance_m`) and bumper-referenced Time-to-Collision (`TTC`).
  - **Occlusion-Resilient Multi-Object Tracking**: Two-stage `ByteTrack`-style association with spatial reach gating and coasting buffers to preserve pedestrian IDs across vehicle occlusions, evaluated with `CLEAR MOT` (`MOTA`) and `IDF1`.
- **Asynchronous Inference & Ego-Motion Latency Compensation**
  - Decouples heavy neural perception (`5 Hz` worker thread) from high-rate vehicle control, transporting delayed bounding boxes, traffic signs, and lane arcs forward to the current control tick via rear-wheel odometry and gyro ego-motion (`avnav/core/localisation/latency.py`), raising simulation throughput from `0.86x` (max step `577 ms`) to `0.97x` real time (`122 ms`).
- **Local Lane Mapping, `A*` Route Planning & Closed-Loop Control**
  - **Ego-Motion Local Lane Map**: Transports camera-frame lane points (`+1.72 m` forward lever-arm offset from rear-axle origin) across frames with uncertainty decay and near-field blind-zone (`~6.6 m`) coverage.
  - **Offline Road-Graph `A*` Navigation & Behaviour Layer**: Admissible travel-time `A*` turn planning over road-segment graphs (`maps/*.json`), coupled with state machines for STOP lines, zebra crossings, traffic lights, perception-only intersection turning, and parked-car overtaking.
  - **Lateral MPC & Pure-Pursuit Fallback**: OSQP-backed lateral Model Predictive Control (`MPCController`) with steering/rate constraints and automatic pure-pursuit fallback on short preview horizons.
- **Automated Data Pipeline & Closed-Loop Acceptance Suite**
  - Automated multi-modal dataset recorder (`tools/record_dataset.py`) capturing synchronized RGB, planar depth, segmentation masks, and ground-truth annotations.
  - Deterministic headless/GUI closed-loop acceptance runners (`tools/bend_acceptance.py`, `tools/city_acceptance.py`, `tools/red_light_acceptance.py`) scoring multi-pose trajectories against supervisor GPS logs strictly off the control path.

---

## Repository Structure

| Path | Description |
|---|---|
| `avnav/core/common/` | Shared typed data contracts (`SensorFrame`, `LaneResult`, `TrackedObject`, `ControlCommand`), frozen units, and coordinate conventions. |
| `avnav/core/perception/` | `SegFormer` lane segmenter, robust lane geometry tracker, classical CV fallback, object/sign detectors, planar depth & TTC estimation. |
| `avnav/core/localisation/` | Rear-wheel + gyro `EgoMotion`, pose history buffer, arc-preserving asynchronous `latency.py` compensator, and map-chain position monitor. |
| `avnav/core/navigation/` | Temporal `local_lane_map.py`, longitudinal `speed_planner.py` arbitration, and `A*` `route_planner.py`. |
| `avnav/core/control/` | Lateral `MPCController` (OSQP) and `PIDController` / pure-pursuit steering & longitudinal control. |
| `avnav/core/evaluation/` | Offline `CLEAR MOT` (`MOTA`, `IDF1`), distance error, and lane-tracking metrics isolated from runtime control. |
| `avnav/adapters/` | `webots_adapter.py` (the **only** module permitted to import Webots), realistic noisy `gps_receiver.py`, HUD speedometer, and live minimap overlay. |
| `tools/` | Dataset recorder, live pipeline runner, offline road-map builder, local CI runner (`run_ci_checks.py`), and closed-loop bend/city/red-light acceptance suites. |
| `examples/` | Pre-executed visual walkthrough notebook (`examples/demo_walkthrough.ipynb`) showcasing module outputs and closed-loop telemetry. |
| `tests/` | Unit, contract, and AST architecture-isolation test suite (`pytest`). |

---

## Quick Start

### 1. Environment Setup (Python 3.12)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,inference,presentation]"
```

*(Note: Training datasets and fine-tuned checkpoint binaries are omitted from this public repository; `SegFormer` and base weights download automatically on first inference run, and unit/architecture tests run without simulator binaries or GPU requirements.)*

### 2. Run Static & Architecture Checks

```bash
python tools/run_ci_checks.py
pytest tests/test_import_guard.py tests/test_common_types.py tests/test_webots_adapter.py
```

### 3. Visual Walkthrough & Live Webots Closed-Loop Run

- **Visual Notebook (no Webots installation required)**: Open [`examples/demo_walkthrough.ipynb`](examples/demo_walkthrough.ipynb) directly on GitHub or in JupyterLab to inspect rendered segmentation, detection, tracking, `A*` routing, and closed-loop trajectory plots.
- **Closed-Loop Webots Acceptance** (requires Webots R2025a):
  ```bash
  python tools/bend_acceptance.py run
  python tools/city_acceptance.py run --route showcase_overtake_destination
  ```

---

## Engineering Conventions Highlighted in Design

1. **Planar Depth vs. Radial Euclidean Distance**: Webots `RangeFinder` measures perpendicular planar depth (`z`), not Euclidean norm. Matching ground truth along the camera forward axis eliminates artificial off-axis range bias near image borders.
2. **Rear-Axle Vehicle Origin vs. Camera Ground Point**: Accounting for the `1.72 m` camera lever arm before ego-motion transport reduces p95 local lane-map drift on bends from `0.54 m` to `0.15 m`.
3. **Runtime Accelerator Auto-Selection**: `pick_device()` prefers `CUDA` → `Apple MPS` → `CPU` without hard-coding `.cuda()`, keeping CI and cross-platform execution reproducible.

---

## Contributors

Developed by a five-person engineering team:
- **Liaoyuan Peng** ([@aply777](https://github.com/aply777)) — System architecture & Webots adapter, asynchronous perception & ego-motion latency compensation, `A*` route planner & minimap/HUD, multi-modal dataset tooling, occlusion tracking extension, closed-loop acceptance suites, CI & end-to-end integration.
- **Qihao Wang** ([@QihaoWang2002](https://github.com/QihaoWang2002)) — Semantic segmentation, robust lane extraction, classical CV fallback, temporal local lane map.
- **Jiaxing Xie** ([@jiaxing-xie](https://github.com/jiaxing-xie)) — Object detection operating-point calibration, depth ranging, TTC & multi-object tracking.
- **Yang Yang** ([@Yang-Yang-yy](https://github.com/Yang-Yang-yy)) — Traffic sign & traffic light recognition, longitudinal speed arbitration & behaviour rules.
- **Weiyi Wang** ([@WeiyiWang-encoder](https://github.com/WeiyiWang-encoder)) — Lateral MPC & PID/pure-pursuit control, shared interface contracts & offline evaluation metrics.

## License

Released under the **GNU Affero General Public License v3.0** (`AGPL-3.0-only`); see [`LICENSE`](LICENSE) and [`LICENSE-MIT-A1.txt`](LICENSE-MIT-A1.txt).

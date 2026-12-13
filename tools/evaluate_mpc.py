"""Compare lateral MPC and pure pursuit on an ideal-path nonlinear bicycle harness.

This is an offline controller experiment, NOT Webots acceptance or a perception test.
The synthetic road supplies ideal observations to both controllers. Speed is held fixed;
throttle/brake outputs are not applied. Use bend_acceptance.py for full-system validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from avnav.core.common import DrivingMode, LaneResult, NavigationDecision  # noqa: E402
from avnav.core.control.mpc_controller import MPCController  # noqa: E402
from avnav.core.control.pid_controller import PIDController  # noqa: E402
from avnav.core.navigation.local_lane_map import LocalLanePath  # noqa: E402

GEOMETRY = dict(wheelbase_m=2.995, max_steering_rad=0.5, camera_forward_m=1.72)


def road(kind: str) -> np.ndarray:
    """A fixed road sampled every 0.1 m, independent of the controller model."""
    s = np.arange(-10.0, 181.0, 0.1)
    if kind == "straight":
        return np.column_stack((s, np.zeros_like(s)))
    # A 25 m straight, a 90-degree R=25 m bend, then another straight.
    turn_s = np.clip(s - 25.0, 0, 25 * math.pi / 2)
    yaw = turn_s / 25
    x = np.where(s < 25, s, 25 + 25 * np.sin(yaw))
    y = 25 * (1 - np.cos(yaw)) + np.maximum(0, s - 25 - 25 * math.pi / 2)
    if kind == "right":
        y *= -1
    return np.column_stack((x, y))


def advance(pose: np.ndarray, speed: float, delta: float, dt: float, wheelbase: float):
    """Exact circular-arc integration of the nonlinear kinematic bicycle."""
    x, y, yaw = pose
    curvature = math.tan(delta) / wheelbase
    change = speed * curvature * dt
    if abs(curvature) < 1e-9:
        x += speed * math.cos(yaw) * dt
        y += speed * math.sin(yaw) * dt
    else:
        x += (math.sin(yaw + change) - math.sin(yaw)) / curvature
        y += (math.cos(yaw) - math.cos(yaw + change)) / curvature
    return np.array([x, y, yaw + change])


def run_case(
    kind: str,
    speed: float,
    offset: float,
    name: str,
    seconds: float = 15.0,
    *,
    controller: PIDController | None = None,
):
    """Compare identical observation policies; tests may inject relaxed timing budgets.

    CLI experiments omit ``controller`` and retain the actual runtime defaults.
    """
    cls = MPCController if name == "mpc" else PIDController
    control = controller if controller is not None else cls(**GEOMETRY)
    points = road(kind)
    pose = np.array([0.0, offset, 0.0])
    decision = NavigationDecision(DrivingMode.LANE_FOLLOW, speed, "fixed_speed_lateral_test")
    dt = 0.01
    trace = []
    for tick in range(round(seconds / dt)):
        # Nearest road point is for this synthetic observation/evaluation harness only.
        nearest = int(np.argmin(np.linalg.norm(points - pose[:2], axis=1)))
        window = points[max(0, nearest - 20) : nearest + 351]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        local = (window - pose[:2]) @ np.array([[c, -s], [s, c]])
        local = local[(local[:, 0] >= -2) & (local[:, 0] <= 30)]
        path = LocalLanePath(points=tuple(map(tuple, local)), valid=True, confidence=1.0)
        visible = [(x - 1.72, y) for x, y in local if x >= 7 + 1.72]
        lane = LaneResult(0.0, 0.0, centreline=visible, valid=True, confidence=1.0)
        before = perf_counter()
        kwargs = {"timestamp": tick * dt} if name == "mpc" else {}
        cmd = control.step(lane, decision, speed, path=path, **kwargs)
        latency = (perf_counter() - before) * 1000
        delta = cmd.steering * GEOMETRY["max_steering_rad"]
        trace.append(
            dict(
                t_s=tick * dt,
                error_m=float(np.linalg.norm(points[nearest] - pose[:2])),
                steering_rad=delta,
                step_ms=latency,
                status=getattr(control, "last_mpc_status", "pure_pursuit"),
            )
        )
        pose = advance(pose, speed, delta, dt, GEOMETRY["wheelbase_m"])
    errors = np.array([row["error_m"] for row in trace])
    steering = np.array([row["steering_rad"] for row in trace])
    timings = np.array([row["step_ms"] for row in trace])
    summary = dict(
        controller=name,
        scenario=kind,
        speed_mps=speed,
        start_offset_m=offset,
        rms_error_m=float(np.sqrt(np.mean(errors**2))),
        max_error_m=float(errors.max()),
        final_error_m=float(errors[-1]),
        outside_075m_ticks=int(np.sum(errors > 0.75)),
        steering_total_variation_rad=float(np.abs(np.diff(steering)).sum()),
        max_steering_rate_rad_s=float(np.max(np.abs(np.diff(steering))) / dt),
        step_p50_ms=float(np.quantile(timings, 0.5)),
        step_p95_ms=float(np.quantile(timings, 0.95)),
        step_max_ms=float(timings.max()),
        statuses=dict(Counter(row["status"] for row in trace)),
    )
    return trace, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "mpc_bicycle")
    parser.add_argument("--seconds", type=float, default=15.0)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 1 <= args.seconds <= 20:
        parser.error("--seconds must be between 1 and 20 (within the supported road)")
    if args.out.exists():
        parser.error("output directory already exists; choose a new one to preserve evidence")
    args.out.mkdir(parents=True)
    summaries = []
    for kind in ("straight", "left", "right"):
        for speed in (5.0, 8.0):
            for name in ("pure_pursuit", "mpc"):
                trace, summary = run_case(kind, speed, 0.3, name, args.seconds)
                summaries.append(summary)
                with (args.out / f"{kind}_{speed:g}_{name}.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(trace[0]))
                    writer.writeheader()
                    writer.writerows(trace)
                print(json.dumps(summary), flush=True)
    evidence = dict(
        description="Synthetic ideal-path, fixed-speed lateral experiment; NOT Webots acceptance",
        python=sys.version,
        platform=platform.platform(),
        processor=platform.processor(),
        seconds=args.seconds,
        runs=summaries,
    )
    (args.out / "summary.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

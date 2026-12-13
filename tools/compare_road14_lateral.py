"""Compare Road 14 runs by road segment using evaluation-only GPS truth.

Example: python tools/compare_road14_lateral.py PP_STEM MPC_STEM --out runs/comparison
The stems omit the ``_telemetry.csv`` and ``_gps.csv`` suffixes. Road 7 and road 12
contain deliberate lane changes, so their right-lane offsets are not tracking errors.
This tool does not certify completion: inspect acceptance summaries separately.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.bend_acceptance import load_run  # noqa: E402
from tools.city_acceptance import ROUTES, _directions, world_roads  # noqa: E402


def analyse(stem: Path) -> tuple[dict, list[dict]]:
    rows = load_run(Path(f"{stem}_telemetry.csv"), Path(f"{stem}_gps.csv"))
    roads = world_roads(ROUTES["showcase_overtake_destination"])
    groups = defaultdict(list)
    for row, direction in zip(rows, _directions(rows), strict=True):
        where = roads.place(row["x"], row["y"])
        if where is None or where[1] is None or direction is None:
            continue
        road, (along, left, tangent) = where
        forwards = direction[0] * math.cos(tangent) + direction[1] * math.sin(tangent) > 0
        row["true_offset"] = road.lane_offset(left, forwards)
        row["road"] = road.name
        row["road_progress_m"] = along if forwards else road.length_m() - along
        groups[road.name].append(row)
    return groups, rows


def metrics(rows: list[dict]) -> dict:
    # Exclude stops from steering variability; report their duration separately in logs.
    moving = [r for r in rows if float(r["speed_mps"]) >= 2.0]
    if not moving:
        return {}
    steer = np.array([float(r["steering"]) for r in moving])
    offsets = np.array([r["true_offset"] for r in moving])
    # Total variation captures frequent corrections without counting tiny sign changes.
    variation, distance, sign, reversals = 0.0, 0.0, 0, 0
    previous = None
    for row, value in zip(moving, steer, strict=True):
        if previous is not None and row["t"] - previous["t"] <= 0.015:
            variation += abs(value - float(previous["steering"]))
            distance += math.hypot(row["x"] - previous["x"], row["y"] - previous["y"])
        else:
            sign = 0
        next_sign = 1 if value >= 0.05 else -1 if value <= -0.05 else 0
        if next_sign:
            reversals += int(sign != 0 and next_sign != sign)
            sign = next_sign
        previous = row
    return {
        "moving_ticks": len(moving),
        "lane_rms_m": math.sqrt(float(np.mean(offsets**2))),
        "lane_max_m": float(np.max(np.abs(offsets))),
        "steering_std": float(np.std(steer)),
        "steering_variation_per_m": float(variation / distance) if distance else float("nan"),
        "steering_sign_reversals": reversals,
    }


def main() -> None:
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pp", type=Path)
    parser.add_argument("mpc", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--road", default="road(6)", help="road for the distance-aligned plot")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    series = {"PP": analyse(args.pp), "MPC": analyse(args.mpc)}
    records = []
    for label, (groups, rows) in series.items():
        for road, points in groups.items():
            result = metrics(points)
            if result:
                records.append({"controller": label, "road": road, **result})
        print(label, "status ticks:", dict(Counter(row["mpc_status"] for row in rows)))
    with (args.out / "road_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")
    for label, (_, rows) in series.items():
        t = [r["t"] for r in rows]
        eligible = [float(r["speed_mps"]) >= 2.0 and "road" in r for r in rows]
        for axis, field in zip(axes, ("true_offset", "steering", "speed_mps"), strict=True):
            values = [
                float(r[field]) if ok else float("nan")
                for r, ok in zip(rows, eligible, strict=True)
            ]
            axis.plot(t, values, label=label, alpha=0.8)
    for axis, label in zip(
        axes, ("true lane offset (m)", "steering (normalized)", "speed (m/s)"), strict=True
    ):
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.3)
        axis.legend()
    axes[-1].set_xlabel("simulation time (s); routes need not align in time")
    fig.savefig(args.out / "timeseries.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")
    for label, (groups, _) in series.items():
        points = [r for r in groups.get(args.road, []) if float(r["speed_mps"]) >= 2.0]
        progress = [r["road_progress_m"] for r in points]
        for axis, field in zip(axes, ("true_offset", "steering", "speed_mps"), strict=True):
            axis.plot(progress, [float(r[field]) for r in points], label=label, alpha=0.8)
    for axis, label in zip(
        axes, ("true lane offset (m)", "steering (normalized)", "speed (m/s)"), strict=True
    ):
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.3)
        axis.legend()
    axes[0].set_title(f"{args.road}: evaluation GPS, moving at least 2 m/s")
    axes[-1].set_xlabel("distance along road in direction of travel (m)")
    fig.savefig(args.out / "road_detail.png", dpi=160)
    plt.close(fig)
    diagnostic = [
        r
        for r in series["MPC"][1]
        if r.get("road") == args.road
        and r.get("mpc_preview_y_m")
        and r.get("mpc_status") == "solved"
    ]
    if diagnostic:
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")
        t = [r["t"] for r in diagnostic]
        axes[0].plot(t, [r["true_offset"] for r in diagnostic], label="true lane offset")
        axes[0].plot(t, [float(r["mpc_preview_y_m"]) for r in diagnostic], label="preview left")
        axes[1].plot(t, [float(r["steering"]) for r in diagnostic], label="steering")
        axes[0].set_ylabel("metres (different reference origins)")
        axes[1].set_ylabel("steering (normalized)")
        axes[1].set_xlabel("simulation time (s)")
        for axis in axes:
            axis.grid(True, alpha=0.3)
            axis.legend()
        fig.suptitle(f"{args.road}: evaluated offset and MPC preview at solved ticks")
        fig.savefig(args.out / "preview_diagnostic.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()

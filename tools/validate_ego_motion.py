"""Measure the ego-motion estimators' drift against the ego GPS and yaw in a live Webots run.

Run through Webots' controller launcher with a world open, for example::

    $WEBOTS_HOME/Contents/MacOS/webots-controller --robot-name=vehicle \\
      tools/validate_ego_motion.py --drive scripted --seconds 40 --out runs/ego_motion.csv

Every estimator from :func:`build_estimators` reads the same frames, so they are compared on one
drive: the bicycle model, wheel speed + gyro, and wheel speed + gyro without learning the
gyro's offset (what the zero-velocity update is worth).

Two ways to drive. ``--drive pipeline`` drives with the normal Pipeline: realistic, but
it only turns where lane following does. ``--drive scripted`` follows a fixed manoeuvre
(stand still, speed up, then alternate left, right and straight) with no perception at
all, which exercises the turning part of the models in Webots' own vehicle physics.
Either way the GPS and the inertial unit are read through the adapter's evaluation-only
methods into the log beside the estimates, never into the core.

The summary scores the estimate over fixed windows (Week 7: odometry drifts, so drift is
measured per window, not per run):
the estimated motion is composed from the window's start, placed in the world with the
true heading there, and compared with where the GPS says the car ended up and with how
far the true heading turned.

The true heading is the yaw of the ego's evaluation-only InertialUnit. In a world without
one it falls back to the GPS course: the chord between equally spaced samples before and
after a tick, at least ``HEADING_BASELINE_M`` long. A centred chord is parallel to the
tangent of the path, but the path's direction is the yaw only while the rear axle does not
slip sideways, so the summary says which reference it used.

A tick without a GPS fix is not logged, and the estimators' motion over it is then lost,
so the next logged tick is marked invalid and no window spans the gap.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
"""Relative ``--out`` paths start here: webots-controller runs the script from tools/."""

HEADING_BASELINE_M = 0.3
"""Shortest GPS chord used for a heading, so a near-standstill gives no heading."""


@dataclass
class Sample:
    """One control tick: GPS truth and the estimator's motion since the previous tick."""

    t: float
    gt_x: float
    gt_y: float
    gt_yaw: float | None = None  # True yaw from the inertial unit, if the world has one.
    dx: float | None = None
    dy: float | None = None
    dpsi: float | None = None
    valid: bool | None = None


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _course(samples: list[Sample], i: int) -> float | None:
    """GPS course at ``i`` from the shortest centred chord of at least the baseline."""
    m = 1
    while i - m >= 0 and i + m < len(samples):
        dx = samples[i + m].gt_x - samples[i - m].gt_x
        dy = samples[i + m].gt_y - samples[i - m].gt_y
        if math.hypot(dx, dy) >= HEADING_BASELINE_M:
            return math.atan2(dy, dx)
        m += 1
    return None


def _headings(samples: list[Sample], i: int, j: int) -> tuple[float, float, str] | None:
    """True headings at ``i`` and ``j``, and their reference: yaw if both have it, else course."""
    if samples[i].gt_yaw is not None and samples[j].gt_yaw is not None:
        return samples[i].gt_yaw, samples[j].gt_yaw, "yaw"
    psi0, psi1 = _course(samples, i), _course(samples, j)
    if psi0 is None or psi1 is None:
        return None
    return psi0, psi1, "gps_course"


def window_drift(samples: list[Sample], window_s: float, stride_s: float = 1.0) -> list[dict]:
    """Score the estimate over windows of ``window_s`` seconds, one starting every stride.

    Windows where any tick's motion is missing or invalid, or where the car barely moves
    and no yaw is logged (no GPS course), are skipped, not scored as zero error.

    Returns:
        One dict per scored window: start time, distance travelled by GPS, position
        error at the end (m), heading error at the end (rad), and the heading reference.

    Raises:
        ValueError: If ``window_s`` or ``stride_s`` is not finite and positive: an empty
            window would score as a perfect one.
    """
    for name, value in (("window_s", window_s), ("stride_s", stride_s)):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive, got {value}")
    results = []
    i = 0
    while i < len(samples):
        start = samples[i]
        j = next((k for k in range(i, len(samples)) if samples[k].t - start.t >= window_s), None)
        if j is None:
            break
        headings = _headings(samples, i, j)
        ticks = samples[i + 1 : j + 1]
        if headings is not None and all(s.valid for s in ticks):
            psi0, psi1, reference = headings
            x = y = psi = 0.0
            for s in ticks:
                x += math.cos(psi) * s.dx - math.sin(psi) * s.dy
                y += math.sin(psi) * s.dx + math.cos(psi) * s.dy
                psi += s.dpsi
            est_x = start.gt_x + math.cos(psi0) * x - math.sin(psi0) * y
            est_y = start.gt_y + math.sin(psi0) * x + math.cos(psi0) * y
            end = samples[j]
            travelled = sum(
                math.hypot(b.gt_x - a.gt_x, b.gt_y - a.gt_y)
                for a, b in zip(samples[i:j], samples[i + 1 : j + 1], strict=True)
            )
            results.append(
                {
                    "t_start_s": round(start.t, 3),
                    "distance_m": travelled,
                    "position_error_m": math.hypot(est_x - end.gt_x, est_y - end.gt_y),
                    "heading_error_rad": abs(_wrap(psi - _wrap(psi1 - psi0))),
                    "heading_reference": reference,
                }
            )
        i = next(
            (k for k in range(i, len(samples)) if samples[k].t - start.t >= stride_s), len(samples)
        )
    return results


def build_estimators() -> dict:
    """The estimators compared on one drive, by the name used in the log and summary."""
    from avnav.core.localisation.ego_motion import BicycleEgoMotion, GyroOdometryEgoMotion

    return {
        "bicycle": BicycleEgoMotion(),
        "gyro": GyroOdometryEgoMotion(),
        "gyro_no_offset_learning": GyroOdometryEgoMotion(standstill_speed_mps=0.0),
    }


MIN_DISTANCE_FOR_PER_20M_M = 10.0
"""Windows shorter than this are left out of the per-20 m figure, which they would inflate."""


def sample_for_tick(
    t: float,
    position: tuple[float, float],
    yaw: float | None,
    motion,
    *,
    after_gap: bool,
) -> Sample:
    """Log one tick: ground truth beside an estimator's motion since the previous tick.

    ``after_gap`` means the previous tick was not logged (no GPS fix). The motion held here
    covers only this tick, so the movement since the last logged tick is unknown and the
    sample is marked invalid; otherwise a window across the gap would miss a tick's travel
    and report it as drift.
    """
    sample = Sample(t=t, gt_x=position[0], gt_y=position[1], gt_yaw=yaw)
    if after_gap:
        sample.valid = False
    elif motion is not None:
        sample.valid = motion.valid
        if motion.valid:
            sample.dx, sample.dy, sample.dpsi = motion.dx_m, motion.dy_m, motion.dpsi_rad
    return sample


def scripted_command(t: float, speed: float):
    """The fixed validation manoeuvre: a standstill, a speed hold and alternating steering.

    Stands still for 1 s, as a car does before it sets off, speeds up for 3 s, then
    repeats 4 s left, 4 s right and 4 s straight at about 5 m/s. Steering is the core's
    normalised command (the adapter maps 1 to 0.5 rad).
    """
    from avnav.core.common import ControlCommand

    if t < 1.0:
        return ControlCommand(steering=0.0, throttle=0.0, brake=1.0, timestamp=t)
    phase = (t - 4.0) % 12.0 if t >= 4.0 else -1.0
    steering = 0.0 if phase < 0.0 or phase >= 8.0 else (0.5 if phase < 4.0 else -0.5)
    error = 5.0 - speed
    throttle = max(0.0, min(1.0, 0.5 * error))
    brake = max(0.0, min(1.0, -0.5 * error))
    return ControlCommand(steering=steering, throttle=throttle, brake=brake, timestamp=t)


def summarise(windows: list[dict]) -> dict:
    """Mean and worst errors over the scored windows, and position error per 20 m."""
    if not windows:
        return {"windows": 0}
    per_20m = [
        w["position_error_m"] / w["distance_m"] * 20.0
        for w in windows
        if w["distance_m"] >= MIN_DISTANCE_FOR_PER_20M_M
    ]
    references = sorted({w["heading_reference"] for w in windows})
    return {
        "windows": len(windows),
        "heading_reference": references[0] if len(references) == 1 else "mixed",
        "position_error_mean_m": sum(w["position_error_m"] for w in windows) / len(windows),
        "position_error_max_m": max(w["position_error_m"] for w in windows),
        "heading_error_mean_rad": sum(w["heading_error_rad"] for w in windows) / len(windows),
        "heading_error_max_rad": max(w["heading_error_rad"] for w in windows),
        "position_error_per_20m_max_m": max(per_20m) if per_20m else None,
    }


def main() -> None:
    """Drive in Webots and log every estimator's motion beside GPS truth."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=25.0, help="Simulated seconds to run.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/ego_motion.csv"),
        help="CSV log; a relative path is taken from the repository root.",
    )
    parser.add_argument("--window-s", type=float, default=5.0)
    parser.add_argument(
        "--drive",
        choices=("pipeline", "scripted"),
        default="pipeline",
        help="Drive with the Pipeline, or with the fixed turning manoeuvre (no perception).",
    )
    parser.add_argument("--perception-hz", type=float, default=5.0)
    parser.add_argument("--semantic-hz", type=float, default=5.0)
    parser.add_argument("--gyro-bias-rps", type=float, default=None)
    parser.add_argument("--gyro-noise-std-rps", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0, help="Seed for the gyro noise.")
    args = parser.parse_args()
    for option in ("seconds", "window_s"):
        value = getattr(args, option)
        if not math.isfinite(value) or value <= 0.0:
            parser.error(f"--{option.replace('_', '-')} must be finite and positive")
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out

    from avnav.adapters.webots_adapter import (
        GYRO_BIAS_RPS,
        GYRO_NOISE_STD_RPS,
        WebotsAdapter,
    )
    from avnav.core.pipeline import Pipeline

    gyro_bias = GYRO_BIAS_RPS if args.gyro_bias_rps is None else args.gyro_bias_rps
    gyro_noise = GYRO_NOISE_STD_RPS if args.gyro_noise_std_rps is None else args.gyro_noise_std_rps
    adapter = WebotsAdapter(gyro_bias_rps=gyro_bias, gyro_noise_std_rps=gyro_noise, seed=args.seed)
    adapter.connect()
    adapter.enable_ground_truth()
    estimators = build_estimators()
    pipeline = (
        Pipeline(
            perception_period_s=1.0 / args.perception_hz,
            semantic_period_s=1.0 / args.semantic_hz,
        )
        if args.drive == "pipeline"
        else None
    )
    tracks: dict[str, list[Sample]] = {name: [] for name in estimators}
    rows = []
    after_gap = False
    while True:
        frame = adapter.read()
        if frame is None or frame.timestamp >= args.seconds:
            break
        if pipeline is not None:
            adapter.write(pipeline.process(frame))
        else:
            adapter.write(scripted_command(frame.timestamp, frame.speed))
        motions = {name: estimator.update(frame) for name, estimator in estimators.items()}
        position = adapter.ground_truth_position()  # Evaluation only: logged, never fed back.
        if position is None:
            after_gap = True  # This tick's motion goes unlogged; no window may span it.
            continue
        yaw = adapter.ground_truth_yaw()  # Evaluation only, like the GPS.
        gyro = estimators["gyro"]
        row = [
            frame.timestamp,
            *position,
            yaw,
            frame.speed,
            adapter.last_speed_source,
            frame.steering_rad,
            frame.yaw_rate_rps,
            gyro.gyro_bias_rps,
            gyro.last_source,
            gyro.last_yaw_rate_residual_rps,
        ]
        for name, motion in motions.items():
            sample = sample_for_tick(frame.timestamp, position, yaw, motion, after_gap=after_gap)
            tracks[name].append(sample)
            row += [sample.valid, sample.dx, sample.dy, sample.dpsi]
        rows.append(row)
        after_gap = False

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = [
            "t_s",
            "gt_x_m",
            "gt_y_m",
            "gt_yaw_rad",
            "speed_mps",
            "speed_source",
            "steering_rad",
            "yaw_rate_rps",
            "gyro_bias_rps",
            "gyro_source",
            "gyro_residual_rps",
        ]
        for name in estimators:
            header += [f"{name}_valid", f"{name}_dx_m", f"{name}_dy_m", f"{name}_dpsi_rad"]
        writer.writerow(header)
        writer.writerows(rows)
    summary = {
        "drive": args.drive,
        "seconds": rows[-1][0] if rows else 0.0,
        "ticks": len(rows),
        "window_s": args.window_s,
        "gyro_model": {"bias_rps": gyro_bias, "noise_std_rps": gyro_noise, "seed": args.seed},
        "gyro_bias_learned_rps": estimators["gyro"].gyro_bias_rps,
        "estimators": {
            name: summarise(window_drift(samples, args.window_s))
            for name, samples in tracks.items()
        },
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"log written: {out}", flush=True)


if __name__ == "__main__":
    main()

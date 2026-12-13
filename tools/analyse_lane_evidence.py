"""Replay saved lane evidence through the current LaneTracker, without neural inference.

Two offline audits, both reading files only.

``fresh``
    Every ``frame_XXXXXX/semantic_mask.npy`` in an evidence bundle is replayed through
    :class:`~avnav.core.perception.lane_tracker.LaneTracker` and compared with what the
    same frame's ``telemetry.json`` recorded live: the learned result at capture time and
    the classical extractor on the same RGB image. The saved mask is the exact segmenter
    output, so no model is loaded. These live frames carry no lane truth, so agreement
    with the historical classical result is a cross-check between two estimators, not
    an accuracy measurement.

``recordings``
    The Webots segmentation images in ``tests/data/recordings`` are decoded to class
    indices, standing in for a perfect segmenter. The official metric compares
    ``LaneResult.lateral_offset`` with each frame's labelled ``lane_offset_true``, the
    approved truth contract, unchanged. A separately labelled diagnostic re-derives
    offset and heading at the camera from the route geometry; it is never the
    Assignment evaluation result. Both use simulator truth, so they are evaluation only:
    nothing here is, or may become, part of the control path.

Run it as a module from the repository root, so the ``avnav`` being audited is the one in
this checkout rather than whichever checkout the environment happens to have installed::

    python -m tools.analyse_lane_evidence fresh \\
        docs/evidence/lane_baseline_5hz_20260912/all_fresh_frames --csv lane_replay.csv
    python -m tools.analyse_lane_evidence recordings tests/data/recordings
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from avnav.adapters.webots_adapter import decode_segmentation_mask, webots_camera_intrinsics
from avnav.core.common import CameraIntrinsics, LaneResult
from avnav.core.evaluation.route import lane_offset_for_world
from avnav.core.perception.lane_tracker import LaneTracker

CAMERA_AHEAD_OF_GPS_M = 1.72
"""Forward distance from the ego GPS to the camera, used by the diagnostic metric only.

The GPS sits in ``BmwX5.sensorsSlotCenter`` at the car origin. The camera sits 0.72 m
ahead inside ``sensorsSlotTop``, which the PROTO places 1 m ahead of the origin. The
diagnostic uses it to separate measurement error from the choice of reference point;
it does not change what ``LaneResult.lateral_offset`` means or what it is scored against.
"""

_MIN_HEADING_BASELINE_M = 0.05


@dataclass
class RecordedLane:
    """One lane result as it was written to ``telemetry.json``."""

    valid: bool
    lateral_offset: float
    heading_error: float
    confidence: float


@dataclass
class FreshSample:
    """A saved fresh-semantic frame, its replay, and what was recorded live."""

    frame_id: int
    replayed: LaneResult
    recorded_learned: RecordedLane
    recorded_classical: RecordedLane


def _recorded(payload: dict) -> RecordedLane:
    return RecordedLane(
        valid=bool(payload["valid"]),
        lateral_offset=float(payload["lateral_offset_m"]),
        heading_error=float(payload["heading_error_rad"]),
        confidence=float(payload["confidence"]),
    )


def replay_fresh_frames(directory: Path, camera: CameraIntrinsics) -> list[FreshSample]:
    """Replay every saved semantic mask under ``directory``, in frame order."""
    tracker = LaneTracker(camera)
    samples = []
    for frame_dir in sorted(directory.glob("frame_*")):
        telemetry = json.loads((frame_dir / "telemetry.json").read_text(encoding="utf-8"))
        mask = np.load(frame_dir / "semantic_mask.npy")
        samples.append(
            FreshSample(
                frame_id=int(telemetry["frame_id"]),
                replayed=tracker.extract(mask),
                recorded_learned=_recorded(telemetry["learned_lane"]),
                recorded_classical=_recorded(telemetry["classical_lane"]),
            )
        )
    if not samples:
        raise FileNotFoundError(f"no frame_* evidence folders under {directory}")
    return samples


def _max_adjacent_jump(offsets: list[float | None]) -> float:
    """Largest offset change between consecutive samples that are both valid."""
    jumps = [
        abs(after - before)
        for before, after in pairwise(offsets)
        if before is not None and after is not None
    ]
    return max(jumps, default=0.0)


def _agreement(pairs: list[tuple[float, float]]) -> tuple[int, float, float]:
    errors = [abs(a - b) for a, b in pairs]
    if not errors:
        return 0, math.nan, math.nan
    return len(errors), float(np.mean(errors)), float(np.max(errors))


def summarise_fresh(samples: list[FreshSample]) -> dict[str, float | int]:
    """Condense a replay into the counts and extremes a reviewer checks first.

    ``*_vs_classical_*`` values compare two estimators on frames without lane truth.
    They show consistency, not accuracy.
    """
    replayed_offsets = [s.replayed.lateral_offset if s.replayed.valid else None for s in samples]
    recorded_offsets = [
        s.recorded_learned.lateral_offset if s.recorded_learned.valid else None for s in samples
    ]
    confidences = np.asarray([s.replayed.confidence for s in samples])
    replayed_n, replayed_mae, replayed_max = _agreement(
        [
            (s.replayed.lateral_offset, s.recorded_classical.lateral_offset)
            for s in samples
            if s.replayed.valid and s.recorded_classical.valid
        ]
    )
    recorded_n, recorded_mae, recorded_max = _agreement(
        [
            (s.recorded_learned.lateral_offset, s.recorded_classical.lateral_offset)
            for s in samples
            if s.recorded_learned.valid and s.recorded_classical.valid
        ]
    )
    return {
        "frames": len(samples),
        "recorded_learned_valid": sum(s.recorded_learned.valid for s in samples),
        "replayed_valid": sum(s.replayed.valid for s in samples),
        "replayed_confidence_min": float(confidences.min()),
        "replayed_confidence_median": float(np.median(confidences)),
        "replayed_confidence_max": float(confidences.max()),
        "recorded_vs_classical_n": recorded_n,
        "recorded_vs_classical_mae_m": recorded_mae,
        "recorded_vs_classical_max_m": recorded_max,
        "replayed_vs_classical_n": replayed_n,
        "replayed_vs_classical_mae_m": replayed_mae,
        "replayed_vs_classical_max_m": replayed_max,
        "recorded_max_adjacent_jump_m": _max_adjacent_jump(recorded_offsets),
        "replayed_max_adjacent_jump_m": _max_adjacent_jump(replayed_offsets),
        "replayed_invalid_with_valid_classical": sum(
            not s.replayed.valid and s.recorded_classical.valid for s in samples
        ),
        "replayed_invalid_with_invalid_classical": sum(
            not s.replayed.valid and not s.recorded_classical.valid for s in samples
        ),
    }


def write_fresh_csv(samples: list[FreshSample], path: Path) -> None:
    """Write one auditable row per replayed frame."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "frame_id",
                "replayed_valid",
                "replayed_offset_m",
                "replayed_heading_rad",
                "replayed_confidence",
                "recorded_learned_valid",
                "recorded_learned_offset_m",
                "recorded_learned_heading_rad",
                "recorded_learned_confidence",
                "classical_valid",
                "classical_offset_m",
                "classical_heading_rad",
                "classical_confidence",
            ]
        )
        for s in samples:
            writer.writerow(
                [
                    s.frame_id,
                    s.replayed.valid,
                    s.replayed.lateral_offset,
                    s.replayed.heading_error,
                    s.replayed.confidence,
                    s.recorded_learned.valid,
                    s.recorded_learned.lateral_offset,
                    s.recorded_learned.heading_error,
                    s.recorded_learned.confidence,
                    s.recorded_classical.valid,
                    s.recorded_classical.lateral_offset,
                    s.recorded_classical.heading_error,
                    s.recorded_classical.confidence,
                ]
            )


def camera_referenced_truth(
    positions: list[tuple[float, float]], world: str
) -> list[tuple[float, float] | None]:
    """Return diagnostic ``(lateral_offset, heading_error)`` at the camera for each position.

    This is a reconstruction for diagnosis, not the approved truth: official lane-offset
    metrics use the labelled ``lane_offset_true``. Heading comes from the GPS track: the
    rear-axle origin moves along the vehicle's heading. The lane direction is the
    gradient of the signed lane-offset field, which
    points left of the lane. Frames before the vehicle has moved have no heading and are
    ``None``; later stationary frames keep the last observed heading.
    """
    track = np.asarray(positions, dtype=np.float64)
    truth: list[tuple[float, float] | None] = []
    yaw = None
    step = 1e-3
    for index in range(len(track)):
        before = track[max(0, index - 1)]
        after = track[min(len(track) - 1, index + 1)]
        if math.hypot(*(after - before)) > _MIN_HEADING_BASELINE_M:
            yaw = math.atan2(after[1] - before[1], after[0] - before[0])
        if yaw is None:
            truth.append(None)
            continue
        x = track[index, 0] + CAMERA_AHEAD_OF_GPS_M * math.cos(yaw)
        y = track[index, 1] + CAMERA_AHEAD_OF_GPS_M * math.sin(yaw)
        normal_x = (
            lane_offset_for_world(x + step, y, world) - lane_offset_for_world(x - step, y, world)
        ) / (2 * step)
        normal_y = (
            lane_offset_for_world(x, y + step, world) - lane_offset_for_world(x, y - step, world)
        ) / (2 * step)
        lane_yaw = math.atan2(-normal_x, normal_y)
        heading = (yaw - lane_yaw + math.pi) % (2 * math.pi) - math.pi
        truth.append((lane_offset_for_world(x, y, world), heading))
    return truth


def _segmentation_png_to_mask(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"could not read segmentation image {path}")
    height, width = bgr.shape[:2]
    alpha = np.full((height, width), 255, dtype=np.uint8)
    return decode_segmentation_mask(np.dstack((bgr, alpha)).tobytes(), width, height)


OFFICIAL = "official"
"""Key of the Assignment metric: the offset at the vehicle origin against labelled
``lane_offset_true``, which is measured there too."""
DIAGNOSTIC = "diagnostic_camera_reference"
"""Key of the diagnostic metric, re-derived at the camera. Not the Assignment result."""


def _error_stats(errors: list[float], name: str, unit: str) -> dict[str, float]:
    values = np.asarray(errors) if errors else np.asarray([math.nan])
    return {
        f"{name}_mae_{unit}": float(np.mean(values)),
        f"{name}_p95_{unit}": float(np.percentile(values, 95)),
        f"{name}_max_{unit}": float(np.max(values)),
    }


def evaluate_recording(
    directory: Path,
    camera: CameraIntrinsics,
    *,
    indices: range | None = None,
) -> dict[str, dict[str, float | int]]:
    """Score the tracker on one recording's ground-truth segmentation.

    Args:
        directory: One recording folder holding ``labels.json`` and ``seg/``.
        camera: Calibration handed to the tracker.
        indices: Frames to score; every frame when omitted.

    Returns:
        Two groups that must not be merged. ``OFFICIAL`` scores the offset moved to the
        vehicle origin (``LaneResult.lateral_offset_at_vehicle_origin``) against each
        frame's labelled ``lane_offset_true``, the approved truth contract, and counts
        invalid results.
        ``DIAGNOSTIC`` compares the same valid results with offset and heading
        re-derived at the camera from the route geometry. It helps tell measurement
        error from extrapolation to the reference point, and is not an evaluation result.

    Raises:
        ValueError: If the images and labels disagree in number, or a scored frame has
            no ``lane_offset_true``.
    """
    labels = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
    frames = labels["frames"]
    images = sorted((directory / "seg").glob("*.png"))
    if len(images) != len(frames):
        raise ValueError(f"{directory}: {len(images)} segmentation images, {len(frames)} labels")
    positions = [tuple(frame["ego_position"][:2]) for frame in frames]
    camera_reference = camera_referenced_truth(positions, labels["world"])

    tracker = LaneTracker(camera)
    scored = invalid = 0
    official_errors: list[float] = []
    diagnostic_offsets: list[float] = []
    diagnostic_headings: list[float] = []
    for index in indices if indices is not None else range(len(frames)):
        if "lane_offset_true" not in frames[index]:
            raise ValueError(f"{directory}: frame {index} has no lane_offset_true")
        scored += 1
        result = tracker.extract(_segmentation_png_to_mask(images[index]))
        if not result.valid:
            invalid += 1
            continue
        # Score at the vehicle origin, where lane_offset_true is measured, not at the
        # camera point 1.72 m ahead (avnav.core.common.types, "Evaluation origin").
        estimate = result.lateral_offset_at_vehicle_origin(camera)
        official_errors.append(abs(estimate - float(frames[index]["lane_offset_true"])))
        reference = camera_reference[index]
        if reference is not None:
            diagnostic_offsets.append(abs(result.lateral_offset - reference[0]))
            diagnostic_headings.append(abs(result.heading_error - reference[1]))

    return {
        OFFICIAL: {
            "frames_scored": scored,
            "valid": scored - invalid,
            "invalid": invalid,
            **_error_stats(official_errors, "lane_offset", "m"),
        },
        DIAGNOSTIC: {
            "valid_frames_with_reference": len(diagnostic_offsets),
            **_error_stats(diagnostic_offsets, "camera_offset", "m"),
            **_error_stats(diagnostic_headings, "camera_heading", "rad"),
        },
    }


def _format(summary: dict[str, float | int], indent: str = "  ") -> str:
    return "\n".join(
        f"{indent}{key}: {value:.3f}" if isinstance(value, float) else f"{indent}{key}: {value}"
        for key, value in summary.items()
    )


def main() -> None:
    """Parse the command line and print the requested audit."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    fresh = commands.add_parser("fresh", help="replay saved fresh-semantic evidence frames")
    fresh.add_argument("directory", type=Path, help="folder holding frame_XXXXXX/ bundles")
    fresh.add_argument("--csv", type=Path, help="also write one row per frame to this CSV")
    recordings = commands.add_parser("recordings", help="score against recording route truth")
    recordings.add_argument("directory", type=Path, help="tests/data/recordings or one run")
    recordings.add_argument("--stride", type=int, default=1, help="score every Nth frame")
    args = parser.parse_args()

    camera = webots_camera_intrinsics()
    if args.command == "fresh":
        samples = replay_fresh_frames(args.directory, camera)
        for s in samples:
            r = s.replayed
            print(
                f"frame {s.frame_id:6d} replayed valid={r.valid!s:5} "
                f"offset={r.lateral_offset:+.3f} heading={r.heading_error:+.3f} "
                f"confidence={r.confidence:.3f} | recorded learned "
                f"offset={s.recorded_learned.lateral_offset:+.3f} "
                f"valid={s.recorded_learned.valid!s:5} | classical "
                f"offset={s.recorded_classical.lateral_offset:+.3f} "
                f"valid={s.recorded_classical.valid}"
            )
        print("summary:")
        print(_format(summarise_fresh(samples)))
        if args.csv is not None:
            write_fresh_csv(samples, args.csv)
            print(f"wrote {args.csv}")
        return

    runs = (
        [args.directory]
        if (args.directory / "labels.json").exists()
        else sorted(p for p in args.directory.iterdir() if (p / "labels.json").exists())
    )
    if args.stride < 1:
        parser.error("--stride must be positive")
    for run in runs:
        frame_count = len(json.loads((run / "labels.json").read_text(encoding="utf-8"))["frames"])
        result = evaluate_recording(run, camera, indices=range(0, frame_count, args.stride))
        print(f"{run.name}:")
        print("  official (LaneResult.lateral_offset vs labelled lane_offset_true):")
        print(_format(result[OFFICIAL], indent="    "))
        print("  diagnostic only (route geometry re-derived at the camera; not the evaluation):")
        print(_format(result[DIAGNOSTIC], indent="    "))


if __name__ == "__main__":
    main()

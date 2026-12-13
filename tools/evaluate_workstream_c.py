"""Offline Workstream C evidence; ground truth is used only after planning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from avnav.core.common import SafetyLevel, SafetyState, SignClass, TrafficSign
from avnav.core.navigation.speed_planner import SpeedPlanner
from avnav.core.perception.sign_recogniser import SignRecogniser


def box_iou(a: list | tuple, b: list | tuple) -> float:
    """Compute intersection over union for pixel xyxy boxes."""
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def match_counts(predictions: list[TrafficSign], labels: list[dict], threshold: float) -> dict:
    """Score each class using confidence-ordered, one-to-one IoU matching.

    Unmatched predictions are false positives; unmatched labels are false negatives.
    This is detection precision/recall, not cropped-sign classification accuracy.
    """
    counts = {}
    for cls in (SignClass.STOP, SignClass.SPEED_LIMIT):
        remaining = [label for label in labels if label["class"] == cls.value]
        candidates = sorted(
            (p for p in predictions if p.cls == cls), key=lambda p: p.score, reverse=True
        )
        tp = 0
        for prediction in candidates:
            overlaps = [box_iou(prediction.bbox, label["bbox"]) for label in remaining]
            if overlaps and max(overlaps) >= threshold:
                remaining.pop(int(np.argmax(overlaps)))
                tp += 1
        counts[cls.value] = {"tp": tp, "fp": len(candidates) - tp, "fn": len(remaining)}
    return counts


def evaluate(
    recording: Path,
    output: Path,
    frames: int,
    value: float | None,
    cruise: float,
    threshold: float,
    overlays: int,
) -> dict:
    """Sample evenly across a recording and save reproducible results and overlays.

    Safety levels are injected test scenarios, not inferred from recorded objects.
    Numeric sign values are explicit demo configuration, never taken from labels.
    """
    metadata = json.loads((recording / "labels.json").read_text(encoding="utf-8"))
    available = sorted(metadata["frames"], key=lambda frame: frame["frame_id"])
    if not available:
        raise ValueError("Recording contains no labelled frames")
    indices = np.linspace(0, len(available) - 1, min(frames, len(available)), dtype=int)
    recogniser = SignRecogniser(speed_limit_value_kmh=value, min_area=20.0)
    planner = SpeedPlanner(default_cruise=cruise)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    elapsed = []
    totals = {cls: dict.fromkeys(("tp", "fp", "fn"), 0) for cls in ("stop", "speed_limit")}
    for index in indices:
        frame = available[int(index)]
        frame_id = frame["frame_id"]
        path = recording / "rgb" / f"{frame_id:06d}.png"
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(f"Cannot read {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        start = perf_counter()
        signs = recogniser.recognise(rgb)
        decisions = {}
        for level in SafetyLevel:
            decision = planner.plan(SafetyState(level=level), signs)
            decisions[level.value] = {
                "target_speed_mps": decision.target_speed,
                "mode": decision.mode.value,
                "reason": decision.reason,
            }
        elapsed.append((perf_counter() - start) * 1000)
        # Evaluation labels never enter recognition or speed planning.
        labels = frame["signs"]
        counts = match_counts(signs, labels, threshold)
        for cls, values in counts.items():
            for key, count in values.items():
                totals[cls][key] += count
        results.append(
            {
                "frame_id": frame_id,
                "counts": counts,
                "decisions": decisions,
                "predictions": [
                    {"class": p.cls.value, "bbox": p.bbox, "score": p.score, "value_kmh": p.value}
                    for p in signs
                ],
            }
        )
        if len(results) <= overlays:
            for boxes, color, prefix in (
                (labels, (0, 200, 0), "GT"),
                (results[-1]["predictions"], (0, 140, 255), "PRED"),
            ):
                for box in boxes:
                    x1, y1, x2, y2 = map(round, box["bbox"])
                    cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 1)
                    cv2.putText(
                        bgr,
                        f"{prefix} {box['class']}",
                        (x1, max(12, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        color,
                        1,
                    )
            if not cv2.imwrite(str(output / f"{frame_id:06d}.png"), bgr):
                raise OSError("Could not write overlay")
    for counts in totals.values():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        counts["precision"] = tp / (tp + fp) if tp + fp else None
        counts["recall"] = tp / (tp + fn) if tp + fn else None
    report = {
        "recording": str(recording.resolve()),
        "frame_count": len(results),
        "iou_threshold": threshold,
        "configured_speed_kmh": value,
        "default_cruise_mps": cruise,
        "min_area": 20.0,
        "safety_source": "injected scenarios, not object-derived safety",
        "timing_scope": (
            "recognition + three planning calls; excludes I/O; includes cold first call"
        ),
        "mean_ms": float(np.mean(elapsed)),
        "p95_ms": float(np.percentile(elapsed, 95)),
        "metrics": totals,
        "frames": results,
    }
    (output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    """Run from repository root with ``python -m tools.evaluate_workstream_c``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recording", type=Path, default=Path("tests/data/recordings/01_left_bend_clear")
    )
    parser.add_argument("--output", type=Path, default=Path("data/workstream_c/01_left_bend_clear"))
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--speed-limit-kmh", type=float, default=None)
    parser.add_argument("--cruise-mps", type=float, default=8.0)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--overlays", type=int, default=10)
    args = parser.parse_args()
    if args.frames < 1 or args.overlays < 0 or not 0 < args.iou <= 1:
        parser.error("frames must be positive, overlays nonnegative, and IoU in (0, 1]")
    if not np.isfinite(args.cruise_mps) or args.cruise_mps < 0:
        parser.error("cruise speed must be finite and nonnegative")
    if args.speed_limit_kmh is not None and (
        not np.isfinite(args.speed_limit_kmh) or args.speed_limit_kmh <= 0
    ):
        parser.error("configured sign speed must be finite and positive")
    report = evaluate(
        args.recording,
        args.output,
        args.frames,
        args.speed_limit_kmh,
        args.cruise_mps,
        args.iou,
        args.overlays,
    )
    print(json.dumps({key: value for key, value in report.items() if key != "frames"}, indent=2))


if __name__ == "__main__":
    main()

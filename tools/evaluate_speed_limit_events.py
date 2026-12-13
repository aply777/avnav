"""Replay held-out speed-limit drives as sign events, not independent crops.

The real sign recogniser runs once per recorded RGB frame. Its predictions are then
replayed through Member C's real speed planner at 10 Hz and both 5 Hz offsets.
Ground-truth boxes, distances and posted values are used only for scoring. This is
an offline sign/planner replay with CLEAR safety, not a closed-loop Webots result.

Example::

    python -m tools.evaluate_speed_limit_events \
        --manifest data/sign_recognition_v4/manifest.json \
        --shared-detector-weights models/avnav_det_v3b_y26s_640.pt \
        --classifier-weights models/avnav_speed_limit_value_calibrated.pt \
        --output runs/sign_training/speed_limit_events/report.json
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from avnav.core.common import SafetyState, SignClass, TrafficSign
from avnav.core.navigation.speed_planner import SpeedPlanner
from avnav.core.perception.sign_recogniser import SignRecogniser
from avnav.core.perception.speed_limit_classifier import (
    MIN_READABLE_SHORT_SIDE_PX,
    MobileNetSpeedLimitClassifier,
    SpeedLimitValueClassifier,
)
from avnav.core.perception.yolo_detector import YoloDetector, YoloSignBackend
from tools.evaluate_workstream_c import box_iou


@dataclass(frozen=True)
class FrameEvidence:
    """One recorded frame with predictions and scoring-only sign truth."""

    frame_id: int
    signs: tuple[TrafficSign, ...]
    truth_bbox: tuple[float, float, float, float] | None
    truth_distance_m: float | None

    @property
    def truth_short_side_px(self) -> float | None:
        if self.truth_bbox is None:
            return None
        x1, y1, x2, y2 = self.truth_bbox
        return min(x2 - x1, y2 - y1)


class SignReader(Protocol):
    """Minimal recogniser interface, injectable in dependency-light tests."""

    def recognise(self, rgb: np.ndarray) -> list[TrafficSign]:
        """Return signs inferred from one RGB frame."""


class SharedYoloSignReader:
    """Read speed limits from the sign boxes produced by the shared YOLO detector.

    This mirrors the live pipeline order: run the shared detector once, then hand its
    same-frame sign boxes to :class:`SignRecogniser` with the OpenCV fallback disabled.
    The wrapper is injectable so unit tests do not need Ultralytics or real checkpoints.
    """

    def __init__(
        self,
        detector: YoloDetector,
        classifier: SpeedLimitValueClassifier,
    ) -> None:
        self.detector = detector
        self.recogniser = SignRecogniser(
            learned_detector=YoloSignBackend(detector),
            speed_limit_classifier=classifier,
            use_classical_fallback=False,
        )

    def recognise(self, rgb: np.ndarray) -> list[TrafficSign]:
        """Run one shared-YOLO pass and classify its same-frame sign boxes."""
        self.detector.detect(rgb)
        signs = self.recogniser.recognise(rgb)
        if self.recogniser.learned_detector_error or self.recogniser.speed_limit_classifier_error:
            error = (
                self.recogniser.learned_detector_error
                or self.recogniser.speed_limit_classifier_error
            )
            raise RuntimeError(f"learned inference failed; refusing to score a fallback: {error}")
        return signs


def _box_size_bin(box: tuple[float, float, float, float]) -> str:
    """Return the README's short-side size band for one detected panel box."""
    short_side = min(box[2] - box[0], box[3] - box[1])
    if short_side < 10.0:
        return "lt_10_px"
    if short_side < MIN_READABLE_SHORT_SIDE_PX:
        return "10_to_15_px"
    return "gte_16_px"


def matched_speed_sign(
    signs: tuple[TrafficSign, ...],
    truth_bbox: tuple[float, float, float, float] | None,
    *,
    iou_threshold: float,
) -> TrafficSign | None:
    """Match one prediction to the scored sign without favouring a correct value."""
    if truth_bbox is None:
        return None
    candidates = [
        (box_iou(sign.bbox, truth_bbox), sign)
        for sign in signs
        if sign.cls is SignClass.SPEED_LIMIT
    ]
    if not candidates:
        return None
    overlap, sign = max(candidates, key=lambda item: (item[0], item[1].score))
    return sign if overlap >= iou_threshold else None


def replay_event(
    evidence: list[FrameEvidence],
    expected_kmh: int,
    *,
    stride: int,
    offset: int,
    iou_threshold: float = 0.5,
    cruise_mps: float = 8.0,
) -> dict:
    """Score one sign passage at a particular perception cadence.

    The planner receives every prediction, including unmatched false positives.
    Matching and distance are consulted only after planning for the report.
    """
    if stride < 1 or not 0 <= offset < stride:
        raise ValueError("stride must be positive and offset must be within stride")
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")
    if expected_kmh not in (45, 55, 65):
        raise ValueError("expected_kmh must be 45, 55 or 65")

    planner = SpeedPlanner(default_cruise=cruise_mps)
    counts = {
        "sampled_frames": 0,
        "visible_frames": 0,
        "readable_truth_frames": 0,
        "matched_frames": 0,
        "correct_read_frames": 0,
        "correct_readable_frames": 0,
        "wrong_read_frames": 0,
        "wrong_active_frames": 0,
    }
    first_readable = None
    first_correct = None
    first_confirmed = None
    first_wrong_active = None
    trace = []
    matched_box_size_bins = {
        name: {"matched": 0, "classified": 0, "correct": 0, "wrong": 0, "abstained": 0}
        for name in ("lt_10_px", "10_to_15_px", "gte_16_px")
    }

    for frame in sorted(evidence, key=lambda item: item.frame_id):
        if frame.frame_id % stride != offset:
            continue
        counts["sampled_frames"] += 1
        if frame.truth_bbox is not None:
            counts["visible_frames"] += 1
        truth_readable = (
            frame.truth_short_side_px is not None
            and frame.truth_short_side_px >= MIN_READABLE_SHORT_SIDE_PX
        )
        if truth_readable:
            counts["readable_truth_frames"] += 1
            if first_readable is None:
                first_readable = {
                    "frame_id": frame.frame_id,
                    "distance_m": frame.truth_distance_m,
                }

        # No labels or oracle values are passed to the production planner.
        planner.plan(
            SafetyState(),
            list(frame.signs),
            perception_fresh=True,
            perception_frame_id=frame.frame_id,
        )
        matched = matched_speed_sign(frame.signs, frame.truth_bbox, iou_threshold=iou_threshold)
        if matched is not None:
            counts["matched_frames"] += 1
            size_counts = matched_box_size_bins[_box_size_bin(matched.bbox)]
            size_counts["matched"] += 1
            if matched.value is None:
                size_counts["abstained"] += 1
            else:
                size_counts["classified"] += 1
            if matched.value == expected_kmh:
                counts["correct_read_frames"] += 1
                size_counts["correct"] += 1
                if truth_readable:
                    counts["correct_readable_frames"] += 1
                if first_correct is None:
                    first_correct = {
                        "frame_id": frame.frame_id,
                        "distance_m": frame.truth_distance_m,
                    }
            elif matched.value is not None:
                counts["wrong_read_frames"] += 1
                size_counts["wrong"] += 1

        active = planner.active_speed_limit_kmh
        if active == expected_kmh and first_confirmed is None:
            first_confirmed = {
                "frame_id": frame.frame_id,
                "distance_m": frame.truth_distance_m,
                "matched_correct_on_activation": matched is not None
                and matched.value == expected_kmh,
            }
        if active is not None and active != expected_kmh:
            counts["wrong_active_frames"] += 1
            if first_wrong_active is None:
                first_wrong_active = {
                    "frame_id": frame.frame_id,
                    "value_kmh": active,
                    "distance_m": frame.truth_distance_m,
                }
        trace.append(
            {
                "frame_id": frame.frame_id,
                "truth_distance_m": frame.truth_distance_m,
                "truth_short_side_px": frame.truth_short_side_px,
                "matched_value_kmh": matched.value if matched is not None else None,
                "active_value_kmh": active,
            }
        )

    return {
        "perception_hz": 10 / stride,
        "offset": offset,
        "counts": counts,
        "first_readable_truth": first_readable,
        "first_correct_read": first_correct,
        "first_confirmed_limit": first_confirmed,
        "first_wrong_active_limit": first_wrong_active,
        "matched_box_size_bins": matched_box_size_bins,
        "trace": trace,
    }


def collect_evidence(recording: Path, reader: SignReader) -> list[FrameEvidence]:
    """Infer all frames once; use labels only to annotate the resulting evidence."""
    metadata = json.loads((recording / "labels.json").read_text(encoding="utf-8"))
    frames = sorted(metadata["frames"], key=lambda frame: frame["frame_id"])
    if not frames:
        raise ValueError(f"recording has no frames: {recording}")
    evidence = []
    for frame in frames:
        frame_id = int(frame["frame_id"])
        labels = [sign for sign in frame["signs"] if sign["class"] == "speed_limit"]
        if len(labels) > 1:
            raise ValueError(f"multiple speed-limit signs in {recording} frame {frame_id}")
        truth = labels[0] if labels else None
        path = recording / "rgb" / f"{frame_id:06d}.png"
        if not path.is_file():
            raise FileNotFoundError(f"recording image is missing or unreadable: {path}")
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"recording image is missing or unreadable: {path}")
        signs = reader.recognise(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if isinstance(reader, SignRecogniser):
            if reader.learned_detector_error or reader.speed_limit_classifier_error:
                raise RuntimeError(
                    "learned inference failed; refusing to score an OpenCV fallback: "
                    f"{reader.learned_detector_error or reader.speed_limit_classifier_error}"
                )
        evidence.append(
            FrameEvidence(
                frame_id=frame_id,
                signs=tuple(signs),
                truth_bbox=tuple(float(x) for x in truth["bbox"]) if truth else None,
                truth_distance_m=float(truth["distance_m"]) if truth else None,
            )
        )
    if not any(frame.truth_bbox is not None for frame in evidence):
        raise ValueError(f"recording contains no speed-limit sign: {recording}")
    return evidence


def resolve_recording(name: str, source: str) -> Path:
    """Resolve exported absolute paths or the project's portable local locations."""
    source_path = Path(source)
    if (source_path / "labels.json").is_file():
        return source_path
    root = Path(__file__).resolve().parents[1]
    for base in (root / "tests" / "data" / "recordings", root / "data" / "sign_recordings"):
        candidate = base / name
        if (candidate / "labels.json").is_file():
            return candidate
    raise FileNotFoundError(f"held-out recording is unavailable: {name} ({source})")


def evaluate_manifest(
    manifest: Path,
    reader: SignReader,
    *,
    recording_name: str | None = None,
    iou_threshold: float = 0.5,
    cruise_mps: float = 8.0,
) -> dict:
    """Replay held-out recordings at 10 Hz and both 5 Hz sampling offsets."""
    data = json.loads(manifest.read_text(encoding="utf-8"))
    test_entries = [entry for entry in data["recordings"] if entry["split"] == "test"]
    if recording_name is not None:
        test_entries = [entry for entry in test_entries if entry["name"] == recording_name]
    if not test_entries:
        raise ValueError("no matching held-out test recordings in manifest")

    results = []
    for entry in test_entries:
        recording = resolve_recording(entry["name"], entry["source"])
        expected_kmh = int(entry["speed_limit_kmh"])
        evidence = collect_evidence(recording, reader)
        results.append(
            {
                "name": entry["name"],
                "expected_kmh": expected_kmh,
                "frames": len(evidence),
                "replays": {
                    "10hz": replay_event(
                        evidence,
                        expected_kmh,
                        stride=1,
                        offset=0,
                        iou_threshold=iou_threshold,
                        cruise_mps=cruise_mps,
                    ),
                    "5hz_offset_0": replay_event(
                        evidence,
                        expected_kmh,
                        stride=2,
                        offset=0,
                        iou_threshold=iou_threshold,
                        cruise_mps=cruise_mps,
                    ),
                    "5hz_offset_1": replay_event(
                        evidence,
                        expected_kmh,
                        stride=2,
                        offset=1,
                        iou_threshold=iou_threshold,
                        cruise_mps=cruise_mps,
                    ),
                },
            }
        )
    return {
        "scope": "offline sign recognition and speed-planner replay; not closed-loop driving",
        "truth_usage": "matching, pixel size and distance for scoring only",
        "cadence_assumption": "recorded every 10 Webots 10 ms steps (10 Hz); stride 2 gives 5 Hz",
        "iou_threshold": iou_threshold,
        "min_readable_short_side_px": MIN_READABLE_SHORT_SIDE_PX,
        "cruise_mps": cruise_mps,
        "recordings": results,
    }


def main() -> None:
    """Run the held-out event replay from the repository root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/sign_recognition_v4/manifest.json")
    )
    parser.add_argument(
        "--detector-weights",
        type=Path,
        default=Path("runs/sign_training/yolov8n_signs_v4_finetune_lr2e4/weights/best.pt"),
        help="Legacy second sign-detector checkpoint; ignored with --shared-detector-weights.",
    )
    parser.add_argument(
        "--shared-detector-weights",
        type=Path,
        default=None,
        help=(
            "Shared eight-class YOLO26 checkpoint. When supplied, signs come from its "
            "same-frame boxes and the OpenCV fallback is disabled, matching the demo."
        ),
    )
    parser.add_argument(
        "--classifier-weights",
        type=Path,
        default=Path("models/avnav_speed_limit_value_calibrated.pt"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("runs/sign_training/speed_limit_events/report.json")
    )
    parser.add_argument("--recording", help="Evaluate one named test recording instead of all")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--cruise-mps", type=float, default=8.0)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device for the detector and numeric classifier.",
    )
    args = parser.parse_args()
    if not 0.0 < args.iou <= 1.0 or not math.isfinite(args.cruise_mps) or args.cruise_mps < 0:
        parser.error("IoU must be in (0, 1] and cruise speed must be finite and non-negative")
    selected_detector_weights = args.shared_detector_weights or args.detector_weights
    for weights in (selected_detector_weights, args.classifier_weights):
        if not weights.is_file():
            parser.error(f"checkpoint is missing: {weights}")

    classifier = MobileNetSpeedLimitClassifier(args.classifier_weights, device=args.device)
    if args.shared_detector_weights is not None:
        reader: SignReader = SharedYoloSignReader(
            YoloDetector(args.shared_detector_weights, device=args.device),
            classifier,
        )
        detector_mode = "shared_yolo26_same_frame_boxes"
    else:
        reader = SignRecogniser(
            weights=args.detector_weights,
            speed_limit_classifier=classifier,
        )
        detector_mode = "legacy_second_sign_detector"
    report = evaluate_manifest(
        args.manifest,
        reader,
        recording_name=args.recording,
        iou_threshold=args.iou,
        cruise_mps=args.cruise_mps,
    )
    report["checkpoints"] = {
        "detector": str(selected_detector_weights.resolve()),
        "numeric_classifier": str(args.classifier_weights.resolve()),
    }
    report["detector_mode"] = detector_mode
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for recording in report["recordings"]:
        for cadence, replay in recording["replays"].items():
            confirmed = replay["first_confirmed_limit"]
            print(
                f"{recording['name']} {cadence}: "
                f"readable={replay['counts']['readable_truth_frames']} "
                f"correct={replay['counts']['correct_read_frames']} "
                f"correct_readable={replay['counts']['correct_readable_frames']} "
                f"confirmed_at_m={confirmed['distance_m'] if confirmed else None} "
                f"wrong_active={replay['counts']['wrong_active_frames']}"
            )
    print(f"Full frame trace: {args.output}")


if __name__ == "__main__":
    main()

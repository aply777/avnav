"""Evaluate Member C's numeric speed-limit classifier on the held-out split.

The report separates raw classification accuracy from the runtime result after the
measured readability gate.  A high gated accuracy with low coverage is therefore
visible rather than being presented as if every detected panel were classified.

Example::

    python -m tools.evaluate_speed_limit_classifier \
        --dataset data/sign_recognition_v2/speed_classifier \
        --weights runs/sign_training/mobilenet_v3_small_speed_limits/best.pt
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2

from avnav.core.perception.speed_limit_classifier import (
    MIN_READABLE_SHORT_SIDE_PX,
    SPEED_LIMIT_CLASSES,
    MobileNetSpeedLimitClassifier,
    SpeedLimitValueClassifier,
)
from tools.train_speed_limit_classifier import (
    ConfidenceCalibration,
    select_confidence_threshold,
)

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def calibrate_on_validation_split(
    dataset: Path,
    classifier: SpeedLimitValueClassifier,
    *,
    min_short_side_px: int = MIN_READABLE_SHORT_SIDE_PX,
) -> ConfidenceCalibration:
    """Select an abstention threshold using readable validation crops only."""
    if (
        isinstance(min_short_side_px, bool)
        or not isinstance(min_short_side_px, int)
        or min_short_side_px <= 0
    ):
        raise ValueError("min_short_side_px must be a positive integer")

    validation_root = dataset / "val"
    class_names = tuple(str(value) for value in SPEED_LIMIT_CLASSES)
    actual_directories = (
        tuple(sorted(path.name for path in validation_root.iterdir() if path.is_dir()))
        if validation_root.is_dir()
        else ()
    )
    if actual_directories != class_names:
        raise ValueError(
            f"validation class directories must be exactly {class_names}, got {actual_directories}"
        )

    samples: list[tuple[float, bool]] = []
    for value_kmh in SPEED_LIMIT_CLASSES:
        paths = sorted(
            path
            for path in (validation_root / str(value_kmh)).iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not paths:
            raise ValueError(f"validation class has no crops: {value_kmh}")
        for path in paths:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"validation crop is unreadable: {path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if min(rgb.shape[:2]) < min_short_side_px:
                continue
            prediction = classifier.predict(rgb)
            if prediction is None:
                raise ValueError(
                    "calibration classifier abstained; initialise it with confidence_threshold=0.0"
                )
            samples.append((prediction.confidence, prediction.value_kmh == value_kmh))

    return select_confidence_threshold(samples)


def write_calibrated_checkpoint(
    source: Path,
    destination: Path,
    calibration: ConfidenceCalibration,
) -> None:
    """Copy a trusted local checkpoint and attach validation calibration metadata."""
    if not source.is_file():
        raise FileNotFoundError(f"speed-limit classifier weights not found: {source}")
    if destination.exists():
        raise ValueError(f"calibrated checkpoint already exists: {destination}")
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "checkpoint calibration requires the optional inference dependencies"
        ) from error

    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    checkpoint["confidence_threshold"] = calibration.threshold
    checkpoint["confidence_calibration"] = asdict(calibration)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, destination)


def evaluate_speed_limit_classifier(
    dataset: Path,
    classifier: SpeedLimitValueClassifier,
    *,
    min_short_side_px: int = MIN_READABLE_SHORT_SIDE_PX,
) -> dict:
    """Return raw and readability-gated metrics for all three held-out classes."""
    if (
        isinstance(min_short_side_px, bool)
        or not isinstance(min_short_side_px, int)
        or min_short_side_px <= 0
    ):
        raise ValueError("min_short_side_px must be a positive integer")

    test_root = dataset / "test"
    class_names = tuple(str(value) for value in SPEED_LIMIT_CLASSES)
    actual_directories = (
        tuple(sorted(path.name for path in test_root.iterdir() if path.is_dir()))
        if test_root.is_dir()
        else ()
    )
    if actual_directories != class_names:
        raise ValueError(
            f"test class directories must be exactly {class_names}, got {actual_directories}"
        )

    per_class: dict[str, dict] = {}
    total = 0
    correct = 0
    eligible_total = 0
    eligible_correct = 0
    eligible_classified = 0

    for value_kmh in SPEED_LIMIT_CLASSES:
        class_name = str(value_kmh)
        paths = sorted(
            path
            for path in (test_root / class_name).iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        predictions: Counter[str] = Counter()
        class_correct = 0
        class_eligible = 0
        class_eligible_correct = 0
        class_eligible_classified = 0
        for path in paths:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"test crop is unreadable: {path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            prediction = classifier.predict(rgb)
            if prediction is None:
                predictions["abstain"] += 1
                predicted_value = None
            else:
                predicted_value = prediction.value_kmh
                predictions[str(predicted_value)] += 1

            is_correct = predicted_value == value_kmh
            class_correct += int(is_correct)
            if min(rgb.shape[:2]) >= min_short_side_px:
                class_eligible += 1
                class_eligible_correct += int(is_correct)
                class_eligible_classified += int(prediction is not None)

        sample_count = len(paths)
        if sample_count == 0:
            raise ValueError(f"held-out test class has no crops: {class_name}")
        per_class[class_name] = {
            "samples": sample_count,
            "raw_correct": class_correct,
            "raw_accuracy": _ratio(class_correct, sample_count),
            "eligible_samples": class_eligible,
            "eligible_classified": class_eligible_classified,
            "eligible_correct": class_eligible_correct,
            "eligible_accuracy": _ratio(class_eligible_correct, class_eligible),
            "accepted_accuracy": _ratio(class_eligible_correct, class_eligible_classified),
            "abstained_by_size_gate": sample_count - class_eligible,
            "abstained_by_confidence": class_eligible - class_eligible_classified,
            "raw_predictions": dict(predictions),
        }
        total += sample_count
        correct += class_correct
        eligible_total += class_eligible
        eligible_correct += class_eligible_correct
        eligible_classified += class_eligible_classified

    return {
        "classes": list(SPEED_LIMIT_CLASSES),
        "min_readable_short_side_px": min_short_side_px,
        "per_class": per_class,
        "overall": {
            "samples": total,
            "raw_correct": correct,
            "raw_accuracy": _ratio(correct, total),
            "eligible_samples": eligible_total,
            "eligible_classified": eligible_classified,
            "eligible_correct": eligible_correct,
            "eligible_accuracy": _ratio(eligible_correct, eligible_total),
            "accepted_accuracy": _ratio(eligible_correct, eligible_classified),
            "readability_coverage": _ratio(eligible_total, total),
            "coverage": _ratio(eligible_classified, total),
        },
    }


def main() -> None:
    """Load the production checkpoint, evaluate the test split and print JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/sign_recognition_v2/speed_classifier"),
    )
    parser.add_argument(
        "--calibration-dataset",
        type=Path,
        default=None,
        help=(
            "Dataset whose val split selects the threshold; defaults to --dataset. "
            "Use this when final test recordings live in a separate exported dataset."
        ),
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("runs/sign_training/mobilenet_v3_small_speed_limits/best.pt"),
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--calibrated-weights",
        type=Path,
        default=None,
        help=(
            "Create a new checkpoint with a validation-calibrated confidence threshold; "
            "the destination must not already exist."
        ),
    )
    parser.add_argument(
        "--min-short-side",
        type=int,
        default=MIN_READABLE_SHORT_SIDE_PX,
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    try:
        weights = args.weights
        calibration = None
        if args.calibrated_weights is not None:
            raw_classifier = MobileNetSpeedLimitClassifier(
                args.weights,
                device=args.device,
                confidence_threshold=0.0,
            )
            calibration = calibrate_on_validation_split(
                args.calibration_dataset or args.dataset,
                raw_classifier,
                min_short_side_px=args.min_short_side,
            )
            write_calibrated_checkpoint(
                args.weights,
                args.calibrated_weights,
                calibration,
            )
            weights = args.calibrated_weights

        classifier = MobileNetSpeedLimitClassifier(weights, device=args.device)
        report = evaluate_speed_limit_classifier(
            args.dataset,
            classifier,
            min_short_side_px=args.min_short_side,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error

    if calibration is not None:
        report["confidence_calibration"] = asdict(calibration)
        report["calibrated_weights"] = str(args.calibrated_weights)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()

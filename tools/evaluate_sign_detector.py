"""Evaluate Member C's trained sign detector on the held-out recording split.

The evaluator always uses the exported ``test`` split and writes generated plots below
``runs/``.  It reports STOP and generic speed-limit metrics separately so a strong STOP
result cannot hide weaker speed-limit recall.

Example::

    python -m tools.evaluate_sign_detector \
        --dataset data/sign_recognition_v2/dataset.yaml \
        --weights runs/sign_training/yolov8n_signs_v2/weights/best.pt \
        --output runs/sign_training/yolov8n_signs_v2_test/metrics.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.train_sign_detector import DatasetSummary, validate_dataset


@dataclass(frozen=True)
class EvaluationConfig:
    """Reproducible settings for held-out YOLO detector evaluation."""

    dataset: Path = Path("data/sign_recognition/dataset.yaml")
    weights: Path = Path("runs/sign_training/yolov8n_webots_sign_detector/weights/best.pt")
    project: Path = Path("runs/sign_training")
    name: str = "yolov8n_webots_sign_detector_test"
    image_size: int = 640
    device: str | None = None

    def validate(self) -> None:
        """Reject bad arguments before loading the model."""
        if isinstance(self.image_size, bool) or self.image_size <= 0:
            raise ValueError("image_size must be a positive integer")
        if not self.name.strip():
            raise ValueError("name must not be empty")
        if not self.weights.is_file():
            raise FileNotFoundError(f"detector checkpoint is missing: {self.weights}")


def evaluation_arguments(config: EvaluationConfig) -> dict[str, Any]:
    """Build the explicit Ultralytics arguments for the held-out split."""
    config.validate()
    arguments: dict[str, Any] = {
        "data": str(config.dataset.resolve()),
        "split": "test",
        "imgsz": config.image_size,
        "rect": True,
        "plots": True,
        "project": str(config.project.resolve()),
        "name": config.name,
        "exist_ok": True,
    }
    if config.device is not None:
        arguments["device"] = config.device
    return arguments


def detector_report(metrics: Any, summary: DatasetSummary, weights: Path) -> dict:
    """Convert Ultralytics metrics into a small, serialisable evidence report."""
    box = metrics.box
    names = dict(metrics.names)
    counts = tuple(int(value) for value in metrics.nt_per_class)
    per_class: dict[str, dict[str, float | int]] = {}
    for class_index, class_name in sorted(names.items()):
        precision, recall, map50, map50_95 = box.class_result(class_index)
        per_class[str(class_name)] = {
            "instances": counts[class_index],
            "precision": float(precision),
            "recall": float(recall),
            "map50": float(map50),
            "map50_95": float(map50_95),
        }

    return {
        "weights": str(weights.resolve()),
        "split": "test",
        "test_images": summary.images_by_split["test"],
        "classes": list(summary.classes),
        "overall": {
            "precision": float(box.mp),
            "recall": float(box.mr),
            "map50": float(box.map50),
            "map50_95": float(box.map),
        },
        "per_class": per_class,
    }


def _ultralytics_factory(weights: Path) -> Any:
    """Load Ultralytics only for a real evaluation run."""
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "sign-training dependencies are missing; install with "
            'pip install -e ".[dev,sign-training]"'
        ) from error
    return YOLO(str(weights.resolve()))


def evaluate(
    config: EvaluationConfig,
    *,
    model_factory: Callable[[Path], Any] | None = None,
) -> dict:
    """Validate the recording split, run YOLO, and return held-out metrics."""
    config.validate()
    summary = validate_dataset(config.dataset)
    if summary.classes_missing_from_test:
        missing = ", ".join(summary.classes_missing_from_test)
        raise ValueError(f"held-out test labels are missing for: {missing}")
    factory = model_factory or _ultralytics_factory
    model = factory(config.weights)
    metrics = model.val(**evaluation_arguments(config))
    return detector_report(metrics, summary, config.weights)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=EvaluationConfig.dataset)
    parser.add_argument("--weights", type=Path, default=EvaluationConfig.weights)
    parser.add_argument("--project", type=Path, default=EvaluationConfig.project)
    parser.add_argument("--name", default=EvaluationConfig.name)
    parser.add_argument("--image-size", type=int, default=EvaluationConfig.image_size)
    parser.add_argument("--device", help="Ultralytics device, for example cpu, 0, or mps.")
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> None:
    """Evaluate the checkpoint and print a reusable JSON report."""
    args = _parser().parse_args()
    config = EvaluationConfig(
        dataset=args.dataset,
        weights=args.weights,
        project=args.project,
        name=args.name,
        image_size=args.image_size,
        device=args.device,
    )
    try:
        report = evaluate(config)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error

    rendered = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()

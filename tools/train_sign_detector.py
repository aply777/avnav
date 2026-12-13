"""Fine-tune a pretrained YOLOv8n detector on Member C's Webots signs.

The script keeps training concerns out of :mod:`avnav`: it validates the exported
recording-level split, loads Ultralytics lazily, and writes generated checkpoints below
``runs/`` (which is git-ignored).  It does not change the live Pipeline or replace the
OpenCV fallback.

Examples::

    python -m tools.train_sign_detector --smoke-test
    python -m tools.train_sign_detector --epochs 60 --patience 12 \
        --optimizer AdamW --learning-rate 0.0002 --device 0
    python -m tools.train_sign_detector --small-target-augmentation \
        --epochs 60 --patience 12 --device 0
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPECTED_CLASSES = ("stop", "speed_limit")
VALID_SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class TrainingConfig:
    """Reproducible settings for one YOLOv8n fine-tuning run."""

    dataset: Path = Path("data/sign_recognition/dataset.yaml")
    model: str = "yolov8n.pt"
    project: Path = Path("runs/sign_training")
    name: str = "yolov8n_webots_sign_detector"
    epochs: int = 100
    image_size: int = 640
    batch_size: int = 16
    workers: int = 4
    seed: int = 5308
    patience: int = 20
    optimizer: str = "auto"
    learning_rate: float | None = None
    device: str | None = None
    small_target_augmentation: bool = False
    smoke_test: bool = False

    def validate(self) -> None:
        """Reject invalid settings before importing or downloading a model."""
        positive_values = {
            "epochs": self.epochs,
            "image_size": self.image_size,
            "batch_size": self.batch_size,
        }
        for name, value in positive_values.items():
            if isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.workers, bool) or self.workers < 0:
            raise ValueError("workers must be a non-negative integer")
        if isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if isinstance(self.patience, bool) or self.patience <= 0:
            raise ValueError("patience must be a positive integer")
        if not self.optimizer.strip():
            raise ValueError("optimizer must not be empty")
        if self.learning_rate is not None:
            if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
                raise ValueError("learning_rate must be finite and positive")
            if self.optimizer.casefold() == "auto":
                raise ValueError("set a non-auto optimizer when specifying learning_rate")
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if not self.name.strip():
            raise ValueError("name must not be empty")


@dataclass(frozen=True)
class DatasetSummary:
    """Validated split sizes and classes read from the export manifest."""

    classes: tuple[str, ...]
    images_by_split: dict[str, int]
    labels_by_split: dict[str, int]
    classes_missing_from_test: tuple[str, ...]


def _files(directory: Path, suffixes: set[str]) -> list[Path]:
    """Return supported files in a single exported split."""
    if not directory.is_dir():
        raise FileNotFoundError(f"dataset directory is missing: {directory}")
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in suffixes)


def validate_dataset(dataset_yaml: Path) -> DatasetSummary:
    """Validate the exporter contract without requiring Ultralytics or PyYAML."""
    dataset_yaml = dataset_yaml.resolve()
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"dataset configuration is missing: {dataset_yaml}")

    manifest_path = dataset_yaml.with_name("manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"dataset manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    classes = tuple(manifest.get("classes", ()))
    if classes != EXPECTED_CLASSES:
        raise ValueError(
            f"dataset classes must be exactly {EXPECTED_CLASSES}, got {classes or 'none'}"
        )
    if manifest.get("split_unit") != "recording":
        raise ValueError("dataset must be split by recording to prevent frame leakage")

    root = dataset_yaml.parent
    images_by_split: dict[str, int] = {}
    labels_by_split: dict[str, int] = {}
    for split in VALID_SPLITS:
        images = _files(root / "images" / split, {".jpg", ".jpeg", ".png"})
        labels = _files(root / "labels" / split, {".txt"})
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        if image_stems != label_stems:
            missing_labels = sorted(image_stems - label_stems)
            missing_images = sorted(label_stems - image_stems)
            raise ValueError(
                f"{split} image/label stems differ; missing labels={missing_labels[:3]}, "
                f"missing images={missing_images[:3]}"
            )
        if not images:
            raise ValueError(f"dataset split is empty: {split}")
        images_by_split[split] = len(images)
        labels_by_split[split] = len(labels)

    test_totals = dict.fromkeys(EXPECTED_CLASSES, 0)
    for recording in manifest.get("recordings", []):
        if recording.get("split") != "test":
            continue
        for class_name in EXPECTED_CLASSES:
            test_totals[class_name] += int(recording.get("labels", {}).get(class_name, 0))
    missing_from_test = tuple(name for name, count in test_totals.items() if count == 0)

    return DatasetSummary(
        classes=classes,
        images_by_split=images_by_split,
        labels_by_split=labels_by_split,
        classes_missing_from_test=missing_from_test,
    )


def training_arguments(config: TrainingConfig) -> dict[str, Any]:
    """Build the explicit Ultralytics arguments used for this experiment."""
    config.validate()
    arguments: dict[str, Any] = {
        "data": str(config.dataset.resolve()),
        "epochs": config.epochs,
        "imgsz": config.image_size,
        "batch": config.batch_size,
        "workers": config.workers,
        "seed": config.seed,
        "patience": config.patience,
        "optimizer": config.optimizer,
        "deterministic": True,
        # Ultralytics' AMP guard downloads a second, release-default model that is
        # unrelated to this experiment.  Full precision fits YOLOv8n comfortably on
        # the project's 8 GB GPU and avoids that hidden network/cache dependency.
        "amp": False,
        "rect": True,
        "pretrained": True,
        "project": str(config.project.resolve()),
        "name": config.name,
        "plots": True,
        "save": True,
        "val": True,
    }
    if config.small_target_augmentation:
        # Rectangular batches disable Mosaic inside Ultralytics.  Mosaic combines
        # four training frames and therefore exposes the detector to smaller signs,
        # matching the long-range speed panels that dominate the held-out drives.
        # Keep this opt-in so existing experiments remain exactly reproducible.
        arguments.update(
            {
                "rect": False,
                "mosaic": 1.0,
                "scale": 0.5,
                "close_mosaic": 10,
            }
        )
    if config.device is not None:
        arguments["device"] = config.device
    if config.learning_rate is not None:
        arguments["lr0"] = config.learning_rate

    if config.smoke_test:
        arguments.update(
            {
                "epochs": 1,
                "batch": min(config.batch_size, 2),
                "workers": 0,
                "fraction": 0.02,
                "name": f"{config.name}_smoke",
                "plots": False,
                "save": False,
                "val": False,
            }
        )
        if config.small_target_augmentation:
            # A one-epoch smoke run has no "last ten epochs" phase.  Keeping the
            # production close_mosaic value would disable Mosaic before the only
            # batch and leave the opt-in path unexercised.
            arguments["close_mosaic"] = 0
    return arguments


def _ultralytics_factory(model: str) -> Any:
    """Load Ultralytics only for a real training run."""
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "sign-training dependencies are missing; install with "
            'pip install -e ".[dev,sign-training]"'
        ) from error
    return YOLO(model)


def train(
    config: TrainingConfig,
    *,
    model_factory: Callable[[str], Any] | None = None,
) -> tuple[DatasetSummary, Any]:
    """Validate the dataset, construct YOLOv8n, and start fine-tuning."""
    config.validate()
    summary = validate_dataset(config.dataset)
    factory = model_factory or _ultralytics_factory
    model = factory(config.model)
    arguments = training_arguments(config)
    if config.smoke_test:
        config.project.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="smoke_", dir=config.project) as smoke_project:
            arguments.update(
                {
                    "project": smoke_project,
                    "name": "run",
                    "exist_ok": True,
                }
            )
            result = model.train(**arguments)
    else:
        result = model.train(**arguments)
    return summary, result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=TrainingConfig.dataset)
    parser.add_argument("--model", default=TrainingConfig.model)
    parser.add_argument("--project", type=Path, default=TrainingConfig.project)
    parser.add_argument("--name", default=TrainingConfig.name)
    parser.add_argument("--epochs", type=int, default=TrainingConfig.epochs)
    parser.add_argument("--image-size", type=int, default=TrainingConfig.image_size)
    parser.add_argument("--batch-size", type=int, default=TrainingConfig.batch_size)
    parser.add_argument("--workers", type=int, default=TrainingConfig.workers)
    parser.add_argument("--seed", type=int, default=TrainingConfig.seed)
    parser.add_argument(
        "--patience",
        type=int,
        default=TrainingConfig.patience,
        help="Stop after this many epochs without validation improvement.",
    )
    parser.add_argument(
        "--optimizer",
        default=TrainingConfig.optimizer,
        help="Ultralytics optimizer name; use a fixed optimizer for controlled fine-tuning.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=TrainingConfig.learning_rate,
        help="Initial learning rate. Requires --optimizer other than auto.",
    )
    parser.add_argument("--device", help="Ultralytics device, for example cpu, 0, or mps.")
    parser.add_argument(
        "--small-target-augmentation",
        action="store_true",
        help=(
            "Enable training-only Mosaic and scale augmentation for distant, small signs; "
            "validation and test images remain unchanged."
        ),
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one epoch on 2%% of training data without saving weights or plots.",
    )
    return parser


def main() -> None:
    """Parse arguments, report the split, and run the requested experiment."""
    args = _parser().parse_args()
    config = TrainingConfig(
        dataset=args.dataset,
        model=args.model,
        project=args.project,
        name=args.name,
        epochs=args.epochs,
        image_size=args.image_size,
        batch_size=args.batch_size,
        workers=args.workers,
        seed=args.seed,
        patience=args.patience,
        optimizer=args.optimizer,
        learning_rate=args.learning_rate,
        device=args.device,
        small_target_augmentation=args.small_target_augmentation,
        smoke_test=args.smoke_test,
    )
    try:
        summary, _ = train(config)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error

    print(f"classes: {', '.join(summary.classes)}")
    print(
        "images: "
        + ", ".join(f"{split}={summary.images_by_split[split]}" for split in VALID_SPLITS)
    )
    if summary.classes_missing_from_test:
        missing = ", ".join(summary.classes_missing_from_test)
        print(f"warning: held-out test labels are still missing for: {missing}")


if __name__ == "__main__":
    main()

"""Train the numeric stage of Member C's two-stage sign recogniser.

The YOLO detector only decides whether a box is a STOP or speed-limit sign.  This
script fine-tunes a small ImageNet-pretrained MobileNetV3 classifier on the exported
speed-panel crops to read 45, 55 or 65.  Generated checkpoints and metrics stay below
the git-ignored ``runs/`` directory.

Examples::

    python -m tools.train_speed_limit_classifier --smoke-test --device cuda
    python -m tools.train_speed_limit_classifier --epochs 30 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

EXPECTED_CLASSES = ("45", "55", "65")
VALID_SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})


@dataclass(frozen=True)
class TrainingConfig:
    """Reproducible settings for the numeric speed-panel classifier."""

    dataset: Path = Path("data/sign_recognition/speed_classifier")
    project: Path = Path("runs/sign_training")
    name: str = "mobilenet_v3_small_speed_limits"
    epochs: int = 30
    image_size: int = 128
    batch_size: int = 16
    workers: int = 0
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 5308
    patience: int = 8
    device: str = "auto"
    pretrained: bool = True
    freeze_backbone: bool = True
    smoke_test: bool = False

    def validate(self) -> None:
        """Reject invalid settings before loading PyTorch or model weights."""
        positive_integers = {
            "epochs": self.epochs,
            "image_size": self.image_size,
            "batch_size": self.batch_size,
            "patience": self.patience,
        }
        for name, value in positive_integers.items():
            if isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.workers, bool) or self.workers < 0:
            raise ValueError("workers must be a non-negative integer")
        if isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError("weight_decay must be finite and non-negative")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda")
        if not self.name.strip():
            raise ValueError("name must not be empty")


@dataclass(frozen=True)
class DatasetSummary:
    """Validated crop counts for each recording-level split."""

    counts_by_split: dict[str, dict[str, int]]
    classes_missing_from_test: tuple[str, ...]


@dataclass(frozen=True)
class ConfidenceCalibration:
    """Validation result for the threshold that separates answers from abstentions."""

    threshold: float
    samples: int
    accepted: int
    accepted_correct: int
    accepted_accuracy: float | None
    coverage: float
    correctness_f1: float


def serialise_training_config(config: TrainingConfig) -> dict[str, Any]:
    """Return checkpoint metadata containing only cross-platform primitive values."""
    values = asdict(config)
    values["dataset"] = str(config.dataset)
    values["project"] = str(config.project)
    return values


def _image_names(directory: Path) -> set[str]:
    """Return supported image names in one numeric class directory."""
    if not directory.is_dir():
        raise FileNotFoundError(f"classifier class directory is missing: {directory}")
    return {
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }


def validate_dataset(dataset: Path) -> DatasetSummary:
    """Validate class order, split coverage, manifest counts and leakage boundaries."""
    dataset = dataset.resolve()
    manifest_path = dataset.parent / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"dataset manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    classes = tuple(manifest.get("speed_classifier_classes", ()))
    if classes != EXPECTED_CLASSES:
        raise ValueError(
            f"classifier classes must be exactly {EXPECTED_CLASSES}, got {classes or 'none'}"
        )
    if manifest.get("split_unit") != "recording":
        raise ValueError("dataset must be split by recording to prevent frame leakage")

    expected_counts = {split: dict.fromkeys(EXPECTED_CLASSES, 0) for split in VALID_SPLITS}
    for recording in manifest.get("recordings", []):
        split = recording.get("split")
        if split not in expected_counts:
            raise ValueError(f"manifest contains unknown split {split!r}")
        for class_name in EXPECTED_CLASSES:
            expected_counts[split][class_name] += int(
                recording.get("classifier_crops", {}).get(class_name, 0)
            )

    counts_by_split: dict[str, dict[str, int]] = {}
    names_by_split: dict[str, set[str]] = {}
    for split in VALID_SPLITS:
        split_counts: dict[str, int] = {}
        split_names: set[str] = set()
        for class_name in EXPECTED_CLASSES:
            names = _image_names(dataset / split / class_name)
            duplicate_names = split_names & names
            if duplicate_names:
                raise ValueError(
                    f"duplicate crop names within {split}: {sorted(duplicate_names)[:3]}"
                )
            split_names.update(names)
            split_counts[class_name] = len(names)
        if split in {"train", "val"}:
            missing = [name for name, count in split_counts.items() if count == 0]
            if missing:
                raise ValueError(f"{split} is missing classifier classes: {', '.join(missing)}")
        if split_counts != expected_counts[split]:
            raise ValueError(
                f"{split} crop counts disagree with manifest: "
                f"files={split_counts}, manifest={expected_counts[split]}"
            )
        counts_by_split[split] = split_counts
        names_by_split[split] = split_names

    for index, first in enumerate(VALID_SPLITS):
        for second in VALID_SPLITS[index + 1 :]:
            overlap = names_by_split[first] & names_by_split[second]
            if overlap:
                raise ValueError(
                    f"classifier crop appears in both {first} and {second}: {sorted(overlap)[:3]}"
                )

    missing_from_test = tuple(
        class_name for class_name, count in counts_by_split["test"].items() if count == 0
    )
    return DatasetSummary(
        counts_by_split=counts_by_split,
        classes_missing_from_test=missing_from_test,
    )


def balanced_class_weights(summary: DatasetSummary) -> tuple[float, ...]:
    """Return inverse-frequency weights whose mean is one."""
    counts = summary.counts_by_split["train"]
    if any(counts[name] <= 0 for name in EXPECTED_CLASSES):
        raise ValueError("every classifier class needs at least one training crop")
    total = sum(counts.values())
    class_count = len(EXPECTED_CLASSES)
    return tuple(total / (class_count * counts[name]) for name in EXPECTED_CLASSES)


def effective_epochs(config: TrainingConfig) -> int:
    """Return one epoch for smoke runs, otherwise the configured duration."""
    config.validate()
    return 1 if config.smoke_test else config.epochs


def select_confidence_threshold(
    samples: Sequence[tuple[float, bool]],
) -> ConfidenceCalibration:
    """Choose a validation-only threshold balancing correct coverage and rejection.

    Treating a correct accepted answer as a true positive, an incorrect accepted
    answer as a false positive, and a correct abstention as a false negative gives a
    reproducible F1 objective. This prevents the trivial but useless solution of
    abstaining on every crop. Ties prefer higher coverage and then the stricter
    threshold.
    """
    if not samples:
        raise ValueError("confidence calibration needs at least one validation sample")
    normalised: list[tuple[float, bool]] = []
    for confidence, correct in samples:
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(float(confidence))
            or not 0.0 <= confidence <= 1.0
        ):
            raise ValueError("calibration confidences must be finite and within [0, 1]")
        if not isinstance(correct, bool):
            raise ValueError("calibration correctness labels must be bool values")
        normalised.append((float(confidence), correct))

    total_correct = sum(correct for _, correct in normalised)
    candidates = sorted({0.0, 1.0, *(confidence for confidence, _ in normalised)})
    best: ConfidenceCalibration | None = None
    best_key: tuple[float, float, float] | None = None
    for threshold in candidates:
        accepted_samples = [sample for sample in normalised if sample[0] >= threshold]
        accepted = len(accepted_samples)
        accepted_correct = sum(correct for _, correct in accepted_samples)
        false_positives = accepted - accepted_correct
        false_negatives = total_correct - accepted_correct
        denominator = 2 * accepted_correct + false_positives + false_negatives
        correctness_f1 = 2 * accepted_correct / denominator if denominator else 1.0
        accepted_accuracy = accepted_correct / accepted if accepted else None
        calibration = ConfidenceCalibration(
            threshold=threshold,
            samples=len(normalised),
            accepted=accepted,
            accepted_correct=accepted_correct,
            accepted_accuracy=accepted_accuracy,
            coverage=accepted / len(normalised),
            correctness_f1=correctness_f1,
        )
        key = (correctness_f1, calibration.coverage, threshold)
        if best_key is None or key > best_key:
            best = calibration
            best_key = key

    if best is None:
        raise RuntimeError("confidence threshold calibration failed")
    return best


def _load_runtime() -> tuple[Any, Any, Any, Any]:
    """Import training-only libraries lazily so normal project use stays lightweight."""
    try:
        import torch
        from torch.utils.data import DataLoader
        from torchvision import datasets, transforms
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    except ImportError as error:
        raise RuntimeError(
            "speed-classifier dependencies are missing; install with "
            'pip install -e ".[dev,sign-training]"'
        ) from error
    model_api = (MobileNet_V3_Small_Weights, mobilenet_v3_small)
    data_api = (DataLoader, datasets, transforms)
    return torch, model_api, data_api, torch.nn


def _select_device(torch: Any, requested: str) -> Any:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    selected = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    if selected == "auto":
        selected = "cpu"
    return torch.device(selected)


def _seed_everything(torch: Any, seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _build_model(torch: Any, model_api: tuple[Any, Any], config: TrainingConfig) -> Any:
    weights_type, constructor = model_api
    weights = weights_type.DEFAULT if config.pretrained else None
    model = constructor(weights=weights)
    if config.freeze_backbone:
        for parameter in model.features.parameters():
            parameter.requires_grad = False
    input_features = model.classifier[-1].in_features
    model.classifier[-1] = torch.nn.Linear(input_features, len(EXPECTED_CLASSES))
    return model


def _transforms(transforms: Any, image_size: int) -> tuple[Any, Any]:
    normalise = transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.RandomAffine(degrees=4, translate=(0.04, 0.04), scale=(0.95, 1.05)),
            transforms.ToTensor(),
            normalise,
        ]
    )
    evaluation_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalise,
        ]
    )
    return train_transform, evaluation_transform


def _data_loaders(
    torch: Any,
    data_api: tuple[Any, Any, Any],
    config: TrainingConfig,
    device: Any,
) -> dict[str, Any]:
    data_loader, datasets, transforms = data_api
    train_transform, evaluation_transform = _transforms(transforms, config.image_size)
    generator = torch.Generator().manual_seed(config.seed)
    loaders: dict[str, Any] = {}
    for split in VALID_SPLITS:
        transform = train_transform if split == "train" else evaluation_transform
        dataset = datasets.ImageFolder(
            config.dataset / split,
            transform=transform,
            allow_empty=True,
        )
        if tuple(dataset.classes) != EXPECTED_CLASSES:
            raise ValueError(
                f"{split} class directories must be exactly {EXPECTED_CLASSES}, "
                f"got {tuple(dataset.classes)}"
            )
        loaders[split] = data_loader(
            dataset,
            batch_size=min(config.batch_size, max(1, len(dataset))),
            shuffle=split == "train",
            num_workers=config.workers,
            pin_memory=device.type == "cuda",
            generator=generator if split == "train" else None,
        )
    return loaders


def _run_epoch(
    torch: Any,
    model: Any,
    loader: Any,
    criterion: Any,
    device: Any,
    *,
    optimizer: Any | None,
    collect_confidence_samples: bool = False,
) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    loss_total = 0.0
    seen = 0
    correct = 0
    true_counts = [0] * len(EXPECTED_CLASSES)
    true_positives = [0] * len(EXPECTED_CLASSES)
    confidence_samples: list[tuple[float, bool]] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
        if collect_confidence_samples:
            confidences, predictions = torch.softmax(logits.detach(), dim=1).max(dim=1)
            confidence_samples.extend(
                zip(
                    (float(value) for value in confidences.cpu()),
                    (bool(value) for value in (predictions == targets).cpu()),
                    strict=True,
                )
            )
        else:
            predictions = logits.argmax(dim=1)
        batch_size = targets.numel()
        loss_total += float(loss.detach()) * batch_size
        seen += batch_size
        correct += int((predictions == targets).sum())
        for class_index in range(len(EXPECTED_CLASSES)):
            class_mask = targets == class_index
            true_counts[class_index] += int(class_mask.sum())
            true_positives[class_index] += int(((predictions == class_index) & class_mask).sum())

    recalls = [
        true_positives[index] / count if count else None for index, count in enumerate(true_counts)
    ]
    available_recalls = [value for value in recalls if value is not None]
    metrics = {
        "loss": loss_total / seen if seen else None,
        "accuracy": correct / seen if seen else None,
        "macro_recall": sum(available_recalls) / len(available_recalls)
        if available_recalls
        else None,
        "recall_by_class": dict(zip(EXPECTED_CLASSES, recalls, strict=True)),
        "samples": seen,
    }
    if collect_confidence_samples:
        metrics["_confidence_samples"] = confidence_samples
    return metrics


def train(
    config: TrainingConfig,
    *,
    runtime_loader: Callable[[], tuple[Any, Any, Any, Any]] = _load_runtime,
) -> tuple[DatasetSummary, dict[str, Any]]:
    """Validate data, train the classification head and save the best checkpoint."""
    config.validate()
    summary = validate_dataset(config.dataset)
    torch, model_api, data_api, nn = runtime_loader()
    _seed_everything(torch, config.seed)
    config.project.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str((config.project / "model_cache").resolve()))
    device = _select_device(torch, config.device)
    model = _build_model(torch, model_api, config).to(device)
    loaders = _data_loaders(torch, data_api, config, device)
    weights = torch.tensor(balanced_class_weights(summary), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    if config.smoke_test:
        temporary = tempfile.TemporaryDirectory(prefix="classifier_smoke_", dir=config.project)
        output = Path(temporary.name)
    else:
        temporary = None
        output = config.project / config.name
        if output.exists() and any(output.iterdir()):
            raise ValueError(f"training output directory must be empty: {output}")
        output.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_recall = -1.0
    best_epoch = 0
    best_calibration: ConfidenceCalibration | None = None
    stale_epochs = 0
    try:
        for epoch in range(1, effective_epochs(config) + 1):
            train_metrics = _run_epoch(
                torch,
                model,
                loaders["train"],
                criterion,
                device,
                optimizer=optimizer,
            )
            val_metrics = _run_epoch(
                torch,
                model,
                loaders["val"],
                criterion,
                device,
                optimizer=None,
                collect_confidence_samples=True,
            )
            confidence_samples = val_metrics.pop("_confidence_samples")
            calibration = select_confidence_threshold(confidence_samples)
            val_metrics["confidence_threshold"] = calibration.threshold
            val_metrics["threshold_coverage"] = calibration.coverage
            val_metrics["threshold_accepted_accuracy"] = calibration.accepted_accuracy
            record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
            history.append(record)
            score = float(val_metrics["macro_recall"] or 0.0)
            print(
                f"epoch {epoch:02d}: train_loss={train_metrics['loss']:.4f}, "
                f"val_loss={val_metrics['loss']:.4f}, val_macro_recall={score:.3f}"
            )
            if score > best_recall:
                best_recall = score
                best_epoch = epoch
                best_calibration = calibration
                stale_epochs = 0
                if not config.smoke_test:
                    torch.save(
                        {
                            "model_state": model.state_dict(),
                            "classes": EXPECTED_CLASSES,
                            "config": serialise_training_config(config),
                            "epoch": epoch,
                            "val_metrics": val_metrics,
                            "confidence_threshold": calibration.threshold,
                            "confidence_calibration": asdict(calibration),
                        },
                        output / "best.pt",
                    )
            else:
                stale_epochs += 1
                if not config.smoke_test and stale_epochs >= config.patience:
                    print(f"early stopping after {epoch} epochs")
                    break

        if not config.smoke_test:
            (output / "metrics.json").write_text(
                json.dumps(
                    {
                        "classes": EXPECTED_CLASSES,
                        "best_epoch": best_epoch,
                        "best_val_macro_recall": best_recall,
                        "best_confidence_calibration": (
                            asdict(best_calibration) if best_calibration is not None else None
                        ),
                        "history": history,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
    finally:
        if temporary is not None:
            temporary.cleanup()

    return summary, {
        "best_epoch": best_epoch,
        "best_val_macro_recall": best_recall,
        "best_confidence_calibration": best_calibration,
        "history": history,
        "device": str(device),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=TrainingConfig.dataset)
    parser.add_argument("--project", type=Path, default=TrainingConfig.project)
    parser.add_argument("--name", default=TrainingConfig.name)
    parser.add_argument("--epochs", type=int, default=TrainingConfig.epochs)
    parser.add_argument("--image-size", type=int, default=TrainingConfig.image_size)
    parser.add_argument("--batch-size", type=int, default=TrainingConfig.batch_size)
    parser.add_argument("--workers", type=int, default=TrainingConfig.workers)
    parser.add_argument("--learning-rate", type=float, default=TrainingConfig.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=TrainingConfig.weight_decay)
    parser.add_argument("--seed", type=int, default=TrainingConfig.seed)
    parser.add_argument("--patience", type=int, default=TrainingConfig.patience)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--unfreeze-backbone", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def main() -> None:
    """Parse arguments, train and report incomplete held-out coverage."""
    args = _parser().parse_args()
    config = TrainingConfig(
        dataset=args.dataset,
        project=args.project,
        name=args.name,
        epochs=args.epochs,
        image_size=args.image_size,
        batch_size=args.batch_size,
        workers=args.workers,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        patience=args.patience,
        device=args.device,
        pretrained=not args.no_pretrained,
        freeze_backbone=not args.unfreeze_backbone,
        smoke_test=args.smoke_test,
    )
    try:
        summary, result = train(config)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error

    for split in VALID_SPLITS:
        counts = summary.counts_by_split[split]
        print(f"{split}: " + ", ".join(f"{name}={counts[name]}" for name in EXPECTED_CLASSES))
    if summary.classes_missing_from_test:
        missing = ", ".join(summary.classes_missing_from_test)
        print(f"warning: held-out test crops are still missing for: {missing}")
    print(
        f"best validation macro recall: {result['best_val_macro_recall']:.3f} "
        f"at epoch {result['best_epoch']} on {result['device']}"
    )
    calibration = result["best_confidence_calibration"]
    if calibration is not None:
        accepted_accuracy = (
            "n/a"
            if calibration.accepted_accuracy is None
            else f"{calibration.accepted_accuracy:.3f}"
        )
        print(
            f"validation confidence threshold: {calibration.threshold:.3f} "
            f"({calibration.accepted}/{calibration.samples} accepted, "
            f"accepted accuracy={accepted_accuracy})"
        )


if __name__ == "__main__":
    main()

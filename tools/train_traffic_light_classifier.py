"""Train Member C's red/amber/green crop classifier on avnav_det_v1.

Only the existing recording-level train and validation splits are used here.
The held-out test split is deliberately not loaded or scored during training.
Generated checkpoints and metrics stay under the git-ignored ``runs/`` tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

CLASSES = ("amber", "green", "red")  # torchvision ImageFolder alphabetical order


@dataclass(frozen=True)
class Config:
    dataset: Path = Path("runs/traffic_light/avnav_det_v1_crops")
    output: Path = Path("runs/traffic_light/mobilenet_v3_small_lights_v1")
    epochs: int = 20
    patience: int = 5
    image_size: int = 96
    batch_size: int = 64
    workers: int = 0
    learning_rate: float = 1e-3
    seed: int = 5308
    device: str = "cuda"
    pretrained: bool = True
    smoke_test: bool = False

    def validate(self) -> None:
        if any(
            value <= 0 for value in (self.epochs, self.patience, self.image_size, self.batch_size)
        ):
            raise ValueError("epochs, patience, image_size, and batch_size must be positive")
        if self.workers < 0 or self.learning_rate <= 0 or self.device not in {"cuda", "cpu"}:
            raise ValueError("invalid workers, learning_rate, or device")
        if self.output.exists() and any(self.output.iterdir()):
            raise FileExistsError(f"training output must be empty: {self.output}")


def validate_crops(dataset: Path) -> dict[str, dict[str, int]]:
    """Check crop counts and recording ownership against the export manifest."""
    manifest_path = dataset / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("split_unit") != "recording" or set(manifest.get("classes", ())) != set(
        CLASSES
    ):
        raise ValueError("manifest must use recording splits and red/amber/green classes")
    recordings = manifest.get("recordings_by_split", {})
    train_recordings = set(recordings.get("train", ()))
    val_recordings = set(recordings.get("val", ()))
    test_recordings = set(recordings.get("test", ()))
    if (
        train_recordings & val_recordings
        or train_recordings & test_recordings
        or val_recordings & test_recordings
    ):
        raise ValueError("recording appears in more than one split")

    counts: dict[str, dict[str, int]] = {}
    for split in ("train", "val"):
        counts[split] = {}
        for state in CLASSES:
            directory = dataset / split / state
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            actual = len(list(directory.glob("*.png")))
            expected = int(manifest["counts_by_split"][split].get(state, 0))
            if actual != expected or actual == 0:
                raise ValueError(f"{split}/{state}: {actual} files, expected {expected}")
            counts[split][state] = actual
    return counts


def _metrics(confusion: list[list[int]]) -> dict[str, object]:
    total = sum(sum(row) for row in confusion)
    correct = sum(confusion[index][index] for index in range(len(CLASSES)))
    precision: dict[str, float | None] = {}
    recall: dict[str, float | None] = {}
    for index, state in enumerate(CLASSES):
        actual = sum(confusion[index])
        predicted = sum(row[index] for row in confusion)
        recall[state] = confusion[index][index] / actual if actual else None
        precision[state] = confusion[index][index] / predicted if predicted else None
    valid_recalls = [value for value in recall.values() if value is not None]
    return {
        "accuracy": correct / total if total else None,
        "macro_recall": sum(valid_recalls) / len(valid_recalls) if valid_recalls else None,
        "precision": precision,
        "recall": recall,
        "confusion": confusion,
        "samples": total,
    }


def train(config: Config) -> dict[str, object]:
    """Fine-tune the classification head and select by validation macro recall."""
    config.validate()
    counts = validate_crops(config.dataset)
    import torch
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(config.device)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    config.output.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str((config.output.parent / "model_cache").resolve()))

    normalise = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    train_transform = transforms.Compose(
        [
            transforms.Resize((config.image_size, config.image_size)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.RandomAffine(degrees=3, translate=(0.03, 0.03)),
            transforms.ToTensor(),
            normalise,
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((config.image_size, config.image_size)),
            transforms.ToTensor(),
            normalise,
        ]
    )
    datasets_by_split = {
        "train": datasets.ImageFolder(config.dataset / "train", transform=train_transform),
        "val": datasets.ImageFolder(config.dataset / "val", transform=val_transform),
    }
    for split, dataset in datasets_by_split.items():
        if tuple(dataset.classes) != CLASSES:
            raise ValueError(f"{split} class order must be {CLASSES}, got {dataset.classes}")
    if config.smoke_test:
        for split, dataset in datasets_by_split.items():
            per_class = 32 if split == "train" else 12
            indices = [
                index
                for class_index in range(len(CLASSES))
                for index in [
                    item
                    for item, (_, target) in enumerate(dataset.samples)
                    if target == class_index
                ][:per_class]
            ]
            datasets_by_split[split] = Subset(dataset, indices)
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=split == "train",
            num_workers=config.workers,
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(config.seed) if split == "train" else None,
        )
        for split, dataset in datasets_by_split.items()
    }

    weights = MobileNet_V3_Small_Weights.DEFAULT if config.pretrained else None
    model = mobilenet_v3_small(weights=weights)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    model.to(device)
    class_weights = torch.tensor(
        [
            sum(counts["train"].values()) / (len(CLASSES) * counts["train"][state])
            for state in CLASSES
        ],
        device=device,
        dtype=torch.float32,
    )
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=config.learning_rate)

    history: list[dict[str, object]] = []
    best_score = -1.0
    best_epoch = 0
    stale = 0
    for epoch in range(1, (1 if config.smoke_test else config.epochs) + 1):
        epoch_results: dict[str, object] = {"epoch": epoch}
        for split in ("train", "val"):
            is_training = split == "train"
            model.train(is_training)
            confusion = [[0 for _ in CLASSES] for _ in CLASSES]
            loss_sum = 0.0
            for images, targets in loaders[split]:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                if is_training:
                    optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(is_training):
                    logits = model(images)
                    loss = criterion(logits, targets)
                    if is_training:
                        loss.backward()
                        optimizer.step()
                predictions = logits.argmax(dim=1)
                loss_sum += float(loss.detach()) * targets.numel()
                for true, predicted in zip(targets.tolist(), predictions.tolist(), strict=True):
                    confusion[true][predicted] += 1
            metrics = _metrics(confusion)
            metrics["loss"] = loss_sum / metrics["samples"]
            epoch_results[split] = metrics
        history.append(epoch_results)
        val_metrics = epoch_results["val"]
        score = float(val_metrics["macro_recall"])
        print(
            f"epoch {epoch:02d}: train_loss={epoch_results['train']['loss']:.4f}, "
            f"val_loss={val_metrics['loss']:.4f}, val_macro_recall={score:.3f}",
            flush=True,
        )
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            if not config.smoke_test:
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "classes": CLASSES,
                        "image_size": config.image_size,
                        "epoch": epoch,
                        "val_metrics": val_metrics,
                        "source_manifest_sha256": hashlib.sha256(
                            (config.dataset / "manifest.json").read_bytes()
                        ).hexdigest(),
                    },
                    config.output / "best.pt",
                )
        else:
            stale += 1
        if stale >= config.patience:
            break

    report: dict[str, object] = {
        "config": {**asdict(config), "dataset": str(config.dataset), "output": str(config.output)},
        "counts": counts,
        "best_epoch": best_epoch,
        "best_val_macro_recall": best_score,
        "history": history,
        "test_evaluated": False,
    }
    (config.output / "training_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Config.dataset)
    parser.add_argument("--output", type=Path, default=Config.output)
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--patience", type=int, default=Config.patience)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=Config.device)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    config = Config(
        dataset=args.dataset,
        output=args.output,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        device=args.device,
        smoke_test=args.smoke_test,
        pretrained=not args.no_pretrained,
    )
    report = train(config)
    print(f"best validation macro recall: {report['best_val_macro_recall']:.3f}")


if __name__ == "__main__":
    main()

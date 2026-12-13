"""Tests for the reproducible Member C YOLOv8n training boundary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.train_sign_detector import (
    EXPECTED_CLASSES,
    TrainingConfig,
    train,
    training_arguments,
    validate_dataset,
)


def _dataset(root: Path, *, classes: tuple[str, ...] = EXPECTED_CLASSES) -> Path:
    dataset = root / "sign_yolo"
    recordings = []
    for split in ("train", "val", "test"):
        (dataset / "images" / split).mkdir(parents=True)
        (dataset / "labels" / split).mkdir(parents=True)
        (dataset / "images" / split / f"{split}_drive__000000.png").write_bytes(b"image")
        (dataset / "labels" / split / f"{split}_drive__000000.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n",
            encoding="utf-8",
        )
        recordings.append(
            {
                "name": f"{split}_drive",
                "split": split,
                "labels": {name: int(name == "stop") for name in classes},
            }
        )
    (dataset / "dataset.yaml").write_text("path: .\n", encoding="utf-8")
    (dataset / "manifest.json").write_text(
        json.dumps(
            {
                "classes": list(classes),
                "split_unit": "recording",
                "recordings": recordings,
            }
        ),
        encoding="utf-8",
    )
    return dataset / "dataset.yaml"


def test_validate_dataset_confirms_split_sizes_and_reports_missing_test_classes(
    tmp_path: Path,
) -> None:
    summary = validate_dataset(_dataset(tmp_path))

    assert summary.images_by_split == {"train": 1, "val": 1, "test": 1}
    assert summary.labels_by_split == summary.images_by_split
    assert summary.classes_missing_from_test == ("speed_limit",)


def test_validate_dataset_requires_the_declared_class_order(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, classes=("stop", "speed_limit_45"))

    with pytest.raises(ValueError, match="dataset classes must be exactly"):
        validate_dataset(dataset)


def test_validate_dataset_rejects_unpaired_images_and_labels(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    (dataset.parent / "labels" / "val" / "val_drive__000000.txt").unlink()

    with pytest.raises(ValueError, match="val image/label stems differ"):
        validate_dataset(dataset)


def test_training_arguments_are_reproducible_and_keep_the_source_aspect_ratio(
    tmp_path: Path,
) -> None:
    config = TrainingConfig(
        dataset=tmp_path / "dataset.yaml",
        project=tmp_path / "runs",
        device="cpu",
    )

    arguments = training_arguments(config)

    assert arguments["seed"] == 5308
    assert arguments["deterministic"] is True
    assert arguments["amp"] is False
    assert arguments["rect"] is True
    assert arguments["pretrained"] is True
    assert arguments["device"] == "cpu"
    assert arguments["epochs"] == 100
    assert arguments["patience"] == 20
    assert arguments["optimizer"] == "auto"
    assert arguments["val"] is True
    assert "mosaic" not in arguments


def test_small_target_augmentation_enables_mosaic_without_touching_evaluation(
    tmp_path: Path,
) -> None:
    arguments = training_arguments(
        TrainingConfig(
            dataset=tmp_path / "dataset.yaml",
            small_target_augmentation=True,
        )
    )

    assert arguments["rect"] is False
    assert arguments["mosaic"] == pytest.approx(1.0)
    assert arguments["scale"] == pytest.approx(0.5)
    assert arguments["close_mosaic"] == 10
    assert arguments["val"] is True


def test_fixed_learning_rate_requires_and_reaches_a_fixed_optimizer(tmp_path: Path) -> None:
    config = TrainingConfig(
        dataset=tmp_path / "dataset.yaml",
        optimizer="AdamW",
        learning_rate=0.0002,
    )

    arguments = training_arguments(config)

    assert arguments["optimizer"] == "AdamW"
    assert arguments["lr0"] == pytest.approx(0.0002)


def test_learning_rate_is_not_silently_ignored_by_auto_optimizer(tmp_path: Path) -> None:
    config = TrainingConfig(dataset=tmp_path / "dataset.yaml", learning_rate=0.0002)

    with pytest.raises(ValueError, match="non-auto optimizer"):
        training_arguments(config)


def test_smoke_test_is_short_and_does_not_save_an_artifact(tmp_path: Path) -> None:
    arguments = training_arguments(
        TrainingConfig(
            dataset=tmp_path / "dataset.yaml",
            project=tmp_path / "runs",
            smoke_test=True,
        )
    )

    assert arguments["epochs"] == 1
    assert arguments["fraction"] == pytest.approx(0.02)
    assert arguments["batch"] == 2
    assert arguments["workers"] == 0
    assert arguments["save"] is False
    assert arguments["plots"] is False
    assert arguments["val"] is False


def test_small_target_smoke_test_keeps_mosaic_enabled(tmp_path: Path) -> None:
    arguments = training_arguments(
        TrainingConfig(
            dataset=tmp_path / "dataset.yaml",
            small_target_augmentation=True,
            smoke_test=True,
        )
    )

    assert arguments["epochs"] == 1
    assert arguments["rect"] is False
    assert arguments["mosaic"] == pytest.approx(1.0)
    assert arguments["close_mosaic"] == 0


def test_train_uses_a_lazy_model_factory_after_dataset_validation(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    calls: dict[str, object] = {}

    class FakeModel:
        def train(self, **kwargs: object) -> str:
            calls["arguments"] = kwargs
            return "trained"

    def factory(model: str) -> FakeModel:
        calls["model"] = model
        return FakeModel()

    summary, result = train(
        TrainingConfig(dataset=dataset, project=tmp_path / "runs", smoke_test=True),
        model_factory=factory,
    )

    assert calls["model"] == "yolov8n.pt"
    assert isinstance(calls["arguments"], dict)
    smoke_project = Path(calls["arguments"]["project"])
    assert smoke_project.parent == (tmp_path / "runs").resolve()
    assert not smoke_project.exists()
    assert summary.images_by_split["train"] == 1
    assert result == "trained"

"""Tests for the two-stage recogniser's numeric classifier training boundary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.train_speed_limit_classifier import (
    EXPECTED_CLASSES,
    DatasetSummary,
    TrainingConfig,
    balanced_class_weights,
    effective_epochs,
    select_confidence_threshold,
    serialise_training_config,
    validate_dataset,
)


def _dataset(
    root: Path,
    *,
    counts: dict[str, dict[str, int]] | None = None,
) -> Path:
    dataset = root / "sign_recognition" / "speed_classifier"
    requested = counts or {
        "train": {"45": 6, "55": 2, "65": 2},
        "val": {"45": 1, "55": 1, "65": 1},
        "test": {"45": 2, "55": 0, "65": 0},
    }
    recordings = []
    for split in ("train", "val", "test"):
        recording_counts: dict[str, int] = {}
        for class_name in EXPECTED_CLASSES:
            directory = dataset / split / class_name
            directory.mkdir(parents=True)
            count = requested[split][class_name]
            recording_counts[class_name] = count
            for index in range(count):
                (directory / f"{split}_drive__{class_name}__{index:02d}.png").write_bytes(b"image")
        recordings.append(
            {
                "name": f"{split}_drive",
                "split": split,
                "classifier_crops": recording_counts,
            }
        )
    (dataset.parent / "manifest.json").write_text(
        json.dumps(
            {
                "speed_classifier_classes": list(EXPECTED_CLASSES),
                "split_unit": "recording",
                "recordings": recordings,
            }
        ),
        encoding="utf-8",
    )
    return dataset


def test_validate_dataset_reports_counts_and_missing_test_classes(tmp_path: Path) -> None:
    summary = validate_dataset(_dataset(tmp_path))

    assert summary.counts_by_split["train"] == {"45": 6, "55": 2, "65": 2}
    assert summary.counts_by_split["val"] == {"45": 1, "55": 1, "65": 1}
    assert summary.counts_by_split["test"] == {"45": 2, "55": 0, "65": 0}
    assert summary.classes_missing_from_test == ("55", "65")


def test_validate_dataset_requires_every_training_and_validation_class(tmp_path: Path) -> None:
    counts = {
        "train": {"45": 2, "55": 0, "65": 2},
        "val": {"45": 1, "55": 1, "65": 1},
        "test": {"45": 1, "55": 0, "65": 0},
    }

    with pytest.raises(ValueError, match="train is missing classifier classes: 55"):
        validate_dataset(_dataset(tmp_path, counts=counts))


def test_validate_dataset_rejects_file_counts_that_disagree_with_manifest(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path)
    (dataset / "train" / "45" / "unexpected.png").write_bytes(b"image")

    with pytest.raises(ValueError, match="train crop counts disagree with manifest"):
        validate_dataset(dataset)


def test_balanced_class_weights_compensate_for_the_large_class(tmp_path: Path) -> None:
    summary = validate_dataset(_dataset(tmp_path))

    assert balanced_class_weights(summary) == pytest.approx((10 / 18, 10 / 6, 10 / 6))


def test_balanced_class_weights_reject_an_empty_training_class() -> None:
    summary = DatasetSummary(
        counts_by_split={
            "train": {"45": 1, "55": 0, "65": 1},
            "val": {"45": 1, "55": 1, "65": 1},
            "test": {"45": 1, "55": 1, "65": 1},
        },
        classes_missing_from_test=(),
    )

    with pytest.raises(ValueError, match="every classifier class"):
        balanced_class_weights(summary)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("epochs", 0),
        ("image_size", 0),
        ("batch_size", 0),
        ("workers", -1),
        ("learning_rate", 0.0),
        ("weight_decay", -0.1),
        ("patience", 0),
        ("device", "mps"),
    ],
)
def test_training_config_rejects_invalid_values(field: str, value: object) -> None:
    values = {field: value}

    with pytest.raises(ValueError):
        TrainingConfig(**values).validate()  # type: ignore[arg-type]


def test_smoke_test_uses_one_epoch_without_changing_the_requested_duration() -> None:
    config = TrainingConfig(epochs=30, smoke_test=True)

    assert effective_epochs(config) == 1
    assert config.epochs == 30


def test_checkpoint_config_serialises_paths_as_plain_strings(tmp_path: Path) -> None:
    config = TrainingConfig(dataset=tmp_path / "data", project=tmp_path / "runs")

    saved = serialise_training_config(config)

    assert saved["dataset"] == str(config.dataset)
    assert saved["project"] == str(config.project)
    assert all(not isinstance(value, Path) for value in saved.values())


def test_confidence_threshold_rejects_low_confidence_validation_error() -> None:
    calibration = select_confidence_threshold(
        [
            (0.95, True),
            (0.80, True),
            (0.40, False),
        ]
    )

    assert calibration.threshold == pytest.approx(0.80)
    assert calibration.accepted == 2
    assert calibration.accepted_correct == 2
    assert calibration.accepted_accuracy == pytest.approx(1.0)
    assert calibration.coverage == pytest.approx(2 / 3)
    assert calibration.correctness_f1 == pytest.approx(1.0)


@pytest.mark.parametrize(
    "samples",
    [[], [(float("nan"), True)], [(0.8, 1)]],
)
def test_confidence_calibration_rejects_invalid_samples(samples) -> None:
    with pytest.raises(ValueError, match="calibration"):
        select_confidence_threshold(samples)

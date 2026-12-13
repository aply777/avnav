"""Unit checks for the traffic-light classifier's split and metric guards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.train_traffic_light_classifier import _metrics, validate_crops


def _dataset(root: Path, *, leaked: bool = False) -> None:
    counts = {}
    for split in ("train", "val"):
        counts[split] = {}
        for state in ("amber", "green", "red"):
            directory = root / split / state
            directory.mkdir(parents=True)
            (directory / f"{split}_{state}.png").write_bytes(b"sample")
            counts[split][state] = 1
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "split_unit": "recording",
                "classes": ["red", "amber", "green"],
                "counts_by_split": counts,
                "recordings_by_split": {
                    "train": ["shared" if leaked else "train_a"],
                    "val": ["shared" if leaked else "val_b"],
                    "test": ["test_c"],
                },
            }
        ),
        encoding="utf-8",
    )


def test_validates_counts_without_loading_test_images(tmp_path: Path) -> None:
    _dataset(tmp_path)
    assert validate_crops(tmp_path) == {
        "train": {"amber": 1, "green": 1, "red": 1},
        "val": {"amber": 1, "green": 1, "red": 1},
    }


def test_rejects_recording_leakage(tmp_path: Path) -> None:
    _dataset(tmp_path, leaked=True)
    with pytest.raises(ValueError, match="more than one split"):
        validate_crops(tmp_path)


def test_metrics_report_precision_recall_and_confusion() -> None:
    confusion = [[2, 1, 0], [0, 3, 0], [1, 0, 1]]
    metrics = _metrics(confusion)
    assert metrics["samples"] == 8
    assert metrics["accuracy"] == 0.75
    assert metrics["recall"]["amber"] == pytest.approx(2 / 3)
    assert metrics["precision"]["red"] == 1.0
    assert metrics["confusion"] == confusion

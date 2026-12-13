"""Tests for the held-out YOLO traffic-sign detector evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.evaluate_sign_detector import (
    EvaluationConfig,
    detector_report,
    evaluate,
    evaluation_arguments,
)
from tools.train_sign_detector import DatasetSummary


class _BoxMetrics:
    mp = 0.9
    mr = 0.7
    map50 = 0.8
    map = 0.6

    def class_result(self, index: int) -> tuple[float, float, float, float]:
        return ((0.95, 0.8, 0.9, 0.7), (0.85, 0.6, 0.7, 0.5))[index]


class _Metrics:
    box = _BoxMetrics()
    names = {0: "stop", 1: "speed_limit"}
    nt_per_class = (5, 7)


def _dataset(root: Path) -> Path:
    dataset = root / "signs"
    recordings = []
    for split in ("train", "val", "test"):
        (dataset / "images" / split).mkdir(parents=True)
        (dataset / "labels" / split).mkdir(parents=True)
        (dataset / "images" / split / f"{split}.png").write_bytes(b"image")
        (dataset / "labels" / split / f"{split}.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
        )
        recordings.append(
            {
                "name": split,
                "split": split,
                "labels": {"stop": 1, "speed_limit": 1},
            }
        )
    (dataset / "dataset.yaml").write_text("path: .\n", encoding="utf-8")
    (dataset / "manifest.json").write_text(
        json.dumps(
            {
                "classes": ["stop", "speed_limit"],
                "split_unit": "recording",
                "recordings": recordings,
            }
        ),
        encoding="utf-8",
    )
    return dataset / "dataset.yaml"


def test_report_keeps_each_detector_class_visible(tmp_path: Path) -> None:
    summary = DatasetSummary(
        classes=("stop", "speed_limit"),
        images_by_split={"train": 1, "val": 1, "test": 12},
        labels_by_split={"train": 1, "val": 1, "test": 12},
        classes_missing_from_test=(),
    )
    weights = tmp_path / "best.pt"

    report = detector_report(_Metrics(), summary, weights)

    assert report["overall"]["map50"] == pytest.approx(0.8)
    assert report["per_class"]["stop"]["instances"] == 5
    assert report["per_class"]["stop"]["recall"] == pytest.approx(0.8)
    assert report["per_class"]["speed_limit"]["recall"] == pytest.approx(0.6)


def test_evaluation_arguments_force_the_held_out_split(tmp_path: Path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    config = EvaluationConfig(
        dataset=tmp_path / "dataset.yaml",
        weights=weights,
        project=tmp_path / "runs",
        device="cpu",
    )

    arguments = evaluation_arguments(config)

    assert arguments["split"] == "test"
    assert arguments["rect"] is True
    assert arguments["plots"] is True
    assert arguments["device"] == "cpu"
    assert Path(arguments["project"]).is_absolute()


def test_evaluate_validates_then_uses_the_lazy_model_factory(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    calls: dict[str, object] = {}

    class FakeModel:
        def val(self, **kwargs: object) -> _Metrics:
            calls["arguments"] = kwargs
            return _Metrics()

    def factory(path: Path) -> FakeModel:
        calls["weights"] = path
        return FakeModel()

    report = evaluate(
        EvaluationConfig(dataset=dataset, weights=weights, project=tmp_path / "runs"),
        model_factory=factory,
    )

    assert calls["weights"] == weights
    assert calls["arguments"]["split"] == "test"
    assert report["test_images"] == 1
    assert report["per_class"]["speed_limit"]["instances"] == 7

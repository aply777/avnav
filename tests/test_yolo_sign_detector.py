"""Unit tests for Member C's optional YOLO sign-localisation boundary."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from avnav.core.common import SignClass
from avnav.core.perception.yolo_sign_detector import YoloSignDetector


class _FakeModel:
    def __init__(self, result: object) -> None:
        self.result = result
        self.arguments: dict[str, object] = {}

    def predict(self, **kwargs: object) -> list[object]:
        self.arguments = kwargs
        return [self.result]


def _result() -> object:
    boxes = SimpleNamespace(
        xyxy=np.array(
            [
                [5.0, 10.0, 25.0, 40.0],
                [30.0, 15.0, 60.0, 55.0],
                [20.0, 20.0, 20.0, 30.0],
                [1.0, 1.0, 4.0, 4.0],
                [-5.0, 10.0, 25.0, 40.0],
            ],
            dtype=np.float32,
        ),
        conf=np.array([0.9, 0.8, 0.95, 0.99, 0.85], dtype=np.float32),
        cls=np.array([0, 1, 0, 2, 0], dtype=np.float32),
    )
    return SimpleNamespace(boxes=boxes, names={0: "stop", 1: "speed_limit", 2: "car"})


def test_detector_translates_known_classes_and_clips_boxes(tmp_path: Path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"local checkpoint")
    model = _FakeModel(_result())
    detector = YoloSignDetector(weights, model_factory=lambda _: model)
    rgb = np.zeros((60, 64, 3), dtype=np.uint8)
    rgb[:, :, 0] = 10
    rgb[:, :, 2] = 30

    detections = detector.detect(rgb)

    assert [item.cls for item in detections] == [SignClass.STOP, SignClass.SPEED_LIMIT]
    assert detections[0].bbox == pytest.approx((5.0, 10.0, 25.0, 40.0))
    assert detections[1].bbox == pytest.approx((30.0, 15.0, 60.0, 55.0))
    assert model.arguments["conf"] == pytest.approx(0.25)
    assert model.arguments["iou"] == pytest.approx(0.5)
    assert "device" not in model.arguments
    submitted = model.arguments["source"]
    assert isinstance(submitted, np.ndarray)
    assert submitted[0, 0].tolist() == [30, 0, 10]


def test_detector_loads_the_model_only_once(tmp_path: Path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"local checkpoint")
    calls: list[Path] = []
    model = _FakeModel(_result())
    detector = YoloSignDetector(
        weights,
        model_factory=lambda path: calls.append(path) or model,
    )
    image = np.zeros((60, 64, 3), dtype=np.uint8)

    detector.detect(image)
    detector.detect(image)

    assert calls == [weights]


def test_missing_checkpoint_is_reported_before_model_import(tmp_path: Path) -> None:
    called = False

    def factory(_: Path) -> object:
        nonlocal called
        called = True
        return _FakeModel(_result())

    detector = YoloSignDetector(tmp_path / "missing.pt", model_factory=factory)

    with pytest.raises(FileNotFoundError, match="weights not found"):
        detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
    assert called is False


@pytest.mark.parametrize("value", [0.0, -0.1, 1.1, float("nan"), float("inf")])
def test_invalid_confidence_is_rejected(value: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        YoloSignDetector("best.pt", confidence=value)


def test_malformed_model_result_is_rejected(tmp_path: Path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"local checkpoint")
    result = SimpleNamespace(
        boxes=SimpleNamespace(
            xyxy=np.zeros((2, 5), dtype=np.float32),
            conf=np.ones(2, dtype=np.float32),
            cls=np.zeros(2, dtype=np.float32),
        ),
        names={0: "stop"},
    )
    detector = YoloSignDetector(weights, model_factory=lambda _: _FakeModel(result))

    with pytest.raises(RuntimeError, match="malformed"):
        detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))

"""Tests for the numeric speed-limit classifier's held-out evaluation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from avnav.core.perception.speed_limit_classifier import SpeedLimitPrediction
from tools.evaluate_speed_limit_classifier import (
    calibrate_on_validation_split,
    evaluate_speed_limit_classifier,
)


class _PixelClassifier:
    """Choose a result from the first RGB channel of a synthetic crop."""

    def predict(self, crop_rgb: np.ndarray) -> SpeedLimitPrediction:
        return SpeedLimitPrediction(int(crop_rgb[0, 0, 0]), 0.9)


class _EncodedClassifier:
    """Read the predicted value and confidence encoded into synthetic RGB pixels."""

    def predict(self, crop_rgb: np.ndarray) -> SpeedLimitPrediction:
        return SpeedLimitPrediction(
            int(crop_rgb[0, 0, 0]),
            float(crop_rgb[0, 0, 1]) / 255.0,
        )


def _write_crop(directory: Path, name: str, size: int, predicted_value: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    # OpenCV writes BGR; set the red channel so the loaded RGB crop starts with value.
    pixels = np.zeros((size, size, 3), dtype=np.uint8)
    pixels[:, :, 2] = predicted_value
    assert cv2.imwrite(str(directory / name), pixels)


def _write_encoded_crop(
    directory: Path,
    name: str,
    *,
    predicted_value: int,
    confidence_byte: int,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    pixels = np.zeros((20, 20, 3), dtype=np.uint8)
    pixels[:, :, 2] = predicted_value
    pixels[:, :, 1] = confidence_byte
    assert cv2.imwrite(str(directory / name), pixels)


def test_report_separates_raw_accuracy_from_size_gated_accuracy(tmp_path: Path) -> None:
    dataset = tmp_path / "classifier"
    _write_crop(dataset / "test" / "45", "large.png", 20, 45)
    _write_crop(dataset / "test" / "45", "small.png", 10, 55)
    _write_crop(dataset / "test" / "55", "large.png", 20, 55)
    _write_crop(dataset / "test" / "65", "large.png", 20, 45)

    report = evaluate_speed_limit_classifier(dataset, _PixelClassifier())

    assert report["per_class"]["45"]["raw_accuracy"] == pytest.approx(0.5)
    assert report["per_class"]["45"]["eligible_accuracy"] == pytest.approx(1.0)
    assert report["per_class"]["45"]["abstained_by_size_gate"] == 1
    assert report["overall"]["raw_accuracy"] == pytest.approx(0.5)
    assert report["overall"]["eligible_accuracy"] == pytest.approx(2 / 3)
    assert report["overall"]["accepted_accuracy"] == pytest.approx(2 / 3)
    assert report["overall"]["readability_coverage"] == pytest.approx(0.75)
    assert report["overall"]["coverage"] == pytest.approx(0.75)


def test_report_requires_all_three_nonempty_test_classes(tmp_path: Path) -> None:
    dataset = tmp_path / "classifier"
    _write_crop(dataset / "test" / "45", "sample.png", 20, 45)
    (dataset / "test" / "55").mkdir(parents=True)
    (dataset / "test" / "65").mkdir(parents=True)

    with pytest.raises(ValueError, match="has no crops: 55"):
        evaluate_speed_limit_classifier(dataset, _PixelClassifier())


def test_validation_calibration_rejects_low_confidence_error(tmp_path: Path) -> None:
    dataset = tmp_path / "classifier"
    _write_encoded_crop(
        dataset / "val" / "45",
        "correct.png",
        predicted_value=45,
        confidence_byte=242,
    )
    _write_encoded_crop(
        dataset / "val" / "55",
        "correct.png",
        predicted_value=55,
        confidence_byte=204,
    )
    _write_encoded_crop(
        dataset / "val" / "65",
        "wrong.png",
        predicted_value=45,
        confidence_byte=102,
    )

    calibration = calibrate_on_validation_split(dataset, _EncodedClassifier())

    assert calibration.threshold == pytest.approx(204 / 255)
    assert calibration.accepted == 2
    assert calibration.accepted_accuracy == pytest.approx(1.0)

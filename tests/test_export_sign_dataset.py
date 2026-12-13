"""Tests for the Member C recording-to-YOLO export boundary."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools.export_sign_dataset import crop_bbox, export_dataset, normalise_bbox


def _recording(root: Path, name: str, signs: list[dict]) -> Path:
    recording = root / name
    (recording / "rgb").mkdir(parents=True)
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    assert cv2.imwrite(str(recording / "rgb" / "000000.png"), image)
    (recording / "labels.json").write_text(
        json.dumps(
            {
                "image_size": [100, 50],
                "frames": [{"frame_id": 0, "signs": signs}],
            }
        ),
        encoding="utf-8",
    )
    return recording


def test_normalise_bbox_converts_xyxy_and_clamps_to_the_image() -> None:
    assert normalise_bbox((-10.0, 5.0, 60.0, 55.0), 100, 50) == pytest.approx((0.3, 0.55, 0.6, 0.9))


def test_crop_bbox_clamps_to_the_source_image() -> None:
    image = np.zeros((50, 100, 3), dtype=np.uint8)

    assert crop_bbox(image, (-10.0, 5.0, 60.0, 55.0)).shape == (45, 60, 3)


def test_export_separates_detection_from_numeric_classification_without_split_leakage(
    tmp_path: Path,
) -> None:
    train = _recording(
        tmp_path,
        "train_drive",
        [
            {"class": "stop", "bbox": [10.0, 10.0, 30.0, 30.0]},
            {"class": "speed_limit", "bbox": [50.0, 5.0, 70.0, 35.0]},
        ],
    )
    test = _recording(tmp_path, "test_drive", [])
    output = tmp_path / "dataset"

    manifest = export_dataset(
        [("train", train), ("test", test)],
        output,
        {"train_drive": 45},
    )

    labels = (output / "labels" / "train" / "train_drive__000000.txt").read_text(encoding="utf-8")
    assert labels.splitlines()[0].startswith("0 ")
    assert labels.splitlines()[1].startswith("1 ")
    assert (output / "images" / "test" / "test_drive__000000.png").is_file()
    assert manifest["split_unit"] == "recording"
    assert manifest["recordings"][0]["split"] == "train"
    assert manifest["recordings"][1]["split"] == "test"
    assert manifest["label_totals"]["stop"] == 1
    assert manifest["label_totals"]["speed_limit"] == 1
    assert manifest["classifier_crop_totals"] == {"45": 1, "55": 0, "65": 0}
    crop_path = output / "speed_classifier" / "train" / "45" / "train_drive__000000__sign01.png"
    crop = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
    assert crop is not None
    assert crop.shape == (30, 20, 3)
    assert not list((output / "speed_classifier" / "train" / "55").iterdir())
    dataset_config = (output / "dataset.yaml").read_text(encoding="utf-8")
    assert f'path: "{output.resolve().as_posix()}"' in dataset_config
    assert "0: stop" in dataset_config
    assert "1: speed_limit" in dataset_config


def test_speed_limit_recording_requires_an_explicit_numeric_value(tmp_path: Path) -> None:
    recording = _recording(
        tmp_path,
        "unclassified_speed",
        [{"class": "speed_limit", "bbox": [10.0, 10.0, 30.0, 30.0]}],
    )

    with pytest.raises(ValueError, match="has no declared --speed-limit-value"):
        export_dataset([("train", recording)], tmp_path / "dataset", {})


def test_same_recording_cannot_leak_into_two_splits(tmp_path: Path) -> None:
    recording = _recording(tmp_path, "one_drive", [])

    with pytest.raises(ValueError, match="assigned more than once"):
        export_dataset(
            [("train", recording), ("test", recording)],
            tmp_path / "dataset",
            {},
        )


def test_export_refuses_to_mix_with_existing_output(tmp_path: Path) -> None:
    recording = _recording(tmp_path, "one_drive", [])
    output = tmp_path / "dataset"
    output.mkdir()
    (output / "old.txt").write_text("stale", encoding="utf-8")

    with pytest.raises(ValueError, match="output directory must be empty"):
        export_dataset([("train", recording)], output, {})

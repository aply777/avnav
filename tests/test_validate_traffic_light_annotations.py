"""Checks for the traffic-light pilot's manual annotation contract."""

from __future__ import annotations

from copy import deepcopy

import pytest

from tools.validate_traffic_light_annotations import validate_annotations


@pytest.fixture
def pilot(tmp_path):
    rgb = tmp_path / "rgb"
    rgb.mkdir()
    for frame_id in (0, 1):
        (rgb / f"{frame_id:06d}.png").write_bytes(b"pilot image")
    return {
        "recording_id": "pilot_01",
        "image_size": [640, 320],
        "frames": [
            {
                "frame_id": 0,
                "timestamp_s": 0.0,
                "image_path": "rgb/000000.png",
                "lights": [
                    {
                        "bbox_xyxy": [100, 50, 116, 88],
                        "state": "red",
                        "relevance": "ego_route",
                        "visibility": "clear",
                        "label_source": "manual_visual",
                    }
                ],
            },
            {
                "frame_id": 1,
                "timestamp_s": 0.1,
                "image_path": "rgb/000001.png",
                "lights": [],
            },
        ],
    }


def test_counts_heads_and_explicit_negative_frames(pilot, tmp_path) -> None:
    counts = validate_annotations(pilot, tmp_path)
    assert counts["frames"] == 2
    assert counts["heads"] == 1
    assert counts["negative_frames"] == 1
    assert counts["state:red"] == 1
    assert counts["relevance:ego_route"] == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("state", "blue"),
        ("relevance", "unknown"),
        ("visibility", "invisible"),
        ("label_source", "model_prediction"),
        ("bbox_xyxy", [100, 50, 100, 88]),
        ("bbox_xyxy", [100, 50, 641, 88]),
    ],
)
def test_rejects_invalid_head_labels(pilot, tmp_path, field, value) -> None:
    data = deepcopy(pilot)
    data["frames"][0]["lights"][0][field] = value
    with pytest.raises(ValueError, match=field):
        validate_annotations(data, tmp_path)


def test_rejects_duplicate_frame_ids(pilot, tmp_path) -> None:
    pilot["frames"][1]["frame_id"] = 0
    with pytest.raises(ValueError, match="frame_id"):
        validate_annotations(pilot, tmp_path)


def test_rejects_out_of_order_frames_and_timestamps(pilot, tmp_path) -> None:
    out_of_order = deepcopy(pilot)
    out_of_order["frames"].reverse()
    with pytest.raises(ValueError, match="frame_id must increase"):
        validate_annotations(out_of_order, tmp_path)

    pilot["frames"][1]["timestamp_s"] = 0.0
    with pytest.raises(ValueError, match="timestamp_s must increase"):
        validate_annotations(pilot, tmp_path)


def test_rejects_missing_image_or_traversal(pilot, tmp_path) -> None:
    pilot["frames"][0]["image_path"] = "../missing.png"
    with pytest.raises(ValueError, match="image_path"):
        validate_annotations(pilot, tmp_path)


def test_rejects_reused_image_path(pilot, tmp_path) -> None:
    pilot["frames"][1]["image_path"] = "rgb/000000.png"
    with pytest.raises(ValueError, match="image_path must be unique"):
        validate_annotations(pilot, tmp_path)


def test_rejects_missing_negative_frame_list(pilot, tmp_path) -> None:
    del pilot["frames"][1]["lights"]
    with pytest.raises(ValueError, match="lights"):
        validate_annotations(pilot, tmp_path)

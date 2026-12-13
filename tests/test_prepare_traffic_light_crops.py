"""Check the traffic-light crop export without the large shared dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from tools.prepare_traffic_light_crops import prepare_crops


def _frame(
    root: Path,
    split: str,
    recording: str,
    objects: list[dict],
    dropped_instances: list[dict] | None = None,
) -> None:
    stem = f"{recording}_000001"
    image_dir = root / "images" / split
    meta_dir = root / "meta" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (32, 24), "black")
    image.save(image_dir / f"{stem}.png")
    (meta_dir / f"{stem}.json").write_text(
        json.dumps(
            {
                "recording": recording,
                "frame_id": 1,
                "timestamp_s": 0.1,
                "objects": objects,
                "dropped_instances": dropped_instances or [],
            }
        ),
        encoding="utf-8",
    )


def _light(state: str, box: list[int] | None = None) -> dict:
    return {
        "class_name": "traffic_light",
        "traffic_light_state": state,
        "visible_bbox": box or [2, 3, 8, 18],
        "distance_m": 15.0,
    }


def test_preserves_recording_splits_and_excludes_unknown_crop(tmp_path: Path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    _frame(source, "train", "train_a", [_light("red"), _light("amber"), _light("green")])
    _frame(source, "val", "val_b", [_light("unknown")])
    _frame(source, "test", "test_c", [_light("red")])

    manifest = prepare_crops(source, output)

    assert manifest["counts_by_split"] == {
        "train": {"red": 1, "amber": 1, "green": 1},
        "val": {"unknown": 1},
        "test": {"red": 1},
    }
    assert manifest["recordings_by_split"] == {
        "train": ["train_a"],
        "val": ["val_b"],
        "test": ["test_c"],
    }
    unknown = next(record for record in manifest["records"] if record["state"] == "unknown")
    assert unknown["crop_path"] is None
    red = output / "train/red/train_a_000001__000.png"
    assert Image.open(red).size == (6, 15)
    assert (output / "manifest.json").is_file()
    assert (output / "preview_train.jpg").is_file()


def test_rejects_recording_leakage(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _frame(source, "train", "same", [_light("red"), _light("amber"), _light("green")])
    _frame(source, "val", "same", [_light("red")])
    _frame(source, "test", "different", [_light("green")])

    with pytest.raises(ValueError, match="cross split boundaries"):
        prepare_crops(source, tmp_path / "output")


def test_rejects_out_of_frame_box(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _frame(source, "train", "train_a", [_light("red", [25, 3, 33, 18])])
    for split in ("val", "test"):
        _frame(source, split, split, [])

    with pytest.raises(ValueError, match="outside"):
        prepare_crops(source, tmp_path / "output")


def test_tiny_ablation_keeps_unverified_candidates_in_train_only(tmp_path: Path) -> None:
    source = tmp_path / "source"
    regular = [_light(state) for state in ("red", "amber", "green")]
    candidate = {
        **_light("green", [2, 3, 5, 11]),
        "dropped_reason": "short_side_under_4",
        "visible_pixels": 24,
        "traffic_light_state_raw": "green",
    }
    rejected = [
        {**candidate, "traffic_light_state_raw": "red"},
        {**candidate, "visible_pixels": 19},
        {**candidate, "visible_bbox": [2, 3, 4, 13]},
    ]
    _frame(source, "train", "train_a", regular, [candidate, *rejected])
    _frame(source, "val", "val_b", regular, [candidate])
    _frame(source, "test", "test_c", regular, [candidate])

    baseline = prepare_crops(source, tmp_path / "baseline")
    augmented = prepare_crops(source, tmp_path / "tiny", include_tiny_train=True)
    filtered = prepare_crops(
        source,
        tmp_path / "tiny_filtered",
        include_tiny_train=True,
        exclude_priority_tiny=True,
    )

    assert baseline["counts_by_split"]["train"] == {"red": 1, "amber": 1, "green": 1}
    assert augmented["counts_by_split"]["train"] == {"red": 1, "amber": 1, "green": 2}
    assert augmented["counts_by_split"]["val"] == baseline["counts_by_split"]["val"]
    assert augmented["counts_by_split"]["test"] == baseline["counts_by_split"]["test"]
    tiny = [r for r in augmented["records"] if r.get("source_annotation")]
    assert len(tiny) == 1
    assert tiny[0]["split"] == "train"
    assert tiny[0]["short_side_px"] == 3
    assert (tmp_path / "tiny" / str(tiny[0]["crop_path"])).is_file()
    assert filtered["counts_by_split"] == baseline["counts_by_split"]
    assert filtered["excluded_priority_tiny"] == {
        "weak_expected_channel": 1,
        "total": 1,
    }


def test_priority_filter_requires_tiny_ablation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires include_tiny_train"):
        prepare_crops(tmp_path / "source", tmp_path / "output", exclude_priority_tiny=True)

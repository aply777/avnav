"""Tests for the offline lane-evidence replay tool. No model inference, no Webots."""

from __future__ import annotations

import base64
import json
import math
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import LaneResult
from tools.analyse_lane_evidence import (
    CAMERA_AHEAD_OF_GPS_M,
    DIAGNOSTIC,
    OFFICIAL,
    FreshSample,
    RecordedLane,
    camera_referenced_truth,
    evaluate_recording,
    replay_fresh_frames,
    summarise_fresh,
)


def _lane(valid: bool, offset: float = 0.0) -> RecordedLane:
    return RecordedLane(valid=valid, lateral_offset=offset, heading_error=0.0, confidence=0.5)


def _sample(frame_id: int, replayed: float | None, learned: float | None, classical: float | None):
    return FreshSample(
        frame_id=frame_id,
        replayed=LaneResult(
            lateral_offset=replayed or 0.0,
            heading_error=0.0,
            confidence=0.3 if replayed is not None else 0.05,
            valid=replayed is not None,
        ),
        recorded_learned=_lane(learned is not None, learned or 0.0),
        recorded_classical=_lane(classical is not None, classical or 0.0),
    )


def test_summary_counts_agreement_jumps_and_fallback_outcomes() -> None:
    samples = [
        _sample(0, replayed=0.1, learned=-1.0, classical=0.0),
        _sample(21, replayed=0.3, learned=-6.0, classical=0.5),
        _sample(42, replayed=None, learned=0.7, classical=0.4),
        _sample(62, replayed=None, learned=None, classical=None),
    ]

    summary = summarise_fresh(samples)

    assert summary["frames"] == 4
    assert summary["recorded_learned_valid"] == 3
    assert summary["replayed_valid"] == 2
    assert summary["replayed_vs_classical_n"] == 2
    assert summary["replayed_vs_classical_mae_m"] == pytest.approx(0.15)
    assert summary["recorded_vs_classical_max_m"] == pytest.approx(6.5)
    assert summary["recorded_max_adjacent_jump_m"] == pytest.approx(6.7)
    assert summary["replayed_max_adjacent_jump_m"] == pytest.approx(0.2)
    assert summary["replayed_invalid_with_valid_classical"] == 1
    assert summary["replayed_invalid_with_invalid_classical"] == 1


def test_replay_reads_saved_masks_and_telemetry(tmp_path: Path) -> None:
    fixture = json.loads(
        (Path(__file__).parent / "data" / "lane_frame_227_mask_rle.json").read_text("utf-8")
    )
    mask = np.frombuffer(zlib.decompress(base64.b64decode(fixture["data"])), dtype=np.uint8)
    frame_dir = tmp_path / "frame_000227"
    frame_dir.mkdir()
    np.save(frame_dir / "semantic_mask.npy", mask.reshape(fixture["shape"]))
    recorded = {"valid": True, "lateral_offset_m": -6.336, "heading_error_rad": 0.866}
    classical = {"valid": True, "lateral_offset_m": 0.477, "heading_error_rad": 0.113}
    telemetry = {
        "frame_id": 227,
        "learned_lane": {**recorded, "confidence": 0.041},
        "classical_lane": {**classical, "confidence": 0.644},
    }
    (frame_dir / "telemetry.json").write_text(json.dumps(telemetry), encoding="utf-8")

    (sample,) = replay_fresh_frames(tmp_path, webots_camera_intrinsics())

    assert sample.frame_id == 227
    assert sample.recorded_learned.lateral_offset == pytest.approx(-6.336)
    assert sample.replayed.valid is True
    assert sample.replayed.lateral_offset == pytest.approx(0.477, abs=0.05)


def test_replay_refuses_an_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        replay_fresh_frames(tmp_path, webots_camera_intrinsics())


def test_camera_truth_on_the_baseline_straight() -> None:
    """Driving along the ego lane centre gives zero truth; a sideways drift gives heading."""
    centred = [(2.0 + 0.5 * i, -1.75) for i in range(5)]
    drifting = [(2.0 + 0.5 * i, -1.75 + 0.05 * i) for i in range(5)]

    centred_truth = camera_referenced_truth(centred, "avnav_baseline.wbt")
    drifting_truth = camera_referenced_truth(drifting, "avnav_baseline.wbt")

    for offset, heading in centred_truth:
        assert offset == pytest.approx(0.0, abs=1e-6)
        assert heading == pytest.approx(0.0, abs=1e-6)
    yaw = math.atan2(0.05, 0.5)
    offset, heading = drifting_truth[2]
    assert heading == pytest.approx(yaw, abs=1e-6)  # Pointing left of the lane: positive.
    assert offset == pytest.approx(0.1 + CAMERA_AHEAD_OF_GPS_M * math.sin(yaw), abs=1e-6)


def _write_centred_lane_recording(directory: Path, lane_offset_true: float) -> None:
    """A three-frame recording: a centred straight lane driven along the lane centre.

    The labels deliberately disagree with the route geometry, so a metric that silently
    read the route instead of ``lane_offset_true`` would be caught.
    """
    camera = webots_camera_intrinsics()
    height, width = 320, 640
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for row in range(int(camera.cy) + 1, height):
        distance_m = camera.fy * camera.height_m / (row - camera.cy)
        left = max(0, round(camera.cx - camera.fx * 5.25 / distance_m))
        divider = round(camera.cx - camera.fx * 1.75 / distance_m)
        right = min(width - 1, round(camera.cx + camera.fx * 1.75 / distance_m))
        image[row, left : right + 1] = (51, 51, 51)
        image[row, max(0, divider - 1) : divider + 2] = (255, 255, 255)
    (directory / "seg").mkdir(parents=True)
    frames = []
    for index in range(3):
        assert cv2.imwrite(str(directory / "seg" / f"{index:06d}.png"), image)
        frames.append(
            {
                "frame_id": index,
                "ego_position": [2.0 + 0.5 * index, -1.75, 0.3],
                "lane_offset_true": lane_offset_true,
            }
        )
    labels = {"world": "avnav_baseline.wbt", "frames": frames}
    (directory / "labels.json").write_text(json.dumps(labels), encoding="utf-8")


def test_official_metric_scores_against_labelled_lane_offset_true(tmp_path: Path) -> None:
    _write_centred_lane_recording(tmp_path, lane_offset_true=0.25)

    result = evaluate_recording(tmp_path, webots_camera_intrinsics())

    official = result[OFFICIAL]
    assert official["frames_scored"] == 3
    assert official["invalid"] == 0
    assert official["lane_offset_mae_m"] == pytest.approx(0.25, abs=0.05)
    diagnostic = result[DIAGNOSTIC]
    assert diagnostic["camera_offset_mae_m"] == pytest.approx(0.0, abs=0.05)
    assert set(official).isdisjoint(diagnostic)


def test_official_metric_refuses_a_frame_without_lane_offset_true(tmp_path: Path) -> None:
    _write_centred_lane_recording(tmp_path, lane_offset_true=0.0)
    labels = json.loads((tmp_path / "labels.json").read_text(encoding="utf-8"))
    del labels["frames"][1]["lane_offset_true"]
    (tmp_path / "labels.json").write_text(json.dumps(labels), encoding="utf-8")

    with pytest.raises(ValueError, match="lane_offset_true"):
        evaluate_recording(tmp_path, webots_camera_intrinsics())


@pytest.mark.parametrize(
    ("recording", "indices"),
    [
        ("04_lead_vehicle_approach_stop", range(0, 150, 10)),
        ("01_left_bend_clear", range(0, 81, 10)),
    ],
)
def test_tracker_meets_labelled_lane_offset_on_recorded_straight_frames(
    recording: str, indices: range
) -> None:
    """Official evaluation on recorded frames, against the approved truth contract.

    Scoped to straight-road frames, including a lead vehicle occluding the lane. Bend
    entries and exits are not covered: there the tracker is known to miss the labelled
    offset by up to about 2 m, which this test must not be read as hiding.
    """
    directory = Path(__file__).parent / "data" / "recordings" / recording

    official = evaluate_recording(directory, webots_camera_intrinsics(), indices=indices)[OFFICIAL]

    assert official["invalid"] == 0
    assert official["lane_offset_max_m"] <= 0.10


def test_camera_truth_has_no_heading_before_the_vehicle_moves() -> None:
    assert camera_referenced_truth([(2.0, -1.75), (2.0, -1.75)], "avnav_baseline.wbt") == [
        None,
        None,
    ]

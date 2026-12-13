"""Tests for Member C's recording-level speed-limit replay."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from avnav.core.common import SignClass, TrafficSign
from tools.evaluate_speed_limit_events import (
    FrameEvidence,
    SharedYoloSignReader,
    collect_evidence,
    evaluate_manifest,
    matched_speed_sign,
    replay_event,
)

BOX = (10.0, 10.0, 30.0, 30.0)


def _sign(value: float | None, bbox: tuple[float, float, float, float] = BOX) -> TrafficSign:
    return TrafficSign(SignClass.SPEED_LIMIT, bbox, 0.9, value=value)


def _frame(frame_id: int, value: float | None, *, size: float = 20.0) -> FrameEvidence:
    return FrameEvidence(
        frame_id=frame_id,
        signs=(_sign(value),) if value is not None else (),
        truth_bbox=(10.0, 10.0, 10.0 + size, 10.0 + size),
        truth_distance_m=20.0 - frame_id,
    )


def test_replay_reports_both_5hz_offsets_and_real_planner_confirmation() -> None:
    evidence = [_frame(frame_id, 55) for frame_id in range(4)]

    ten_hz = replay_event(evidence, 55, stride=1, offset=0)
    even = replay_event(evidence, 55, stride=2, offset=0)
    odd = replay_event(evidence, 55, stride=2, offset=1)

    assert ten_hz["first_correct_read"] == {"frame_id": 0, "distance_m": 20.0}
    assert ten_hz["first_confirmed_limit"]["frame_id"] == 1
    assert even["first_confirmed_limit"]["frame_id"] == 2
    assert odd["first_confirmed_limit"]["frame_id"] == 3
    assert even["counts"]["sampled_frames"] == 2
    assert odd["counts"]["sampled_frames"] == 2


def test_unreadable_sign_stays_in_denominator_and_is_not_claimed_as_read() -> None:
    evidence = [_frame(0, None, size=10.0), _frame(1, None, size=11.0)]

    replay = replay_event(evidence, 65, stride=1, offset=0)

    assert replay["counts"]["visible_frames"] == 2
    assert replay["counts"]["readable_truth_frames"] == 0
    assert replay["first_correct_read"] is None
    assert replay["first_confirmed_limit"] is None


def test_correct_readable_count_uses_the_same_frames_as_readable_truth() -> None:
    # A prediction can match and be correct before the truth reaches the 16 px gate.
    evidence = [_frame(0, 55, size=15.8), _frame(1, 55, size=20.0)]

    replay = replay_event(evidence, 55, stride=1, offset=0)

    assert replay["counts"]["correct_read_frames"] == 2
    assert replay["counts"]["readable_truth_frames"] == 1
    assert replay["counts"]["correct_readable_frames"] == 1


def test_replay_groups_matched_predictions_by_detector_box_size() -> None:
    tiny_box = (10.0, 10.0, 18.0, 20.0)
    small_box = (10.0, 10.0, 22.0, 24.0)
    readable_box = (10.0, 10.0, 30.0, 32.0)
    evidence = [
        FrameEvidence(0, (_sign(None, tiny_box),), tiny_box, 15.0),
        FrameEvidence(1, (_sign(None, small_box),), small_box, 14.0),
        FrameEvidence(2, (_sign(55, readable_box),), readable_box, 13.0),
    ]

    replay = replay_event(evidence, 55, stride=1, offset=0)

    assert replay["matched_box_size_bins"] == {
        "lt_10_px": {
            "matched": 1,
            "classified": 0,
            "correct": 0,
            "wrong": 0,
            "abstained": 1,
        },
        "10_to_15_px": {
            "matched": 1,
            "classified": 0,
            "correct": 0,
            "wrong": 0,
            "abstained": 1,
        },
        "gte_16_px": {
            "matched": 1,
            "classified": 1,
            "correct": 1,
            "wrong": 0,
            "abstained": 0,
        },
    }


def test_wrong_unmatched_prediction_is_still_sent_to_planner() -> None:
    far_box = (100.0, 100.0, 120.0, 120.0)
    evidence = [FrameEvidence(i, (_sign(45, far_box),), BOX, 15.0 - i) for i in range(2)]

    replay = replay_event(evidence, 55, stride=1, offset=0)

    assert replay["counts"]["matched_frames"] == 0
    assert replay["first_correct_read"] is None
    assert replay["first_wrong_active_limit"]["value_kmh"] == 45.0
    assert replay["counts"]["wrong_active_frames"] == 1


def test_matching_does_not_select_the_correct_classification_over_higher_iou() -> None:
    wrong = _sign(45)
    correct = _sign(55, (12.0, 12.0, 28.0, 28.0))

    assert matched_speed_sign((wrong, correct), BOX, iou_threshold=0.5) is wrong


class _FixedReader:
    def recognise(self, rgb: np.ndarray) -> list[TrafficSign]:
        return [_sign(55)]


class _SharedDetectorStub:
    def __init__(self) -> None:
        self._last_rgb = None
        self.last_signs = []

    def detect(self, rgb: np.ndarray) -> list:
        from avnav.core.perception.yolo_detector import SideDetection

        self._last_rgb = rgb
        self.last_signs = [SideDetection("speed_limit_sign", BOX, 0.9)]
        return []


class _ValueClassifierStub:
    def predict(self, crop_rgb: np.ndarray):
        from avnav.core.perception.speed_limit_classifier import SpeedLimitPrediction

        return SpeedLimitPrediction(55, 0.8)


def test_shared_yolo_reader_reuses_detector_boxes_without_classical_fallback() -> None:
    reader = SharedYoloSignReader(_SharedDetectorStub(), _ValueClassifierStub())

    signs = reader.recognise(np.zeros((40, 40, 3), np.uint8))

    assert len(signs) == 1
    assert signs[0].cls is SignClass.SPEED_LIMIT
    assert signs[0].value == 55


def _write_recording(root: Path) -> None:
    (root / "rgb").mkdir(parents=True)
    for i in range(2):
        assert cv2.imwrite(str(root / "rgb" / f"{i:06d}.png"), np.zeros((40, 40, 3), np.uint8))
    labels = {
        "frames": [
            {
                "frame_id": i,
                "signs": [{"class": "speed_limit", "bbox": list(BOX), "distance_m": 12.0 - i}],
            }
            for i in range(2)
        ]
    }
    (root / "labels.json").write_text(json.dumps(labels), encoding="utf-8")


def test_manifest_evaluates_test_only_and_does_not_use_truth_as_predictions(tmp_path: Path) -> None:
    recording = tmp_path / "held_out"
    _write_recording(recording)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "recordings": [
                    {
                        "name": "training",
                        "source": str(tmp_path / "unavailable"),
                        "split": "train",
                        "speed_limit_kmh": 45,
                    },
                    {
                        "name": "held_out",
                        "source": str(recording),
                        "split": "test",
                        "speed_limit_kmh": 65,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    report = evaluate_manifest(manifest, _FixedReader())

    assert len(report["recordings"]) == 1
    assert report["recordings"][0]["name"] == "held_out"
    # The reader predicted 55; the 65 label must never be injected into the planner.
    replay = report["recordings"][0]["replays"]["10hz"]
    assert replay["first_correct_read"] is None
    assert replay["first_confirmed_limit"] is None
    assert replay["first_wrong_active_limit"]["value_kmh"] == 55.0


def test_collect_evidence_rejects_missing_rgb(tmp_path: Path) -> None:
    _write_recording(tmp_path)
    (tmp_path / "rgb" / "000001.png").unlink()

    with pytest.raises(FileNotFoundError, match="000001.png"):
        collect_evidence(tmp_path, _FixedReader())

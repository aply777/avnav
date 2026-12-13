"""Checks for independent Webots light-replay bookkeeping and runtime hand-off."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import tools.evaluate_traffic_light_webots as light_replay
from avnav.core.navigation.stop_manoeuvre import StopPhase
from avnav.core.perception.traffic_light_classifier import (
    TrafficLightColourPrediction,
    TrafficLightReading,
)
from avnav.core.perception.yolo_detector import SideDetection
from tools.evaluate_traffic_light_webots import (
    _crop_box,
    detector_coverage_by_stop_line_distance,
    evaluate_with_detector,
    red_encounter_timing,
    replay_red_light_rule,
    select_single_light,
    summarise,
    summarise_learned,
    training_size_floor,
    validate_recording_cadence,
)


def test_missing_box_does_not_count_as_classifier_error() -> None:
    rows = [
        {"truth": "red", "bbox": [1, 2, 4, 8], "predicted": "red"},
        {"truth": "red", "bbox": None, "predicted": None},
        {"truth": "green", "bbox": [1, 2, 4, 8], "predicted": "red"},
        {"truth": "off", "bbox": [1, 2, 4, 8], "predicted": "red"},
    ]
    report = summarise(rows)
    assert report["known_state_frames"] == 3
    assert report["off_frames"] == 1
    assert report["frames_with_oracle_box"] == 2
    assert report["correct_colour_with_oracle_box"] == 1
    assert report["conditional_colour_metrics"]["accuracy"] == 0.5


def test_learned_box_selection_does_not_use_truth_or_colour_confidence() -> None:
    detections = [
        {"bbox": [10, 10, 14, 20], "detector_confidence": 0.55, "colour_confidence": 0.99},
        {"bbox": [100, 10, 104, 20], "detector_confidence": 0.8, "colour_confidence": 0.4},
    ]

    assert select_single_light(detections) is detections[1]
    assert select_single_light([]) is None


def test_learned_box_summary_separates_misses_and_false_red() -> None:
    rows = [
        {
            "truth": "red",
            "oracle_bbox": [0, 0, 4, 10],
            "bbox": [0, 0, 4, 10],
            "matches_oracle": True,
            "predicted": "red",
        },
        {
            "truth": "green",
            "oracle_bbox": [0, 0, 4, 10],
            "bbox": None,
            "matches_oracle": False,
            "predicted": None,
        },
        {
            "truth": "green",
            "oracle_bbox": [0, 0, 4, 10],
            "bbox": [20, 0, 24, 10],
            "matches_oracle": False,
            "predicted": "red",
        },
        {
            "truth": "off",
            "oracle_bbox": None,
            "bbox": [20, 0, 24, 10],
            "matches_oracle": False,
            "predicted": "red",
        },
    ]

    report = summarise_learned(rows)

    assert report["known_state_frames"] == 3
    assert report["frames_with_oracle_box"] == 3
    assert report["frames_with_detected_light"] == 2
    assert report["matched_detector_frames"] == 1
    assert report["detector_misses_on_visible_lights"] == 1
    assert report["detector_mismatches_on_visible_lights"] == 1
    assert report["colour_errors_on_matched_boxes"] == 0
    assert report["detector_recall_on_visible_lights"] == pytest.approx(1 / 3)
    assert report["joint_correct_frames"] == 1
    assert report["joint_correct_rate_on_visible_lights"] == pytest.approx(1 / 3)
    assert report["false_red_on_known_non_red"] == 1
    assert report["selected_red_without_oracle_match"] == 2


def test_detector_coverage_is_split_by_stop_line_distance() -> None:
    rows = [
        {
            "oracle_bbox": [0, 0, 4, 10],
            "matches_oracle": matched,
            "stop_line_from_front_m": distance,
        }
        for distance, matched in ((10, True), (15, False), (20, True), (39.9, False), (40, True))
    ]

    report = detector_coverage_by_stop_line_distance(rows)

    assert report["0_to_20_m"] == {
        "visible_frames": 2,
        "matched_detector_frames": 1,
        "detector_recall": 0.5,
    }
    assert report["20_to_40_m"]["visible_frames"] == 2
    assert report["20_to_40_m"]["matched_detector_frames"] == 1
    assert report["over_40_m"]["detector_recall"] == 1.0


def test_oracle_box_is_bounded_and_rounds_outwards() -> None:
    assert _crop_box([1.5, 2.5, 4.5, 8.5], (640, 320)) == (1, 2, 5, 9)
    with pytest.raises(ValueError, match="outside image"):
        _crop_box([-1, 2, 4, 8], (640, 320))


def test_training_size_floor_ignores_validation_and_test() -> None:
    manifest = {
        "records": [
            {"split": "train", "state": "green", "short_side_px": 4},
            {"split": "train", "state": "unknown", "short_side_px": 1},
            {"split": "val", "state": "red", "short_side_px": 2},
            {"split": "test", "state": "red", "short_side_px": 1},
        ]
    }
    assert training_size_floor(manifest) == 4


def test_sampling_requires_contiguous_10_hz_frames() -> None:
    frames = [{"frame_id": index, "time_s": 1.0 + index * 0.1} for index in range(3)]
    validate_recording_cadence(frames)

    with pytest.raises(ValueError, match="0.1-second"):
        validate_recording_cadence([{"frame_id": 0, "time_s": 0.0}, {"frame_id": 1, "time_s": 0.2}])
    with pytest.raises(ValueError, match="contiguous"):
        validate_recording_cadence([{"frame_id": 0, "time_s": 0.0}, {"frame_id": 2, "time_s": 0.1}])
    with pytest.raises(ValueError, match="at least two"):
        validate_recording_cadence([{"frame_id": 0, "time_s": 0.0}])


def test_red_timing_requires_consecutive_samples_and_stays_before_line() -> None:
    rows = [
        {
            "frame_id": index,
            "time_s": index * 0.1,
            "stop_line_from_front_m": 10 - index,
            "truth": truth,
            "predicted": predicted,
            "near_transition": False,
        }
        for index, truth, predicted in (
            (0, "green", "red"),
            (1, "green", "red"),
            (2, "red", "red"),
            (3, "red", None),
            (4, "red", "red"),
            (5, "red", "red"),
            (6, "red", "red"),
        )
    ]
    rows.append(
        {
            "frame_id": 7,
            "time_s": 0.7,
            "stop_line_from_front_m": -1,
            "truth": "green",
            "predicted": "red",
            "near_transition": False,
        }
    )

    report = red_encounter_timing(rows)

    assert [item["frame_id"] for item in report["false_red_confirmations_before_line"]] == [1]
    encounter = report["red_encounters_before_line"][0]
    assert encounter["start_frame_id"] == 2
    assert encounter["confirmed_frame_id"] == 5
    assert encounter["confirmed_stop_line_from_front_m"] == 5
    assert encounter["confirmation_latency_s"] == pytest.approx(0.3)


def test_red_timing_records_unconfirmed_encounter() -> None:
    rows = [
        {
            "frame_id": 0,
            "time_s": 0.0,
            "stop_line_from_front_m": 2.0,
            "truth": "red",
            "predicted": "red",
            "near_transition": True,
        },
        {
            "frame_id": 1,
            "time_s": 0.2,
            "stop_line_from_front_m": -0.1,
            "truth": "red",
            "predicted": "red",
            "near_transition": False,
        },
    ]

    encounter = red_encounter_timing(rows)["red_encounters_before_line"][0]

    assert encounter["confirmed_frame_id"] is None


def test_rule_shadow_uses_runtime_evidence_and_scores_truth_afterward() -> None:
    rows = []
    for frame_id, truth, predicted, distance_m in (
        (0, "red", "red", 8.0),
        (1, "red", "red", 7.5),
        (2, "red", "green", 7.0),
        (3, "green", "green", 6.5),
        (4, "green", "green", 6.0),
    ):
        rows.append(
            {
                "frame_id": frame_id,
                "time_s": frame_id * 0.2,
                "truth": truth,
                "stop_line_from_front_m": distance_m - 3.0,
                "detections": [
                    {
                        "bbox": [100.0, 80.0, 110.0, 95.0],
                        "detector_confidence": 0.9,
                        "predicted": predicted,
                        "colour_confidence": 0.95,
                        "distance_m": distance_m,
                    }
                ],
            }
        )

    report = replay_red_light_rule(rows, speed_mps=5.0)

    assert [item["to_phase"] for item in report["transitions"]] == [
        StopPhase.APPROACH.value,
        StopPhase.PROCEED.value,
    ]
    assert report["false_approach_transitions"] == 0
    assert report["unsafe_proceed_transitions"] == 0


def test_learned_replay_calls_runtime_detector_and_classifier(tmp_path: Path, monkeypatch) -> None:
    recording = tmp_path / "recording"
    rgb_dir = recording / "rgb"
    depth_dir = recording / "depth"
    rgb_dir.mkdir(parents=True)
    depth_dir.mkdir()
    for frame_id in range(2):
        Image.fromarray(np.zeros((6, 8, 3), dtype=np.uint8)).save(rgb_dir / f"{frame_id:06d}.png")
        np.savez_compressed(
            depth_dir / f"{frame_id:06d}.npz",
            depth=np.full((6, 8), 10.0, dtype=np.float32),
        )
    labels = {
        "world": "test.wbt",
        "image_size": [8, 6],
        "settings": {"speed_kmh": 0},
        "traffic_light_transitions": [],
        "frames": [
            {
                "frame_id": frame_id,
                "time_s": frame_id * 0.1,
                "traffic_light": {
                    "state": "red",
                    "bbox": [2, 1, 7, 5],
                    "stop_line_from_front_m": 10.0,
                },
            }
            for frame_id in range(2)
        ],
    }
    (recording / "labels.json").write_text(json.dumps(labels), encoding="utf-8")

    calls = {"detect": 0, "classify": 0}

    class FakeDetector:
        def __init__(self, weights, score_threshold):
            assert weights == tmp_path / "detector.pt"
            assert score_threshold == light_replay.DETECTOR_CONFIDENCE
            self.last_traffic_lights = []

        def detect(self, rgb):
            calls["detect"] += 1
            assert rgb.shape == (6, 8, 3)
            self.last_traffic_lights = [SideDetection("traffic_light", (2.0, 1.0, 7.0, 5.0), 0.8)]
            return []

    class FakeClassifier:
        def __init__(self, weights):
            assert weights == tmp_path / "colour.pt"

    def fake_classify(rgb, boxes, classifier):
        calls["classify"] += 1
        assert len(boxes) == 1
        assert isinstance(classifier, FakeClassifier)
        return [
            TrafficLightReading(
                boxes[0].bbox,
                boxes[0].score,
                TrafficLightColourPrediction("red", 0.9, (0.05, 0.05, 0.9)),
                touches_image_border=True,
            )
        ]

    monkeypatch.setattr(light_replay, "YoloDetector", FakeDetector)
    monkeypatch.setattr(light_replay, "MobileNetTrafficLightClassifier", FakeClassifier)
    monkeypatch.setattr(light_replay, "classify_traffic_light_boxes", fake_classify)
    monkeypatch.setattr(
        light_replay,
        "_load_colour_checkpoint_metadata",
        lambda dataset, weights: ({"epoch": 5}, 4),
    )

    report = evaluate_with_detector(
        recording,
        tmp_path / "dataset",
        tmp_path / "colour.pt",
        tmp_path / "detector.pt",
        tmp_path / "report.json",
    )

    assert calls == {"detect": 2, "classify": 2}
    assert report["sampling"]["10_hz"]["all_frames"]["joint_correct_frames"] == 2
    assert report["predictions"][0]["detections"][0]["distance_m"] == pytest.approx(10.0)
    assert report["predictions"][0]["detections"][0]["touches_image_border"] is True

"""Pure matching and joint-score tests without loading either model."""

from pathlib import Path

import pytest

from tools.evaluate_traffic_light_detector_boxes import box_iou, evaluate, match_boxes, score_frames


def test_match_boxes_is_one_to_one_and_rejects_low_iou() -> None:
    truth = [(0, 0, 10, 10), (20, 0, 30, 10)]
    detected = [(1, 0, 11, 10), (0, 0, 10, 10), (20, 0, 30, 10), (40, 0, 50, 10)]

    assert box_iou(truth[0], detected[1]) == 1.0
    assert match_boxes(truth, detected) == [(0, 1), (1, 2)]


def test_tiny_light_uses_raw_box_and_size_aware_iou() -> None:
    tiny_truth = [(0.0, 0.0, 4.0, 10.0)]
    shifted_raw_box = [(1.4, 0.0, 5.4, 10.0)]

    assert box_iou(tiny_truth[0], shifted_raw_box[0]) < 0.5
    assert match_boxes(tiny_truth, shifted_raw_box) == [(0, 0)]
    assert match_boxes(tiny_truth, shifted_raw_box, minimum_iou=0.5) == []
    assert match_boxes([(0, 0, 10, 10)], [(4, 0, 14, 10)]) == []


def test_match_boxes_checks_smaller_candidate_after_large_candidate_fails() -> None:
    truth = [(0, 0, 20, 40), (100, 0, 104, 10)]
    detected = [(0, 0, 20, 18), (100, 0, 104, 4)]

    assert box_iou(truth[0], detected[0]) == pytest.approx(0.45)
    assert box_iou(truth[1], detected[1]) == pytest.approx(0.4)
    assert match_boxes(truth, detected) == [(1, 1)]


def test_ignored_light_uses_detection_centre_even_with_small_overlap() -> None:
    frames = [
        {
            "truth": [],
            "ignored_regions": [{"bbox": [19, 0, 22, 10], "reason": "short_side_under_4"}],
            "detections": [{"bbox": [10, 0, 30, 10], "state": "red"}],
        }
    ]

    assert box_iou((10, 0, 30, 10), (19, 0, 22, 10)) == pytest.approx(0.15)
    result = score_frames(frames)
    assert result["ignored_detections"] == 1
    assert result["ignored_predicted_red"] == 1
    assert result["unmatched_detections"] == 0


def test_score_frames_counts_missed_red_and_false_red_on_empty_image() -> None:
    frames = [
        {
            "truth": [
                {"bbox": [0, 0, 10, 10], "state": "red"},
                {"bbox": [20, 0, 30, 10], "state": "green"},
                {"bbox": [40, 0, 50, 10], "state": "unknown"},
            ],
            "detections": [
                {"bbox": [20, 0, 30, 10], "state": "red"},
                {"bbox": [40, 0, 50, 10], "state": "red"},
            ],
        },
        {"truth": [], "detections": [{"bbox": [0, 0, 10, 10], "state": "red"}]},
    ]

    result = score_frames(frames)

    assert result["truth_known"] == 2
    assert result["matched_known"] == 1
    assert result["joint_known_recall"] == 0.0
    assert result["red_total"] == 1
    assert result["red_correct"] == 0
    assert result["joint_red_recall"] == 0.0
    assert result["false_red_known_non_red"] == 1
    assert result["unknown_predicted_red"] == 1
    assert result["unmatched_predicted_red"] == 1


def test_score_frames_separates_dropped_lights_and_reports_size_recall() -> None:
    frames = [
        {
            "truth": [
                {"bbox": [0, 0, 4, 10], "state": "red"},
                {"bbox": [40, 0, 60, 20], "state": "green"},
            ],
            "ignored_regions": [{"bbox": [20, 0, 23, 10], "reason": "short_side_under_4"}],
            "detections": [
                {"bbox": [1.4, 0, 5.4, 10], "crop_bbox": [1, 0, 6, 10], "state": "red"},
                {"bbox": [19.5, 0, 24, 10], "state": "red"},
                {"bbox": [70, 0, 80, 10], "state": "red"},
            ],
        }
    ]

    result = score_frames(frames)

    assert result["ignored_detections"] == 1
    assert result["ignored_predicted_red"] == 1
    assert result["unmatched_detections"] == 1
    assert result["unmatched_predicted_red"] == 1
    assert result["by_short_side"]["4_to_7_px"]["detection_recall"] == 1.0
    assert result["by_short_side"]["4_to_7_px"]["joint_recall"] == 1.0
    assert result["by_short_side"]["16_px_and_up"]["detection_recall"] == 0.0


def test_evaluation_refuses_to_claim_results_without_b_detector(tmp_path: Path) -> None:
    output = tmp_path / "report.json"

    with pytest.raises(FileNotFoundError, match="shared detector checkpoint is missing"):
        evaluate(tmp_path, tmp_path, tmp_path / "missing.pt", tmp_path / "colour.pt", output)

    assert not output.exists()

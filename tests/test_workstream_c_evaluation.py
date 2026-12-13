"""Check evaluation accounting independently of detector quality."""

import pytest

from avnav.core.common import SignClass, TrafficSign
from tools.evaluate_workstream_c import box_iou, match_counts


def test_iou_partial_and_disjoint_boxes() -> None:
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert box_iou((0, 0, 10, 10), (20, 0, 30, 10)) == 0


def test_duplicate_predictions_only_match_one_label() -> None:
    prediction = TrafficSign(SignClass.STOP, (0, 0, 10, 10), 0.9)
    counts = match_counts(
        [prediction, prediction], [{"class": "stop", "bbox": [0, 0, 10, 10]}], 0.5
    )
    assert counts["stop"] == {"tp": 1, "fp": 1, "fn": 0}


def test_wrong_class_counts_as_false_positive_and_miss() -> None:
    prediction = TrafficSign(SignClass.SPEED_LIMIT, (0, 0, 10, 10), 0.9)
    counts = match_counts([prediction], [{"class": "stop", "bbox": [0, 0, 10, 10]}], 0.5)
    assert counts["stop"] == {"tp": 0, "fp": 0, "fn": 1}
    assert counts["speed_limit"] == {"tp": 0, "fp": 1, "fn": 0}


def test_nonoverlapping_candidate_is_not_a_detection_success() -> None:
    prediction = TrafficSign(SignClass.SPEED_LIMIT, (509, 139, 524, 155), 0.695)
    counts = match_counts(
        [prediction], [{"class": "speed_limit", "bbox": [523.5, 134.5, 554.5, 171.5]}], 0.5
    )
    assert counts["speed_limit"] == {"tp": 0, "fp": 1, "fn": 1}

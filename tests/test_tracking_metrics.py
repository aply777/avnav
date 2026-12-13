"""Tests for the multi-object tracking metrics and the recording evaluation helpers.

No inference runs here: tracks are built by hand, so each test pins exactly one
counting rule that is easy to get silently wrong.
"""

from __future__ import annotations

import math

import pytest

from avnav.core.common import ObjectClass, TrackedObject
from avnav.core.evaluation.tracking import (
    TrackingFrame,
    TruthBox,
    box_iou,
    combine,
    evaluate_tracking,
    match_frame,
)
from tools.evaluate_tracking import tracks_from_json, tracks_to_json, truth_for_frame

CAR = ObjectClass.VEHICLE
PERSON = ObjectClass.PEDESTRIAN


def _track(track_id: int, box=(0, 0, 10, 10), cls=CAR) -> TrackedObject:
    return TrackedObject(track_id=track_id, cls=cls, bbox=box, score=0.9)


def _truth(identity: int, box=(0, 0, 10, 10), cls=CAR) -> TruthBox:
    return TruthBox(identity=identity, cls=cls, bbox=box)


def test_box_iou() -> None:
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_perfect_tracking() -> None:
    frames = [TrackingFrame([_track(7)], [_truth(3131)]) for _ in range(5)]

    scores = evaluate_tracking(frames)

    assert scores.mota == 1.0
    assert scores.idf1 == 1.0
    assert scores.motp == 1.0
    assert (scores.id_switches, scores.fragmentations) == (0, 0)
    assert (scores.mostly_tracked, scores.partially_tracked, scores.mostly_lost) == (1, 0, 0)


def test_a_new_track_id_for_the_same_object_is_an_id_switch() -> None:
    """Six frames on track 1, then four on track 2: one switch, and IDF1 drops."""
    frames = [TrackingFrame([_track(1)], [_truth(3131)]) for _ in range(6)]
    frames += [TrackingFrame([_track(2)], [_truth(3131)]) for _ in range(4)]

    scores = evaluate_tracking(frames)

    assert scores.id_switches == 1
    assert scores.mota == pytest.approx(1 - 1 / 10)
    # Only the six frames on the assigned track are identity-consistent.
    assert scores.idf1 == pytest.approx(2 * 6 / (10 + 10))
    assert scores.predicted_tracks == 2


def test_a_gap_then_the_same_track_is_a_fragmentation_not_a_switch() -> None:
    frames = [
        TrackingFrame([_track(1)], [_truth(3131)]),
        TrackingFrame([], [_truth(3131)]),
        TrackingFrame([_track(1)], [_truth(3131)]),
    ]

    scores = evaluate_tracking(frames)

    assert scores.misses == 1
    assert scores.fragmentations == 1
    assert scores.id_switches == 0


def test_an_object_absent_from_the_ground_truth_is_not_a_fragmentation() -> None:
    """Leaving the view is not losing the track."""
    frames = [
        TrackingFrame([_track(1)], [_truth(3131)]),
        TrackingFrame([], []),
        TrackingFrame([_track(1)], [_truth(3131)]),
    ]

    assert evaluate_tracking(frames).fragmentations == 0


def test_unmatched_predictions_are_false_positives() -> None:
    frames = [TrackingFrame([_track(1), _track(2, box=(50, 50, 60, 60))], [_truth(3131)])]

    scores = evaluate_tracking(frames)

    assert scores.false_positives == 1
    assert scores.precision == 0.5
    assert scores.mota == 0.0


def test_matching_never_crosses_classes() -> None:
    """A pedestrian box on top of a car is a false positive and the car a miss."""
    frames = [TrackingFrame([_track(1, cls=PERSON)], [_truth(3131, cls=CAR)])]

    scores = evaluate_tracking(frames)

    assert (scores.matches, scores.misses, scores.false_positives) == (0, 1, 1)


def test_iou_threshold_is_inclusive() -> None:
    track = [_track(1, box=(0, 0, 10, 10))]
    truth = [_truth(3131, box=(0, 0, 10, 20))]  # IoU exactly 0.5

    assert len(match_frame(track, truth, 0.5)) == 1
    assert match_frame(track, truth, 0.51) == []


def test_matching_is_one_to_one_and_prefers_the_higher_iou() -> None:
    tracks = [_track(1, box=(0, 0, 10, 10)), _track(2, box=(1, 0, 11, 10))]
    truth = [_truth(3131, box=(1, 0, 11, 10))]

    assert match_frame(tracks, truth, 0.3) == [(1, 0, 1.0)]


def test_ignored_ground_truth_is_neither_a_miss_nor_a_false_positive() -> None:
    small = _truth(4892, box=(100, 100, 104, 108))
    frames = [TrackingFrame([_track(1, box=small.bbox)], [], ignored=[small])]

    scores = evaluate_tracking(frames)

    assert (scores.misses, scores.false_positives, scores.predicted_boxes) == (0, 0, 0)
    assert math.isnan(scores.mota)


def test_trajectory_coverage_classes() -> None:
    """Matched in 9/10, 5/10 and 1/10 of present frames: MT, PT and ML."""
    frames = []
    for i in range(10):
        tracks = [_track(1, box=(0, 0, 10, 10))]
        if i < 5:
            tracks.append(_track(2, box=(20, 0, 30, 10)))
        if i < 1:
            tracks.append(_track(3, box=(40, 0, 50, 10)))
        if i == 9:
            tracks = tracks[1:]
        frames.append(
            TrackingFrame(
                tracks,
                [_truth(1, (0, 0, 10, 10)), _truth(2, (20, 0, 30, 10)), _truth(3, (40, 0, 50, 10))],
            )
        )

    scores = evaluate_tracking(frames)

    assert (scores.mostly_tracked, scores.partially_tracked, scores.mostly_lost) == (1, 1, 1)


def test_no_ground_truth_gives_nan_not_a_perfect_score() -> None:
    scores = evaluate_tracking([TrackingFrame([], [])])

    assert math.isnan(scores.mota)
    assert math.isnan(scores.motp)
    assert math.isnan(scores.idf1)


def test_invalid_iou_threshold_is_rejected() -> None:
    with pytest.raises(ValueError):
        evaluate_tracking([], iou_threshold=0.0)


def test_combine_pools_counts_rather_than_averaging_ratios() -> None:
    long = evaluate_tracking([TrackingFrame([_track(1)], [_truth(1)]) for _ in range(9)])
    short = evaluate_tracking([TrackingFrame([], [_truth(2)])])

    pooled = combine([long, short])

    assert pooled.truth_boxes == 10
    assert pooled.mota == pytest.approx(0.9)


def test_truth_for_frame_uses_webots_id_and_ignores_small_boxes() -> None:
    frame = {
        "objects": [
            {"webots_id": 3131, "class": "vehicle", "bbox": [0, 0, 40, 30]},
            {"webots_id": 4892, "class": "obstacle", "bbox": [0, 0, 8, 10]},
        ]
    }

    scored, ignored = truth_for_frame(frame, min_height_px=20)

    assert [(b.identity, b.cls) for b in scored] == [(3131, ObjectClass.VEHICLE)]
    assert [b.identity for b in ignored] == [4892]


def test_track_cache_round_trip() -> None:
    tracks = [_track(4, box=(1.5, 2.0, 30.0, 40.0), cls=PERSON)]

    assert tracks_from_json(tracks_to_json(tracks)) == tracks

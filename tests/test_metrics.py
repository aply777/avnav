"""Tests for the evaluation metrics. Workstream D.

The metrics compare perception results against simulator ground truth *off the control
path*. These tests pin the two conventions that are easiest to get silently wrong:

* frames are joined by ``frame_id`` and only frames present on both sides count;
* when there is nothing comparable the metric returns ``NaN``, never a plausible zero.

Two comparability rules are proposals awaiting team confirmation (see the module
docstring of :mod:`avnav.core.evaluation.metrics`): a perception lane with
``valid=False`` is not counted, and object distances are matched identity-free. Two
rules are enforced rather than proposed: non-finite distances never poison the mean,
and no pair is formed against ground truth nearer than
``MIN_RELIABLE_DISTANCE_M`` — the reliability floor belongs to the labels, so finite
near estimates are still scored against whatever far truth exists.
"""

from __future__ import annotations

import math

import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import (
    GroundTruthSample,
    LaneResult,
    ObjectClass,
    PerceptionResult,
    TrackedObject,
)
from avnav.core.evaluation.metrics import distance_mae, lateral_error

CAMERA = webots_camera_intrinsics()
"""The project calibration: the camera's ground point is 1.72 m ahead of the origin."""


def _lane(lateral_offset: float, valid: bool = True) -> LaneResult:
    return LaneResult(
        lateral_offset=lateral_offset,
        heading_error=0.0,
        confidence=1.0 if valid else 0.0,
        valid=valid,
    )


def _perception(frame_id: int, lateral_offset: float, distances: list[float]) -> PerceptionResult:
    objects = [
        TrackedObject(
            track_id=i,
            cls=ObjectClass.VEHICLE,
            bbox=(0.0, 0.0, 10.0, 10.0),
            score=0.9,
            distance_m=distance,
        )
        for i, distance in enumerate(distances)
    ]
    return PerceptionResult(
        frame_id=frame_id, timestamp=0.0, lane=_lane(lateral_offset), objects=objects
    )


def _truth(
    frame_id: int, lane_offset_true: float | None, ranges: dict[int, float]
) -> GroundTruthSample:
    return GroundTruthSample(
        frame_id=frame_id,
        lane_offset_true=lane_offset_true,
        object_ranges=ranges,
    )


def test_lateral_error_is_the_mean_absolute_offset_error() -> None:
    """Per-frame absolute errors average out, with the sign removed first."""
    results = [_perception(0, -0.5, []), _perception(1, 0.0, [])]
    truth = [_truth(0, -0.4, {}), _truth(1, 0.2, {})]

    assert lateral_error(results, truth, camera=CAMERA) == pytest.approx(0.15)  # (0.1 + 0.2) / 2


def test_lateral_error_uses_absolute_value() -> None:
    """Sign must not cancel: -0.5 against +0.5 is a one-metre error, not zero."""
    results = [_perception(0, -0.5, [])]
    truth = [_truth(0, 0.5, {})]

    assert lateral_error(results, truth, camera=CAMERA) == pytest.approx(1.0)


def test_lateral_error_joins_on_frame_id() -> None:
    """Frames present on only one side are ignored, never counted as zero error."""
    results = [_perception(0, 0.0, []), _perception(2, 5.0, [])]  # frame 2 has no truth
    truth = [_truth(0, 0.0, {}), _truth(3, 5.0, {})]  # frame 3 has no result

    assert lateral_error(results, truth, camera=CAMERA) == pytest.approx(0.0)


def test_lateral_error_skips_invalid_lanes() -> None:
    """An extractor that did not measure must not count as a wrong measurement."""
    lane = _lane(lateral_offset=-3.0, valid=False)
    results = [
        PerceptionResult(frame_id=0, timestamp=0.0, lane=lane, objects=[]),
        _perception(1, 0.1, []),
    ]
    truth = [_truth(0, 0.0, {}), _truth(1, 0.0, {})]

    assert lateral_error(results, truth, camera=CAMERA) == pytest.approx(0.1)


def test_lateral_error_skips_frames_without_ground_truth_offset() -> None:
    """A ground-truth sample with no lane offset cannot be compared to anything."""
    results = [_perception(0, 5.0, []), _perception(1, 0.2, [])]
    truth = [_truth(0, None, {}), _truth(1, 0.0, {})]

    assert lateral_error(results, truth, camera=CAMERA) == pytest.approx(0.2)


def test_lateral_error_is_nan_when_nothing_is_comparable() -> None:
    """No comparable frames must read as NaN, never as a perfect zero."""
    results = [_perception(0, 0.0, [])]
    truth = [_truth(1, 0.0, {})]

    assert math.isnan(lateral_error(results, truth, camera=CAMERA))


def test_distance_mae_is_identity_free() -> None:
    """Estimates and truth are matched by closeness, not by any id.

    There is no id linking a ``TrackedObject`` to a ground-truth entry yet, so each
    measurement is paired with the nearest unused true distance. Reordering either side
    must not change the result.
    """
    results = [_perception(0, 0.0, [12.0, 8.0, 10.0])]
    truth = [_truth(0, 0.0, {1: 10.5, 2: 7.5, 3: 11.5})]

    assert distance_mae(results, truth) == pytest.approx(0.5)


def test_distance_mae_averages_over_frames_and_ignores_none() -> None:
    """Unmeasured distances are skipped; the mean spans every comparable pair."""
    results = [
        _perception(0, 0.0, [10.0, None]),  # None is not a measurement
        _perception(1, 0.0, [4.0]),
    ]
    truth = [_truth(0, 0.0, {1: 10.4}), _truth(1, 0.0, {1: 4.6})]

    assert distance_mae(results, truth) == pytest.approx(0.5)  # (0.4 + 0.6) / 2


def test_distance_mae_matches_the_nearest_unused_truth() -> None:
    """Each measurement is scored against the closest true distance left in the frame.

    Extra entries on either side are ignored: a phantom detection with nothing near it
    (or a true object no detector reported) does not inflate a *distance* metric, which
    scores readings rather than recall. This matching is the identity-free stand-in
    until the shared types carry a track-to-ground-truth id mapping.
    """
    results = [_perception(0, 0.0, [10.0])]
    truth = [_truth(0, 0.0, {1: 10.5, 2: 3.0})]  # the 3 m entry is a missed-object extra

    assert distance_mae(results, truth) == pytest.approx(0.5)

    phantom = [_perception(0, 0.0, [2.0, 10.0])]  # the 2 m reading has no true object
    assert distance_mae(phantom, [_truth(0, 0.0, {1: 10.5})]) == pytest.approx(0.5)


def test_distance_mae_is_nan_when_nothing_is_comparable() -> None:
    """Empty or fully unmeasured inputs must not read as a perfect score."""
    results = [_perception(0, 0.0, [])]
    truth = [_truth(0, 0.0, {})]

    assert math.isnan(distance_mae(results, truth))


def test_distance_mae_skips_non_finite_readings() -> None:
    """One NaN or inf distance must not propagate into the whole mean.

    The adapter converts unusable depth samples to NaN, so estimates and ground truth
    can both carry non-finite values; they are dropped before matching.
    """
    results = [_perception(0, 0.0, [float("nan"), float("inf"), 10.0])]
    truth = [_truth(0, 0.0, {1: 10.5, 2: float("nan")})]

    assert distance_mae(results, truth) == pytest.approx(0.5)


def test_distance_mae_scores_a_near_estimate_against_a_far_truth() -> None:
    """The 4 m limit belongs to the ground truth, not to the estimate.

    An estimate of 3.9 m for an object whose true distance is 10 m is a six-metre
    error and must be scored, not discarded into a NaN.
    """
    results = [_perception(0, 0.0, [3.9])]
    truth = [_truth(0, 0.0, {1: 10.0})]

    assert distance_mae(results, truth) == pytest.approx(6.1)


def test_distance_mae_excludes_unreliable_truth_but_keeps_other_readings() -> None:
    """Only the unreliable near-field *truth* is dropped before matching.

    A near estimate that has no remaining truth to match is simply left over, exactly
    like any unmatched reading, instead of inflating the error.
    """
    results = [_perception(0, 0.0, [3.0, 10.0])]
    truth = [_truth(0, 0.0, {1: 3.2, 2: 10.5})]  # the 3.2 m truth is not trusted

    assert distance_mae(results, truth) == pytest.approx(0.5)


def test_distance_mae_is_nan_when_only_the_near_field_has_truth() -> None:
    """A frame whose only ground truth sits under the reliability floor yields NaN."""
    results = [_perception(0, 0.0, [3.0])]
    truth = [_truth(0, 0.0, {1: 3.2})]

    assert math.isnan(distance_mae(results, truth))


def test_distance_mae_keeps_the_reliability_boundary_inclusive() -> None:
    """4.0 m is the documented boundary, and it is a usable distance."""
    results = [_perception(0, 0.0, [4.0])]
    truth = [_truth(0, 0.0, {1: 4.0})]

    assert distance_mae(results, truth) == pytest.approx(0.0)


def _circle_lane(radius_m: float, offset_m: float, heading_rad: float, left_bend: bool):
    """Exact lane geometry for a car on a circular lane, as seen from two points.

    The rear axle sits ``offset_m`` left of a lane centre of radius ``radius_m``, the car
    points ``heading_rad`` left of the lane direction, and the camera's ground point is
    the calibration's forward offset ahead. Returns the ideal camera-point measurement
    (offset and heading relative to the lane there) and the true rear-axle offset.
    """
    side = 1.0 if left_bend else -1.0
    centre = (0.0, side * radius_m)

    def offset_and_direction(x: float, y: float) -> tuple[float, float]:
        r = math.hypot(x - centre[0], y - centre[1])
        offset = side * (radius_m - r)
        direction = math.atan2(y - centre[1], x - centre[0]) + side * math.pi / 2
        return offset, direction

    rear = (0.0, centre[1] - side * (radius_m - side * offset_m))  # offset_m left of centre
    truth, lane_direction = offset_and_direction(*rear)
    yaw = lane_direction + heading_rad
    d = CAMERA.forward_offset_m
    camera_point = (rear[0] + d * math.cos(yaw), rear[1] + d * math.sin(yaw))
    camera_offset, camera_direction = offset_and_direction(*camera_point)
    camera_heading = (yaw - camera_direction + math.pi) % (2 * math.pi) - math.pi
    return camera_offset, camera_heading, truth


@pytest.mark.parametrize("left_bend", [True, False])
@pytest.mark.parametrize("offset_m", [-1.0, 0.0, 0.3, 1.0])
@pytest.mark.parametrize("heading_rad", [-0.15, 0.0, 0.05, 0.15])
def test_lane_offsets_are_scored_at_the_vehicle_origin_on_a_bend(
    left_bend: bool, offset_m: float, heading_rad: float
) -> None:
    """On the 20 m avnav bend, the moved estimate is within the curvature term of truth.

    Only the unreported curvature term remains after the move, about
    d**2 / (2 R) = 0.074 m here, whatever the offset and heading.
    """
    radius_m = 20.0
    camera_offset, camera_heading, truth = _circle_lane(radius_m, offset_m, heading_rad, left_bend)
    lane = LaneResult(
        lateral_offset=camera_offset, heading_error=camera_heading, confidence=1.0, valid=True
    )
    result = PerceptionResult(frame_id=1, timestamp=0.0, lane=lane)

    error = lateral_error([result], [_truth(1, truth, {})], camera=CAMERA)

    curvature_term = CAMERA.forward_offset_m**2 / (2 * radius_m)
    assert error == pytest.approx(abs(lane.lateral_offset_at_vehicle_origin(CAMERA) - truth))
    assert error <= 1.2 * curvature_term


def test_scoring_the_camera_point_directly_would_be_four_times_worse_on_the_bend() -> None:
    """The worst case is what matters for a metric, so compare the worst cases.

    For a car that follows the bend, the camera point can happen to sit near the
    rear-axle offset, so the move does not help every single frame. Across offsets and
    headings, though, the direct comparison is off by up to about 0.33 m and the moved
    estimate by at most about 0.085 m.
    """
    direct, moved = [], []
    for left_bend in (True, False):
        for offset_m in (-1.0, -0.3, 0.0, 0.3, 1.0):
            for heading_rad in (-0.15, -0.05, 0.0, 0.05, 0.15):
                camera_offset, camera_heading, truth = _circle_lane(
                    20.0, offset_m, heading_rad, left_bend
                )
                lane = LaneResult(
                    lateral_offset=camera_offset,
                    heading_error=camera_heading,
                    confidence=1.0,
                    valid=True,
                )
                direct.append(abs(camera_offset - truth))
                moved.append(abs(lane.lateral_offset_at_vehicle_origin(CAMERA) - truth))

    assert max(direct) == pytest.approx(0.33, abs=0.01)
    assert max(moved) == pytest.approx(0.085, abs=0.01)


def test_on_a_straight_lane_the_move_is_exact_to_first_order() -> None:
    """Pointing 0.1 rad left on a straight lane puts the camera 1.72 sin(0.1) m further left."""
    d = CAMERA.forward_offset_m
    lane = LaneResult(
        lateral_offset=0.2 + d * math.sin(0.1), heading_error=0.1, confidence=1.0, valid=True
    )

    assert lane.lateral_offset_at_vehicle_origin(CAMERA) == pytest.approx(0.2, abs=2e-3)


def test_an_invalid_lane_has_no_offset_to_move() -> None:
    with pytest.raises(ValueError, match="invalid"):
        _lane(0.4, valid=False).lateral_offset_at_vehicle_origin(CAMERA)

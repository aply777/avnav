"""Latency compensation: a stale lane, object or sign moved to where the car is now."""

from __future__ import annotations

import math

import numpy as np
import pytest

from avnav.core.common import (
    CameraIntrinsics,
    EgoMotion,
    LaneResult,
    ObjectClass,
    SignClass,
    TrackedObject,
    TrafficSign,
)
from avnav.core.localisation.latency import transport_lane, transport_observations
from avnav.core.perception.traffic_light_classifier import (
    TrafficLightColourPrediction,
    TrafficLightReading,
)

CAMERA = CameraIntrinsics(
    fx=585.8, fy=585.8, cx=320.0, cy=160.0, height_m=1.78, pitch_rad=0.0, forward_offset_m=1.72
)


def _motion(before: tuple[float, float, float], after: tuple[float, float, float]) -> EgoMotion:
    """The motion between two world poses ``(x, y, yaw)``, as an estimator reports it."""
    dx, dy = _in_frame(after[:2], before)
    return EgoMotion(0.0, 0.2, dx, dy, after[2] - before[2], valid=True)


def _in_frame(point, pose) -> tuple[float, float]:
    x, y, yaw = pose
    dx, dy = point[0] - x, point[1] - y
    return math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy


def _measure_circle(pose, *, radius: float, centreline_to_m: float = 20.0) -> LaneResult:
    """The lane a perfect tracker reports from ``pose`` for a left bend about (0, radius)."""
    x, y, yaw = pose
    camera = (
        x + CAMERA.forward_offset_m * math.cos(yaw),
        y + CAMERA.forward_offset_m * math.sin(yaw),
    )
    # Walk along the camera's lateral axis to the circle: camera + t * (-sin yaw, cos yaw).
    ux, uy = -math.sin(yaw), math.cos(yaw)
    px, py = camera[0], camera[1] - radius
    half_b = px * ux + py * uy
    root = math.sqrt(half_b**2 - (px**2 + py**2 - radius**2))
    t = min(-half_b + root, -half_b - root, key=abs)  # The crossing nearer the camera.
    lane_x, lane_y = camera[0] + t * ux, camera[1] + t * uy
    lane_direction = math.atan2(lane_y - radius, lane_x) + math.pi / 2
    centreline = []
    for step in range(400):
        angle = -math.pi / 2 + step * 0.002
        forward, left = _in_frame(
            (radius * math.cos(angle), radius + radius * math.sin(angle)), (*camera, yaw)
        )
        if 5.0 <= forward <= centreline_to_m:
            centreline.append((forward, left))
    return LaneResult(
        lateral_offset=-t,
        heading_error=math.atan2(math.sin(yaw - lane_direction), math.cos(yaw - lane_direction)),
        centreline=centreline,
        confidence=0.9,
        valid=True,
    )


def test_no_motion_changes_nothing() -> None:
    lane = _measure_circle((0.0, 0.3, 0.05), radius=30.0)
    moved = transport_lane(lane, EgoMotion(0.0, 0.0, 0.0, 0.0, 0.0, valid=True), CAMERA)

    assert moved.lateral_offset == pytest.approx(lane.lateral_offset, abs=1e-12)
    assert moved.heading_error == pytest.approx(lane.heading_error, abs=1e-12)
    np.testing.assert_allclose(moved.centreline, lane.centreline, atol=1e-12)


def test_a_car_drifting_on_a_straight_lane_drifts_further() -> None:
    """Pointing 0.1 rad left of the lane, 2 m of travel adds 2 * tan(0.1) m of offset."""
    lane = LaneResult(lateral_offset=0.5, heading_error=0.1, confidence=0.9, valid=True)
    moved = transport_lane(lane, EgoMotion(0.0, 0.2, 2.0, 0.0, 0.0, valid=True), CAMERA)

    assert moved.lateral_offset == pytest.approx(0.5 + 2.0 * math.tan(0.1))
    assert moved.heading_error == pytest.approx(0.1)


def test_a_car_following_a_bend_stays_on_it() -> None:
    """3 m along a 30 m bend: the lane turns with the car, so offset and heading hold.

    Moving only the straight line would subtract the car's 0.1 rad turn from a lane that
    turned by the same amount; the curvature from the centreline is what prevents that.
    """
    radius = 30.0
    before = (0.0, 0.0, 0.0)
    angle = 3.0 / radius
    after = (radius * math.sin(angle), radius * (1 - math.cos(angle)), angle)
    lane = _measure_circle(before, radius=radius)

    moved = transport_lane(lane, _motion(before, after), CAMERA)
    truth = _measure_circle(after, radius=radius)
    straight_only = transport_lane(
        LaneResult(lane.lateral_offset, lane.heading_error, confidence=0.9, valid=True),
        _motion(before, after),
        CAMERA,
    )

    assert moved.lateral_offset == pytest.approx(truth.lateral_offset, abs=0.02)
    assert moved.heading_error == pytest.approx(truth.heading_error, abs=0.01)
    assert abs(straight_only.heading_error - truth.heading_error) > 0.09


@pytest.mark.parametrize("after", [(2.4, 0.3, 0.12), (1.6, -0.2, -0.05), (0.0, 0.0, 0.1)])
def test_any_pose_change_reads_the_lane_as_measured_from_the_new_pose(after) -> None:
    """Off the centre and turning freely, including a turn on the spot about the axle."""
    radius = 40.0
    before = (0.0, 0.4, 0.04)
    lane = _measure_circle(before, radius=radius)

    moved = transport_lane(lane, _motion(before, after), CAMERA)
    truth = _measure_circle(after, radius=radius)

    assert moved.lateral_offset == pytest.approx(truth.lateral_offset, abs=0.02)
    assert moved.heading_error == pytest.approx(truth.heading_error, abs=0.01)


def test_the_centreline_moves_with_the_car() -> None:
    lane = LaneResult(0.0, 0.0, centreline=[(10.0, 0.0), (20.0, 1.0)], confidence=0.9, valid=True)
    moved = transport_lane(lane, EgoMotion(0.0, 0.2, 2.0, 0.0, 0.0, valid=True), CAMERA)

    np.testing.assert_allclose(moved.centreline, [(8.0, 0.0), (18.0, 1.0)])


def test_an_invalid_lane_is_left_alone_and_unknown_motion_invalidates_a_valid_one() -> None:
    invalid = LaneResult(lateral_offset=0.0, heading_error=0.0)
    unknown = EgoMotion.unavailable(0.0, 0.2, "outside_history")
    valid = LaneResult(lateral_offset=0.3, heading_error=0.02, confidence=0.8, valid=True)

    assert transport_lane(invalid, unknown, CAMERA) is invalid
    moved = transport_lane(valid, unknown, CAMERA)
    assert moved.valid is False
    assert valid.valid is True


def _box_seen_from(pose, point, *, size_m: float, height_m: float) -> tuple[tuple, float]:
    """Project a static square sign at world ``point`` into the camera at ``pose``."""
    forward, left = _in_frame(point, pose)
    depth = forward - CAMERA.forward_offset_m
    centre_u = CAMERA.cx - left * CAMERA.fx / depth
    centre_v = CAMERA.cy + (CAMERA.height_m - height_m) * CAMERA.fy / depth
    half = size_m * CAMERA.fx / depth / 2.0
    return (centre_u - half, centre_v - half, centre_u + half, centre_v + half), depth


@pytest.mark.parametrize("after", [(2.0, 0.0, 0.0), (2.4, 0.3, 0.12), (1.0, -0.1, -0.08)])
def test_a_static_sign_reads_as_it_would_from_the_new_pose(after) -> None:
    before = (0.0, 0.0, 0.0)
    landmark = (24.0, -3.0)
    bbox, depth = _box_seen_from(before, landmark, size_m=0.75, height_m=2.0)
    sign = TrafficSign(cls=SignClass.STOP, bbox=bbox, score=0.9, distance_m=depth)

    (moved,) = transport_observations([sign], _motion(before, after), CAMERA)
    bbox_now, depth_now = _box_seen_from(after, landmark, size_m=0.75, height_m=2.0)

    assert moved.distance_m == pytest.approx(depth_now)
    assert moved.bbox == pytest.approx(bbox_now)
    assert sign.distance_m == pytest.approx(depth)  # The input is not changed.
    # A pinhole size check reads the same physical size as at the capture.
    width = (moved.bbox[2] - moved.bbox[0]) * moved.distance_m / CAMERA.fx
    assert width == pytest.approx(0.75)


def test_a_traffic_light_reading_uses_the_same_structural_transport_contract() -> None:
    reading = TrafficLightReading(
        bbox=(300.0, 80.0, 340.0, 140.0),
        detector_score=0.9,
        colour=TrafficLightColourPrediction("red", 0.95, (0.02, 0.03, 0.95)),
        distance_m=10.0,
        image_size_px=(640, 320),
    )

    (moved,) = transport_observations(
        [reading], EgoMotion(0.0, 0.2, 1.0, 0.0, 0.0, valid=True), CAMERA
    )

    assert moved.distance_m == pytest.approx(9.0)
    assert moved.bbox != reading.bbox
    assert moved.colour is reading.colour
    assert moved.image_size_px == (640, 320)


def test_an_object_the_car_has_reached_is_kept_at_zero_distance() -> None:
    obstacle = TrackedObject(
        track_id=3,
        cls=ObjectClass.OBSTACLE,
        bbox=(300.0, 150.0, 340.0, 200.0),
        score=0.8,
        distance_m=1.5,
    )
    (moved,) = transport_observations(
        [obstacle], EgoMotion(0.0, 0.2, 2.0, 0.0, 0.0, valid=True), CAMERA
    )

    assert moved.distance_m == 0.0
    assert moved.bbox == obstacle.bbox
    assert moved.track_id == 3


def test_unmeasured_items_and_unknown_motion_copy_the_items_unchanged() -> None:
    unmeasured = TrafficSign(cls=SignClass.SPEED_LIMIT, bbox=(1.0, 2.0, 3.0, 4.0), score=0.5)
    measured = TrafficSign(cls=SignClass.STOP, bbox=(1.0, 2.0, 3.0, 4.0), score=0.5, distance_m=9.0)
    unknown = EgoMotion.unavailable(0.0, 0.2, "broken_history")

    moved = transport_observations([unmeasured, measured], unknown, CAMERA)

    assert moved == [unmeasured, measured]
    assert moved[0] is not unmeasured

"""Synthetic and recorded-data regression tests for Workstream A's local lane map."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import CameraIntrinsics, EgoMotion, LaneResult
from avnav.core.navigation.local_lane_map import LocalLaneMap
from avnav.core.perception.lane_tracker import LaneTracker
from tools.analyse_lane_evidence import _segmentation_png_to_mask


def _camera(forward_offset_m: float = 1.72) -> CameraIntrinsics:
    return CameraIntrinsics(
        fx=500.0,
        fy=500.0,
        cx=320.0,
        cy=160.0,
        height_m=1.78,
        pitch_rad=0.0,
        forward_offset_m=forward_offset_m,
    )


def _lane(
    points: list[tuple[float, float]],
    *,
    confidence: float = 0.9,
    valid: bool = True,
) -> LaneResult:
    return LaneResult(
        lateral_offset=0.0,
        heading_error=0.0,
        centreline=points,
        confidence=confidence,
        valid=valid,
    )


def _motion(
    *,
    start_s: float = 0.0,
    duration_s: float = 0.1,
    forward_m: float = 0.0,
    left_m: float = 0.0,
    heading_rad: float = 0.0,
) -> EgoMotion:
    return EgoMotion(
        t_from_s=start_s,
        t_to_s=start_s + duration_s,
        dx_m=forward_m,
        dy_m=left_m,
        dpsi_rad=heading_rad,
        valid=True,
    )


def _seed(lane_map: LocalLaneMap, points: list[tuple[float, float]]) -> None:
    lane_map.advance(_motion())
    lane_map.observe(_lane(points), _camera())


def _assert_points(
    actual: tuple[tuple[float, float], ...],
    expected: tuple[tuple[float, float], ...],
    *,
    absolute_tolerance: float | None = None,
) -> None:
    assert len(actual) == len(expected)
    for actual_point, expected_point in zip(actual, expected, strict=True):
        assert actual_point == pytest.approx(expected_point, abs=absolute_tolerance)


def test_observation_moves_camera_points_into_the_vehicle_frame() -> None:
    lane_map = LocalLaneMap(
        minimum_path_points=1,
        minimum_near_path_points=1,
        minimum_near_span_m=0.0,
        maximum_near_forward_m=5.0,
    )

    lane_map.advance(_motion())
    lane_map.observe(_lane([(2.0, 0.2)]), _camera(forward_offset_m=1.72))
    path = lane_map.path()

    _assert_points(path.points, ((3.72, 0.2),))
    assert path.valid is True


@pytest.mark.parametrize(
    "lane",
    [
        _lane([(1.0, 0.0)], valid=False),
        _lane([(1.0, 0.0)], confidence=0.1),
    ],
)
def test_unreliable_observation_does_not_seed_the_map(lane: LaneResult) -> None:
    lane_map = LocalLaneMap(minimum_observation_confidence=0.25)
    lane_map.observe(lane, _camera())

    assert lane_map.path().points == ()


def test_forward_motion_moves_retained_points_towards_the_vehicle() -> None:
    lane_map = LocalLaneMap(minimum_path_points=1)
    _seed(lane_map, [(8.28, 1.0)])  # 10 m ahead of the rear axle after the 1.72 m offset.

    lane_map.advance(_motion(forward_m=2.0))

    _assert_points(lane_map.path().points, ((8.0, 1.0),))


def test_left_turn_uses_the_shared_ego_motion_transform() -> None:
    lane_map = LocalLaneMap(minimum_path_points=1, maximum_forward_m=40.0)
    _seed(lane_map, [(8.28, 0.0)])

    lane_map.advance(_motion(heading_rad=math.pi / 2.0))

    _assert_points(lane_map.path().points, ((0.0, -10.0),), absolute_tolerance=1e-12)


def test_nearby_observation_uses_predict_correct_fusion() -> None:
    lane_map = LocalLaneMap(
        minimum_path_points=1,
        maximum_near_forward_m=20.0,
        range_variance_per_m=0.0,
        process_variance_per_s=0.0,
        process_variance_per_m=0.0,
        process_variance_per_rad=0.0,
    )
    _seed(lane_map, [(8.28, 0.0)])
    before_confidence = lane_map.path().confidence

    lane_map.observe(_lane([(8.28, 0.4)]), _camera())
    path = lane_map.path()

    assert len(path.points) == 1
    assert path.points[0] == pytest.approx((10.0, 0.2))
    assert path.confidence > before_confidence
    assert path.mean_residual_m == pytest.approx(0.4)


def test_observation_that_jumps_to_another_lane_is_rejected() -> None:
    lane_map = LocalLaneMap(
        minimum_path_points=1,
        maximum_near_forward_m=20.0,
    )
    _seed(lane_map, [(4.28, 0.0), (8.28, 0.0), (12.28, 0.0)])
    before = lane_map.path().points

    lane_map.observe(_lane([(4.28, -5.0), (8.28, -5.0), (12.28, -5.0)]), _camera())

    assert lane_map.path().points == before


def test_observation_within_the_innovation_gate_still_fuses() -> None:
    lane_map = LocalLaneMap(
        minimum_path_points=1,
        maximum_near_forward_m=20.0,
    )
    _seed(lane_map, [(4.28, 0.0), (8.28, 0.0), (12.28, 0.0)])
    before = lane_map.path().points

    lane_map.observe(_lane([(4.28, 0.6), (8.28, 0.6), (12.28, 0.6)]), _camera())

    assert lane_map.path().points != before


def test_transport_uncertainty_reduces_confidence_with_elapsed_time() -> None:
    lane_map = LocalLaneMap(
        minimum_path_points=1,
        maximum_near_forward_m=20.0,
        process_variance_per_s=0.5,
        process_variance_per_m=0.0,
        process_variance_per_rad=0.0,
    )
    _seed(lane_map, [(3.28, 0.0)])
    initial_confidence = lane_map.path().confidence

    lane_map.advance(_motion(duration_s=0.5))

    assert lane_map.path().confidence < initial_confidence


def test_point_lifetime_depends_on_seconds_not_call_count() -> None:
    fast = LocalLaneMap(minimum_path_points=1, maximum_age_s=1.0)
    slow = LocalLaneMap(minimum_path_points=1, maximum_age_s=1.0)
    _seed(fast, [(3.28, 0.0)])
    _seed(slow, [(3.28, 0.0)])

    for index in range(10):
        fast.advance(_motion(start_s=index * 0.1, duration_s=0.1))
    for index in range(5):
        slow.advance(_motion(start_s=index * 0.2, duration_s=0.2))

    assert fast.path().points
    assert slow.path().points
    fast.advance(_motion(start_s=1.0, duration_s=0.01))
    slow.advance(_motion(start_s=1.0, duration_s=0.01))
    assert fast.path().points == ()
    assert slow.path().points == ()


def test_slow_motion_keeps_points_until_they_reach_the_near_field() -> None:
    """At 1 m/s, points need about five seconds to travel from camera range to 0--3 m."""
    lane_map = LocalLaneMap()
    _seed(lane_map, [(5.0, 0.0), (6.0, 0.0), (8.0, 0.0)])

    for index in range(50):
        lane_map.advance(_motion(start_s=index * 0.1, duration_s=0.1, forward_m=0.1))

    path = lane_map.path()
    assert path.valid
    assert path.nearest_forward_m == pytest.approx(1.72)


def test_default_distance_cap_keeps_points_after_twelve_metres_of_travel() -> None:
    """At 6 m/s, the new default must not expire points sooner than the old 2 s limit."""
    lane_map = LocalLaneMap(
        minimum_path_points=1,
        maximum_near_forward_m=40.0,
    )
    _seed(lane_map, [(20.0, 0.0)])

    lane_map.advance(_motion(duration_s=2.0, forward_m=12.0))

    path = lane_map.path()
    assert len(path.points) == 1
    assert path.points[0][0] == pytest.approx(9.72)


def test_unobserved_distance_prunes_a_point_even_within_the_time_cap() -> None:
    lane_map = LocalLaneMap(
        minimum_path_points=1,
        maximum_near_forward_m=40.0,
        maximum_unobserved_travel_m=1.0,
    )
    _seed(lane_map, [(28.28, 0.0)])

    lane_map.advance(_motion(duration_s=0.1, forward_m=1.01))

    assert lane_map.path().points == ()


def test_elapsed_time_cap_removes_evidence_while_stopped() -> None:
    lane_map = LocalLaneMap(
        minimum_path_points=1,
        maximum_near_forward_m=10.0,
        maximum_age_s=3.0,
    )
    _seed(lane_map, [(3.28, 0.0)])

    lane_map.advance(_motion(duration_s=3.01))

    assert lane_map.path().points == ()


def test_short_stop_keeps_a_valid_near_field_path_for_restart() -> None:
    lane_map = LocalLaneMap()
    _seed(lane_map, [(0.0, 0.0), (1.0, 0.0), (4.0, 0.0)])

    lane_map.advance(_motion(duration_s=5.0))
    stopped = lane_map.path()
    lane_map.advance(_motion(start_s=5.0, duration_s=0.5, forward_m=0.5))

    assert stopped.valid
    assert lane_map.path().valid


@pytest.mark.parametrize("motion", [None, EgoMotion.unavailable(0.0, 0.1, "unhealthy")])
def test_missing_or_invalid_motion_discards_history(motion: EgoMotion | None) -> None:
    lane_map = LocalLaneMap(minimum_path_points=1)
    _seed(lane_map, [(3.28, 0.0)])

    lane_map.advance(motion)

    assert lane_map.path().points == ()


def test_path_is_invalid_without_near_field_coverage() -> None:
    lane_map = LocalLaneMap(minimum_path_points=3, maximum_near_forward_m=3.0)
    _seed(lane_map, [(4.28, 0.0), (8.28, 0.0), (12.28, 0.0)])

    path = lane_map.path()

    assert path.nearest_forward_m == pytest.approx(6.0)
    assert path.valid is False


def test_path_is_invalid_with_only_one_near_field_point() -> None:
    lane_map = LocalLaneMap(minimum_path_points=3, maximum_near_forward_m=3.0)
    _seed(lane_map, [(0.28, 0.0), (4.28, 0.0), (8.28, 0.0)])

    path = lane_map.path()

    assert path.nearest_forward_m == pytest.approx(2.0)
    assert path.valid is False


def test_path_requires_near_field_points_with_forward_span() -> None:
    lane_map = LocalLaneMap(minimum_path_points=3, maximum_near_forward_m=3.0)
    _seed(lane_map, [(0.28, 0.0), (0.48, 0.0), (4.28, 0.0)])

    assert lane_map.path().valid is False

    lane_map.reset()
    _seed(lane_map, [(0.28, 0.0), (0.88, 0.0), (4.28, 0.0)])

    assert lane_map.path().valid is True


def test_current_observation_reseeds_but_stays_invalid_until_motion_recovers() -> None:
    lane_map = LocalLaneMap(
        minimum_path_points=1,
        minimum_near_path_points=1,
        minimum_near_span_m=0.0,
        maximum_near_forward_m=5.0,
    )
    _seed(lane_map, [(3.28, 0.0)])
    lane_map.advance(None)

    lane_map.observe(_lane([(2.28, 1.0)]), _camera())

    reset_path = lane_map.path()
    _assert_points(reset_path.points, ((4.0, 1.0),))
    assert reset_path.valid is False

    lane_map.advance(_motion(start_s=0.1))
    assert lane_map.path().valid is True


def _headings(track: np.ndarray) -> list[float]:
    headings: list[float] = []
    yaw = 0.0
    for index in range(len(track)):
        before = track[max(0, index - 1)]
        after = track[min(len(track) - 1, index + 1)]
        delta = after - before
        distance = math.hypot(float(delta[0]), float(delta[1]))
        if distance > 0.05:
            yaw = math.atan2(float(delta[1]), float(delta[0]))
        headings.append(yaw)
    return headings


def _offset_at_vehicle(
    points: tuple[tuple[float, float], ...], near_m: float = 3.0
) -> float | None:
    near = [(forward, left) for forward, left in points if 0.0 <= forward <= near_m]
    if len(near) < 2 or np.ptp([forward for forward, _ in near]) < 0.5:
        return None
    _, intercept = np.polyfit(*np.asarray(near).T, 1)
    return -float(intercept)


def _replay_recording(
    step: int, recording: str = "01_left_bend_clear"
) -> tuple[int, int, float, float]:
    directory = Path(__file__).parent / "data" / "recordings" / recording
    frames = json.loads((directory / "labels.json").read_text(encoding="utf-8"))["frames"]
    masks = sorted((directory / "seg").glob("*.png"))
    positions = np.asarray([frame["ego_position"][:2] for frame in frames])
    yaw = _headings(positions)
    camera = webots_camera_intrinsics()
    tracker = LaneTracker(camera)
    lane_map = LocalLaneMap()
    previous: int | None = None
    covered = 0
    total = 0
    baseline_errors: list[float] = []
    map_errors: list[float] = []

    for index in range(0, len(frames), step):
        lane = tracker.extract(_segmentation_png_to_mask(masks[index]))
        if previous is None:
            motion = None
        else:
            displacement_world = positions[index] - positions[previous]
            cosine = math.cos(yaw[previous])
            sine = math.sin(yaw[previous])
            motion = EgoMotion(
                t_from_s=previous * 0.1,
                t_to_s=index * 0.1,
                dx_m=float(cosine * displacement_world[0] + sine * displacement_world[1]),
                dy_m=float(-sine * displacement_world[0] + cosine * displacement_world[1]),
                dpsi_rad=(yaw[index] - yaw[previous] + math.pi) % (2 * math.pi) - math.pi,
                valid=True,
            )
        lane_map.advance(motion)
        lane_map.observe(lane, camera)
        path = lane_map.path()
        previous = index
        total += 1

        estimate = _offset_at_vehicle(path.points) if path.valid else None
        if estimate is None:
            continue
        covered += 1
        if not lane.valid:
            continue
        truth = float(frames[index]["lane_offset_true"])
        baseline_errors.append(abs(lane.lateral_offset_at_vehicle_origin(camera) - truth))
        map_errors.append(abs(estimate - truth))

    return (
        covered,
        total,
        float(np.percentile(baseline_errors, 95)),
        float(np.percentile(map_errors, 95)),
    )


@pytest.mark.parametrize("step", [1, 2], ids=["10_hz", "5_hz"])
def test_recording_replay_has_near_coverage_and_improves_p95(step: int) -> None:
    """Oracle motion and perfect segmentation isolate the map, not end-to-end runtime."""
    covered, total, baseline_p95, map_p95 = _replay_recording(step)

    assert covered / total >= 0.75
    assert map_p95 < baseline_p95


@pytest.mark.parametrize("recording", ["01_left_bend_clear", "06_right_bend"])
def test_slow_bend_replays_keep_near_field_coverage(recording: str) -> None:
    """Distance-aware retention covers both bend directions despite their low-speed ticks."""
    covered, total, _, _ = _replay_recording(2, recording)

    assert covered / total >= 0.90

"""assess_safety judges every object in the ego lane and acts on the most urgent one."""

from __future__ import annotations

import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import LaneResult, ObjectClass, SafetyLevel, TrackedObject
from avnav.core.perception.distance import assess_safety

CAMERA = webots_camera_intrinsics()  # 640x320, fx = 585.8, cx = 320

STRAIGHT = LaneResult(
    lateral_offset=0.0,
    heading_error=0.0,
    centreline=[(float(f), 0.0) for f in range(5, 31, 5)],
    confidence=0.9,
    valid=True,
)
BEND = LaneResult(  # The 20 m left bend: the lane centre is f**2 / 40 m to the left.
    lateral_offset=0.0,
    heading_error=0.0,
    centreline=[(float(f), f * f / 40.0) for f in range(5, 21)],
    confidence=0.9,
    valid=True,
)


def _at(track_id, forward_m, left_m, width_m, *, closing=None, cls=ObjectClass.VEHICLE):
    """An object whose box spans ``width_m`` around ``left_m``, at planar depth ``forward_m``."""
    u_left = CAMERA.cx - (left_m + width_m / 2) * CAMERA.fx / forward_m
    u_right = CAMERA.cx - (left_m - width_m / 2) * CAMERA.fx / forward_m
    return TrackedObject(
        track_id=track_id,
        cls=cls,
        bbox=(u_left, 140.0, u_right, 180.0),
        score=0.9,
        distance_m=forward_m,
        closing_speed_mps=closing,
        hits=3,
    )


def test_the_most_urgent_object_wins_not_the_nearest() -> None:
    """Weiyi's case: a receding car at 16 m, and one closing at 20 m/s from 20 m (TTC 1 s)."""
    receding = _at(1, 16.0, 0.0, 1.6, closing=-2.0)
    approaching = _at(2, 20.0, 0.0, 1.6, closing=20.0)

    state = assess_safety([receding, approaching], 8.0)

    assert state.level is SafetyLevel.STOP
    assert state.trigger_id == 2


def test_an_oncoming_car_in_the_other_lane_does_not_stop_the_ego() -> None:
    """At 20 m and 16 m/s of closing speed it would be a 1.25 s TTC, if it were in our lane."""
    oncoming = _at(1, 20.0, 3.5, 1.6, closing=16.0)

    assert assess_safety([oncoming], 8.0).level is SafetyLevel.STOP  # no lane given: counts
    assert assess_safety([oncoming], 8.0, camera=CAMERA, lane=STRAIGHT).level is SafetyLevel.CLEAR


def test_a_cone_on_the_shoulder_does_not_slow_the_ego() -> None:
    """The baseline world's cone, 2.45 m right, 12 m ahead; the lane edge is 1.75 m right."""
    cone = _at(1, 12.0, -2.45, 0.3, cls=ObjectClass.OBSTACLE)

    assert assess_safety([cone], 8.0).level is not SafetyLevel.CLEAR  # no lane given: counts
    assert assess_safety([cone], 8.0, camera=CAMERA, lane=STRAIGHT).level is SafetyLevel.CLEAR


def test_a_car_ahead_on_a_bend_still_counts() -> None:
    """15 m into the 20 m bend the lane centre is 5.6 m left; a straight corridor misses it."""
    ahead = _at(1, 15.0, 15.0**2 / 40.0, 1.6, closing=4.0)

    assert assess_safety([ahead], 8.0, camera=CAMERA, lane=BEND).level is SafetyLevel.SLOW_DOWN
    assert assess_safety([ahead], 8.0, camera=CAMERA, lane=STRAIGHT).level is SafetyLevel.CLEAR


def test_an_object_dead_ahead_counts_even_where_the_lane_turns_away() -> None:
    """A pedestrian straight ahead at the bend: if the car fails to turn, it hits them."""
    pedestrian = _at(1, 12.0, 0.0, 0.5, cls=ObjectClass.PEDESTRIAN)

    assert assess_safety([pedestrian], 8.0, camera=CAMERA, lane=BEND).level is not SafetyLevel.CLEAR


def test_a_car_parked_in_the_oncoming_lane_does_not_slow_the_ego() -> None:
    """Its measured inner edge is 2.0 m left, over the 1.75 m lane edge, with no extra margin."""
    parked = _at(1, 8.9, 2.9, 1.8)  # spans +2.0 to +3.8 m; 8.9 m at 8 m/s is a 1.1 s TTC

    assert assess_safety([parked], 8.0).level is SafetyLevel.STOP  # no lane given: counts
    assert assess_safety([parked], 8.0, camera=CAMERA, lane=STRAIGHT).level is SafetyLevel.CLEAR


@pytest.mark.parametrize("left_m", [0.0, 2.4, -2.4])
def test_an_object_in_or_across_the_lane_edge_counts(left_m: float) -> None:
    """A car straddling the lane edge (span 1.6 to 3.2 m) still overlaps the lane."""
    car = _at(1, 10.0, left_m, 1.6)

    assert assess_safety([car], 8.0, camera=CAMERA, lane=STRAIGHT).level is not SafetyLevel.CLEAR


def test_without_a_valid_lane_every_object_counts() -> None:
    """Where the lane is unknown, slowing for a cone beside it beats missing a car in it."""
    cone = _at(1, 12.0, -2.45, 0.3, cls=ObjectClass.OBSTACLE)
    lost = LaneResult(lateral_offset=0.0, heading_error=0.0, valid=False)

    assert assess_safety([cone], 8.0, camera=CAMERA, lane=lost).level is not SafetyLevel.CLEAR


def test_a_car_in_the_lane_still_counts_when_the_centreline_has_a_non_finite_point() -> None:
    """An unknown lane centre must not read as "not in the lane"; the object counts."""
    broken = LaneResult(
        lateral_offset=0.0,
        heading_error=0.0,
        centreline=[(5.0, 0.6), (10.0, float("nan")), (15.0, 5.6), (20.0, 10.0)],
        confidence=0.9,
        valid=True,
    )
    ahead = _at(1, 12.0, 12.0**2 / 40.0, 1.6, closing=4.0)  # in the bend lane, off the axis

    assert assess_safety([ahead], 8.0, camera=CAMERA, lane=broken).level is SafetyLevel.SLOW_DOWN


def test_an_object_beyond_the_centreline_is_not_filtered_by_lane() -> None:
    """Past the farthest centreline point the lane centre is unknown, so the object counts."""
    far_on_bend = _at(1, 30.0, 30.0**2 / 40.0, 1.6, closing=20.0)  # TTC 1.5 s, in the bend lane
    oncoming = _at(2, 35.0, 3.5, 1.6, closing=16.0)  # TTC 2.2 s, in the other lane

    assert assess_safety([far_on_bend], 8.0, camera=CAMERA, lane=BEND).level is SafetyLevel.STOP
    state = assess_safety([oncoming], 8.0, camera=CAMERA, lane=STRAIGHT)
    assert state.level is SafetyLevel.SLOW_DOWN  # the documented price of not extrapolating


def test_the_time_to_collision_of_an_excluded_object_is_recomputed() -> None:
    """An object outside the path must not keep a stale ttc_s from the tracker."""
    cone = _at(1, 12.0, -2.45, 0.3, closing=3.0, cls=ObjectClass.OBSTACLE)
    cone.ttc_s = 0.5

    state = assess_safety([cone], 8.0, camera=CAMERA, lane=STRAIGHT)

    assert state.level is SafetyLevel.CLEAR  # excluded from the decision
    assert cone.ttc_s == pytest.approx(4.0)  # 12 m at 3 m/s


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_objects_of_equal_severity_are_broken_by_distance(order: tuple[int, int]) -> None:
    """Both are STOP on distance alone; the nearer one is reported, whatever the order."""
    objects = [_at(1, 4.0, 0.0, 1.6), _at(2, 3.0, 0.0, 1.6)]

    state = assess_safety([objects[i] for i in order], 1.0)

    assert state.level is SafetyLevel.STOP
    assert state.trigger_id == 2
    assert state.trigger_distance == 3.0

"""The overtaker: when it overtakes a standing vehicle, and the path it gives (#26 stage 2)."""

from __future__ import annotations

import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import EgoMotion, LaneResult, ObjectClass, SegmentationClass, TrackedObject
from avnav.core.navigation.intersection_navigator import ground_grid
from avnav.core.navigation.overtaker import LaneChangeOvertaker, OvertakePlan

CAMERA = webots_camera_intrinsics()  # 640x320; 1.72 m ahead of the rear axle
LANE_WIDTH_M = 5.375
FRONT_M = 3.68
SPEED = 7.7  # the showcase route's speed on road(12) when the parked car comes into view

STRAIGHT = LaneResult(
    lateral_offset=0.0,
    heading_error=0.0,
    centreline=[(float(f), 0.0) for f in range(5, 26, 5)],  # in view to 25 m only
    confidence=0.9,
    valid=True,
)


def _at(track_id, forward_m, left_m=0.0, width_m=1.5, *, closing=SPEED, cls=ObjectClass.VEHICLE):
    """A tracked object spanning ``width_m`` around ``left_m``, at planar depth ``forward_m``."""
    u_left = CAMERA.cx - (left_m + width_m / 2) * CAMERA.fx / forward_m
    u_right = CAMERA.cx - (left_m - width_m / 2) * CAMERA.fx / forward_m
    return TrackedObject(
        track_id=track_id,
        cls=cls,
        bbox=(u_left, 140.0, u_right, 180.0),
        score=0.9,
        distance_m=forward_m,
        closing_speed_mps=closing,
        hits=5,
    )


def _road_mask(left_lane: str = "clear") -> np.ndarray:
    """Every pixel below the horizon road, but the left lane: ``clear``, ``kerb`` (not road
    from 12 to 30 m) or ``object`` (a vehicle from 20 to 21.5 m, the rest road)."""
    mask = np.zeros((320, 640), dtype=np.uint8)  # the Webots camera image
    forward, left = ground_grid(mask.shape, CAMERA)
    mask[np.isfinite(forward)] = int(SegmentationClass.ROAD)
    beside = np.abs(left - LANE_WIDTH_M) < 1.0
    if left_lane == "kerb":
        mask[beside & (forward >= 12.0) & (forward <= 30.0)] = int(SegmentationClass.BACKGROUND)
    elif left_lane == "object":
        mask[beside & (forward >= 20.0) & (forward <= 21.5)] = int(SegmentationClass.VEHICLE)
    return mask


def _tick(
    overtaker, objects, t, *, fresh=True, blocked=False, motion=None, mask=None, lane=STRAIGHT
):
    overtaker.update(
        objects=objects,
        lane=lane,
        mask=_road_mask() if mask is None else mask,
        camera=CAMERA,
        motion=motion,
        timestamp=t,
        speed=SPEED,
        fresh=fresh,
        blocked=blocked,
        front_bumper_m=FRONT_M,
    )


def _watch(overtaker, depths, **kwargs):
    """Fresh frames 0.2 s apart of one standing car, track 7, at these depths."""
    for k, depth in enumerate(depths):
        _tick(overtaker, [_at(7, depth)], 0.2 * k, **kwargs)


def test_a_car_standing_in_the_lane_is_overtaken_after_three_fresh_frames() -> None:
    overtaker = LaneChangeOvertaker()

    _tick(overtaker, [_at(7, 34.0)], 0.0)
    _tick(overtaker, [_at(7, 32.5)], 0.2)
    assert not overtaker.active
    _tick(overtaker, [_at(7, 31.0)], 0.4)

    assert overtaker.active
    assert overtaker.overtakes == 1


def test_beyond_the_lane_in_view_the_straight_lane_still_places_the_car() -> None:
    """The lane centre line ends at 25 m; the car at 31 m still counts as in the lane."""
    overtaker = LaneChangeOvertaker()

    _watch(overtaker, [34.0, 32.5, 31.0])

    assert overtaker.active


@pytest.mark.parametrize(
    ("make", "why"),
    [
        (lambda d: _at(7, d, closing=2.0), "it moves away from the ego at 5.7 m/s: a lead car"),
        (lambda d: _at(7, d, cls=ObjectClass.PEDESTRIAN), "a person is never overtaken"),
        (lambda d: _at(7, d, cls=ObjectClass.OBSTACLE), "only vehicles are overtaken"),
        (lambda d: _at(7, d, left_m=LANE_WIDTH_M), "it stands in the left lane, not ours"),
        (lambda d: _at(7, d, closing=None), "its closing speed is not known yet"),
    ],
)
def test_only_a_vehicle_standing_in_our_lane_is_overtaken(make, why) -> None:
    overtaker = LaneChangeOvertaker()

    for k, depth in enumerate([34.0, 32.5, 31.0, 29.5]):
        _tick(overtaker, [make(depth)], 0.2 * k)

    assert overtaker.overtakes == 0, why


def test_held_frames_do_not_count_towards_the_three() -> None:
    overtaker = LaneChangeOvertaker()

    _tick(overtaker, [_at(7, 34.0)], 0.0)
    for k in range(10):
        _tick(overtaker, [_at(7, 34.0)], 0.01 * (k + 1), fresh=False)

    assert not overtaker.active


def test_a_new_track_restarts_the_count() -> None:
    overtaker = LaneChangeOvertaker()

    _tick(overtaker, [_at(7, 34.0)], 0.0)
    _tick(overtaker, [_at(7, 32.5)], 0.2)
    _tick(overtaker, [_at(8, 31.0)], 0.4)

    assert not overtaker.active
    assert "1/3" in overtaker.last_state


def test_nothing_starts_while_something_else_governs_the_car() -> None:
    overtaker = LaneChangeOvertaker()

    _watch(overtaker, [34.0, 32.5, 31.0], blocked=True)

    assert overtaker.overtakes == 0
    assert overtaker.last_state == "blocked"


def test_too_close_to_change_lane_before_it_is_not_overtaken() -> None:
    """The lane change must end 1.5 m before the front reaches the car: from 18 m it can't."""
    overtaker = LaneChangeOvertaker()

    _watch(overtaker, [20.0, 19.0, 18.0])

    assert overtaker.overtakes == 0
    assert "too close" in overtaker.last_state


@pytest.mark.parametrize(
    ("left_lane", "why"),
    [("kerb", "the left lane is not road"), ("object", "something is in the left lane")],
)
def test_a_left_lane_that_is_not_free_road_is_not_used(left_lane, why) -> None:
    overtaker = LaneChangeOvertaker()

    _watch(overtaker, [34.0, 32.5, 31.0], mask=_road_mask(left_lane))

    assert overtaker.overtakes == 0
    assert why in overtaker.last_state


def test_another_object_on_the_path_stops_the_overtake() -> None:
    """A cone on the left lane's centre, 25 m ahead, lies on the planned path."""
    overtaker = LaneChangeOvertaker()

    for k, depth in enumerate([34.0, 32.5, 31.0]):
        cone = _at(9, 25.0, left_m=LANE_WIDTH_M, width_m=0.5, cls=ObjectClass.OBSTACLE)
        _tick(overtaker, [_at(7, depth), cone], 0.2 * k)

    assert overtaker.overtakes == 0
    assert "track 9 is on the path" in overtaker.last_state


@pytest.mark.parametrize(
    ("lane", "why"),
    [
        (
            LaneResult(
                1.5, 0.0, [(float(f), -1.5) for f in range(5, 26, 5)], confidence=0.9, valid=True
            ),
            "the car is 1.5 m off the lane centre",
        ),
        (
            LaneResult(
                0.0,
                0.0,
                [(float(f), f * f / 80.0) for f in range(5, 26, 5)],
                confidence=0.9,
                valid=True,
            ),
            "the lane bends",
        ),
        (
            LaneResult(
                0.0,
                0.0,
                [(5.0, 0.0), (10.0, 1.0), (15.0, 0.0), (20.0, 1.0), (25.0, 0.0)],
                confidence=0.9,
                valid=True,
            ),
            "the lane zigzags 0.6 m about its line: it is not straight",
        ),
        (LaneResult(0.0, 0.0, [], confidence=0.0, valid=False), "no lane"),
    ],
)
def test_only_on_a_straight_lane_with_the_car_on_it(lane, why) -> None:
    overtaker = LaneChangeOvertaker()

    _watch(overtaker, [34.0, 32.5, 31.0], lane=lane)

    assert overtaker.overtakes == 0, why


def _started(rear_axle_m: float = 33.0) -> LaneChangeOvertaker:
    """An overtaker that has just decided, with the car's rear ``rear_axle_m`` ahead."""
    overtaker = LaneChangeOvertaker()
    depth = rear_axle_m - CAMERA.forward_offset_m
    _watch(overtaker, [depth + 3.0, depth + 1.5, depth])
    assert overtaker.active
    return overtaker


def test_the_path_moves_one_lane_left_before_the_car_and_back_after_it() -> None:
    rear = 33.0
    path = _started(rear).path()
    forward, left = np.asarray(path.points).T

    assert path.valid and path.turn == "overtake"
    assert left[0] == pytest.approx(0.0, abs=1e-9)
    # Fully in the left lane from 1.5 m before the front bumper reaches the car's rear...
    beside = (forward >= rear - FRONT_M - 1.5) & (forward <= rear + 5.0 + 1.2 + 1.5)
    assert np.all(np.abs(left[beside] - LANE_WIDTH_M) < 1e-6)
    # ... and back in the lane 18 m after the rear bumper clears its front by 1.5 m.
    back = rear + 5.0 + 1.2 + 1.5 + 18.0
    assert np.all(np.abs(left[forward >= back]) < 1e-6)
    assert forward[-1] == pytest.approx(back + 10.0, abs=0.01)


def test_the_path_is_smooth_enough_at_the_route_speed() -> None:
    """A half cosine over 18 m: under 2 m/s^2 sideways at the controller's 3 m/s route cap."""
    plan = OvertakePlan(
        shift_start_m=10.0, shift_m=18.0, hold_end_m=40.0, lane_width_m=5.375, tail_m=10.0
    )
    xs = np.arange(0.0, 70.0, 0.1)
    ys = np.array([plan.lateral_m(x) for x in xs])
    curvature = np.abs(np.gradient(np.gradient(ys, xs), xs))

    assert np.max(curvature) * 3.0**2 < 2.0
    assert np.max(np.abs(np.diff(ys))) < 0.1  # no jump


def test_the_path_moves_with_the_car_and_ends_back_in_the_lane() -> None:
    overtaker = _started(33.0)
    plan_back = 33.0 + 5.0 + 1.2 + 1.5 + 18.0

    t, travelled = 0.4, 0.0
    while overtaker.active and travelled < 100.0:
        t += 0.05
        travelled += 0.15  # 3 m/s
        _tick(
            overtaker, [], t, fresh=False, motion=EgoMotion(t - 0.05, t, 0.15, 0.0, 0.0, valid=True)
        )
        if travelled == pytest.approx(20.0, abs=0.08):
            # The path is carried with the car: it starts beside it, where the plan is at
            # this point of the road (the car here drives straight on, not along it).
            forward, left = overtaker.path().points[0]
            assert -1.0 < forward <= 0.0
            assert left == pytest.approx(overtaker.plan.lateral_m(travelled + forward), abs=0.05)

    assert not overtaker.active
    assert overtaker.last_state == "done"
    assert travelled == pytest.approx(plan_back, abs=0.2)


def test_behaviour_table_drives_overtaker_through_blocked_watch_out_pass_back_and_done() -> None:
    """N5: exercise every telemetry state in the behaviour transition table."""
    overtaker = LaneChangeOvertaker(confirm_frames=2)

    assert overtaker.last_state == "idle"
    _tick(overtaker, [_at(7, 34.0)], 0.0, blocked=True)
    assert overtaker.last_state == "blocked"

    _tick(overtaker, [_at(7, 34.0)], 0.2)
    assert overtaker.last_state.startswith("watching")
    _tick(overtaker, [_at(7, 32.5)], 0.4)
    assert overtaker.active and overtaker.last_state.startswith("out")

    plan = overtaker.plan
    assert plan is not None
    outward_end = plan.shift_start_m + plan.shift_m
    _tick(
        overtaker,
        [],
        0.5,
        fresh=False,
        motion=EgoMotion(0.4, 0.5, outward_end + 0.1, 0.0, 0.0, valid=True),
    )
    assert overtaker.last_state.startswith("passing")

    _tick(
        overtaker,
        [],
        0.6,
        fresh=False,
        motion=EgoMotion(0.5, 0.6, plan.hold_end_m - outward_end, 0.0, 0.0, valid=True),
    )
    assert overtaker.last_state.startswith("back")

    _tick(
        overtaker,
        [],
        0.7,
        fresh=False,
        motion=EgoMotion(0.6, 0.7, plan.shift_m + 0.1, 0.0, 0.0, valid=True),
    )
    assert not overtaker.active
    assert overtaker.last_state == "done"


def test_a_car_measured_farther_than_planned_moves_the_return_later() -> None:
    overtaker = _started(33.0)
    first_back = max(p[0] for p in overtaker.path().points if p[1] > LANE_WIDTH_M - 1e-6)

    # 5 m on, a fresh frame puts the car's rear 2 m farther than first measured.
    motion = EgoMotion(0.4, 2.0, 5.0, 0.0, 0.0, valid=True)
    _tick(overtaker, [_at(7, 33.0 + 2.0 - 5.0 - CAMERA.forward_offset_m)], 2.0, motion=motion)
    later_back = max(p[0] for p in overtaker.path().points if p[1] > LANE_WIDTH_M - 1e-6)

    assert later_back + 5.0 == pytest.approx(first_back + 2.0, abs=0.5)


def test_no_ego_motion_ends_the_manoeuvre() -> None:
    overtaker = _started()

    _tick(overtaker, [], 0.5, fresh=False, motion=None)

    assert not overtaker.active
    assert "no ego-motion" in overtaker.last_state


def test_reset_forgets_the_manoeuvre() -> None:
    overtaker = _started()

    overtaker.reset()

    assert not overtaker.active
    assert not overtaker.path().valid


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shift_m": 0.0},
        {"lane_width_m": float("nan")},
        {"corridor_m": (30.0, 12.0)},
        {"confirm_frames": 0},
    ],
)
def test_invalid_settings_are_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        LaneChangeOvertaker(**kwargs)

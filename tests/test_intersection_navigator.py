"""Crossing an intersection where the lane ends: the navigator, its route and the controller."""

from __future__ import annotations

import base64
import json
import math
import zlib
from pathlib import Path

import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import (
    DrivingMode,
    EgoMotion,
    LaneResult,
    NavigationDecision,
    SegmentationClass,
)
from avnav.core.control.pid_controller import PIDController
from avnav.core.navigation.intersection_navigator import (
    TURNS,
    IntersectionNavigator,
    RoutePath,
    turn_path,
)

LOST = LaneResult(lateral_offset=0.0, heading_error=0.0, valid=False)
VALID = LaneResult(
    lateral_offset=0.0,
    heading_error=0.0,
    centreline=[(5.0, 0.0), (10.0, 0.0), (15.0, 0.0)],
    confidence=1.0,
    valid=True,
)
# The right-hand lane of a city bend, radius 40.5 - 8.06 m, bending right.
RIGHT_BEND = LaneResult(
    lateral_offset=0.0,
    heading_error=0.0,
    centreline=[(x, -(x**2) / (2.0 * 32.44)) for x in range(6, 23, 2)],
    confidence=1.0,
    valid=True,
)
VERGE_AHEAD = np.full((320, 640), SegmentationClass.BACKGROUND, dtype=np.uint8)
GEOMETRY = {
    "straight_m": 35.0,
    "left_radius_m": 18.8,
    "right_radius_m": 8.0,
    "exit_m": 15.0,
    "lane_width_m": 5.375,
    "lane_change_m": 20.0,
}
CAMERA = webots_camera_intrinsics()


def _mask(pose: str) -> np.ndarray:
    """A learned mask captured in Webots with the car stopped at ``pose``; see its source."""
    fixture_path = Path(__file__).parent / "data" / f"intersection_{pose}_mask_rle.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    decoded = zlib.decompress(base64.b64decode(fixture["data"]))
    return np.frombuffer(decoded, dtype=np.uint8).reshape(fixture["shape"])


AT_THE_EDGE = _mask("edge2")


def _still(t0: float, t1: float) -> EgoMotion:
    return EgoMotion(t0, t1, 0.0, 0.0, 0.0, valid=True)


def _arrive(
    navigator: IntersectionNavigator,
    *,
    mask=AT_THE_EDGE,
    speed=0.0,
    lost_s=1.1,
    camera=CAMERA,
    followed=VALID,
) -> None:
    """Follow the lane ``followed``, then lose it at a stop for ``lost_s``, 10 ms per tick."""
    navigator.update(
        lane=followed,
        mask=mask,
        motion=None,
        timestamp=0.0,
        speed=5.0,
        lane_fresh=True,
        camera=camera,
    )
    t = 0.0
    while t < lost_s:
        t = round(t + 0.01, 2)
        navigator.update(
            lane=LOST,
            mask=mask,
            motion=_still(t - 0.01, t),
            timestamp=t,
            speed=speed,
            lane_fresh=False,
            camera=camera,
        )


@pytest.mark.parametrize(
    ("turn", "end", "heading"),
    [
        ("straight", (35.0, 0.0), (1.0, 0.0)),
        ("left", (18.8, 18.8 + 15.0), (0.0, 1.0)),
        # One lane to the right of the arc's end: the right-hand lane of the right road.
        ("right", (8.0 - 5.375, -(8.0 + 20.0 + 15.0)), (0.0, -1.0)),
    ],
)
def test_a_turn_path_ends_in_the_exit_road_heading_along_it(turn, end, heading) -> None:
    points = turn_path(turn, **GEOMETRY)

    assert points[0] == pytest.approx((0.0, 0.0))
    assert points[-1] == pytest.approx(end, abs=0.3)
    (x0, y0), (x1, y1) = points[-2], points[-1]
    step = math.hypot(x1 - x0, y1 - y0)
    assert ((x1 - x0) / step, (y1 - y0) / step) == pytest.approx(heading, abs=1e-6)
    assert all(math.dist(a, b) <= 0.5 + 1e-6 for a, b in zip(points, points[1:], strict=False))


def test_a_right_turn_changes_lane_without_a_kink_or_a_turn_tighter_than_its_arc() -> None:
    points = np.array(turn_path("right", **GEOMETRY))
    headings = np.unwrap(np.arctan2(np.diff(points[:, 1]), np.diff(points[:, 0])))
    lengths = np.hypot(*np.diff(points, axis=0).T)
    curvature = np.abs(np.diff(headings)) / lengths[1:]

    assert np.max(np.abs(np.diff(headings))) < 0.1
    assert np.max(curvature) < 1.0 / 8.0 + 0.01
    # A half-cosine shift of 5.375 m over 20 m heads at most atan(pi * 5.375 / 40), 23 deg,
    # off the right road's direction.
    assert np.min(headings) > -math.pi / 2.0 - math.atan(math.pi * 5.375 / 40.0) - 0.01


@pytest.mark.parametrize("turn", TURNS)
def test_a_turn_path_runs_straight_up_to_the_crossing_road_first(turn) -> None:
    at_the_edge = turn_path(turn, **GEOMETRY)
    points = turn_path(turn, approach_m=10.7, **GEOMETRY)

    before = [p for p in points if p[0] < 10.7 - 1e-9]
    assert before and all(left == 0.0 for _, left in before)
    np.testing.assert_allclose(points[len(before) :], np.add(at_the_edge, (10.7, 0.0)), atol=1e-9)
    assert all(math.dist(a, b) <= 0.5 + 1e-6 for a, b in zip(points, points[1:], strict=False))


@pytest.mark.parametrize("pose", ["edge1", "edge2", "stop1"])
def test_a_car_stopped_at_the_edge_turns_where_it_stands(pose) -> None:
    """The road opens on the right at the nearest ground in view, so the turn starts now."""
    navigator = IntersectionNavigator(turns=("right",))

    _arrive(navigator, mask=_mask(pose))

    assert navigator.active
    assert navigator.path().turn == "right"
    assert navigator.crossings == ["right"]
    assert navigator.last_approach_m == 0.0
    # As arrays: pytest 9.2 no longer compares nested tuples with approx.
    first = np.asarray(turn_path("right", **GEOMETRY)[:3])
    assert np.asarray(navigator.path().points[:3]) == pytest.approx(first)


@pytest.mark.parametrize(("pose", "edge_m"), [("zebra", 10.99), ("approach2", 19.25)])
def test_a_car_stopped_short_of_the_intersection_drives_up_to_it_before_turning(
    pose, edge_m
) -> None:
    """The city run that left the road: stopped on the zebra crossing 11 m short, the car
    turned right at once, through the sidewalk and outside the crossing road's barrier."""
    navigator = IntersectionNavigator(turns=("right",))

    _arrive(navigator, mask=_mask(pose))

    assert navigator.active
    approach = navigator.last_approach_m
    assert approach == pytest.approx(edge_m, abs=0.75)
    points = navigator.path().points
    assert all(left == 0.0 for forward, left in points if forward <= approach)
    assert min(left for forward, left in points if forward <= approach + 3.0) < -0.5


def _drive_up(navigator: IntersectionNavigator, *steps, lost_s: float = 1.1) -> None:
    """Follow lanes with a fresh mask every 0.2 s, then lose the lane at a stop, as ``_arrive``.

    Each step is ``(metres driven since the last, mask, lane)``, and may add the motion
    since the mask's capture; the first step's metres are ignored. The stop keeps the last
    step's mask, and lasts ``lost_s``.
    """
    t = 0.0
    for i, (forward_m, mask, lane, *since) in enumerate(steps):
        t = round(0.2 * i, 2)
        navigator.update(
            lane=lane,
            mask=mask,
            motion=None if i == 0 else EgoMotion(t - 0.2, t, forward_m, 0.0, 0.0, valid=True),
            timestamp=t,
            speed=5.0,
            lane_fresh=True,
            camera=CAMERA,
            since_capture=since[0] if since else None,
        )
    stopped = t
    while t < stopped + lost_s and not navigator.active:
        t = round(t + 0.01, 2)
        navigator.update(
            lane=LOST,
            mask=steps[-1][1],
            motion=_still(t - 0.01, t),
            timestamp=t,
            speed=0.0,
            lane_fresh=False,
            camera=CAMERA,
        )


def test_a_car_stopped_with_the_edge_in_the_blind_zone_drives_up_to_it_before_turning() -> None:
    """#47's city run: the car stopped 2.6 m short of the edge, nearer than the ground the
    camera sees, turned at once and ended on the exit road's kerb."""
    navigator = IntersectionNavigator(turns=("right",))
    seen = navigator.approach_distance(_mask("zebra"), CAMERA)

    _drive_up(
        navigator,
        (0.0, _mask("zebra"), VALID),
        (4.0, AT_THE_EDGE, VALID),  # The edge is in the blind zone: open at the nearest ground.
        (4.0, AT_THE_EDGE, VALID),
    )

    assert navigator.active
    assert navigator.last_approach_m == pytest.approx(seen - 8.0)
    expected = turn_path("right", approach_m=seen - 8.0, **GEOMETRY)
    assert np.asarray(navigator.path().points) == pytest.approx(np.asarray(expected))


@pytest.mark.parametrize(
    ("since", "nearer_m"),
    [
        (EgoMotion(-0.1, 0.0, 0.5, 0.0, 0.0, valid=True), 0.5),
        (EgoMotion.unavailable(-0.1, 0.0, "gap_too_long"), None),
    ],
    ids=["moved since", "unknown since"],
)
def test_an_opening_on_an_older_mask_is_placed_where_the_car_is_now(since, nearer_m) -> None:
    """With asynchronous perception the mask is a period old; at 5 m/s that is 0.5 m."""
    navigator = IntersectionNavigator(turns=("right",))
    seen = navigator.approach_distance(_mask("zebra"), CAMERA)

    _drive_up(
        navigator,
        (0.0, _mask("zebra"), VALID, since),
        (4.0, AT_THE_EDGE, VALID),
        (4.0, AT_THE_EDGE, VALID),
    )

    assert navigator.active
    expected = 0.0 if nearer_m is None else seen - nearer_m - 8.0
    assert navigator.last_approach_m == pytest.approx(expected)


def test_an_opening_seen_farther_on_once_the_edge_is_in_the_blind_zone_does_not_move_it() -> None:
    """A mask that misses the near opening and finds one 20 m on would turn 16 m too late."""
    navigator = IntersectionNavigator(turns=("right",))
    seen = navigator.approach_distance(_mask("zebra"), CAMERA)

    _drive_up(
        navigator,
        (0.0, _mask("zebra"), VALID),
        (4.0, AT_THE_EDGE, VALID),
        (0.5, _mask("approach2"), VALID),
        (3.5, AT_THE_EDGE, VALID),
    )

    assert navigator.active
    assert navigator.last_approach_m == pytest.approx(seen - 8.0)


def test_an_opening_driven_past_is_dropped_and_the_next_one_kept() -> None:
    navigator = IntersectionNavigator(turns=("right",))
    seen = navigator.approach_distance(_mask("zebra"), CAMERA)

    _drive_up(
        navigator,
        (0.0, _mask("zebra"), VALID),
        (4.0, AT_THE_EDGE, VALID),
        (8.0, AT_THE_EDGE, VALID),  # 0.7 m past the opening: no longer kept.
        (20.0, _mask("zebra"), VALID),  # The next intersection.
        (5.0, AT_THE_EDGE, VALID),
    )

    assert navigator.active
    assert navigator.last_approach_m == pytest.approx(seen - 5.0)


# #51's city run with MPC: 11 m before the first intersection, the zebra crossing's stripes
# read as a lane followed closely, 7.7 deg off the road and curved.
STRIPES_AS_A_LANE = LaneResult(
    lateral_offset=0.41,
    heading_error=-0.134,
    centreline=[(x, 0.41 + 0.134 * x + x**2 / 60.0) for x in range(6, 23, 2)],
    confidence=0.13,
    valid=True,
)


# Nearer the crossing the lanes still ran straight, but spanned too little to measure a bend.
SHORT_STRAIGHT = LaneResult(
    lateral_offset=0.0,
    heading_error=0.0,
    centreline=[(8.0, 0.0), (10.0, 0.0), (12.0, 0.0)],
    confidence=0.2,
    valid=True,
)


def test_one_lane_read_off_the_road_sets_neither_its_direction_nor_its_bend() -> None:
    """On its own, the stripes' reading kept the city car from ever crossing: the four
    lanes before it, nearer the crossing, measured no bend."""
    steps = [(0.0, AT_THE_EDGE, VALID)] + [(1.0, AT_THE_EDGE, VALID)] * 2
    steps += [(1.0, AT_THE_EDGE, SHORT_STRAIGHT)] * 4
    steps.append((1.0, AT_THE_EDGE, STRIPES_AS_A_LANE))
    navigator = IntersectionNavigator(turns=("right",))
    on_its_own = IntersectionNavigator(turns=("right",), road_lanes=1)

    _drive_up(navigator, *steps)
    _drive_up(on_its_own, *steps)

    assert navigator.active
    assert navigator.last_road_heading_rad == pytest.approx(0.0)
    assert not on_its_own.active


def test_a_car_creeping_to_the_edge_in_bursts_still_starts_a_crossing() -> None:
    """#51's city run with MPC: each time the lane came back the car drove on, up to
    1.4 m/s, so it was never slower than 1 m/s for a whole second."""
    navigator = IntersectionNavigator(turns=("right",))
    navigator.update(
        lane=VALID,
        mask=AT_THE_EDGE,
        motion=None,
        timestamp=0.0,
        speed=5.0,
        lane_fresh=True,
        camera=CAMERA,
    )
    for i in range(1, 300):
        t = i * 0.01
        burst = i % 60 >= 40  # 0.2 s at 1.4 m/s in every 0.6 s, with the lane back
        speed = 1.4 if burst else 0.3
        navigator.update(
            lane=VALID if burst else LOST,
            mask=AT_THE_EDGE,
            motion=EgoMotion(t - 0.01, t, speed * 0.01, 0.0, 0.0, valid=True),
            timestamp=t,
            speed=speed,
            lane_fresh=i % 20 == 0,
            camera=CAMERA,
        )
        if navigator.active:
            break

    assert navigator.active
    assert t < 1.5


def test_a_bend_in_most_of_the_last_lanes_still_keeps_a_crossing_from_starting() -> None:
    """The lane tracker sees a bend coming 8 to 25 m ahead, so the lanes before a loss in
    the bend are mostly curved."""
    steps = [(0.0, AT_THE_EDGE, VALID), (1.6, AT_THE_EDGE, VALID)]
    steps += [(1.6, AT_THE_EDGE, RIGHT_BEND)] * 3
    navigator = IntersectionNavigator(turns=("straight",))

    _drive_up(navigator, *steps)

    assert not navigator.active


@pytest.mark.parametrize(
    ("arrival", "why"),
    [
        ({"mask": VERGE_AHEAD}, "the road ends: verge ahead"),
        (
            {"mask": _mask("roadend")},
            "the bend world's road end, where the segmenter labels the grass as road but "
            "draws no markings",
        ),
        (
            {"followed": RIGHT_BEND},
            "the lane was lost in a right-hand bend, where the road opens on the right as "
            "it curves: the city run that then turned into the bend's inner barrier",
        ),
        ({"mask": None}, "no mask to see road ahead with"),
        ({"camera": None}, "no calibration to place the mask on the ground"),
        ({"speed": 3.0}, "still moving: a lane dropout in a bend, not a stop"),
        ({"lost_s": 0.5}, "not stopped for long enough"),
    ],
)
def test_no_crossing_starts_without_every_sign_of_an_intersection(arrival: dict, why: str) -> None:
    navigator = IntersectionNavigator(turns=("straight",))

    _arrive(navigator, **arrival)

    assert not navigator.active, why


def test_a_car_stopped_at_a_junction_is_told_apart_from_a_lost_lane() -> None:
    """For the overlay: stopped where a crossing can start, the car is waiting at a junction;
    at a road end it has just lost its lane; once the crossing starts it is no longer waiting."""
    waiting = IntersectionNavigator(turns=("right",))
    _arrive(waiting, lost_s=0.5)  # Not stopped long enough to start yet.
    road_end = IntersectionNavigator(turns=("right",))
    _arrive(road_end, mask=VERGE_AHEAD, lost_s=0.5)
    crossing = IntersectionNavigator(turns=("right",))
    _arrive(crossing)

    assert not waiting.active and waiting.last_junction_ahead
    assert not road_end.last_junction_ahead
    assert crossing.active and not crossing.last_junction_ahead


def test_the_junction_flag_clears_when_the_lane_is_back() -> None:
    navigator = IntersectionNavigator(turns=("right",))
    _arrive(navigator, lost_s=0.5)
    waiting = navigator.last_junction_ahead

    navigator.update(
        lane=VALID,
        mask=AT_THE_EDGE,
        motion=_still(0.5, 0.51),
        timestamp=0.51,
        speed=0.0,
        lane_fresh=True,
        camera=CAMERA,
    )

    assert waiting and not navigator.last_junction_ahead


def test_a_lane_lost_in_a_bend_is_not_a_junction() -> None:
    """The road opens on the right as a right-hand bend curves: a crossing never starts
    there, so the overlay must not say the car is waiting at a junction."""
    in_the_bend = IntersectionNavigator(turns=("right",))

    _arrive(in_the_bend, followed=RIGHT_BEND, lost_s=0.5)

    assert not in_the_bend.last_junction_ahead


def test_a_junction_whose_road_never_opens_stops_counting_as_one() -> None:
    """Stood long enough, and the side road is not there: no crossing will start, so the car
    is stuck, not waiting."""
    navigator = IntersectionNavigator(turns=("right",))
    navigator.approach_distance = lambda *args, **kwargs: None
    navigator._opening_ahead = lambda *args, **kwargs: None

    _arrive(navigator, lost_s=0.5)
    waiting = navigator.last_junction_ahead
    _arrive(navigator, lost_s=2.0)

    assert waiting
    assert not navigator.active and not navigator.last_junction_ahead


def test_a_lane_that_comes_and_goes_at_the_stop_still_starts_a_crossing() -> None:
    """At the city intersection one frame in three read crossing stripes as a lane."""
    navigator = IntersectionNavigator(turns=("left",))
    navigator.update(
        lane=VALID,
        mask=AT_THE_EDGE,
        motion=None,
        timestamp=0.0,
        speed=5.0,
        lane_fresh=True,
        camera=CAMERA,
    )
    for i in range(1, 200):
        t = i * 0.01
        lane = VALID if i % 60 < 20 else LOST
        navigator.update(
            lane=lane,
            mask=AT_THE_EDGE,
            motion=_still(t - 0.01, t),
            timestamp=t,
            speed=0.3,
            lane_fresh=i % 20 == 0,
            camera=CAMERA,
        )
        if navigator.active:
            break

    assert navigator.active


def test_a_car_held_at_the_stop_line_crosses_though_it_sees_few_markings() -> None:
    """With the STOP rule on, the city car stood 1.6 m before the line, where markings
    covered 0.27% of the ground in view, and with a threshold of 0.5% it never crossed."""
    navigator = IntersectionNavigator(turns=("left",))
    stop_line = _mask("stopline")
    navigator.markings_in_view(stop_line, CAMERA)
    assert 0.001 < navigator.last_line_fraction < 0.005

    _arrive(navigator, mask=stop_line)

    assert navigator.active


def _wait_then_reach_the_edge(navigator: IntersectionNavigator, *, waiting_speed: float) -> None:
    """Follow a lane, lose it and spend 15 s at ``waiting_speed`` with nothing ahead to cross,
    then stand at the edge for 1.1 s."""
    navigator.update(
        lane=VALID,
        mask=AT_THE_EDGE,
        motion=None,
        timestamp=0.0,
        speed=5.0,
        lane_fresh=True,
        camera=CAMERA,
    )
    t = 0.0
    while t < 15.0:
        t = round(t + 0.01, 2)
        navigator.update(
            lane=LOST,
            mask=VERGE_AHEAD,
            motion=EgoMotion(t - 0.01, t, waiting_speed * 0.01, 0.0, 0.0, valid=True),
            timestamp=t,
            speed=waiting_speed,
            lane_fresh=False,
            camera=CAMERA,
        )
    stood = t
    while t < stood + 1.1 and not navigator.active:
        t = round(t + 0.01, 2)
        navigator.update(
            lane=LOST,
            mask=AT_THE_EDGE,
            motion=_still(t - 0.01, t),
            timestamp=t,
            speed=0.0,
            lane_fresh=False,
            camera=CAMERA,
        )


def test_a_long_wait_standing_does_not_age_the_lane_or_the_road() -> None:
    """A STOP rule's hold, or a red light, keeps the car standing past recent_lane_s."""
    navigator = IntersectionNavigator(turns=("left",))

    _wait_then_reach_the_edge(navigator, waiting_speed=0.0)

    assert navigator.active


def test_driving_on_without_a_lane_still_ages_it() -> None:
    """15 s of driving with no lane: the lane and the road's direction are too old."""
    navigator = IntersectionNavigator(turns=("left",))

    _wait_then_reach_the_edge(navigator, waiting_speed=2.0)

    assert not navigator.active


def test_a_car_that_never_had_a_lane_does_not_cross() -> None:
    navigator = IntersectionNavigator(turns=("straight",))

    for i in range(100):
        t = i * 0.01
        navigator.update(
            lane=LOST,
            mask=AT_THE_EDGE,
            motion=None,
            timestamp=t,
            speed=0.0,
            lane_fresh=False,
            camera=CAMERA,
        )

    assert not navigator.active


def test_fixed_turns_repeat_in_order_and_a_seed_repeats_its_random_turns() -> None:
    fixed = IntersectionNavigator(turns=("left", "right"))
    picks = [fixed._next_turn() for _ in range(5)]
    first, second = IntersectionNavigator(seed=7), IntersectionNavigator(seed=7)

    assert picks == ["left", "right", "left", "right", "left"]
    assert [first._next_turn() for _ in range(10)] == [second._next_turn() for _ in range(10)]
    assert set(IntersectionNavigator(seed=1)._next_turn() for _ in range(1)) <= set(TURNS)


def test_the_route_moves_with_the_car_and_drops_what_is_behind() -> None:
    navigator = IntersectionNavigator(turns=("straight",))
    _arrive(navigator)

    navigator.update(
        lane=LOST,
        mask=AT_THE_EDGE,
        motion=EgoMotion(1.0, 1.5, 2.0, 0.0, 0.0, valid=True),
        timestamp=1.5,
        speed=4.0,
        lane_fresh=False,
    )

    points = navigator.path().points
    # Points more than a metre behind the rear axle are dropped.
    assert points[0][0] == pytest.approx(-0.5)
    assert points[-1] == pytest.approx((33.0, 0.0))


def test_a_lane_seen_late_in_the_crossing_hands_back_to_lane_following() -> None:
    navigator = IntersectionNavigator(turns=("straight",), handover_frames=3)
    _arrive(navigator)

    def drive(lane: LaneResult, forward_m: float, t: float) -> None:
        navigator.update(
            lane=lane,
            mask=AT_THE_EDGE,
            motion=EgoMotion(t - 0.1, t, forward_m, 0.0, 0.0, valid=True),
            timestamp=t,
            speed=3.0,
            lane_fresh=True,
        )

    drive(VALID, 5.0, 1.0)
    drive(VALID, 5.0, 1.1)
    drive(VALID, 5.0, 1.2)
    assert navigator.active, "a valid lane early in the crossing must not end it"
    completed = []
    for i in range(3):
        drive(VALID, 4.0, 1.3 + 0.1 * i)
        completed.append(navigator.last_crossing_completed)

    assert not navigator.active
    assert any(completed)


def test_behaviour_table_drives_navigator_from_idle_through_handover() -> None:
    """N5: expose idle, waiting, crossing and the handover transition."""
    navigator = IntersectionNavigator(
        turns=("straight",),
        handover_frames=1,
        handover_progress=0.0,
    )

    assert not navigator.active
    navigator.update(
        lane=VALID,
        mask=AT_THE_EDGE,
        motion=None,
        timestamp=0.0,
        speed=5.0,
        lane_fresh=True,
        camera=CAMERA,
    )
    navigator.update(
        lane=LOST,
        mask=AT_THE_EDGE,
        motion=_still(0.0, 0.1),
        timestamp=0.1,
        speed=0.0,
        lane_fresh=False,
        camera=CAMERA,
    )
    assert navigator.last_junction_ahead
    assert not navigator.active

    timestamp = 0.1
    while not navigator.active and timestamp < 1.5:
        next_timestamp = round(timestamp + 0.01, 2)
        navigator.update(
            lane=LOST,
            mask=AT_THE_EDGE,
            motion=_still(timestamp, next_timestamp),
            timestamp=next_timestamp,
            speed=0.0,
            lane_fresh=False,
            camera=CAMERA,
        )
        timestamp = next_timestamp

    assert navigator.active
    assert navigator.path().turn == "straight"

    navigator.update(
        lane=VALID,
        mask=AT_THE_EDGE,
        motion=EgoMotion(timestamp, timestamp + 0.1, 1.0, 0.0, 0.0, valid=True),
        timestamp=timestamp + 0.1,
        speed=3.0,
        lane_fresh=True,
        camera=CAMERA,
    )
    assert not navigator.active


def test_an_invalid_motion_ends_the_crossing() -> None:
    navigator = IntersectionNavigator(turns=("left",))
    _arrive(navigator)

    navigator.update(
        lane=LOST,
        mask=AT_THE_EDGE,
        motion=EgoMotion.unavailable(1.0, 1.01, "gyro fault"),
        timestamp=1.01,
        speed=1.0,
        lane_fresh=False,
    )

    assert not navigator.active
    assert not navigator.last_crossing_completed


def _controller() -> PIDController:
    return PIDController(wheelbase_m=2.995, max_steering_rad=0.5, camera_forward_m=1.72)


def _follow(target: float = 8.0) -> NavigationDecision:
    return NavigationDecision(mode=DrivingMode.LANE_FOLLOW, target_speed=target, reason="x")


class _Route:
    def __init__(self, points) -> None:
        self.valid = True
        self.points = tuple(points)


def test_the_controller_follows_a_right_turn_without_a_lane_at_crossing_speed() -> None:
    """On the arc, pure pursuit commands the arc's own curvature: atan(L / R) to the right."""
    controller = _controller()
    route = _Route(turn_path("right", **GEOMETRY))

    command = controller.step(LOST, _follow(8.0), 2.0, route=route)

    assert controller.last_steering_source == "route"
    assert command.steering == pytest.approx(-math.atan(2.995 / 8.0) / 0.5, abs=0.02)
    # The 8 m arc's curve limit, sqrt(1 m/s² x 8 m), is below the 3 m/s crossing speed.
    assert controller.last_speed_cap == "curve"
    assert controller.last_target_mps == pytest.approx(math.sqrt(8.0), abs=0.2)
    assert command.throttle > 0.0


def test_a_stop_decision_still_stops_a_car_on_a_route() -> None:
    controller = _controller()
    stop = NavigationDecision(mode=DrivingMode.STOP, target_speed=0.0, reason="stop_sign")

    command = controller.step(LOST, stop, 3.0, route=_Route(turn_path("left", **GEOMETRY)))

    assert (command.throttle, command.brake) == (0.0, 1.0)
    assert controller.last_steering_source == "stop"


def test_a_navigator_needs_ego_motion_in_the_pipeline() -> None:
    from avnav.core.pipeline import Pipeline

    with pytest.raises(ValueError, match="navigator needs an ego_motion"):
        Pipeline(navigator=IntersectionNavigator())


def test_telemetry_shows_the_approach_and_a_right_side_that_stays_closed() -> None:
    from tools.run_webots_pipeline import _route_text

    crossing = IntersectionNavigator(turns=("right",))
    _arrive(crossing, mask=_mask("zebra"))
    # The road opens 19.8 m ahead, past this navigator's reach: no crossing starts.
    waiting = IntersectionNavigator(turns=("right",), max_approach_m=15.0)
    _arrive(waiting, mask=_mask("approach2"))

    assert _route_text(crossing).startswith("right ")
    assert _route_text(crossing).endswith("approach=11.3m road=+0.0deg")
    assert not waiting.active
    assert _route_text(waiting).endswith("right=closed")
    assert " lines=0.179 " in _route_text(waiting)


def _arrive_turned(navigator: IntersectionNavigator, turned_rad: float, *, then=()) -> None:
    """Follow a lane, turn ``turned_rad`` while losing it, then wait stopped, as in the city.

    ``then`` lists ``(lane, motion)`` pairs for the first ticks after the turn.
    """
    navigator.update(
        lane=VALID,
        mask=_mask("stop1"),
        motion=None,
        timestamp=0.0,
        speed=5.0,
        lane_fresh=True,
        camera=CAMERA,
    )
    navigator.update(
        lane=LOST,
        mask=_mask("stop1"),
        motion=EgoMotion(0.0, 0.5, 2.0, 0.0, turned_rad, valid=True),
        timestamp=0.5,
        speed=2.0,
        lane_fresh=False,
        camera=CAMERA,
    )
    extra = list(then)
    t = 0.5
    while not navigator.active and t < 3.0:
        t = round(t + 0.01, 2)
        lane, motion = extra.pop(0) if extra else (LOST, _still(t - 0.01, t))
        navigator.update(
            lane=lane,
            mask=_mask("stop1"),
            motion=motion,
            timestamp=t,
            speed=0.0,
            lane_fresh=True,
            camera=CAMERA,
        )


def _exit_heading(navigator: IntersectionNavigator) -> float:
    (x0, y0), (x1, y1) = navigator.path().points[-2:]
    return math.atan2(y1 - y0, x1 - x0)


def test_a_car_stopped_turned_against_the_road_lays_its_turn_out_along_the_road() -> None:
    """The city's first right turn: the lane-loss stop left the car 13 deg right of the road,
    and a path drawn straight ahead of the car led into the barrier of the road it entered."""
    navigator = IntersectionNavigator(turns=("right",))

    _arrive_turned(navigator, math.radians(-13.0))

    assert navigator.active
    assert navigator.last_approach_m == 0.0
    assert navigator.last_road_heading_rad == pytest.approx(math.radians(13.0))
    # The exit runs along the right road: a right angle from the road, not from the car.
    assert _exit_heading(navigator) == pytest.approx(math.radians(13.0 - 90.0), abs=1e-6)


def test_after_a_gap_in_the_ego_motion_no_crossing_starts_until_a_lane_is_followed() -> None:
    """The road's direction is lost with the gyro: laid out along the car's own heading,
    13 deg off the road, the turn would lead into the barrier again (#33 review)."""
    navigator = IntersectionNavigator(turns=("right",))

    _arrive_turned(
        navigator,
        math.radians(-13.0),
        then=[(LOST, EgoMotion.unavailable(0.5, 0.51, "gyro fault"))],
    )
    assert not navigator.active, "a crossing started without the road's direction"

    # A fresh lane, followed closely, gives the direction back; the next loss crosses.
    for i, lane in enumerate([VALID, LOST, LOST]):
        t = 3.01 + 0.01 * i
        navigator.update(
            lane=lane,
            mask=_mask("stop1"),
            motion=_still(t - 0.01, t),
            timestamp=t,
            speed=0.0,
            lane_fresh=True,
            camera=CAMERA,
        )
    assert navigator.active
    assert navigator.last_road_heading_rad == 0.0


def test_a_lane_read_far_off_centre_does_not_reset_the_road_direction() -> None:
    """At the city intersection a crossing's stripes once read as a lane 7.3 m off centre."""
    stripes = LaneResult(
        lateral_offset=7.29,
        heading_error=0.4,
        centreline=[(5.0, 7.0), (10.0, 9.0)],
        confidence=0.2,
        valid=True,
    )
    navigator = IntersectionNavigator(turns=("right",))

    _arrive_turned(navigator, math.radians(-13.0), then=[(stripes, _still(0.5, 0.51))])

    assert navigator.last_road_heading_rad == pytest.approx(math.radians(13.0))


def test_lanes_held_between_semantic_refreshes_neither_hand_over_nor_date_the_lane() -> None:
    """Between semantic refreshes perception holds the last lane (#33 review)."""
    navigator = IntersectionNavigator(turns=("straight",), handover_frames=3)
    _arrive(navigator)

    def drive(forward_m: float, t: float, fresh: bool) -> None:
        navigator.update(
            lane=VALID,
            mask=AT_THE_EDGE,
            motion=EgoMotion(t - 0.1, t, forward_m, 0.0, 0.0, valid=True),
            timestamp=t,
            speed=3.0,
            lane_fresh=fresh,
            camera=CAMERA,
        )

    for i in range(10):  # 25 m of 35: past the 60% after which a lane may hand over
        drive(2.5, 1.2 + 0.1 * i, fresh=False)
    assert navigator.active, "the same held lane counted as new lane measurements"
    for i in range(3):
        drive(0.5, 2.2 + 0.1 * i, fresh=True)
    assert not navigator.active

    idle = IntersectionNavigator(turns=("straight",))
    idle.update(
        lane=VALID, mask=AT_THE_EDGE, motion=None, timestamp=0.0, speed=5.0, lane_fresh=True
    )
    idle.update(
        lane=VALID, mask=AT_THE_EDGE, motion=None, timestamp=9.0, speed=5.0, lane_fresh=False
    )
    assert idle._last_valid_lane_driving_s == 0.0


class _NoObjects:
    def detect(self, rgb):
        return []

    def recognise(self, rgb):
        return []


class _MotionStub:
    def __init__(self) -> None:
        self.last: float | None = None

    def reset(self) -> None:
        self.last = None

    def update(self, frame):
        previous, self.last = self.last, frame.timestamp
        if previous is None:
            return None
        return EgoMotion(previous, frame.timestamp, 0.3, 0.0, 0.0, valid=True)


class _CountingLaneMap:
    def __init__(self) -> None:
        self.resets: list[float] = []
        self.now = 0.0

    def reset(self) -> None:
        self.resets.append(self.now)

    def advance(self, motion) -> None:
        if motion is not None:
            self.now = motion.t_to_s

    def observe(self, lane, camera) -> None:
        pass

    def path(self):
        return RoutePath(valid=False)


class _HandoverAfterFreshLanes:
    """Starts a crossing on its first update and ends it after ``frames`` new valid lanes."""

    def __init__(self, frames: int) -> None:
        self.frames = frames
        self.active = False
        self.started = False
        self.fresh: list[float] = []
        self.ended_s: float | None = None

    def reset(self) -> None:
        pass

    def update(
        self, *, lane, mask, motion, timestamp, speed, lane_fresh, camera=None, since_capture=None
    ) -> None:
        if lane_fresh:
            self.fresh.append(timestamp)
        if not self.started:
            self.started = self.active = True
            return
        if self.active and lane_fresh and lane.valid and len(self.fresh) > self.frames:
            self.active = False
            self.ended_s = timestamp

    def path(self) -> RoutePath:
        return RoutePath(valid=self.active, points=((0.0, 0.0), (5.0, 0.0)) if self.active else ())


def test_the_pipeline_counts_only_semantic_lanes_and_clears_the_map_at_both_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Perception every 0.1 s, semantics every 0.5 s: only every fifth lane is new (#33)."""
    from avnav.core.common import SensorFrame
    from avnav.core.pipeline import Pipeline

    navigator, lane_map = _HandoverAfterFreshLanes(frames=2), _CountingLaneMap()
    pipeline = Pipeline(
        detector=_NoObjects(),
        sign_recogniser=_NoObjects(),
        lane_map=lane_map,
        ego_motion=_MotionStub(),
        navigator=navigator,
        perception_period_s=0.10,
        semantic_period_s=0.50,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", lambda frame: VALID)

    for i in range(16):
        pipeline.process(
            SensorFrame(
                frame_id=i,
                timestamp=round(0.1 * i, 2),
                rgb=np.zeros((20, 20, 3), dtype=np.uint8),
                speed=3.0,
                camera=webots_camera_intrinsics(width=20, height=20),
            )
        )

    assert navigator.fresh == [0.0, 0.5, 1.0, 1.5]
    # Started on the first tick; ended at the second new lane after it, not 0.2 s later.
    assert navigator.ended_s == pytest.approx(1.0)
    assert lane_map.resets == [0.0, pytest.approx(1.0)]


class _RouteOnlyController:
    """A plug-in that follows a navigator's route but takes no lane-map path (#33 review)."""

    def __init__(self) -> None:
        self.routes: list = []

    def step(self, lane, decision, speed, route=None):
        from avnav.core.common import ControlCommand

        self.routes.append(route)
        return ControlCommand(steering=0.0, throttle=0.0, brake=1.0)


class _PathOnlyController:
    def __init__(self) -> None:
        self.paths: list = []

    def step(self, lane, decision, speed, path=None):
        from avnav.core.common import ControlCommand

        self.paths.append(path)
        return ControlCommand(steering=0.0, throttle=0.0, brake=1.0)


def _run_pipeline(controller, *, lane_map=None, ticks: int = 3) -> None:
    from avnav.core.common import SensorFrame
    from avnav.core.pipeline import Pipeline

    pipeline = Pipeline(
        detector=_NoObjects(),
        sign_recogniser=_NoObjects(),
        controller=controller,
        lane_map=lane_map,
        ego_motion=_MotionStub(),
        navigator=_HandoverAfterFreshLanes(frames=100),
        perception_period_s=0.10,
    )
    pipeline._lane_from_rgb = lambda frame: VALID
    for i in range(ticks):
        pipeline.process(
            SensorFrame(
                frame_id=i,
                timestamp=round(0.1 * i, 2),
                rgb=np.zeros((20, 20, 3), dtype=np.uint8),
                speed=3.0,
                camera=webots_camera_intrinsics(width=20, height=20),
            )
        )


@pytest.mark.parametrize("lane_map", [None, _CountingLaneMap()], ids=["no lane map", "lane map"])
def test_a_controller_that_takes_a_route_but_no_path_follows_the_crossing(lane_map) -> None:
    """It used to be called with path= as well, and raised TypeError on the first crossing."""
    controller = _RouteOnlyController()

    _run_pipeline(controller, lane_map=lane_map)

    # The stand-in navigator starts its crossing on the first tick.
    assert all(route is not None and route.valid for route in controller.routes)
    assert len(controller.routes) == 3


def test_a_controller_that_takes_a_path_but_no_route_still_gets_its_path() -> None:
    controller = _PathOnlyController()

    _run_pipeline(controller, lane_map=_CountingLaneMap())

    assert len(controller.paths) == 3
    assert all(path is not None for path in controller.paths)

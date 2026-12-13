"""Map position from odometry and completed crossings (#62, N4)."""

from __future__ import annotations

import math

import pytest

from avnav.core.common import EgoMotion
from avnav.core.localisation.map_position import MapPositionTracker
from avnav.core.navigation.route_planner import Chain, Place, RoadMap, RoutePlan


def _road_map() -> RoadMap:
    return RoadMap.from_dict(
        {
            "version": 1,
            "world": "test",
            "intersections": [
                {
                    "id": "west",
                    "kind": "dead_end",
                    "x": 0.0,
                    "y": 0.0,
                    "arms": [
                        {
                            "arm": "east",
                            "heading_out_rad": 0.0,
                            "x": 0.0,
                            "y": 0.0,
                            "chain": "first",
                        }
                    ],
                },
                {
                    "id": "middle",
                    "kind": "intersection",
                    "x": 100.0,
                    "y": 0.0,
                    "arms": [
                        {
                            "arm": "west",
                            "heading_out_rad": math.pi,
                            "x": 100.0,
                            "y": 0.0,
                            "chain": "first",
                        },
                        {
                            "arm": "east",
                            "heading_out_rad": 0.0,
                            "x": 100.0,
                            "y": 0.0,
                            "chain": "second",
                        },
                    ],
                },
                {
                    "id": "east",
                    "kind": "dead_end",
                    "x": 160.0,
                    "y": 0.0,
                    "arms": [
                        {
                            "arm": "west",
                            "heading_out_rad": math.pi,
                            "x": 160.0,
                            "y": 0.0,
                            "chain": "second",
                        }
                    ],
                },
            ],
            "chains": [
                {
                    "id": "first",
                    "from": ["west", "east"],
                    "to": ["middle", "west"],
                    "roads": ["road-a", "road-b"],
                    "road_lengths_m": [40.0, 60.0],
                    "road_ends": [[0.0, 0.0], [40.0, 0.0], [100.0, 0.0]],
                },
                {
                    "id": "second",
                    "from": ["middle", "east"],
                    "to": ["east", "west"],
                    "roads": ["road-c"],
                    "road_lengths_m": [60.0],
                    "road_ends": [[100.0, 0.0], [160.0, 0.0]],
                },
            ],
        }
    )


def _plan() -> RoutePlan:
    return RoutePlan(
        turns=("straight",),
        intersections=("middle",),
        chains=("first", "second"),
        roads=("road-b", "road-c"),
        cost_s=0.0,
        expanded=0,
    )


def _curved_route() -> tuple[RoadMap, RoutePlan]:
    """Three quarter bends expose the road-centre versus offset-lane length difference."""
    quarter_circle_m = 10.0 * math.pi / 2.0
    curved = Chain(
        "curved",
        ("west", "east"),
        ("middle", "west"),
        ("arc-a", "arc-b", "arc-c"),
        (quarter_circle_m,) * 3,
        ((0.0, 0.0), (10.0, 10.0), (0.0, 20.0), (-10.0, 10.0)),
    )
    straight = Chain(
        "straight",
        ("middle", "east"),
        ("east", "west"),
        ("road-d",),
        (10.0,),
        ((-10.0, 10.0), (-20.0, 10.0)),
    )
    road_map = RoadMap("curved-test", {}, {curved.id: curved, straight.id: straight})
    plan = RoutePlan(
        turns=("left",),
        intersections=("middle",),
        chains=(curved.id, straight.id),
        roads=(*curved.roads, *straight.roads),
        cost_s=0.0,
        expanded=0,
    )
    return road_map, plan


def _motion(distance_m: float, *, turn_rad: float = 0.0) -> EgoMotion:
    if turn_rad == 0.0:
        dx, dy = distance_m, 0.0
    else:
        radius = distance_m / turn_rad
        dx = radius * math.sin(turn_rad)
        dy = radius * (1.0 - math.cos(turn_rad))
    return EgoMotion(0.0, 1.0, dx, dy, turn_rad, valid=True)


def test_normal_progress_tracks_the_chain_and_distance() -> None:
    tracker = MapPositionTracker(
        _road_map(), Place("road-b", "middle"), _plan(), mismatch_margin_m=10.0
    )

    assert tracker.position.chain == "first"
    assert tracker.position.distance_m == pytest.approx(40.0)
    assert tracker.position.expected_intersection == "middle"
    assert tracker.position.completed_crossings == 0

    position = tracker.update(_motion(12.0))

    assert position.valid
    assert not position.mismatch
    assert position.distance_m == pytest.approx(52.0)


def test_a_completed_crossing_early_anchors_the_next_chain() -> None:
    tracker = MapPositionTracker(
        _road_map(), Place("road-b", "middle"), _plan(), mismatch_margin_m=10.0
    )
    tracker.update(_motion(20.0))
    tracker.update(_motion(8.0), crossing_active=True)

    position = tracker.update(_motion(4.0), crossing_completed=True)

    assert position.valid
    assert not position.mismatch
    assert position.chain == "second"
    assert position.distance_m == 0.0
    assert position.expected_intersection is None
    assert position.completed_crossings == 1


def test_an_extra_completion_after_the_final_planned_crossing_is_a_mismatch() -> None:
    tracker = MapPositionTracker(
        _road_map(), Place("road-b", "middle"), _plan(), mismatch_margin_m=10.0
    )
    tracker.update(None, crossing_completed=True)

    assert not tracker.update(_motion(20.0)).mismatch
    position = tracker.update(None, crossing_completed=True)

    assert not position.valid
    assert position.mismatch
    assert position.reason == "map_mismatch"
    assert position.chain == "second"
    assert position.completed_crossings == 1


def test_the_final_chain_is_valid_within_its_length_and_margin() -> None:
    tracker = MapPositionTracker(
        _road_map(), Place("road-b", "middle"), _plan(), mismatch_margin_m=10.0
    )
    tracker.update(None, crossing_completed=True)

    position = tracker.update(_motion(70.0))

    assert position.valid
    assert not position.mismatch
    assert position.chain == "second"
    assert position.distance_m == pytest.approx(70.0)
    assert position.expected_intersection is None


def test_travel_beyond_the_final_chain_and_margin_is_a_mismatch() -> None:
    tracker = MapPositionTracker(
        _road_map(), Place("road-b", "middle"), _plan(), mismatch_margin_m=10.0
    )
    tracker.update(None, crossing_completed=True)

    position = tracker.update(_motion(71.0))

    assert not position.valid
    assert position.mismatch
    assert position.reason == "map_mismatch"
    assert position.chain == "second"
    assert position.distance_m == pytest.approx(71.0)
    assert position.expected_intersection is None


def test_a_missing_intersection_past_the_chain_and_margin_is_a_mismatch() -> None:
    tracker = MapPositionTracker(
        _road_map(), Place("road-b", "middle"), _plan(), mismatch_margin_m=5.0
    )

    position = tracker.update(_motion(66.0))

    assert not position.valid
    assert position.mismatch
    assert position.reason == "map_mismatch"
    assert position.chain == "first"
    assert position.expected_intersection == "middle"


def test_curve_allowance_does_not_call_an_offset_lane_a_map_mismatch() -> None:
    road_map, plan = _curved_route()
    kwargs = dict(mismatch_margin_m=1.0, max_road_centre_offset_m=2.0)
    safe = MapPositionTracker(road_map, Place("arc-a", "middle"), plan, **kwargs)
    too_far = MapPositionTracker(road_map, Place("arc-a", "middle"), plan, **kwargs)

    # Chain centre: 47.12 m.  Three quarter turns at a 2 m offset can add 9.42 m,
    # then the configured base margin adds 1 m: 57 m is plausible, 58 m is not.
    assert not safe.update(_motion(57.0)).mismatch
    assert too_far.update(_motion(58.0)).mismatch


def test_arc_odometry_accumulates_distance_along_the_route() -> None:
    tracker = MapPositionTracker(_road_map(), Place("road-b", "middle"), _plan())

    position = tracker.update(_motion(10.0, turn_rad=math.pi / 3.0))

    assert position.distance_m == pytest.approx(50.0)


def test_invalid_motion_stays_invalid_until_a_crossing_reanchors_it() -> None:
    tracker = MapPositionTracker(_road_map(), Place("road-b", "middle"), _plan())
    unavailable = EgoMotion.unavailable(0.0, 1.0, "gap")

    assert not tracker.update(unavailable).valid
    assert not tracker.update(_motion(5.0)).valid

    position = tracker.update(None, crossing_completed=True)
    assert position.valid
    assert position.chain == "second"


@pytest.mark.parametrize("margin", [-1.0, math.inf, math.nan])
def test_invalid_mismatch_margins_are_rejected(margin: float) -> None:
    with pytest.raises(ValueError, match="mismatch_margin_m"):
        MapPositionTracker(
            _road_map(), Place("road-b", "middle"), _plan(), mismatch_margin_m=margin
        )


@pytest.mark.parametrize("offset", [-1.0, math.inf, math.nan])
def test_invalid_road_centre_offsets_are_rejected(offset: float) -> None:
    with pytest.raises(ValueError, match="max_road_centre_offset_m"):
        MapPositionTracker(
            _road_map(),
            Place("road-b", "middle"),
            _plan(),
            max_road_centre_offset_m=offset,
        )

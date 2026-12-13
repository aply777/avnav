"""Driving to a destination: the runner plans the navigator's turns on the road map (#62, N3)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from tools.city_acceptance import (
    ROUTES,
    SHOWCASE,
    SHOWCASE_DESTINATION,
    SHOWCASE_OVERTAKE,
    SHOWCASE_OVERTAKE_DESTINATION,
)
from tools.run_webots_pipeline import (
    PLUGIN_OPTIONS,
    REPO_ROOT,
    apply_destination,
    build_map_position,
    build_plugins,
    plan_destination,
)

NAVIGATOR = "avnav.core.navigation.intersection_navigator:IntersectionNavigator"
EGO_MOTION = "avnav.core.localisation.ego_motion:GyroOdometryEgoMotion"
SHOWCASE_MAP = REPO_ROOT / "maps" / "avnav_city_showcase.json"


def _args(**values) -> argparse.Namespace:
    """The runner's options as main() leaves them, with the navigator and the showcase map."""
    options = dict.fromkeys(PLUGIN_OPTIONS)
    options.update(
        detector_weights=None,
        route_seed=0,
        route_turns=None,
        navigator=NAVIGATOR,
        ego_motion=EGO_MOTION,
        road_map=SHOWCASE_MAP,
        start="road(8):17",
        destination="road(12):17",
    )
    options.update(values)
    return argparse.Namespace(**options)


def test_the_planned_turns_reach_the_navigator() -> None:
    args = _args()

    text = apply_destination(args)
    navigator = build_plugins(args)["navigator"]

    assert args.route_turns == "right,left"
    assert navigator.turns == ("right", "left")
    assert text.startswith("route plan road(8):17 -> road(12):17: right at 17, left at 16;")
    assert "A* expanded 4 states, Dijkstra 4" in text


def test_a_star_and_dijkstra_plan_the_same_route() -> None:
    astar, dijkstra = plan_destination(_args(destination="road(14):17"))

    assert astar.turns == dijkstra.turns == ("right", "left")
    assert astar.cost_s == pytest.approx(dijkstra.cost_s)
    assert (astar.expanded, dijkstra.expanded) == (4, 6)


def test_a_destination_builds_the_odometry_and_crossing_position_monitor() -> None:
    args = _args(destination="road(14):17")
    astar, _ = plan_destination(args)

    tracker = build_map_position(args, astar)

    assert tracker is not None
    assert tracker.position.chain == astar.chains[0]
    assert tracker.position.expected_intersection == astar.intersections[0]
    assert tracker.position.valid


def test_without_a_destination_nothing_changes() -> None:
    args = _args(road_map=None, start=None, destination=None, route_turns="left")

    assert apply_destination(args) is None
    assert build_map_position(args) is None
    assert args.route_turns == "left"


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"start": None}, "--start missing"),
        ({"road_map": None, "start": None}, "--road-map, --start missing"),
        ({"destination": None}, "--destination missing"),
        ({"route_turns": "left"}, "not both"),
        ({"navigator": None}, "needs --navigator"),
        ({"navigator": "none"}, "needs --navigator"),
        ({"ego_motion": None}, "needs --ego-motion"),
        ({"road_map": Path("maps/nowhere.json")}, "--destination: .*nowhere"),
        ({"destination": "road(99):17"}, "--destination: road\\(99\\) is not on the map"),
        ({"start": "road(8)"}, "--destination: a place is road:node"),
        ({"destination": "road(8):17", "start": "road(10):17"}, "no intersection to cross"),
        ({"destination": "road(8):16"}, "--destination: .*arm reached on a bend"),
    ],
)
def test_options_that_cannot_plan_say_why(values, message) -> None:
    with pytest.raises(ValueError, match=message):
        apply_destination(_args(**values))


@pytest.mark.parametrize(
    ("planned", "given"),
    [(SHOWCASE_DESTINATION, SHOWCASE), (SHOWCASE_OVERTAKE_DESTINATION, SHOWCASE_OVERTAKE)],
    ids=["showcase", "showcase_overtake"],
)
def test_a_destination_route_asks_for_what_its_given_route_drives(planned, given) -> None:
    args = planned.runner_args()

    assert "--route-turns" not in args
    assert args[len(args) - len(given.extra_runner_args) :] == given.extra_runner_args
    road_map = args[args.index("--road-map") + 1]
    assert (REPO_ROOT / road_map).is_file()
    astar, _ = plan_destination(
        _args(
            road_map=REPO_ROOT / road_map,
            start=args[args.index("--start") + 1],
            destination=args[args.index("--destination") + 1],
        )
    )
    assert astar.turns == tuple(given.turns.split(","))
    assert astar.roads == tuple(place for place in given.places if place.startswith("road("))
    # Scored like the given route: the same places, time, roads and stop.
    assert (planned.places, planned.seconds, planned.stop_behind) == (
        given.places,
        given.seconds,
        given.stop_behind,
    )
    assert planned.lane_change_roads == given.lane_change_roads
    assert planned.overtake_roads == given.overtake_roads


def test_the_destination_routes_are_listed() -> None:
    assert ROUTES["showcase_destination"] is SHOWCASE_DESTINATION
    assert ROUTES["showcase_overtake_destination"] is SHOWCASE_OVERTAKE_DESTINATION


def test_routes_without_a_destination_keep_their_given_turns() -> None:
    for name in ("demo", "showcase", "showcase_overtake"):
        args = ROUTES[name].runner_args()
        assert args[args.index("--route-turns") + 1] == ROUTES[name].turns
        assert "--destination" not in args

"""Route planning on the road map by A* (#62, N2; W9 slides 11 to 13, Lab 9 §1)."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import pytest

from avnav.core.navigation.intersection_navigator import (
    MAX_BEND_CURVATURE,
    TURNS,
    IntersectionNavigator,
)
from avnav.core.navigation.route_planner import (
    GOAL,
    MAP_VERSION,
    START,
    Arm,
    Chain,
    Leg,
    Node,
    Place,
    RoadMap,
    a_star,
    arc_turn_rad,
    build_route_graph,
    classify_turn,
    plan_route,
)
from tests.test_build_road_map import DEAD_END_WORLD
from tools.build_road_map import build_road_map
from tools.city_acceptance import DEMO, SHOWCASE

REPO = Path(__file__).resolve().parent.parent
CITY = RoadMap.from_json(REPO / "maps" / "avnav_city_showcase.json")
ROAD_8_NORTH = Place("road(8)", "17")  # where both city routes start, towards the STOP sign

# Lab 9 §1's road network, as the lab gives it: 10 nodes, A to J.
LAB9_COORDS = {
    "A": (0, 4), "B": (2, 4), "C": (5, 4),
    "D": (0, 2), "E": (2, 2), "F": (5, 2),
    "G": (0, 0), "H": (2, 0), "I": (5, 0), "J": (7, 0),
}  # fmt: skip
LAB9_GRAPH = {
    "A": [("B", 3), ("D", 4), ("E", 5)],
    "B": [("A", 3), ("C", 5), ("E", 2)],
    "C": [("B", 5), ("F", 3), ("F", 4)],
    "D": [("A", 4), ("E", 6), ("G", 5), ("H", 4)],
    "E": [("B", 2), ("D", 6), ("F", 1), ("H", 3), ("I", 6)],
    "F": [("C", 3), ("E", 1), ("I", 2)],
    "G": [("D", 5), ("H", 2)],
    "H": [("G", 2), ("D", 4), ("E", 3), ("I", 4)],
    "I": [("H", 4), ("E", 6), ("F", 2), ("J", 1)],
    "J": [("I", 1)],
}


def _lab9_euclidean(node: str) -> float:
    return math.dist(LAB9_COORDS[node], LAB9_COORDS["J"])


def _roads(spec) -> tuple[str, ...]:
    return tuple(place for place in spec.places if place.startswith("road("))


# --- A* on Lab 9's graph ---------------------------------------------------------------------


def test_a_star_and_dijkstra_find_lab_9s_cost_and_a_star_expands_fewer() -> None:
    astar = a_star(LAB9_GRAPH, "A", "J", _lab9_euclidean)
    dijkstra = a_star(LAB9_GRAPH, "A", "J")

    # Lab 9's own a_star and dijkstra: cost 9, with 6 and 10 nodes explored.
    assert astar.cost == dijkstra.cost == 9
    assert (astar.expanded, dijkstra.expanded) == (6, 10)
    # A-B-E-F-I-J (Lab 9's answer) and A-E-F-I-J both cost 9; E's two entries tie.
    assert astar.path in (("A", "B", "E", "F", "I", "J"), ("A", "E", "F", "I", "J"))
    assert len(astar.labels) == len(astar.path) - 1


def test_a_star_returns_the_labels_of_the_edges_taken() -> None:
    graph = {"s": [("a", 1.0, "first"), ("b", 5.0, "dear")], "a": [("t", 1.0, "second")]}

    found = a_star(graph, "s", "t")

    assert found.path == ("s", "a", "t")
    assert found.labels == ("first", "second")
    assert found.cost == 2.0


def test_a_worse_entry_left_on_the_heap_does_not_change_the_path() -> None:
    # "a" is pushed at 5 straight from s, then reached for 2 through b and finalised.
    # The entry at 5 is still on the heap when popped later, and must be skipped.
    graph = {"s": [("a", 5.0), ("b", 1.0)], "b": [("a", 1.0)], "a": [("t", 4.0)]}

    found = a_star(graph, "s", "t")

    assert found.path == ("s", "b", "a", "t")
    assert found.cost == 6.0
    assert found.expanded == 4


def test_an_inconsistent_heuristic_still_finds_the_cheapest_path() -> None:
    """Admissible but not consistent: c is first reached the dear way, then reopened."""
    graph = {
        "s": [("a", 1.0), ("b", 1.0)],
        "a": [("c", 2.0)],
        "b": [("c", 0.1)],
        "c": [("g", 2.0)],
    }
    # Never above the true cost to g (h*(b) = 2.1), but h(b) > cost(b, c) + h(c).
    h = {"s": 0.0, "a": 0.0, "b": 2.1, "c": 0.0, "g": 0.0}

    astar = a_star(graph, "s", "g", h.get)
    dijkstra = a_star(graph, "s", "g")

    assert astar.cost == dijkstra.cost == pytest.approx(3.1)
    assert astar.path == ("s", "b", "c", "g")
    assert astar.expanded == 6  # s, a, c at 3.0, b, c again at 1.1, g


class _CountingGraph(dict):
    """An adjacency list that counts how often A* expands each node: once per ``get``."""

    def __init__(self, edges) -> None:
        super().__init__(edges)
        self.expansions = Counter()

    def get(self, node, default=None):
        self.expansions[node] += 1
        return super().get(node, default)


@pytest.mark.parametrize("straight_approaches_only", [True, False])
def test_on_the_city_map_a_star_expands_each_state_once(straight_approaches_only) -> None:
    """The straight-line heuristic is consistent there, so nothing is reopened."""
    for goal in _every_place(CITY):
        graph = build_route_graph(
            CITY, ROAD_8_NORTH, goal, straight_approaches_only=straight_approaches_only
        )
        counting = _CountingGraph(graph.edges)

        try:
            a_star(counting, START, GOAL, graph.heuristic)
        except ValueError:
            continue  # only through a crossing from a bend

        assert max(counting.expansions.values()) == 1, goal


def test_a_star_refuses_an_unreachable_goal_and_a_negative_cost() -> None:
    with pytest.raises(ValueError, match="no route"):
        a_star({"s": [("a", 1.0)]}, "s", "t")
    with pytest.raises(ValueError, match="cost"):
        a_star({"s": [("t", -1.0)]}, "s", "t")


# --- the city's routes -------------------------------------------------------------------------


def test_the_demo_route_is_one_left_turn() -> None:
    plan = plan_route(CITY, ROAD_8_NORTH, Place("road(1)", "16"))

    assert plan.turns == tuple(DEMO.turns.split(",")) == ("left",)
    assert plan.intersections == ("17",)
    assert plan.roads == _roads(DEMO)


def test_the_showcase_route_turns_right_then_left_to_the_parked_car() -> None:
    plan = plan_route(CITY, ROAD_8_NORTH, Place("road(12)", "17"))

    # SHOWCASE's third turn is for an intersection the route stops before.
    assert plan.turns == tuple(SHOWCASE.turns.split(","))[:2] == ("right", "left")
    assert plan.intersections == ("17", "16")
    assert plan.roads == _roads(SHOWCASE)


def test_west_along_road_14_turns_right_then_left_never_straight_at_17() -> None:
    # Straight on at 17 leads onto road(15), and so along road(14) the other way.
    plan = plan_route(CITY, ROAD_8_NORTH, Place("road(14)", "17"))

    assert plan.turns == ("right", "left")
    assert plan.roads[-3:] == ("road(12)", "road(13)", "road(14)")


@pytest.mark.parametrize(
    "turn_cost_s",
    [
        {"left": 0.0, "straight": 0.0, "right": 0.0},
        {"left": 30.0, "straight": 0.0, "right": 0.0},
        {"left": 0.0, "straight": 30.0, "right": 30.0},
        {"left": 6.0, "straight": 0.0, "right": 4.0},
    ],
)
def test_the_city_routes_do_not_depend_on_turn_penalties(turn_cost_s) -> None:
    demo = plan_route(CITY, ROAD_8_NORTH, Place("road(1)", "16"), turn_cost_s=turn_cost_s)
    showcase = plan_route(CITY, ROAD_8_NORTH, Place("road(14)", "17"), turn_cost_s=turn_cost_s)

    assert demo.turns == ("left",)
    assert showcase.turns == ("right", "left")


def test_a_star_expands_fewer_states_than_dijkstra_for_the_same_route() -> None:
    goal = Place("road(14)", "17")
    astar = plan_route(CITY, ROAD_8_NORTH, goal)
    dijkstra = plan_route(CITY, ROAD_8_NORTH, goal, heuristic="zero")

    assert astar.turns == dijkstra.turns
    assert astar.cost_s == pytest.approx(dijkstra.cost_s)
    assert astar.expanded < dijkstra.expanded


@pytest.mark.parametrize(
    ("straight_approaches_only", "routed", "fewer_at_least"),
    [
        (False, 1024, 1024 // 4),  # every pair; the heuristic saves work on 384 (28 Oct)
        (True, 372, 372 // 4),  # those without a crossing from a bend; 120 (31 Oct)
    ],
)
def test_a_star_is_as_cheap_as_dijkstra_and_never_expands_more_on_the_city_map(
    straight_approaches_only, routed, fewer_at_least
) -> None:
    places = _every_place(CITY)
    planned = fewer = 0
    for start in places:
        for goal in places:
            try:
                astar = plan_route(
                    CITY, start, goal, straight_approaches_only=straight_approaches_only
                )
            except ValueError:
                continue
            dijkstra = plan_route(
                CITY,
                start,
                goal,
                heuristic="zero",
                straight_approaches_only=straight_approaches_only,
            )
            assert astar.cost_s == pytest.approx(dijkstra.cost_s), (start, goal)
            assert astar.expanded <= dijkstra.expanded, (start, goal)
            planned += 1
            fewer += astar.expanded < dijkstra.expanded

    assert len(places) ** 2 == 1024
    assert planned == routed
    assert fewer > fewer_at_least


def test_the_plans_cost_is_its_roads_and_crossings_in_time() -> None:
    plan = plan_route(CITY, ROAD_8_NORTH, Place("road(1)", "16"))

    # From road(8)'s end: across 17 from its south arm to its west arm, 19.5 m out each
    # way, at 3 m/s; then road(0), 40.5 m around a quarter turn, at 8 m/s.
    crossing_s = math.hypot(19.5, 19.5) / 3.0
    assert plan.cost_s == pytest.approx(crossing_s + 40.5 * math.pi / 2.0 / 8.0, abs=0.05)
    # A penalty is added once per turn of its kind.
    penalised = plan_route(
        CITY,
        ROAD_8_NORTH,
        Place("road(1)", "16"),
        turn_cost_s={"left": 6.0, "straight": 1.0, "right": 4.0},
    )
    assert penalised.cost_s == pytest.approx(plan.cost_s + 6.0)


def test_the_goal_road_ahead_on_the_start_road_needs_no_turn() -> None:
    there = plan_route(CITY, ROAD_8_NORTH, ROAD_8_NORTH)
    ahead = plan_route(CITY, Place("road(10)", "17"), ROAD_8_NORTH)
    behind = plan_route(CITY, ROAD_8_NORTH, Place("road(9)", "17"))

    assert (there.turns, there.cost_s, there.roads) == ((), 0.0, ("road(8)",))
    assert ahead.turns == ()
    assert ahead.roads == ("road(10)", "road(9)", "road(8)")
    assert behind.turns == ("right", "right")  # road(9) is behind: once round the block


def test_the_plans_turns_build_the_navigator() -> None:
    plan = plan_route(CITY, ROAD_8_NORTH, Place("road(14)", "17"))

    navigator = IntersectionNavigator(turns=plan.turns)

    assert navigator is not None
    assert set(plan.turns) <= set(TURNS)


# --- only crossings the navigator can start -----------------------------------------------------


def test_half_the_citys_arms_are_reached_from_a_bend() -> None:
    straight = {
        (node.id, arm.name): CITY.approach_is_straight(node.id, arm.name)
        for node in CITY.nodes.values()
        for arm in node.arms
    }

    assert straight == {
        ("17", "south"): True,  # road(8)
        ("17", "east"): True,  # road(7)
        ("16", "north"): True,  # road(5)
        ("16", "west"): True,  # road(10)
        ("17", "north"): False,  # road(15)'s bend
        ("17", "west"): False,  # road(0)'s bend
        ("16", "east"): False,  # road(11)'s bend
        ("16", "south"): False,  # road(4)'s bend
    }
    for node in CITY.nodes.values():
        for arm in node.arms:
            curvature = CITY.approach_curvature(node.id, arm.name)
            if straight[(node.id, arm.name)]:
                assert curvature < 0.001  # the map's rounding
            else:
                assert curvature == pytest.approx(1 / 40.5, rel=1e-3)  # a quarter circle


def test_the_planner_and_the_navigator_share_one_bend_limit() -> None:
    assert IntersectionNavigator().max_bend_curvature == MAX_BEND_CURVATURE


@pytest.mark.parametrize("angle", [0.0, 0.01, 0.2, math.pi / 2, math.pi, 1.9 * math.pi])
def test_an_arcs_turn_comes_back_from_its_chord_and_length(angle: float) -> None:
    radius = 40.5
    length = radius * angle if angle else 30.0
    chord = 2.0 * radius * math.sin(angle / 2.0) if angle else 30.0

    assert arc_turn_rad(chord, length) == pytest.approx(angle, abs=1e-9)


@pytest.mark.parametrize(("chord", "length"), [(1.0, 0.0), (1.0, -2.0), (-0.5, 2.0)])
def test_an_arc_needs_a_length_and_a_chord(chord: float, length: float) -> None:
    with pytest.raises(ValueError, match="positive length"):
        arc_turn_rad(chord, length)


def _one_road(length_m: float, curvature: float) -> RoadMap:
    """Two dead ends joined by one circular arc of ``length_m``, curving by ``curvature``."""
    chord = 2.0 * math.sin(curvature * length_m / 2.0) / curvature if curvature else length_m
    a, b = (0.0, 0.0), (chord, 0.0)
    nodes = {
        "a": Node("a", "dead_end", *a, (Arm("east", 0.0, *a, "c"),)),
        "b": Node("b", "dead_end", *b, (Arm("west", math.pi, *b, "c"),)),
    }
    chain = Chain("c", ("a", "east"), ("b", "west"), ("road(0)",), (length_m,), (a, b))
    return RoadMap("", nodes, {"c": chain})


@pytest.mark.parametrize(
    ("length_m", "curvature", "straight"),
    [
        (10.0, 0.010, False),  # ends 0.99958 of the length apart, "straight" by chord ratio
        (100.0, 0.002, True),  # 0.99833 apart, a "bend" by chord ratio
        (63.6, 1 / 40.5, False),  # one of the city's quarter bends
        (30.0, 0.0, True),
    ],
)
def test_a_road_is_straight_by_its_curvature_not_by_how_far_apart_its_ends_lie(
    length_m: float, curvature: float, straight: bool
) -> None:
    """Qihao's two cases on #80: a chord ratio of 0.999 judges both wrongly."""
    road_map = _one_road(length_m, curvature)

    for node, arm in (("b", "west"), ("a", "east")):  # driven either way
        assert road_map.approach_curvature(node, arm) == pytest.approx(curvature, abs=1e-9)
        assert road_map.approach_is_straight(node, arm) is straight


def test_the_bend_limit_passed_in_is_the_one_applied() -> None:
    """Above the city's bends' 0.0247 1/m, every arm offers its crossings."""
    goal = Place("road(8)", "16")

    plan = plan_route(CITY, ROAD_8_NORTH, goal, max_bend_curvature=0.03)

    assert plan.turns == ("right", "left", "straight")
    assert all(
        CITY.approach_is_straight(node.id, arm.name, 0.03)
        for node in CITY.nodes.values()
        for arm in node.arms
    )


def _arrivals(plan, start: Place) -> list[tuple[str, str]]:
    """The ``(node, arm)`` the car arrives on at each intersection the plan crosses."""
    leg, _ = CITY.leg(start)
    arrivals = [leg.to]
    for node, chain_id in zip(plan.intersections, plan.chains[1:], strict=True):
        chain = CITY.chains[chain_id]
        leg = Leg(chain, forwards=chain.start[0] == node)
        arrivals.append(leg.to)
    return arrivals[: len(plan.intersections)]


def test_no_plan_crosses_from_a_bend_and_the_others_are_unchanged() -> None:
    places = _every_place(CITY)
    for start in places:
        for goal in places:
            unrestricted = plan_route(CITY, start, goal, straight_approaches_only=False)
            try:
                plan = plan_route(CITY, start, goal)
            except ValueError as error:
                assert "arm reached on a bend" in str(error), (start, goal)
                continue
            assert (plan.turns, plan.roads) == (unrestricted.turns, unrestricted.roads)
            arrivals = _arrivals(plan, start)
            assert [node for node, _ in arrivals] == list(plan.intersections)
            assert all(CITY.approach_is_straight(*arrival) for arrival in arrivals)


def test_all_of_c2_and_on_through_17_is_refused_and_says_why() -> None:
    """Measured on 31 Oct: after road(15)'s bend, 17's north arm, no crossing started."""
    goal = Place("road(8)", "16")
    with pytest.raises(ValueError, match="arm reached on a bend"):
        plan_route(CITY, ROAD_8_NORTH, goal)

    lifted = plan_route(CITY, ROAD_8_NORTH, goal, straight_approaches_only=False)
    assert lifted.turns == ("right", "left", "straight")
    assert lifted.intersections == ("17", "16", "17")


# --- the heuristic -----------------------------------------------------------------------------


def _every_place(road_map: RoadMap) -> list[Place]:
    return [
        Place(road, node)
        for chain in road_map.chains.values()
        for road in chain.roads
        for node in (chain.start[0], chain.end[0])
    ]


@pytest.mark.parametrize("goal", _every_place(CITY), ids=str)
def test_the_heuristic_never_overestimates_on_the_city_map(goal: Place) -> None:
    graph = build_route_graph(CITY, ROAD_8_NORTH, goal)

    for state in graph.edges:
        if state == GOAL:
            continue
        try:
            true_cost = a_star(graph.edges, state, GOAL).cost  # Dijkstra: the true cost to go
        except ValueError:
            continue  # no route from this state
        assert graph.heuristic(state) <= true_cost + 1e-9, state


def test_plan_route_refuses_settings_that_make_the_heuristic_overestimate() -> None:
    goal = Place("road(14)", "17")
    with pytest.raises(ValueError, match="crossing_mps"):
        plan_route(CITY, ROAD_8_NORTH, goal, crossing_mps=10.0)
    with pytest.raises(ValueError, match="turn_cost_s"):
        plan_route(
            CITY, ROAD_8_NORTH, goal, turn_cost_s={"left": -1.0, "straight": 0.0, "right": 0.0}
        )
    with pytest.raises(ValueError, match="turn_cost_s"):
        plan_route(CITY, ROAD_8_NORTH, goal, turn_cost_s={"left": 1.0})
    with pytest.raises(ValueError, match="heuristic"):
        plan_route(CITY, ROAD_8_NORTH, goal, heuristic="manhattan")


# --- turns, places and the map -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("arrival", "leave", "turn"),
    [
        ("south", "north", "straight"),
        ("south", "west", "left"),
        ("south", "east", "right"),
        ("north", "west", "right"),
        ("east", "south", "left"),
        ("south", "south", None),
    ],
)
def test_turns_come_from_the_arms_headings(arrival, leave, turn) -> None:
    heading = {"north": math.pi / 2, "east": 0.0, "south": -math.pi / 2, "west": math.pi}

    assert classify_turn(heading[arrival], heading[leave]) == turn


def test_a_goal_past_a_dead_end_cannot_be_reached() -> None:
    road_map = RoadMap.from_dict(build_road_map(DEAD_END_WORLD, "dead_end"))

    # Driving out to road(3)'s dead end, there is no U-turn back.
    with pytest.raises(ValueError, match="no route"):
        plan_route(road_map, Place("road(3)", "end(road(3))"), Place("road(1)", "end(road(2))"))
    plan = plan_route(road_map, Place("road(3)", "1"), Place("road(2)", "end(road(2))"))
    assert plan.turns == ("left",)  # south into 1 from its north arm, out east
    assert plan.roads == ("road(3)", "road(1)", "road(2)")


def test_places_parse_and_must_be_on_the_map() -> None:
    assert Place.parse("road(8):17") == Place("road(8)", "17")
    assert Place.parse("road(2):end(road(2))") == Place("road(2)", "end(road(2))")
    with pytest.raises(ValueError, match="road:node"):
        Place.parse("road(8)")
    with pytest.raises(ValueError, match="not on the map"):
        plan_route(CITY, Place("road(99)", "17"), ROAD_8_NORTH)
    with pytest.raises(ValueError, match="not towards 18"):
        plan_route(CITY, Place("road(8)", "18"), ROAD_8_NORTH)


def test_a_map_of_another_version_is_refused(tmp_path: Path) -> None:
    data = json.loads((REPO / "maps" / "avnav_city_showcase.json").read_text())
    data["version"] = MAP_VERSION + 1
    (tmp_path / "map.json").write_text(json.dumps(data))

    with pytest.raises(ValueError, match="version"):
        RoadMap.from_json(tmp_path / "map.json")

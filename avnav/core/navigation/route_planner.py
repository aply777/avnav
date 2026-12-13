"""Route planning on a road map: which way to turn at each intersection (#62, N2). Workstream E.

The navigator (:mod:`avnav.core.navigation.intersection_navigator`) crosses an
intersection from perception alone, but it has to be told which way to turn. This module
plans those turns to reach a destination. It follows W9, "Planning and Decision Making",
and Lab 9 §1:

- the road network is a weighted graph whose edge weight is travel time, not hop count
  (W9 slide 17);
- the search is A*, f = g + h, on a min-heap (W9 slide 12; Lab 9 ``a_star``). Dijkstra is
  A* with h = 0 (W9 slides 11 and 17), so :func:`a_star` serves for both, and
  ``expanded`` shows what the heuristic saves;
- the heuristic is the straight-line distance at cruise speed, which never overestimates
  (W9 slide 13); see "Why the heuristic is admissible" below.

**The map** is JSON, built offline from the world by ``tools/build_road_map.py``. It holds
the intersections, their arms and the chains of road between them, with lengths. It is
loaded at start-up, and nothing here reads the world, GPS or the car's pose. README,
"Navigating on a road map", gives the engineering case for a map.

**Turns need an arm-level graph.** At an intersection the car arrives on one arm and
leaves on another, and that choice is the turn. So a search state is "at intersection X,
having arrived on arm a", not X alone: an edge-based graph, the way production routers
attach turn costs and restrictions. A U-turn is not offered, since the navigator has none.

**The cost** of each step is time:

- crossing an intersection: the straight-line distance between the arm where the car
  arrives and the one it leaves, at ``crossing_mps``, plus ``turn_cost_s`` for the turn.
  The default ``crossing_mps`` is 3 m/s, the controller's cap on a navigator's route;
- a chain of road: its centre-line length at ``cruise_mps``. The plan starts where the
  start road ends and ends where the goal road begins, as the map does not know where
  along a road the car is.

**Only crossings the navigator can start.** The navigator takes the end of a lane for an
intersection only when the lanes before it ran straight: in a bend the lane is lost too,
and the road opens on the right as it curves (its ``max_bend_curvature``). Half the
city's arms are reached from a bend: 17 north and west, 16 east and south. Arriving on
one, the car stops at the edge and no crossing starts; measured on 31 Oct after all of
road(15)'s bend, the lanes before the loss curved by 0.0097 1/m against the 0.008 limit.
So a crossing is offered only from an arm whose last road, driven towards it, curves by
no more than that same limit (:meth:`RoadMap.approach_is_straight`, with
:data:`~avnav.core.navigation.intersection_navigator.MAX_BEND_CURVATURE`). It is one
constant, so the two cannot drift apart. A route that needs one from a bend has no plan,
and :func:`plan_route` says so. ``straight_approaches_only=False`` lifts this, for maps
whose roads the navigator does not drive.

``turn_cost_s`` adds nothing by default, so a plan is the quickest route as our car drives
it. A router for real traffic would add seconds for a left turn across oncoming traffic;
the city's routes stay the same for any such penalty, which the tests check.

**Why the heuristic is admissible.** For a state at an arm's mouth, h is the
straight-line distance from there to where the goal road begins, at ``cruise_mps``. Any
route there is a sequence of crossings and roads. A crossing covers its straight-line
distance at ``crossing_mps``, no faster than cruise, and adds no negative turn cost. A
road is no shorter than the straight line between its ends. By the triangle inequality
the route is at least the straight line, so h never exceeds its cost. (The map's joints
leave a few centimetres between neighbouring ends, far less than any curve's slack;
``tests/test_route_planner.py`` checks h from every state of the city map.) That is why
:func:`plan_route` refuses a ``crossing_mps`` above ``cruise_mps`` or a negative turn
cost.
"""

from __future__ import annotations

import heapq
import itertools
import json
import math
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from avnav.core.navigation.intersection_navigator import MAX_BEND_CURVATURE, TURNS

MAP_VERSION = 1
"""The map format this module reads: ``version`` in ``tools/build_road_map.py``'s JSON."""

CRUISE_MPS = 8.0
"""Speed along a road: the pipeline's default cruise."""

CROSSING_MPS = 3.0
"""Speed through an intersection: the controller's cap on a navigator's route."""

NO_TURN_COST_S = {turn: 0.0 for turn in TURNS}

START = "start"
"""The search's start node: the end of the start road."""
GOAL = "goal"
"""The search's goal node: the beginning of the goal road."""


# --- the map ---------------------------------------------------------------------------------


def arc_turn_rad(chord_m: float, length_m: float) -> float:
    """How far a circular arc of ``length_m`` turns, in radians, when its ends lie
    ``chord_m`` apart.

    An arc turning by a has chord / length = 2 sin(a / 2) / a, which falls from 1 at a = 0
    to 0 at a full circle, so a is found by bisection. Ends as far apart as the length, or
    farther (a straight road, give or take the map's rounding), turn by 0.

    Raises:
        ValueError: For a length that is not positive, or a negative chord.
    """
    if not (length_m > 0.0 and chord_m >= 0.0):
        raise ValueError("an arc needs a positive length and a chord of at least 0")
    ratio = chord_m / length_m
    if ratio >= 1.0:
        return 0.0
    low, high = 0.0, 2.0 * math.pi
    for _ in range(60):
        angle = (low + high) / 2.0
        if 2.0 * math.sin(angle / 2.0) / angle > ratio:
            low = angle
        else:
            high = angle
    return (low + high) / 2.0


@dataclass(frozen=True)
class Arm:
    """One arm of a node: where its road begins, and the chain of road that leaves it."""

    name: str
    heading_out_rad: float
    x: float
    y: float
    chain: str


@dataclass(frozen=True)
class Node:
    """An intersection, or a dead end with one arm."""

    id: str
    kind: str
    x: float
    y: float
    arms: tuple[Arm, ...]

    def arm(self, name: str) -> Arm:
        """The arm called ``name``. Raises ``KeyError`` when there is none."""
        for arm in self.arms:
            if arm.name == name:
                return arm
        raise KeyError(f"node {self.id} has no {name} arm")


@dataclass(frozen=True)
class Chain:
    """Roads between two nodes' arms, in order from ``start`` to ``end``; drivable both ways."""

    id: str
    start: tuple[str, str]
    """The ``(node, arm)`` it leaves from, in the order stored."""
    end: tuple[str, str]
    roads: tuple[str, ...]
    road_lengths_m: tuple[float, ...]
    road_ends: tuple[tuple[float, float], ...]
    """Where the roads meet, from ``start`` to ``end``: one more point than roads."""

    @property
    def length_m(self) -> float:
        return sum(self.road_lengths_m)


@dataclass(frozen=True)
class Place:
    """Where the car is or must go: a road, and the node it drives towards along it."""

    road: str
    """For example ``"road(8)"``."""
    towards: str
    """The node at that end of the road's chain, for example ``"17"``."""

    @classmethod
    def parse(cls, text: str) -> Place:
        """``"road(8):17"`` → ``Place("road(8)", "17")``.

        Raises:
            ValueError: Without a ``:`` between the two.
        """
        road, sep, towards = text.rpartition(":")
        if not sep or not road or not towards:
            raise ValueError(f"a place is road:node, e.g. road(8):17, not {text!r}")
        return cls(road, towards)


@dataclass(frozen=True)
class Leg:
    """A chain driven one way: its roads, lengths and road ends in the order driven."""

    chain: Chain
    forwards: bool

    @property
    def roads(self) -> tuple[str, ...]:
        return self.chain.roads if self.forwards else self.chain.roads[::-1]

    @property
    def lengths_m(self) -> tuple[float, ...]:
        lengths = self.chain.road_lengths_m
        return lengths if self.forwards else lengths[::-1]

    @property
    def points(self) -> tuple[tuple[float, float], ...]:
        return self.chain.road_ends if self.forwards else self.chain.road_ends[::-1]

    @property
    def to(self) -> tuple[str, str]:
        """The ``(node, arm)`` it arrives at."""
        return self.chain.end if self.forwards else self.chain.start


@dataclass(frozen=True)
class RoadMap:
    """The road network: nodes by id, chains by id, and each road's chain."""

    world: str
    nodes: Mapping[str, Node]
    chains: Mapping[str, Chain]

    @classmethod
    def from_json(cls, path: Path | str) -> RoadMap:
        """Load a map written by ``tools/build_road_map.py``.

        Raises:
            ValueError: For another format version.
        """
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, data: Mapping) -> RoadMap:
        """The map from its JSON data. Raises ``ValueError`` for another format version."""
        if data.get("version") != MAP_VERSION:
            raise ValueError(f"road map version {data.get('version')!r}; expected {MAP_VERSION}")
        nodes = {
            n["id"]: Node(
                n["id"],
                n["kind"],
                float(n["x"]),
                float(n["y"]),
                tuple(
                    Arm(
                        a["arm"],
                        float(a["heading_out_rad"]),
                        float(a["x"]),
                        float(a["y"]),
                        a["chain"],
                    )
                    for a in n["arms"]
                ),
            )
            for n in data["intersections"]
        }
        chains = {
            c["id"]: Chain(
                c["id"],
                tuple(c["from"]),
                tuple(c["to"]),
                tuple(c["roads"]),
                tuple(float(v) for v in c["road_lengths_m"]),
                tuple((float(x), float(y)) for x, y in c["road_ends"]),
            )
            for c in data["chains"]
        }
        return cls(str(data.get("world", "")), nodes, chains)

    def leg(self, place: Place) -> tuple[Leg, int]:
        """The chain a place is on, driven towards its node, and the road's index on it.

        Raises:
            ValueError: For a road not on the map, a node at neither end of its chain,
                or a chain that starts and ends at that node.
        """
        chain = next((c for c in self.chains.values() if place.road in c.roads), None)
        if chain is None:
            raise ValueError(f"{place.road} is not on the map of {self.world or 'this world'}")
        ends = (chain.start[0], chain.end[0])
        if place.towards not in ends:
            raise ValueError(
                f"{place.road} runs between {ends[0]} and {ends[1]}, not towards {place.towards}"
            )
        if ends[0] == ends[1]:
            raise ValueError(f"{place.road}'s chain starts and ends at {place.towards}")
        leg = Leg(chain, forwards=chain.end[0] == place.towards)
        return leg, leg.roads.index(place.road)

    def leaving(self, node: str, arm: str) -> Leg:
        """The chain that leaves ``node`` on ``arm``, driven away from it."""
        chain = self.chains[self.nodes[node].arm(arm).chain]
        return Leg(chain, forwards=chain.start == (node, arm))

    def approach_curvature(self, node: str, arm: str) -> float:
        """The curvature, in 1/m, of the last road before ``node``'s ``arm``.

        The map keeps each road's length and ends, not its shape, so the road is taken for
        one circular arc: its turn (:func:`arc_turn_rad`) over its length. The city's roads
        are straight or quarter circles.
        """
        chain = self.chains[self.nodes[node].arm(arm).chain]
        if chain.end == (node, arm):
            length, ends = chain.road_lengths_m[-1], chain.road_ends[-2:]
        else:
            length, ends = chain.road_lengths_m[0], chain.road_ends[:2]
        return arc_turn_rad(math.dist(*ends), length) / length

    def approach_is_straight(
        self, node: str, arm: str, max_curvature: float = MAX_BEND_CURVATURE
    ) -> bool:
        """Whether the last road before ``node``'s ``arm``, driven towards it, is straight:
        it curves by no more than ``max_curvature``, by default the navigator's own limit.

        The navigator measures its lanes 8 to 25 m ahead of the car, and this the map's
        centre line. In the city the two agree: the bends' centre lines curve by
        0.0247 1/m, and the lanes before the loss after road(15)'s bend by 0.0097, both
        above the 0.008 limit; the straight roads, by the map's rounding, by at most
        0.0009.
        """
        return self.approach_curvature(node, arm) <= max_curvature


# --- search ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Search:
    """What :func:`a_star` found."""

    path: tuple[Hashable, ...]
    """The nodes from the start to the goal."""
    labels: tuple[object, ...]
    """The label of each edge taken, one fewer than nodes; ``None`` for an unlabelled edge."""
    cost: float
    expanded: int
    """Expansions: nodes taken off the heap at their cheapest cost so far, the goal
    included. With a consistent heuristic each node is expanded once, as Lab 9 counts
    ``explored``; an inconsistent one may expand a node again (see :func:`a_star`)."""


Edge = tuple  # (neighbour, cost) or (neighbour, cost, label)
Graph = Mapping[Hashable, Iterable[Edge]]


def a_star(
    graph: Graph,
    start: Hashable,
    goal: Hashable,
    heuristic: Callable[[Hashable], float] | None = None,
) -> Search:
    """The cheapest path from ``start`` to ``goal``, by A* (W9 slide 12; Lab 9 §1).

    ``graph`` is Lab 9's adjacency list, ``{node: [(neighbour, cost), ...]}``; an edge
    may carry a third item, a label returned with the path. Without a ``heuristic`` this
    is Dijkstra's algorithm. Ties in f go to the smaller g, as in Lab 9's heap, then to
    the edge pushed first.

    A node is reopened when a cheaper path to it turns up after it was expanded, so the
    result is the cheapest for any admissible heuristic, consistent or not. Lab 9 closes a
    node for good when it is first popped, which is right only for a consistent one. The
    road map's straight-line heuristic is consistent but for the map's few-centimetre
    joints: an edge never costs less than the straight line it spans at cruise speed. So
    on the city map, as in Lab 9, A* expands each node once (tested).

    Raises:
        ValueError: When the goal cannot be reached, or for a negative edge cost.
    """
    h = heuristic or (lambda node: 0.0)
    tie = itertools.count()
    frontier = [(h(start), 0.0, next(tie), start)]
    best_g: dict[Hashable, float] = {start: 0.0}
    came_from: dict[Hashable, tuple[Hashable, object]] = {}  # node -> (parent, edge label)
    expanded = 0
    while frontier:
        _, g, _, node = heapq.heappop(frontier)
        if g > best_g[node]:
            continue  # a cheaper path to this node was found after this entry was pushed
        expanded += 1
        if node == goal:
            path, labels = [node], []
            while path[-1] != start:
                parent, label = came_from[path[-1]]
                path.append(parent)
                labels.append(label)
            return Search(tuple(path[::-1]), tuple(labels[::-1]), g, expanded)
        for neighbour, cost, *rest in graph.get(node, ()):
            if cost < 0.0:
                raise ValueError(f"edge {node!r} → {neighbour!r} costs {cost}; A* needs cost ≥ 0")
            g_next = g + cost
            if g_next < best_g.get(neighbour, math.inf):
                best_g[neighbour] = g_next
                came_from[neighbour] = (node, rest[0] if rest else None)
                heapq.heappush(frontier, (g_next + h(neighbour), g_next, next(tie), neighbour))
    raise ValueError(f"no route from {start!r} to {goal!r}")


# --- turns and the route graph ---------------------------------------------------------------


def classify_turn(arrival_heading_out_rad: float, exit_heading_out_rad: float) -> str | None:
    """The turn from arriving on one arm to leaving on another, or ``None`` for a U-turn.

    Headings point out of the intersection, so the car drives in on the arrival arm's
    reverse. The cross product of the two driving directions gives the side, and their
    dot product straight on (within 45°) or back (a U-turn).
    """
    heading_in = arrival_heading_out_rad + math.pi
    cross = math.sin(exit_heading_out_rad - heading_in)
    dot = math.cos(exit_heading_out_rad - heading_in)
    if dot >= math.cos(math.pi / 4.0):
        return "straight"
    if dot <= -math.cos(math.pi / 4.0):
        return None
    return "left" if cross > 0.0 else "right"


@dataclass(frozen=True)
class Step:
    """One intersection on a route: the turn there, and the arm and chain the car leaves on."""

    node: str
    turn: str
    arm: str
    chain: str


@dataclass(frozen=True)
class RouteGraph:
    """The arm-level graph for one start and goal: what :func:`plan_route` searches."""

    edges: dict[Hashable, list[Edge]]
    """``START``, ``GOAL`` and ``(node, arrival arm)`` states; edges labelled with a
    :class:`Step` where they cross an intersection."""
    heuristic: Callable[[Hashable], float]
    start_leg: Leg
    start_index: int
    """The start road's place on ``start_leg``."""
    goal_index: int
    """The goal road's place on its leg."""


def build_route_graph(
    road_map: RoadMap,
    start: Place,
    goal: Place,
    *,
    cruise_mps: float = CRUISE_MPS,
    crossing_mps: float = CROSSING_MPS,
    turn_cost_s: Mapping[str, float] | None = None,
    straight_approaches_only: bool = True,
    max_bend_curvature: float = MAX_BEND_CURVATURE,
) -> RouteGraph:
    """The arm-level graph from ``start`` to ``goal``, and its admissible heuristic.

    With ``straight_approaches_only``, an arm reached from a bend offers no crossing (see
    the module docstring): one whose last road curves by more than
    ``max_bend_curvature``, which should be the navigator's. Leaving out edges only raises
    a route's cost, so the heuristic stays admissible.

    Raises:
        ValueError: For a place not on the map, a speed that is not positive, a
            ``crossing_mps`` above ``cruise_mps``, or a turn cost that is negative or for
            no turn in :data:`TURNS`.
    """
    costs = dict(NO_TURN_COST_S if turn_cost_s is None else turn_cost_s)
    if set(costs) != set(TURNS) or any(not c >= 0.0 for c in costs.values()):
        raise ValueError(f"turn_cost_s needs a cost of at least 0 s for each of {TURNS}")
    if not (cruise_mps > 0.0 and 0.0 < crossing_mps <= cruise_mps):
        raise ValueError("speeds must be positive, and crossing_mps no faster than cruise_mps")
    start_leg, start_index = road_map.leg(start)
    goal_leg, goal_index = road_map.leg(goal)
    goal_point = goal_leg.points[goal_index]  # where the goal road begins, as driven

    def to_goal_s(leg: Leg, after: int = -1) -> float | None:
        """Time from the end of road ``after`` (-1 for the leg's start) to the goal road,
        when it lies ahead on this leg; 0 when road ``after`` is the goal road."""
        if leg != goal_leg or goal_index < after:
            return None
        return sum(leg.lengths_m[after + 1 : goal_index]) / cruise_mps

    edges: dict[Hashable, list[Edge]] = {START: [], GOAL: []}
    direct = to_goal_s(start_leg, start_index)
    if direct is not None:
        edges[START].append((GOAL, direct))
    edges[START].append((start_leg.to, sum(start_leg.lengths_m[start_index + 1 :]) / cruise_mps))
    for node in road_map.nodes.values():
        for arrival in node.arms:
            state = (node.id, arrival.name)
            edges[state] = []
            if straight_approaches_only and not road_map.approach_is_straight(
                node.id, arrival.name, max_bend_curvature
            ):
                continue
            for leave in node.arms:
                turn = classify_turn(arrival.heading_out_rad, leave.heading_out_rad)
                if leave is arrival or turn is None:
                    continue
                crossing = (
                    math.hypot(leave.x - arrival.x, leave.y - arrival.y) / crossing_mps
                    + costs[turn]
                )
                leg = road_map.leaving(node.id, leave.name)
                step = Step(node.id, turn, leave.name, leg.chain.id)
                partial = to_goal_s(leg)
                if partial is not None:
                    edges[state].append((GOAL, crossing + partial, step))
                edges[state].append((leg.to, crossing + leg.chain.length_m / cruise_mps, step))

    def heuristic(state: Hashable) -> float:
        if state in (START, GOAL):
            return 0.0
        arm = road_map.nodes[state[0]].arm(state[1])
        return math.hypot(goal_point[0] - arm.x, goal_point[1] - arm.y) / cruise_mps

    return RouteGraph(edges, heuristic, start_leg, start_index, goal_index)


@dataclass(frozen=True)
class RoutePlan:
    """A route: the navigator's turns, and what they were planned on."""

    turns: tuple[str, ...]
    """One of :data:`~avnav.core.navigation.intersection_navigator.TURNS` per
    intersection crossed, for ``IntersectionNavigator(turns=...)``."""
    intersections: tuple[str, ...]
    chains: tuple[str, ...]
    """The chains driven, the start's first."""
    roads: tuple[str, ...]
    """The roads driven, from the start road to the goal road."""
    cost_s: float
    expanded: int


def plan_route(
    road_map: RoadMap,
    start: Place,
    goal: Place,
    *,
    cruise_mps: float = CRUISE_MPS,
    crossing_mps: float = CROSSING_MPS,
    turn_cost_s: Mapping[str, float] | None = None,
    heuristic: str = "euclidean",
    straight_approaches_only: bool = True,
    max_bend_curvature: float = MAX_BEND_CURVATURE,
) -> RoutePlan:
    """The quickest route from ``start`` to ``goal``, by A* on the arm-level graph.

    ``heuristic="zero"`` runs Dijkstra instead, for comparing ``expanded``. Only crossings
    from a straight approach are planned, one curving by no more than
    ``max_bend_curvature``, unless ``straight_approaches_only`` is false.

    Raises:
        ValueError: For a goal that cannot be reached, or reached only through a crossing
            from a bend; an unknown ``heuristic``; or any :func:`build_route_graph` error.
    """
    if heuristic not in ("euclidean", "zero"):
        raise ValueError(f"heuristic is 'euclidean' or 'zero', not {heuristic!r}")
    graph = build_route_graph(
        road_map,
        start,
        goal,
        cruise_mps=cruise_mps,
        crossing_mps=crossing_mps,
        turn_cost_s=turn_cost_s,
        straight_approaches_only=straight_approaches_only,
        max_bend_curvature=max_bend_curvature,
    )
    try:
        found = a_star(
            graph.edges, START, GOAL, graph.heuristic if heuristic == "euclidean" else None
        )
    except ValueError as error:
        if straight_approaches_only:
            try:
                plan_route(
                    road_map,
                    start,
                    goal,
                    cruise_mps=cruise_mps,
                    crossing_mps=crossing_mps,
                    turn_cost_s=turn_cost_s,
                    straight_approaches_only=False,
                )
            except ValueError:
                pass
            else:
                raise ValueError(
                    f"no route from {start} to {goal} that the navigator can drive: every "
                    "route crosses an intersection from an arm reached on a bend"
                ) from error
        raise ValueError(f"no route from {start} to {goal}") from error
    steps = [label for label in found.labels if isinstance(label, Step)]
    legs = [graph.start_leg, *(road_map.leaving(s.node, s.arm) for s in steps)]
    roads = [road for leg in legs for road in leg.roads]
    first = graph.start_index
    last = sum(len(leg.roads) for leg in legs[:-1]) + graph.goal_index
    return RoutePlan(
        turns=tuple(s.turn for s in steps),
        intersections=tuple(s.node for s in steps),
        chains=tuple(leg.chain.id for leg in legs),
        roads=tuple(roads[first : last + 1]),
        cost_s=found.cost,
        expanded=found.expanded,
    )

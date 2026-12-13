"""Build the road map that route planning runs on, offline, from a Webots world (#62, N1).

    python tools/build_road_map.py worlds/avnav_city_showcase.wbt \
        --out maps/avnav_city_showcase.json

The map is what a car downloads before a trip. It holds the intersections, which arm
each road leaves an intersection from, and the chains of road between them, with their
lengths. It holds no lane geometry, no signs, no obstacles and nothing live, and the
pipeline never reads the world file: ``avnav.core.navigation.route_planner`` loads this
JSON. README, "Navigating on a road map", gives the engineering case for using a map at
all.

**How the world becomes a graph.**
- The ``StraightRoadSegment``, ``CurvedRoadSegment`` and ``RoadIntersection`` nodes come
  from :func:`tools.city_acceptance.load_roads`, which the city check scores with.
- An intersection's arms start where a road's end meets the intersection's edge, its
  ``outer`` reach. Each arm is named north, east, south or west, from
  :meth:`~tools.city_acceptance.Intersection.arm_of`.
- Two road ends within :data:`JOIN_M` of each other are a joint. Following the joints
  from an arm leads along a **chain** of roads, to another intersection's arm or to a
  dead end, which becomes a node with one arm.
- Roads that no intersection reaches, such as a lone road, form chains from one dead end
  to another, so no road is left off the map. Roads that close a loop of their own, with
  no intersection and no dead end on it, are refused: the map has no node to start them.
- Ends are joined by position, not by the segments' ``startJunction`` and
  ``endJunction`` fields. In the city those disagree with the geometry: road(0) starts
  at intersection 17's west arm but names junction 25 as its start.

**The JSON** (``version`` 1) lists ``intersections``, each with ``kind``
``"intersection"`` or ``"dead_end"``, its centre and its ``arms``. Each arm gives its name,
``heading_out_rad`` (pointing out of the node), where its road begins, and its chain.
``chains`` lists each chain once, from one node's arm to another's, with its ``roads`` in
that order, each road's centre-line length, and ``road_ends``, the points where the
roads meet, from the first node to the last. A chain is drivable both ways.

``road_shapes``, one per road and in the same direction, samples each road's centre line
every :data:`SHAPE_STEP_M`, ends included, so a curved road can be drawn as it is: the
minimap draws them (#62, V3). Route planning does not read them; a map without them still
loads.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.city_acceptance import Intersection, RoadSegment, load_roads  # noqa: E402

MAP_VERSION = 1

JOIN_M = 0.5
"""Road ends closer than this meet. The city's neighbouring ends are up to 0.11 m apart,
from rounding in the segments' rotations."""

ARM_NAMES = {(0, 1): "north", (1, 0): "east", (0, -1): "south", (-1, 0): "west"}
"""An arm's name from :meth:`~tools.city_acceptance.Intersection.arm_of`'s unit vector."""

_HEADINGS = {"north": math.pi / 2.0, "east": 0.0, "south": -math.pi / 2.0, "west": math.pi}

SHAPE_STEP_M = 2.0
"""Spacing of the points along each road's centre line in ``road_shapes``, at most."""


def _axis(dx: float, dy: float) -> tuple[int, int]:
    """The world axis nearest a direction, as :meth:`Intersection.arm_of` names an arm."""
    if abs(dx) > abs(dy):
        return (1 if dx > 0.0 else -1, 0)
    return (0, 1 if dy > 0.0 else -1)


def _at_mouth(intersection: Intersection, end: tuple[float, float]) -> bool:
    """Whether a road end lies on the intersection's edge, where one of its arms begins."""
    across, along = sorted((abs(end[0] - intersection.x), abs(end[1] - intersection.y)))
    return abs(along - intersection.outer) <= JOIN_M and across <= intersection.inner


def _node_id(intersection: Intersection) -> str:
    """``"17"`` for ``intersection(17)``."""
    return intersection.name.removeprefix("intersection(").removesuffix(")")


def _round(value: float) -> float:
    return round(value, 3)


def _centre_line(segment: RoadSegment, from_end: int) -> list[list[float]]:
    """The segment's centre line from its end ``from_end``, a point every :data:`SHAPE_STEP_M`
    at most, both ends included."""
    count = max(1, math.ceil(segment.length_m() / SHAPE_STEP_M))
    points = []
    for k in range(count + 1):
        u = k / count
        if segment.radius is None:
            x = segment.x + u * segment.length * math.cos(segment.heading)
            y = segment.y + u * segment.length * math.sin(segment.heading)
        else:
            angle = segment.heading + u * segment.total_angle
            x = segment.x + segment.radius * math.cos(angle)
            y = segment.y + segment.radius * math.sin(angle)
        points.append([_round(x), _round(y)])
    return points if from_end == 0 else points[::-1]


def build_road_map(text: str, world: str) -> dict:
    """The road map of a world's text, as the JSON-ready dictionary the module describes.

    Raises:
        ValueError: For a road end that touches two intersections, a road that joins
            more than one other at an end, or roads that close a loop of their own with
            no intersection and no dead end on it.
    """
    roads = load_roads(text)
    # Every road end: (segment, 0 for its start or 1 for its end, the point).
    ends = [
        (segment, i, point) for segment in roads.segments for i, point in enumerate(segment.ends())
    ]
    mouths: dict[tuple[str, int], tuple[Intersection, str]] = {}
    for segment, i, point in ends:
        touching = [n for n in roads.intersections if _at_mouth(n, point)]
        if len(touching) > 1:
            raise ValueError(f"{segment.name}'s end at {point} touches two intersections")
        if touching:
            arm = ARM_NAMES[touching[0].arm_of(point)]
            mouths[(segment.name, i)] = (touching[0], arm)

    def joined(segment: RoadSegment, i: int) -> tuple[RoadSegment, int] | None:
        point = segment.ends()[i]
        others = [
            (other, j)
            for other, j, q in ends
            if other is not segment and math.dist(point, q) <= JOIN_M
        ]
        if len(others) > 1:
            raise ValueError(f"{segment.name}'s end at {point} meets more than one road")
        return others[0] if others else None

    nodes: dict[str, dict] = {}
    for intersection in sorted(roads.intersections, key=lambda n: _node_id(n)):
        nodes[_node_id(intersection)] = {
            "id": _node_id(intersection),
            "kind": "intersection",
            "x": _round(intersection.x),
            "y": _round(intersection.y),
            "arms": [],
        }
    chains: list[dict] = []
    walked: set[tuple[str, int]] = set()

    def free(segment: RoadSegment, i: int) -> bool:
        """Whether end ``i`` of ``segment`` leads nowhere: no intersection, no other road."""
        return (segment.name, i) not in mouths and joined(segment, i) is None

    def dead_end(segment: RoadSegment, i: int, inwards: tuple[float, float]) -> tuple[str, str]:
        """Add the dead-end node at end ``i`` of ``segment``; return it and its one arm.

        The node is ``end(<road>)``, or ``end(<road>, <i>)`` when the road leads nowhere
        at both ends. Its arm points along ``inwards``, the way into the road.
        """
        name = f"end({segment.name}, {i})" if free(segment, 1 - i) else f"end({segment.name})"
        x, y = segment.ends()[i]
        nodes[name] = {"id": name, "kind": "dead_end", "x": _round(x), "y": _round(y), "arms": []}
        return name, ARM_NAMES[_axis(*inwards)]

    def walk(segment: RoadSegment, i: int, start_node: str, start_arm: str) -> None:
        """Follow the chain that leaves ``start_node`` on ``start_arm`` along ``segment``,
        which touches the node at its end ``i``."""
        names, lengths, points, shapes = [], [], [segment.ends()[i]], []
        walked.add((segment.name, i))
        while True:
            names.append(segment.name)
            lengths.append(_round(segment.length_m()))
            shapes.append(_centre_line(segment, i))
            far = 1 - i
            points.append(segment.ends()[far])
            if (segment.name, far) in mouths:
                intersection, arm = mouths[(segment.name, far)]
                walked.add((segment.name, far))
                end_node, end_arm = _node_id(intersection), arm
                break
            nxt = joined(segment, far)
            if nxt is None:
                # A dead end's one arm points back along the road.
                back = (points[-2][0] - points[-1][0], points[-2][1] - points[-1][1])
                end_node, end_arm = dead_end(segment, far, back)
                walked.add((segment.name, far))
                break
            segment, i = nxt
        chain_id = f"c{len(chains) + 1}"
        chains.append(
            {
                "id": chain_id,
                "from": [start_node, start_arm],
                "to": [end_node, end_arm],
                "roads": names,
                "road_lengths_m": lengths,
                "length_m": _round(sum(lengths)),
                "road_ends": [[_round(x), _round(y)] for x, y in points],
                "road_shapes": shapes,
            }
        )
        for node, arm, (x, y) in (
            (start_node, start_arm, points[0]),
            (end_node, end_arm, points[-1]),
        ):
            nodes[node]["arms"].append(
                {
                    "arm": arm,
                    "heading_out_rad": _round(_HEADINGS[arm]),
                    "x": _round(x),
                    "y": _round(y),
                    "chain": chain_id,
                }
            )

    order = {name: k for k, name in enumerate(ARM_NAMES.values())}
    starts = sorted(mouths.items(), key=lambda kv: (_node_id(kv[1][0]), order[kv[1][1]]))
    for (name, i), (intersection, arm) in starts:
        if (name, i) not in walked:
            segment = next(s for s in roads.segments if s.name == name)
            walk(segment, i, _node_id(intersection), arm)
    # Roads no intersection reaches, such as a lone road or a car park's: each chain of
    # them runs from one dead end to another. Walk each from its first free end.
    for segment in roads.segments:
        mapped = {name for chain in chains for name in chain["roads"]}
        if segment.name in mapped:
            continue
        for i in (0, 1):
            if free(segment, i) and (segment.name, i) not in walked:
                a, b = segment.ends()[i], segment.ends()[1 - i]
                start_node, start_arm = dead_end(segment, i, (b[0] - a[0], b[1] - a[1]))
                walk(segment, i, start_node, start_arm)
                break
    mapped = {name for chain in chains for name in chain["roads"]}
    loops = [s.name for s in roads.segments if s.name not in mapped]
    if loops:
        raise ValueError(
            f"{', '.join(loops)} close a loop with no intersection or dead end on it: the "
            "map has no node to start them from"
        )
    for node in nodes.values():
        node["arms"].sort(key=lambda a: order[a["arm"]])
        names = [a["arm"] for a in node["arms"]]
        if len(set(names)) != len(names) and node["kind"] == "intersection":
            raise ValueError(f"intersection {node['id']} has two roads on one arm: {names}")
    return {
        "version": MAP_VERSION,
        "world": world,
        "intersections": list(nodes.values()),
        "chains": chains,
    }


_POINT = re.compile(r"\[\s*(-?[\d.]+),\s*(-?[\d.]+)\s*\]")


def to_json(road_map: dict) -> str:
    """The map as indented JSON, with each ``[x, y]`` point on one line."""
    return _POINT.sub(r"[\1, \2]", json.dumps(road_map, indent=2)) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("world", type=Path, help="the .wbt file")
    parser.add_argument("--out", type=Path, required=True, help="the JSON map to write")
    args = parser.parse_args(argv)
    road_map = build_road_map(args.world.read_text(), args.world.stem)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_json(road_map))
    print(
        f"{args.out}: {len(road_map['intersections'])} nodes, {len(road_map['chains'])} chains, "
        f"{sum(c['length_m'] for c in road_map['chains']):.1f} m of road"
    )


if __name__ == "__main__":
    main()

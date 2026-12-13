"""The city showcase world: the city without its clutter, plus a parked car, a pedestrian,
the stopped car that hides them, and the signal where the route ends."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from tools.city_acceptance import load_roads

WORLDS = Path(__file__).resolve().parent.parent / "worlds"
CITY = (WORLDS / "avnav_city.wbt").read_text(encoding="utf-8")
SHOWCASE = (WORLDS / "avnav_city_showcase.wbt").read_text(encoding="utf-8")
REMOVED = ("TrafficCone", "OilBarrel", "CrossRoadsTrafficLight")
JUNCTION_LIGHT = "GenericTrafficLight {\n  translation -34.665 55.2732 0\n"
"""The first intersection's light, removed too; its PROTO stays, for the signal."""
ADDED = ("PARKED_CAR", "PEDESTRIAN", "OCCLUDER", "STOP_LINE", "TRAFFIC_LIGHT")

_NODE = re.compile(r"^(?:DEF (\w+) )?(\w+) \{\n.*?^\}\n", re.M | re.S)


def _nodes(text: str) -> list[tuple[str | None, str, str]]:
    """Every top-level node as (DEF name, kind, its text)."""
    return [(m.group(1), m.group(2), m.group(0)) for m in _NODE.finditer(text)]


def _protos(text: str) -> list[str]:
    return re.findall(r'^EXTERNPROTO "([^"]+)"$', text, re.M)


def _translation(node: str) -> tuple[float, float]:
    match = re.search(r"^  translation (\S+) (\S+) ", node, re.M)
    assert match is not None
    return float(match.group(1)), float(match.group(2))


def _added(name: str) -> str:
    (node,) = [text for def_name, _, text in _nodes(SHOWCASE) if def_name == name]
    return node


def test_the_showcase_is_the_city_without_its_clutter_plus_our_nodes() -> None:
    city = [
        node
        for node in _nodes(CITY)
        if node[1] not in REMOVED and not node[2].startswith(JUNCTION_LIGHT)
    ]
    showcase = [node for node in _nodes(SHOWCASE) if node[0] not in ADDED]

    assert [text for _, _, text in showcase] == [text for _, _, text in city]
    assert [kind for name, kind, _ in _nodes(SHOWCASE) if name in ADDED] == [
        "CitroenCZero",
        "Pedestrian",
        "BmwX5",
        "Solid",
        "GenericTrafficLight",
    ]
    assert not [kind for _, kind, _ in _nodes(SHOWCASE) if kind in REMOVED]
    assert sum(text.startswith(JUNCTION_LIGHT) for _, _, text in _nodes(CITY)) == 1


def test_only_the_used_protos_are_declared() -> None:
    removed = [p for p in _protos(CITY) if p.rsplit("/", 1)[1][: -len(".proto")] in REMOVED]
    added = [p for p in _protos(SHOWCASE) if p not in _protos(CITY)]

    assert len(removed) == len(REMOVED)
    assert [p.rsplit("/", 1)[1] for p in added] == ["CitroenCZero.proto", "Pedestrian.proto"]
    assert _protos(SHOWCASE) == [p for p in _protos(CITY) if p not in removed] + added


def _lane_place(x: float, y: float) -> tuple[str, float]:
    """The road a point is on, and its offset from the centre of the right-hand lane of
    the road's own direction."""
    segment, (_, left, _) = load_roads(SHOWCASE).place(x, y)
    return segment.name, segment.lane_offset(left, True)


def test_the_parked_car_stands_in_road_12s_northbound_lane_facing_north() -> None:
    """Its rear is 35 m into the 69 m straight, leaving room for a lane change past it."""
    node = _added("PARKED_CAR")
    x, y = _translation(node)
    road, offset = _lane_place(x, y)

    assert road == "road(12)"  # it runs north, from y = -4.5 to 64.5
    assert offset == pytest.approx(0.0, abs=0.01)
    assert y - 0.37 == pytest.approx(-4.5 + 35.0, abs=0.01)  # the rear, 0.37 m behind
    assert "rotation 0 0 1 1.5708" in node
    assert "color 0.6 0.1 0.1" in node  # the palette colour SegFormer maps to VEHICLE


def test_the_pedestrian_crosses_road_14_beyond_the_stop_line_to_its_north_edge() -> None:
    """59.5 m into road(14)'s straight, which runs west from x = 64.5. They end inside its
    guardrail (rightBarrier), at the road's edge, more than the safety corridor's 1.75 m
    from our lane's centre, so that it is the signal that holds the car at the end of the
    route. The node's translation is where the walk ends."""
    node = _added("PEDESTRIAN")
    x, y = _translation(node)
    line_x, _ = _translation(_added("STOP_LINE"))

    assert 64.5 - x == pytest.approx(59.5, abs=0.01)
    assert 113.0625 + 1.75 + 0.3 < y < 105.0 + 21.5 / 2  # clear of our path, on the road
    assert x < line_x - 0.3 - 1.0  # beyond the 0.3 m line, away from the car
    assert "enableBoundingObject TRUE" in node


def _controller_args(node: str) -> dict[str, str]:
    return dict(re.findall(r'"--([\w-]+)=([^"]+)"', node))


def test_the_pedestrian_walks_across_from_the_far_side_when_the_ego_comes_near() -> None:
    node = _added("PEDESTRIAN")
    args = _controller_args(node)
    start, end = (tuple(float(v) for v in p.split()) for p in args["trajectory"].split(","))

    assert 'controller "avnav_pedestrian"' in node
    assert end == _translation(node)
    assert start[0] == end[0] and start[1] < 105.0 < end[1]  # across the centre line
    assert args["trigger"] == "EGO"
    assert float(args["trigger-distance"]) > 0.0


def test_the_stopped_car_hides_the_crossing_from_the_next_lane() -> None:
    """The multiple-threat crossing: stopped in the westbound inner lane, facing west, a
    few metres before the pedestrian's line, between it and the approaching car."""
    node = _added("OCCLUDER")
    x, y = _translation(node)
    road, _ = _lane_place(x, y)
    pedestrian_x, _ = _translation(_added("PEDESTRIAN"))

    assert road == "road(14)"
    assert y == pytest.approx(105.0 + 5.375 / 2, abs=0.01)  # the inner westbound lane
    assert 3.0 <= x - pedestrian_x <= 8.0  # on the car's side of the crossing line
    assert "rotation 0 0 1 3.14159" in node
    assert 'controller "<none>"' in node
    assert "color 0.6 0.1 0.1" in node


@pytest.mark.parametrize(
    ("kind", "x", "y"),
    [
        ("StopSign", -34.6, 34.3),
        ("YieldSign", -55.5, 66.5),
        ("PedestrianCrossing", 45.0, -26.0),
        ("PedestrianCrossing", -61.5, 45.1),
    ],
)
def test_the_scenes_on_the_route_are_kept(kind: str, x: float, y: float) -> None:
    places = [_translation(text) for _, k, text in _nodes(SHOWCASE) if k == kind]

    assert any(math.dist(place, (x, y)) < 0.2 for place in places)


def test_the_stop_line_crosses_both_westbound_lanes_just_ahead_of_the_stopped_car() -> None:
    """Its translation is the centre of its near edge in our lane, which
    tools/city_acceptance.py scores the final stop against; the strip lies ahead of it.
    The stopped car, its front 3.68 m ahead of its rear axle, waits short of it."""
    node = _added("STOP_LINE")
    x, y = _translation(node)
    road, offset = _lane_place(x, y)
    occluder_x, _ = _translation(_added("OCCLUDER"))

    assert road == "road(14)"
    assert offset == pytest.approx(0.0, abs=0.01)
    assert 0.0 < occluder_x - 3.68 - x < 1.0
    assert "size 0.3 10.75 0.002" in node  # across both westbound lanes
    assert "translation -0.15 -2.6875 0" in node  # ahead, centred on the two lanes


def test_the_signal_faces_the_westbound_lanes_and_is_red_before_the_car_comes() -> None:
    """As in the traffic-light world: 1 m past the line's near edge, just off the road on
    the right, with its lamps towards the approaching car (a GenericTrafficLight's look
    along +x). The car reaches road(14) at about 99 s with plain options and later with
    the full stack. The controller steps every 0.52 s, so the green lasts the greenTime
    rounded up to those steps, then 1.56 s of amber; the red then outlasts any run."""
    node = _added("TRAFFIC_LIGHT")
    x, y = _translation(node)
    line_x, _ = _translation(_added("STOP_LINE"))
    fields = dict(re.findall(r"^  (startGreen|greenTime|redTime) (\S+)$", node, re.M))

    assert x == pytest.approx(line_x - 1.0)
    assert 105.0 + 21.5 / 2 < y < 105.0 + 21.5 / 2 + 1.0
    assert "rotation" not in node
    assert fields["startGreen"] == "TRUE"
    assert math.ceil(float(fields["greenTime"]) / 0.512) * 0.52 + 1.56 < 95.0
    assert float(fields["redTime"]) >= 300.0


def test_the_signal_is_the_only_traffic_light() -> None:
    """The first intersection's light governs road(7)'s westbound traffic, but the camera
    on road(8) sees its lamps, and the red-light rule, which cannot yet tell which light
    is ours, held the car in that junction for good (measured 1 Nov). So the showcase
    keeps one light, the one its route must obey."""
    lights = [name for name, kind, _ in _nodes(SHOWCASE) if "TrafficLight" in kind]

    assert lights == ["TRAFFIC_LIGHT"]

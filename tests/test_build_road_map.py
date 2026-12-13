"""The road map built offline from a world (#62, N1)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tools.build_road_map import JOIN_M, SHAPE_STEP_M, build_road_map, main, to_json
from tools.city_acceptance import load_roads

REPO = Path(__file__).resolve().parent.parent
CITY_WORLDS = ("avnav_city", "avnav_city_demo", "avnav_city_showcase")
CURVE_M = 40.5 * math.pi / 2.0  # a quarter turn at the city's 40.5 m radius
SHORT_CHAIN_M = 30.0 + CURVE_M + 30.0
LONG_CHAIN_M = 3 * CURVE_M + 2 * 69.0


def _city() -> dict:
    return build_road_map((REPO / "worlds" / "avnav_city_showcase.wbt").read_text(), "showcase")


def _chain(road_map: dict, road: str) -> dict:
    return next(c for c in road_map["chains"] if road in c["roads"])


def test_the_city_is_two_intersections_joined_by_four_chains() -> None:
    road_map = _city()

    assert [(n["id"], n["kind"]) for n in road_map["intersections"]] == [
        ("16", "intersection"),
        ("17", "intersection"),
    ]
    chains = {(tuple(c["from"]), tuple(c["to"])): c["roads"] for c in road_map["chains"]}
    assert chains == {
        (("16", "north"), ("17", "east")): ["road(5)", "road(6)", "road(7)"],
        (("16", "east"), ("17", "north")): [
            "road(11)",
            "road(12)",
            "road(13)",
            "road(14)",
            "road(15)",
        ],
        (("16", "south"), ("17", "west")): ["road(4)", "road(3)", "road(2)", "road(1)", "road(0)"],
        (("16", "west"), ("17", "south")): ["road(10)", "road(9)", "road(8)"],
    }


def test_each_arm_names_the_chain_that_leaves_it_and_where_it_begins() -> None:
    road_map = _city()
    chains = {c["id"]: c for c in road_map["chains"]}

    for node in road_map["intersections"]:
        assert [a["arm"] for a in node["arms"]] == ["north", "east", "south", "west"]
        for arm in node["arms"]:
            chain = chains[arm["chain"]]
            end = 0 if chain["from"] == [node["id"], arm["arm"]] else -1
            assert [chain["from"], chain["to"]][end] == [node["id"], arm["arm"]]
            assert math.dist(chain["road_ends"][end], (arm["x"], arm["y"])) < 1e-9
            # The arm's road begins 19.5 m out, in the direction the arm is named for.
            out = (math.cos(arm["heading_out_rad"]), math.sin(arm["heading_out_rad"]))
            reach = (arm["x"] - node["x"]) * out[0] + (arm["y"] - node["y"]) * out[1]
            assert reach == pytest.approx(19.5, abs=0.1)


def test_road_9_and_road_8_meet_17_on_its_south_arm() -> None:
    chain = _chain(_city(), "road(8)")

    assert chain["roads"][-1] == "road(8)"
    assert chain["to"] == ["17", "south"]
    assert chain["road_ends"][-1] == pytest.approx([-45.0, 25.5], abs=0.01)


def test_chain_lengths_are_the_centre_lines_sums() -> None:
    lengths = sorted(c["length_m"] for c in _city()["chains"])

    assert lengths == pytest.approx(
        [SHORT_CHAIN_M, SHORT_CHAIN_M, LONG_CHAIN_M, LONG_CHAIN_M], abs=0.5
    )
    for chain in _city()["chains"]:
        assert sum(chain["road_lengths_m"]) == pytest.approx(chain["length_m"], abs=0.01)
        assert len(chain["road_ends"]) == len(chain["roads"]) + 1
        ends = chain["road_ends"]
        for k, length in enumerate(chain["road_lengths_m"]):
            assert math.dist(ends[k], ends[k + 1]) <= length + 0.5  # a chord is no longer


def test_each_road_shape_runs_along_its_centre_line_between_its_ends() -> None:
    """The minimap draws these: a curve must be drawn as a curve, not as its chord."""
    road_map = _city()
    world = (REPO / "worlds" / "avnav_city_showcase.wbt").read_text()
    segments = {s.name: s for s in load_roads(world).segments}
    curved = 0
    for chain in road_map["chains"]:
        ends, shapes = chain["road_ends"], chain["road_shapes"]
        assert len(shapes) == len(chain["roads"])
        for k, (name, shape) in enumerate(zip(chain["roads"], shapes, strict=True)):
            # Each shape is its own segment's; neighbouring ends meet within JOIN_M.
            assert math.dist(shape[0], ends[k]) <= JOIN_M
            assert math.dist(shape[-1], ends[k + 1]) <= JOIN_M
            steps = [math.dist(a, b) for a, b in zip(shape, shape[1:], strict=False)]
            assert max(steps) <= SHAPE_STEP_M + 1e-6
            assert sum(steps) == pytest.approx(chain["road_lengths_m"][k], rel=0.002)
            segment = segments[name]
            if segment.radius is not None:
                curved += 1
                for point in shape:
                    assert math.dist(point, (segment.x, segment.y)) == pytest.approx(
                        segment.radius, abs=0.01
                    )
    assert curved > 0


def test_the_written_map_puts_each_point_on_one_line() -> None:
    text = to_json(_city())

    assert json.loads(text) == _city()
    assert '"road_ends": [\n' in text and "[45.0, -25.5]" in text


def test_the_three_city_worlds_share_one_network() -> None:
    maps = [build_road_map((REPO / "worlds" / f"{w}.wbt").read_text(), w) for w in CITY_WORLDS]

    assert maps[0]["intersections"] == maps[1]["intersections"] == maps[2]["intersections"]
    assert maps[0]["chains"] == maps[1]["chains"] == maps[2]["chains"]


@pytest.mark.parametrize("world", CITY_WORLDS)
def test_the_committed_maps_are_up_to_date(world: str) -> None:
    built = build_road_map((REPO / "worlds" / f"{world}.wbt").read_text(), world)

    assert json.loads((REPO / "maps" / f"{world}.json").read_text()) == built


DEAD_END_WORLD = """\
RoadIntersection {
  translation 0 0 0.02
  id "1"
  roadsWidth 20
}
StraightRoadSegment {
  translation 15 0 0.02
  id "1"
  length 30
}
StraightRoadSegment {
  translation 45 0.05 0.02
  rotation 0 0 1 1.5708
  id "2"
  length 10
}
StraightRoadSegment {
  translation 0 15 0.02
  rotation 0 0 1 1.5708
  id "3"
  length 20
}
"""


def test_a_road_that_leads_nowhere_ends_in_a_node_with_one_arm() -> None:
    road_map = build_road_map(DEAD_END_WORLD, "dead_end")

    nodes = {n["id"]: n for n in road_map["intersections"]}
    assert set(nodes) == {"1", "end(road(2))", "end(road(3))"}
    assert [a["arm"] for a in nodes["1"]["arms"]] == ["north", "east"]
    for end in ("end(road(2))", "end(road(3))"):
        assert nodes[end]["kind"] == "dead_end"
        assert len(nodes[end]["arms"]) == 1
    # The east arm's chain turns north at a joint 0.05 m off; its dead end faces back south.
    east = _chain(road_map, "road(1)")
    assert east["roads"] == ["road(1)", "road(2)"]
    assert east["to"] == ["end(road(2))", "south"]
    assert east["length_m"] == pytest.approx(40.0)
    assert nodes["end(road(2))"]["x"] == pytest.approx(45.0)


LONE_ROAD = """\
StraightRoadSegment {
  translation 100 50 0.02
  id "9"
  length 25
}
"""

TWO_LONE_ROADS = """\
StraightRoadSegment {
  translation 100 80 0.02
  id "10"
  length 20
}
StraightRoadSegment {
  translation 120 80 0.02
  rotation 0 0 1 1.5708
  id "11"
  length 15
}
"""

LOOP_OF_ROADS = "".join(
    f"""StraightRoadSegment {{
  translation {x} {y} 0.02
  rotation 0 0 1 {heading}
  id "{n}"
  length 20
}}
"""
    for n, (x, y, heading) in enumerate(
        [(200, 0, 0), (220, 0, 1.5708), (220, 20, 3.14159), (200, 20, -1.5708)], start=20
    )
)


def test_a_lone_road_is_mapped_between_two_dead_ends() -> None:
    road_map = build_road_map(DEAD_END_WORLD + LONE_ROAD, "lone")

    chain = _chain(road_map, "road(9)")
    assert chain["roads"] == ["road(9)"]
    assert chain["length_m"] == pytest.approx(25.0)
    assert {chain["from"][0], chain["to"][0]} == {"end(road(9), 0)", "end(road(9), 1)"}
    nodes = {n["id"]: n for n in road_map["intersections"]}
    start, end = nodes["end(road(9), 0)"], nodes["end(road(9), 1)"]
    assert (start["kind"], end["kind"]) == ("dead_end", "dead_end")
    assert (start["x"], end["x"]) == (100.0, 125.0)
    assert (start["arms"][0]["arm"], end["arms"][0]["arm"]) == ("east", "west")  # into the road
    # The rest of the world is mapped as before.
    assert _chain(road_map, "road(1)")["roads"] == ["road(1)", "road(2)"]


def test_lone_roads_joined_end_to_end_make_one_chain() -> None:
    road_map = build_road_map(DEAD_END_WORLD + TWO_LONE_ROADS, "lone")

    chain = _chain(road_map, "road(10)")
    assert chain["roads"] == ["road(10)", "road(11)"]
    assert chain["from"] == ["end(road(10))", "east"]
    assert chain["to"] == ["end(road(11))", "south"]
    assert chain["length_m"] == pytest.approx(35.0)


def test_roads_closing_a_loop_with_no_node_on_it_are_refused() -> None:
    with pytest.raises(
        ValueError, match=r"road\(20\), road\(21\), road\(22\), road\(23\) close a loop"
    ):
        build_road_map(DEAD_END_WORLD + LOOP_OF_ROADS, "loop")


def test_main_writes_the_map(tmp_path: Path, capsys) -> None:
    world = tmp_path / "w.wbt"
    world.write_text(DEAD_END_WORLD)

    main([str(world), "--out", str(tmp_path / "maps" / "w.json")])

    road_map = json.loads((tmp_path / "maps" / "w.json").read_text())
    assert road_map["version"] == 1
    assert road_map["world"] == "w"
    assert "3 nodes, 2 chains, 60.0 m of road" in capsys.readouterr().out

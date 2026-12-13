"""The city demonstration world: the city with one parked car in the ego lane (#26)."""

from __future__ import annotations

import re
from pathlib import Path

WORLDS = Path(__file__).resolve().parent.parent / "worlds"
CITY = WORLDS / "avnav_city.wbt"
DEMO = WORLDS / "avnav_city_demo.wbt"

# road(1) runs along x = -105 from y = 4.5 to -64.5, and its four lanes are 5.375 m wide.
# Heading south, the right-hand lane is the westernmost: its centre is 1.5 lanes west.
ROAD_1_X = -105.0
LANE_WIDTH_M = 5.375


def _node_lines(text: str) -> list[str]:
    """A world's lines without comments or blank lines."""
    return [
        line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")
    ]


def _parked_car() -> str:
    text = DEMO.read_text(encoding="utf-8")
    start = text.index("DEF PARKED_CAR CitroenCZero {")
    return text[start : text.index("\n}", start) + 2]


def test_the_demo_is_the_city_with_one_parked_car_added() -> None:
    demo = DEMO.read_text(encoding="utf-8")
    citroen = [line for line in demo.splitlines() if "citroen/CitroenCZero.proto" in line]
    assert len(citroen) == 1
    assert demo.count(_parked_car()) == 1

    without_the_car = demo.replace(_parked_car(), "").replace(citroen[0] + "\n", "")

    assert _node_lines(without_the_car) == _node_lines(CITY.read_text(encoding="utf-8"))


def test_the_parked_car_stands_in_the_ego_lane_of_road_1_facing_the_traffic_direction() -> None:
    block = _parked_car()
    match = re.search(r"translation ([-\d.]+) ([-\d.]+) ([-\d.]+)", block)
    assert match is not None
    x, y, _ = (float(value) for value in match.groups())

    assert x == ROAD_1_X - 1.5 * LANE_WIDTH_M
    assert -64.5 < y < 4.5
    assert "rotation 0 0 1 -1.5708" in block  # facing south, as the lane's traffic
    # The colour the segmentation palette maps to VEHICLE, as for the bend worlds' car.
    assert "color 0.6 0.1 0.1" in block

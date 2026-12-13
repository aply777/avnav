"""The occlusion world: a pedestrian crosses from behind a panel (issue #62, T2)."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from avnav.core.evaluation.route import lane_offset_for_world

WORLD = Path(__file__).resolve().parent.parent / "worlds" / "avnav_occlusion.wbt"
EGO_LANE = (-3.5, 0.0)
ROAD_EDGE_Y = -3.5


def _block(name: str) -> str:
    text = WORLD.read_text(encoding="utf-8")
    start = text.index(f"\nDEF {name} ")  # the node, not the header comment
    return text[start : text.index("\n}", start)]


def _translation(block: str) -> tuple[float, float, float]:
    match = re.search(r"translation ([-\d.]+) ([-\d.]+) ([-\d.]+)", block)
    assert match is not None
    return tuple(float(value) for value in match.groups())


def _field(block: str, name: str) -> float:
    match = re.search(rf"{name} ([-\d.]+)", block)
    assert match is not None, name
    return float(match.group(1))


def _trajectory() -> list[tuple[float, float]]:
    match = re.search(r'"--trajectory=([^"]+)"', _block("PEDESTRIAN"))
    assert match is not None
    return [tuple(float(v) for v in point.split()) for point in match.group(1).split(",")]


def test_the_pedestrian_walks_across_the_ego_lane_beyond_the_panel() -> None:
    board_x, board_y, _ = _translation(_block("BOARD"))
    (x0, y0), (x1, y1) = _trajectory()

    assert x0 == x1 == pytest.approx(board_x + 3.0)  # straight across, 3 m beyond it
    assert y0 < board_y - 1.0  # starts beyond the panel's far side, on the grass
    assert y1 > EGO_LANE[1]  # and ends past the ego lane
    assert _translation(_block("PEDESTRIAN"))[:2] == (x0, y0)  # placed where it starts
    assert '"--speed=1.2"' in _block("PEDESTRIAN")


def test_the_panel_stands_on_the_verge_facing_the_car() -> None:
    board = _block("BOARD")
    _, board_y, _ = _translation(board)
    half = _field(board, "displayWidth") / 2.0 + _field(board, "frameThickness")

    assert board_y + half < ROAD_EDGE_Y  # wholly off the road
    assert _field(board, "displayHeight") > 1.8  # taller than the pedestrian
    assert "poleNumber 0" in board  # standing on the ground
    # Its recognition colour is in no class of the adapter's palette: not lane line.
    assert "recognitionColors [\n    0.55 0.55 0.6\n  ]" in board


def test_the_column_covers_the_pedestrian_for_about_a_second_15_m_out() -> None:
    """The planned geometry, from a camera standing in the ego lane 15 m before the path."""
    board_x, board_y, _ = _translation(_block("BOARD"))
    board = _block("BOARD")
    half = _field(board, "displayWidth") / 2.0 + _field(board, "frameThickness")
    (path_x, _), _ = _trajectory()
    camera_x, camera_y = path_x - 15.0, -1.75

    def bearing(x: float, y: float) -> float:
        return math.atan2(y - camera_y, x - camera_x)

    near, far = sorted((bearing(board_x, board_y - half), bearing(board_x, board_y + half)))
    behind = [
        y / 100.0
        for y in range(-1200, -300)
        if bearing(path_x, y / 100.0 + 0.27) > near and bearing(path_x, y / 100.0 - 0.27) < far
    ]

    assert behind, "the column never hides the pedestrian"
    # Partly or wholly behind it, which the detector misses, for 0.5 to 1.5 s at 1.2 m/s.
    assert 0.5 <= (behind[-1] - behind[0]) / 1.2 <= 1.5


def test_the_straight_world_has_lane_ground_truth() -> None:
    assert lane_offset_for_world(150.0, -1.75, "avnav_occlusion.wbt") == 0.0
    assert lane_offset_for_world(150.0, -1.25, "avnav_occlusion.wbt") == pytest.approx(0.5)

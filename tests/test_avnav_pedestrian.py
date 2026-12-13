"""The showcase's triggered pedestrian controller, without Webots."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

_PATH = (
    Path(__file__).resolve().parent.parent
    / "controllers"
    / "avnav_pedestrian"
    / "avnav_pedestrian.py"
)
_SPEC = importlib.util.spec_from_file_location("avnav_pedestrian", _PATH)
pedestrian = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pedestrian)

PATH = [(30.0, 100.0), (30.0, 113.0625)]


def test_the_trajectory_is_read_as_points() -> None:
    assert pedestrian.parse_trajectory("30 100, 30 113.0625") == PATH


@pytest.mark.parametrize("text", ["30 100", "30 100, 30 100"])
def test_a_trajectory_needs_two_distinct_points(text: str) -> None:
    with pytest.raises(ValueError, match="two points"):
        pedestrian.parse_trajectory(text)


def test_the_walk_starts_at_the_first_point_facing_along_the_path() -> None:
    assert pedestrian.position_along(PATH, 0.0) == pytest.approx((30.0, 100.0, math.pi / 2))


def test_the_walk_moves_along_the_path() -> None:
    assert pedestrian.position_along(PATH, 6.5) == pytest.approx((30.0, 106.5, math.pi / 2))


def test_the_walk_ends_and_stays_at_the_last_point() -> None:
    length = pedestrian.path_length(PATH)

    assert length == pytest.approx(13.0625)
    assert pedestrian.position_along(PATH, length + 50.0)[:2] == pytest.approx(PATH[-1])


def test_a_path_with_a_corner_turns_at_it() -> None:
    corner = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0)]

    assert pedestrian.position_along(corner, 5.0) == pytest.approx((4.0, 1.0, math.pi / 2))


def test_the_ego_triggers_the_walk_only_within_the_distance_of_the_end() -> None:
    assert not pedestrian.triggered((106.0, 113.0), PATH, 75.0)
    assert pedestrian.triggered((104.0, 113.0), PATH, 75.0)


def test_the_gait_repeats_every_eight_frames() -> None:
    cycle = 8 * pedestrian.CYCLE_TO_DISTANCE_RATIO
    first, first_height = pedestrian.gait(0.05)
    again, again_height = pedestrian.gait(0.05 + cycle)

    assert len(first) == len(pedestrian.JOINT_NAMES)
    assert again == pytest.approx(first)
    assert again_height == pytest.approx(first_height)


@pytest.mark.parametrize(
    "argv",
    [["--trajectory=0 0, 1 0", "--speed=0"], ["--trajectory=0 0, 1 0", "--trigger-distance=-1"]],
)
def test_settings_must_be_positive(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        pedestrian.parse_args(argv)

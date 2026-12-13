"""The route geometry that defines lane-offset ground truth.

``LaneResult.lateral_offset`` is measured against these numbers, so a sign error here
inverts every evaluation that uses them, quietly and consistently. The checks below fix
the convention against positions whose correct answer is known independently: the world
file's own lane centres, and measurements taken from recordings before this module
existed.
"""

from __future__ import annotations

import pytest

from avnav.core.evaluation.route import lane_offset, lane_offset_for_world

FORWARD_LANE_Y = -1.75
REVERSED_LANE_Y = 1.75


def test_a_vehicle_on_its_lane_centre_reads_zero() -> None:
    """The world starts the ego exactly on its lane centre, so frame zero must read zero."""
    assert lane_offset(2.0, FORWARD_LANE_Y) == pytest.approx(0.0, abs=1e-9)
    assert lane_offset(78.25, 70.0, reversed_route=True) == pytest.approx(0.0, abs=1e-9)


def test_positive_means_left_of_the_lane_centre() -> None:
    """The sign convention, checked in the direction the ego actually travels.

    Heading +X, left is +Y, so a larger y is a positive offset. Heading -X in the
    reversed world it is the other way about.
    """
    assert lane_offset(30.0, FORWARD_LANE_Y + 0.5) == pytest.approx(0.5)
    assert lane_offset(30.0, FORWARD_LANE_Y - 0.5) == pytest.approx(-0.5)

    assert lane_offset(30.0, REVERSED_LANE_Y - 0.5, reversed_route=True) == pytest.approx(0.5)
    assert lane_offset(30.0, REVERSED_LANE_Y + 0.5, reversed_route=True) == pytest.approx(-0.5)


def test_cutting_a_left_bend_reads_left_and_a_right_bend_reads_right() -> None:
    """Inside a left-hander is to the left; inside a right-hander is to the right.

    This is the pair most easily got backwards, and getting it backwards would make a
    lane extractor look wrong in exactly the place a real one struggles.
    """
    cx, cy = 60.0, 20.0
    inside_forward = (cx + 21.0, cy)
    inside_reversed = (cx + 17.5, cy)

    assert lane_offset(*inside_forward) > 0, "inside a left bend is left of the lane centre"
    assert lane_offset(*inside_reversed, reversed_route=True) < 0, (
        "inside a right bend is right of the lane centre"
    )


def test_the_lane_centre_through_the_bend_reads_zero_both_ways() -> None:
    """Forward the ego takes the outer lane at 21.75 m; reversed, the inner at 18.25."""
    cx, cy = 60.0, 20.0
    assert lane_offset(cx + 21.75, cy) == pytest.approx(0.0, abs=1e-9)
    assert lane_offset(cx + 18.25, cy, reversed_route=True) == pytest.approx(0.0, abs=1e-9)


def test_the_second_straight_uses_the_mirrored_lane() -> None:
    """Travelling +Y our lane is x = 81.75; travelling -Y it is 78.25."""
    assert lane_offset(81.75, 50.0) == pytest.approx(0.0, abs=1e-9)
    assert lane_offset(78.25, 50.0, reversed_route=True) == pytest.approx(0.0, abs=1e-9)


def test_the_world_name_selects_the_direction() -> None:
    """Only the reversed world drives the route backwards."""
    assert lane_offset_for_world(2.0, FORWARD_LANE_Y, "avnav_baseline.wbt") == pytest.approx(0.0)
    assert lane_offset_for_world(2.0, FORWARD_LANE_Y, "avnav_cluttered.wbt") == pytest.approx(0.0)
    assert lane_offset_for_world(78.25, 70.0, "avnav_right_bend.wbt") == pytest.approx(0.0)


def test_it_agrees_with_measurements_taken_before_it_existed() -> None:
    """Cross-checked against figures derived by hand from the recordings.

    The clear run was measured at 0.92 m inside its lane centre on average through the
    bend, and the right-bend run at 1.06 m inside its own. Those were computed from raw
    GPS traces without this module, so agreement is evidence rather than circularity.
    """
    cx, cy = 60.0, 20.0

    assert lane_offset(cx + 21.75 - 0.92, cy) == pytest.approx(0.92, abs=0.01)
    assert lane_offset(cx + 18.25 - 1.06, cy, reversed_route=True) == pytest.approx(-1.06, abs=0.01)


def test_an_unknown_world_raises_instead_of_guessing() -> None:
    """A world this geometry does not describe must fail, not return a plausible number.

    Treating anything unrecognised as a forward route would give a renamed or newly added
    world an answer that looks entirely ordinary — a lane offset is a small number either
    way, so nothing about the value would reveal it had been measured against the wrong
    route.
    """
    with pytest.raises(ValueError, match="no route geometry"):
        lane_offset_for_world(2.0, -1.75, "some_other_world.wbt")

    with pytest.raises(ValueError, match="avnav_baseline.wbt"):
        lane_offset_for_world(2.0, -1.75, "avnav_baseline.wbt.bak")


def test_the_city_world_has_no_lane_truth_and_says_so() -> None:
    """The Webots city sample is not the avnav route, so its lane offset is refused."""
    with pytest.raises(ValueError, match="no lane ground truth"):
        lane_offset_for_world(-36.94, 0.0, "avnav_city.wbt")


def test_every_world_in_the_repository_is_classified() -> None:
    """Adding a world without saying which way it runs must fail here, not in a dataset.

    The runtime error only fires for whoever calls the function. This fires for whoever
    adds the world, which is the person who knows the answer.
    """
    from pathlib import Path

    from avnav.core.evaluation.route import (
        FORWARD_WORLDS,
        REVERSED_WORLDS,
        STRAIGHT_WORLDS,
        UNMAPPED_WORLDS,
    )

    worlds = {p.name for p in (Path(__file__).resolve().parent.parent / "worlds").glob("*.wbt")}
    assert worlds, "no worlds found, so this test is checking nothing"

    unclassified = worlds - FORWARD_WORLDS - REVERSED_WORLDS - STRAIGHT_WORLDS - UNMAPPED_WORLDS
    assert not unclassified, (
        f"{sorted(unclassified)} have no route direction. Add each to FORWARD_WORLDS, "
        f"REVERSED_WORLDS or STRAIGHT_WORLDS in avnav/core/evaluation/route.py once its "
        f"lane layout is known, or to UNMAPPED_WORLDS if it has no lane ground truth."
    )
    assert not (STRAIGHT_WORLDS & (FORWARD_WORLDS | REVERSED_WORLDS | UNMAPPED_WORLDS))

    assert not (FORWARD_WORLDS & REVERSED_WORLDS), "a world cannot run both ways"
    assert not (UNMAPPED_WORLDS & (FORWARD_WORLDS | REVERSED_WORLDS)), (
        "a world cannot be both mapped and unmapped"
    )

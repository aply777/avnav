"""PoseHistory: motion between any two recent ticks, from composed per-tick motion."""

from __future__ import annotations

import math

import pytest

from avnav.core.common import EgoMotion
from avnav.core.localisation.ego_motion import arc_step
from avnav.core.localisation.pose_history import PoseHistory


def _circle(history: PoseHistory, seconds: float, *, start: float = 0.0) -> None:
    """Feed 10 ms ticks of a 5 m/s, 0.1 rad bicycle-model circle."""
    for k in range(round(seconds * 100)):
        t_from, t_to = round(start + k * 0.01, 2), round(start + (k + 1) * 0.01, 2)
        history.add(EgoMotion(t_from, t_to, *arc_step(5.0, 0.1, 2.995, 0.01), valid=True))


def test_motion_between_two_ticks_is_the_exact_arc_between_them() -> None:
    history = PoseHistory()
    _circle(history, 2.0)

    motion = history.motion_between(0.5, 1.7)

    radius = 2.995 / math.tan(0.1)
    angle = 5.0 * 1.2 / radius
    assert motion.valid
    assert (motion.t_from_s, motion.t_to_s) == (0.5, 1.7)
    assert motion.dpsi_rad == pytest.approx(angle)
    assert (motion.dx_m, motion.dy_m) == pytest.approx(
        (radius * math.sin(angle), radius * (1 - math.cos(angle)))
    )


def test_motions_between_consecutive_spans_compose_to_the_whole_span() -> None:
    """Moving a world point 0.2 -> 1.0 -> 1.9 lands where 0.2 -> 1.9 puts it."""
    history = PoseHistory()
    _circle(history, 2.0)

    point = history.motion_between(0.2, 1.0).transform_point(12.0, -1.5)
    point = history.motion_between(1.0, 1.9).transform_point(*point)

    assert point == pytest.approx(history.motion_between(0.2, 1.9).transform_point(12.0, -1.5))


def test_a_tick_with_itself_is_no_motion() -> None:
    history = PoseHistory()
    _circle(history, 0.5)

    motion = history.motion_between(0.3, 0.3)

    assert (motion.dx_m, motion.dy_m, motion.dpsi_rad) == (0.0, 0.0, 0.0)


def test_only_the_horizon_is_kept() -> None:
    history = PoseHistory(horizon_s=1.0)
    _circle(history, 3.0)

    assert history.motion_between(1.5, 3.0).reason == "outside_history"
    assert history.motion_between(2.0, 3.0).valid
    assert history.motion_between(2.0, 3.5).reason == "outside_history"


def test_an_invalid_tick_breaks_the_chain_and_a_new_one_starts_after_it() -> None:
    """The car moved by an unknown amount over the bad tick, so nothing spans it."""
    history = PoseHistory()
    _circle(history, 1.0)
    history.add(EgoMotion.unavailable(1.0, 1.01, "gap_too_long"))
    _circle(history, 1.0, start=1.01)

    assert history.motion_between(0.5, 1.5).reason == "broken_history"
    assert history.motion_between(0.5, 1.0).valid
    assert history.motion_between(1.01, 1.5).valid


def test_a_missing_tick_breaks_the_chain_too() -> None:
    history = PoseHistory()
    _circle(history, 1.0)
    _circle(history, 1.0, start=1.05)

    assert history.motion_between(0.5, 1.5).reason == "broken_history"
    assert history.motion_between(1.05, 1.5).valid


def test_a_restarted_clock_and_reset_both_forget_the_old_run() -> None:
    history = PoseHistory()
    _circle(history, 2.0, start=5.0)
    _circle(history, 1.0)
    assert history.motion_between(5.5, 6.5).reason == "outside_history"
    assert history.motion_between(0.2, 0.8).valid

    history.reset()
    assert history.motion_between(0.2, 0.8).reason == "outside_history"


def test_the_first_tick_none_is_ignored_and_a_bad_horizon_refused() -> None:
    history = PoseHistory()
    history.add(None)
    assert history.motion_between(0.0, 0.0).reason == "outside_history"

    with pytest.raises(ValueError, match="horizon_s"):
        PoseHistory(horizon_s=0.0)

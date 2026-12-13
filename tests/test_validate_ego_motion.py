"""The offline drift scoring of tools/validate_ego_motion.py, on synthetic drives."""

from __future__ import annotations

import math

import pytest

from avnav.core.common import EgoMotion
from avnav.core.localisation.ego_motion import arc_step
from tools.validate_ego_motion import Sample, sample_for_tick, summarise, window_drift


def _drive(speed: float, steering: float, seconds: float, *, yaw_bias: float = 0.0):
    """GPS samples of a car on a bicycle-model arc, with the estimator's motions.

    ``yaw_bias`` is added to every estimated heading change, as a drifting estimator would.
    """
    samples, x, y, psi, t = [], 0.0, 0.0, 0.3, 0.0
    samples.append(Sample(t=t, gt_x=x, gt_y=y))
    while t < seconds:
        dx, dy, dpsi = arc_step(speed, steering, 2.995, 0.01)
        x += math.cos(psi) * dx - math.sin(psi) * dy
        y += math.sin(psi) * dx + math.cos(psi) * dy
        psi += dpsi
        t = round(t + 0.01, 2)
        samples.append(Sample(t=t, gt_x=x, gt_y=y, dx=dx, dy=dy, dpsi=dpsi + yaw_bias, valid=True))
    return samples


@pytest.mark.parametrize("steering", [0.0, 0.15, -0.15])
def test_an_exact_estimate_scores_no_drift_on_straights_and_bends(steering: float) -> None:
    """The scoring itself, including the GPS heading, must add no error of its own."""
    windows = window_drift(_drive(5.0, steering, 12.0), window_s=5.0)

    assert len(windows) >= 6
    for window in windows:
        assert window["position_error_m"] < 1e-6
        assert window["heading_error_rad"] < 1e-6
        assert window["distance_m"] == pytest.approx(25.0, abs=0.1)


def test_a_yaw_rate_bias_shows_up_as_heading_and_position_drift() -> None:
    """0.0001 rad per tick is 0.05 rad over 5 s, and it bends the estimated path."""
    summary = summarise(window_drift(_drive(5.0, 0.0, 12.0, yaw_bias=1e-4), window_s=5.0))

    assert summary["heading_error_max_rad"] == pytest.approx(0.05, abs=1e-3)
    assert summary["position_error_max_m"] == pytest.approx(0.625, abs=0.05)


def test_windows_with_missing_motion_or_no_movement_are_skipped_not_zero() -> None:
    standing = [
        Sample(t=k * 0.01, gt_x=0.0, gt_y=0.0, dx=0.0, dy=0.0, dpsi=0.0, valid=True)
        for k in range(800)
    ]
    assert window_drift(standing, window_s=5.0) == []

    gap = _drive(5.0, 0.0, 12.0)
    gap[300].valid = False
    scored = window_drift(gap, window_s=5.0)
    assert all(not (w["t_start_s"] < 3.0 <= w["t_start_s"] + 5.0) for w in scored)
    assert summarise([]) == {"windows": 0}


def test_the_scripted_manoeuvre_turns_both_ways_and_holds_speed() -> None:
    from tools.validate_ego_motion import scripted_command

    assert scripted_command(0.5, 0.0).brake == 1.0
    assert scripted_command(1.0, 0.0).steering == 0.0
    assert scripted_command(1.0, 0.0).throttle > 0.0
    assert scripted_command(4.0, 5.0).steering > 0.0
    assert scripted_command(8.0, 5.0).steering < 0.0
    assert scripted_command(12.0, 5.0).steering == 0.0
    assert scripted_command(4.0, 3.0).throttle > 0.0
    assert scripted_command(4.0, 7.0).brake > 0.0


def test_every_compared_estimator_reads_the_same_frames_independently() -> None:
    """Each needs its own history: one shared instance would see every frame twice."""
    from tools.validate_ego_motion import build_estimators

    estimators = build_estimators()

    assert {"bicycle", "gyro", "gyro_no_offset_learning"} <= estimators.keys()
    assert len({id(estimator) for estimator in estimators.values()}) == len(estimators)


def _slipping_drive(seconds: float, *, with_yaw: bool) -> list[Sample]:
    """A car crabbing along +x at 5 m/s while its body turns at 0.02 rad/s: lateral slip.

    The path's direction never changes, so the GPS course stays at zero, while the yaw
    turns 0.1 rad in 5 s. The estimator's motions are exact.
    """
    samples, x, psi, t = (
        [Sample(t=0.0, gt_x=0.0, gt_y=0.0, gt_yaw=0.0 if with_yaw else None)],
        0.0,
        0.0,
        0.0,
    )
    while t < seconds:
        step, dpsi = 0.05, 0.0002
        dx, dy = math.cos(psi) * step, -math.sin(psi) * step  # +x in the body frame
        x, psi, t = x + step, psi + dpsi, round(t + 0.01, 2)
        samples.append(
            Sample(
                t=t,
                gt_x=x,
                gt_y=0.0,
                gt_yaw=psi if with_yaw else None,
                dx=dx,
                dy=dy,
                dpsi=dpsi,
                valid=True,
            )
        )
    return samples


def test_heading_drift_is_scored_against_true_yaw_not_the_gps_course() -> None:
    """With slip the course and the yaw part; an exact estimate is exact only against yaw."""
    against_yaw = summarise(window_drift(_slipping_drive(12.0, with_yaw=True), window_s=5.0))
    against_course = summarise(window_drift(_slipping_drive(12.0, with_yaw=False), window_s=5.0))

    assert against_yaw["heading_reference"] == "yaw"
    assert against_yaw["heading_error_max_rad"] < 1e-9
    assert against_yaw["position_error_max_m"] < 1e-6
    assert against_course["heading_reference"] == "gps_course"
    assert against_course["heading_error_max_rad"] == pytest.approx(0.1, abs=1e-3)


def test_a_tick_after_a_gps_gap_is_invalid_so_no_window_spans_the_gap() -> None:
    """The unlogged tick's travel is lost, so a window across it would show false drift."""
    motion = EgoMotion(0.0, 0.01, 0.05, 0.0, 0.0, valid=True)

    after = sample_for_tick(3.0, (15.0, 0.0), None, motion, after_gap=True)
    normal = sample_for_tick(3.01, (15.05, 0.0), 0.2, motion, after_gap=False)

    assert after.valid is False and after.dx is None
    assert (normal.valid, normal.dx, normal.gt_yaw) == (True, 0.05, 0.2)

    drive = _drive(5.0, 0.0, 12.0)
    del drive[300]  # The tick at 3.00 s had no GPS fix.
    drive[300] = sample_for_tick(
        3.01, (drive[300].gt_x, drive[300].gt_y), None, motion, after_gap=True
    )
    scored = window_drift(drive, window_s=5.0)
    assert scored
    assert all(not (w["t_start_s"] < 3.0 <= w["t_start_s"] + 5.0) for w in scored)


@pytest.mark.parametrize("window_s", [0.0, -1.0, float("nan"), float("inf")])
def test_an_empty_or_unbounded_window_is_refused(window_s: float) -> None:
    """A zero-length window has no ticks and would score as perfect."""
    with pytest.raises(ValueError, match="window_s must be finite and positive"):
        window_drift(_drive(5.0, 0.0, 6.0), window_s=window_s)

"""Real-QP control tests and failure-policy regressions, without Webots or weights."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("osqp")
pytest.importorskip("scipy")

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import DrivingMode, LaneResult, NavigationDecision, SensorFrame
from avnav.core.control.mpc_controller import MPCController
from avnav.core.control.pid_controller import PIDController
from avnav.core.navigation.intersection_navigator import turn_path
from avnav.core.navigation.local_lane_map import LocalLanePath
from avnav.core.pipeline import Pipeline
from tools.run_webots_pipeline import (
    PLUGIN_OPTIONS,
    build_plugins,
    default_controller,
    telemetry_row,
)

GEOMETRY = dict(wheelbase_m=2.995, max_steering_rad=0.5, camera_forward_m=1.72)


def controller(**kwargs):
    # Wall-time speed is measured by the benchmark, not asserted on shared CI runners.
    return MPCController(**GEOMETRY, budget_s=2.0, solver_time_limit_s=1.0, **kwargs)


def lane(valid=True):
    return LaneResult(
        lateral_offset=0.0,
        heading_error=0.0,
        valid=valid,
        confidence=1.0,
        centreline=[(7.0, 0.0), (20.0, 0.0)],
    )


def follow(speed=8.0):
    return NavigationDecision(DrivingMode.LANE_FOLLOW, speed, "cruise")


def straight(offset=0.0):
    return LocalLanePath(points=tuple((x, offset) for x in np.arange(-2.0, 31.0, 0.5)), valid=True)


def arc(sign=1):
    angles = np.arange(-0.1, 1.2, 0.02)
    return LocalLanePath(
        points=tuple((25 * math.sin(a), sign * 25 * (1 - math.cos(a))) for a in angles),
        valid=True,
    )


def bend(sign=1):
    """A lane path that starts under the car, so the near-field check accepts it."""
    angles = np.linspace(0.0, 1.2, 80)
    return LocalLanePath(
        points=tuple((25 * math.sin(a), sign * 25 * (1 - math.cos(a))) for a in angles),
        valid=True,
    )


def route(turn="left"):
    """The navigator's actual route geometry, including a right turn's lane change."""
    return LocalLanePath(
        points=tuple(
            turn_path(
                turn,
                straight_m=35.0,
                left_radius_m=18.8,
                right_radius_m=8.0,
                exit_m=15.0,
                approach_m=3.0,
                lane_width_m=5.375,
                lane_change_m=20.0,
            )
        ),
        valid=True,
    )


def test_straight_path_has_zero_steering_and_actual_solver_is_used():
    mpc = controller()
    cmd = mpc.step(lane(), follow(), 8.0, path=straight())
    assert mpc.last_mpc_status == "solved"
    assert cmd.steering == pytest.approx(0.0, abs=1e-8)


def test_observed_preview_ignores_unobserved_near_field_and_optimises_at_low_speed():
    mpc = controller(observed_preview=True, minimum_lane_speed_mps=0.5, lane_resume_speed_mps=0.6)
    clean = list(straight(0.3).points)
    corrupted = [(x, y + 5.0 if x < 6 else y) for x, y in clean]
    a, mask, dt = mpc._observed_reference(clean, 2.0)
    b, other_mask, other_dt = mpc._observed_reference(corrupted, 2.0)
    np.testing.assert_allclose(a, b)
    np.testing.assert_array_equal(mask, other_mask)
    assert dt == other_dt and dt > mpc.prediction_dt_s
    assert not mask[0] and mask.any()
    cmd = mpc.step(lane(), follow(), 2.0, path=straight(0.3))
    assert mpc.last_mpc_status == "solved"
    assert cmd.steering > 0


def test_valid_lane_without_preview_uses_pursuit_without_mpc_braking():
    mpc = controller(observed_preview=True, minimum_lane_speed_mps=0.5, lane_resume_speed_mps=0.6)
    short = LocalLanePath(points=((1.0, 0.1), (2.0, 0.1), (3.0, 0.1)), valid=True)
    for tick in range(5):
        cmd = mpc.step(lane(), follow(), 3.0, path=short, timestamp=tick * 0.1)
        assert cmd.steering > 0.0
        assert mpc.last_mpc_status == "fallback:pure_pursuit:insufficient_observed_preview"
    assert cmd.brake == 0.0
    assert mpc.last_speed_cap != "mpc_unavailable"
    resumed = mpc.step(lane(), follow(), 3.0, path=straight(0.3), timestamp=0.5)
    assert mpc.last_mpc_status == "solved" and resumed.brake == 0.0


def test_mpc_uses_valid_frame_when_lane_map_has_no_forward_preview():
    mpc = controller(observed_preview=True, minimum_lane_speed_mps=0.5, lane_resume_speed_mps=0.6)
    near_map = LocalLanePath(points=((0.0, 0.0), (1.0, 0.0), (2.0, 0.0)), valid=True)
    camera_lane = replace(lane(), centreline=[(x, 0.2) for x in np.arange(5.0, 13.0, 0.5)])
    for tick in range(8):
        cmd = mpc.step(camera_lane, follow(), 5.0, path=near_map, timestamp=tick * 0.1)
        assert mpc.last_mpc_status == "solved"
        assert mpc.last_preview_source == "centreline"
        assert cmd.brake == 0.0 and cmd.steering > 0.0


def test_invalid_lane_keeps_existing_lane_loss_braking():
    mpc = controller(
        observed_preview=True, minimum_lane_speed_mps=0.5, lane_resume_speed_mps=0.6, grace_frames=3
    )
    mpc.step(lane(), follow(), 5.0, path=straight(), timestamp=0.0)
    for tick in range(1, 4):
        cmd = mpc.step(lane(False), follow(), 5.0, path=straight(), timestamp=tick * 0.1)
        assert cmd.throttle == 0.0
        assert cmd.brake == pytest.approx(tick / 3)
        assert "pure_pursuit" not in mpc.last_mpc_status


def test_mpc_accepts_sparse_supported_camera_points():
    mpc = controller(observed_preview=True, minimum_lane_speed_mps=0.5, lane_resume_speed_mps=0.6)
    observed = replace(lane(), centreline=[(5.0, 0.2), (7.0, 0.2), (9.0, 0.2)])
    cmd = mpc.step(observed, follow(), 5.0)
    assert mpc.last_mpc_status == "solved"
    assert mpc.last_preview_source == "centreline"
    assert cmd.steering > 0.0


def test_preview_at_walking_speed_reaches_a_distant_observed_lane():
    mpc = controller(observed_preview=True, minimum_lane_speed_mps=0.5, lane_resume_speed_mps=0.6)
    points = [(float(x), 0.2) for x in np.arange(9.0, 14.1, 0.25)]
    reference, supported, prediction_dt = mpc._observed_reference(points, 0.7)
    assert prediction_dt > 0.6
    assert sum(supported) >= 2
    assert np.all(reference[supported, 0] >= 9.0)
    path = LocalLanePath(points=points, valid=True)
    cmd = mpc.step(lane(), follow(), 0.7, path=path)
    assert mpc.last_mpc_status == "solved"
    assert cmd.steering > 0


def test_preview_rate_penalty_reduces_initial_change():
    light = controller(observed_preview=True, preview_rate_weight=1.0, max_steering_rate_rad_s=5.0)
    heavy = controller(
        observed_preview=True, preview_rate_weight=100.0, max_steering_rate_rad_s=5.0
    )
    ref, supported, dt = light._observed_reference(list(straight(0.5).points), 6.0)
    a = light._optimise(ref, 6.0, 0.1, dt, cross_track_only=True, supported=supported)
    b = heavy._optimise(ref, 6.0, 0.1, dt, cross_track_only=True, supported=supported)
    assert 0 < b[0] < a[0]


@pytest.mark.parametrize("offset", [-0.5, 0.5])
def test_lateral_error_corrects_towards_path_with_real_qp(offset):
    mpc = controller()
    cmd = mpc.step(lane(), follow(), 8.0, path=straight(offset))
    assert mpc.last_mpc_status == "solved"
    assert cmd.steering * offset > 0.0
    assert abs(cmd.steering * 0.5) <= 0.006 + 1e-8
    assert np.max(np.abs(mpc.last_solution_rad)) <= 0.5001
    assert np.max(np.abs(np.diff(mpc.last_solution_rad))) <= 0.0601


def test_left_and_right_bends_are_symmetric():
    left, right = controller(), controller()
    for i in range(20):
        a = left.step(lane(), follow(), 5.0, path=arc(1), timestamp=i * 0.01)
        b = right.step(lane(), follow(), 5.0, path=arc(-1), timestamp=i * 0.01)
    assert left.last_mpc_status == right.last_mpc_status == "solved"
    assert a.steering > 0
    assert a.steering == pytest.approx(-b.steering, abs=1e-5)


def test_timestamp_controls_first_move_rate_and_repeated_tick_does_not_advance():
    mpc = controller()
    first = mpc.step(lane(), follow(), 8, path=straight(0.5), timestamp=1.0)
    same = mpc.step(lane(), follow(), 8, path=straight(0.5), timestamp=1.0)
    second = mpc.step(lane(), follow(), 8, path=straight(0.5), timestamp=1.02)
    assert first == same
    assert abs(second.steering - first.steering) * 0.5 <= 0.6 * 0.02 + 1e-8
    # A world reset starts with the same steering state as a fresh controller.
    reset = mpc.step(lane(), follow(), 8, path=straight(0.5), timestamp=0.0)
    assert reset.steering == pytest.approx(first.steering)


def test_stop_overrides_qp_slew_and_repeated_timestamp():
    mpc = controller()
    mpc.step(lane(), follow(), 8, path=straight(0.5), timestamp=1.0)
    cmd = mpc.step(
        lane(),
        NavigationDecision(DrivingMode.STOP, 0, "obstacle"),
        8,
        path=straight(0.5),
        timestamp=1.0,
    )
    assert (cmd.steering, cmd.throttle, cmd.brake) == (0.0, 0.0, 1.0)
    assert mpc.last_mpc_status == "safety_stop"
    assert mpc._warm_start is None


def test_repeated_timestamp_applies_new_speed_cap_without_optimising(monkeypatch):
    mpc = controller()
    first = mpc.step(lane(), follow(), 3, path=straight(0.5), timestamp=1.0)
    assert first.throttle == 1

    def unexpected_solve(*args, **kwargs):
        pytest.fail("Repeated time must not advance the QP")

    monkeypatch.setattr(mpc, "_optimise", unexpected_solve)
    slow = NavigationDecision(DrivingMode.SLOW, 1, "safety_slow_down")
    cmd = mpc.step(lane(), slow, 3, path=straight(0.5), timestamp=1.0)
    assert cmd.throttle == 0 and cmd.brake == 1
    assert cmd.steering == first.steering
    assert mpc.last_target_mps == 1
    assert mpc.last_mpc_status == "held:repeated_timestamp"
    assert mpc.last_solution_rad is None and mpc.last_solve_ms is None


def test_repeated_timestamp_lane_loss_brakes_without_consuming_extra_grace():
    mpc = controller(grace_frames=3)
    first = mpc.step(lane(), follow(), 3, path=straight(0.5), timestamp=1.0)
    for timestamp, expected_brake, expected_count in [
        (1.0, 1 / 3, 1),
        (1.0, 1 / 3, 1),
        (1.01, 2 / 3, 2),
        (1.01, 2 / 3, 2),
        (1.02, 1, 3),
    ]:
        cmd = mpc.step(lane(False), follow(), 3, timestamp=timestamp)
        assert cmd.throttle == 0 and cmd.brake == pytest.approx(expected_brake)
        assert mpc._invalid_frames == expected_count
        assert cmd.steering == (0 if expected_count == 3 else first.steering)


def test_repeated_stop_then_lane_loss_cannot_resume_cached_throttle():
    mpc = controller()
    mpc.step(lane(), follow(), 3, path=straight(), timestamp=1.0)
    mpc.step(lane(), NavigationDecision(DrivingMode.STOP, 0, "obstacle"), 3, timestamp=1.0)
    cmd = mpc.step(lane(False), follow(), 3, path=straight(), timestamp=1.0)
    assert (cmd.steering, cmd.throttle, cmd.brake) == (0, 0, 1)


@pytest.mark.parametrize("reason", ["infeasible", "timeout"])
def test_solver_failure_keeps_speed_cap_and_reports_fallback(monkeypatch, reason):
    mpc = controller()
    baseline = PIDController(**GEOMETRY)

    def fail(*args, **kwargs):
        raise RuntimeError(reason)

    monkeypatch.setattr(mpc, "_optimise", fail)
    cmd = mpc.step(lane(), follow(2), 8, path=straight(0.5))
    old = baseline.step(lane(), follow(2), 8, path=straight(0.5))
    assert (cmd.throttle, cmd.brake) == (old.throttle, old.brake)
    assert cmd.brake > 0
    assert mpc.last_mpc_status == f"fallback:{reason}"
    assert mpc.fallback_count == 1
    assert abs(cmd.steering * 0.5) <= 0.006 + 1e-8


def test_lost_lane_brakes_even_with_a_valid_map_and_stops_after_grace():
    mpc = controller(grace_frames=3)
    mpc.step(lane(), follow(), 5, path=arc())
    for expected_brake in [1 / 3, 2 / 3, 1]:
        cmd = mpc.step(lane(False), follow(), 5, path=arc())
        assert cmd.throttle == 0
        assert cmd.brake == pytest.approx(expected_brake)
    assert cmd.steering == 0
    assert mpc.last_mpc_status == "safety_stop"


@pytest.mark.parametrize("speed", [0, 0.1, 0.49])
def test_low_speed_uses_bounded_pure_pursuit(speed):
    mpc = controller()
    cmd = mpc.step(lane(), follow(), speed, path=straight(0.5))
    assert mpc.last_mpc_status == "baseline:low_speed"
    assert math.isfinite(cmd.steering)


def test_visible_points_are_not_extrapolated_back_through_camera_blind_zone():
    mpc = controller()
    mpc.step(lane(), follow(), 8)
    assert mpc.last_mpc_status == "baseline:insufficient_path"
    observed = replace(lane(), centreline=[(x, 0.2) for x in np.arange(7, 30)])
    mpc.step(observed, follow(), 8)
    assert mpc.last_mpc_status == "baseline:near_field_gap"


def test_short_map_never_gets_padded_to_fill_horizon():
    mpc = controller()
    short = LocalLanePath(points=straight().points[:12], valid=True)
    mpc.step(lane(), follow(), 8, path=short)
    assert mpc.last_mpc_status == "baseline:short_path"


def test_lane_following_below_five_mps_uses_pure_pursuit():
    mpc = controller()
    cmd = mpc.step(lane(), follow(3), 3, path=straight(), timestamp=1.0)
    assert mpc.last_mpc_status == "baseline:low_speed"
    assert mpc.last_solution_rad is None
    assert math.isfinite(cmd.steering)


def test_lane_handover_has_hysteresis():
    mpc = controller()
    mpc.step(lane(), follow(4.0), 4.0, path=straight(), timestamp=1.0)
    assert mpc.last_mpc_status == "baseline:low_speed"

    mpc.step(lane(), follow(5.2), 5.2, path=straight(), timestamp=1.1)
    assert mpc.last_mpc_status == "baseline:low_speed"

    mpc.step(lane(), follow(5.6), 5.6, path=straight(), timestamp=1.2)
    assert mpc.last_mpc_status == "solved"


def test_solve_period_holds_steering_between_solves():
    mpc = controller(solve_period_s=0.05)
    first = mpc.step(lane(), follow(8), 8, path=straight(), timestamp=1.0)
    assert mpc.last_mpc_status == "solved"

    held = mpc.step(lane(), follow(8), 8, path=straight(), timestamp=1.01)
    assert mpc.last_mpc_status == "held:solve_period"
    assert held.steering == first.steering

    mpc.step(lane(), follow(8), 8, path=straight(), timestamp=1.06)
    assert mpc.last_mpc_status == "solved"


def test_route_at_standstill_uses_pure_pursuit_instead_of_dividing_by_speed():
    mpc = controller()
    cmd = mpc.step(lane(False), follow(3), 0.0, route=route("left"), timestamp=1.0)
    assert mpc.last_mpc_status == "baseline:low_speed"
    assert math.isfinite(cmd.steering)


@pytest.mark.parametrize("turn", ["left", "right"])
def test_route_is_optimised_in_path_order_even_without_a_lane(turn):
    mpc = controller()
    cmd = mpc.step(lane(False), follow(3), 3, route=route(turn), timestamp=0.01)
    assert mpc.last_steering_source == "route"
    assert mpc.last_mpc_status == "solved"
    assert mpc.last_solution_rad is not None
    # The first move is still rate-limited, unlike the old unslewed pure pursuit.
    assert abs(cmd.steering * 0.5) <= 0.6 * 0.01 + 1e-8


def test_route_keeps_its_own_order_through_turns_that_do_not_advance_x():
    points = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (0.5, 1.5)]
    mpc = controller()
    reference = mpc._reference(points, 1.0, ordered=True)
    assert len(reference) == mpc.horizon + 1
    assert reference[-1, 1] > reference[0, 1]


def test_lane_following_resumes_after_a_route():
    mpc = controller()
    mpc.step(lane(False), follow(3), 3, route=route("left"), timestamp=1.0)
    assert mpc.last_mpc_status == "solved"
    turn = mpc.step(lane(False), follow(3), 3, route=route("left"), timestamp=1.01)
    assert turn.steering != 0.0

    mpc.step(lane(), follow(5), 5, path=bend(1), timestamp=1.02)
    assert mpc.last_steering_source == "lane_map"
    assert mpc.last_mpc_status == "solved"
    assert mpc.last_solution_rad is not None


def test_curve_gate_keeps_straight_lane_following_on_pure_pursuit():
    mpc = controller(curve_gate=True)
    for i in range(5):
        cmd = mpc.step(lane(), follow(8), 8, path=straight(), timestamp=1.0 + i * 0.01)
        assert mpc.last_mpc_status == "baseline:straight_lane"
        assert mpc.last_solution_rad is None
    assert math.isfinite(cmd.steering)


def test_curve_gate_engages_mpc_on_a_bend():
    mpc = controller(curve_gate=True)
    curved_lane = replace(lane(), centreline=list(bend(1).points))
    for i in range(4):
        mpc.step(curved_lane, follow(8), 8, path=bend(1), timestamp=1.0 + i * 0.01)
    assert mpc.last_mpc_status == "solved"
    assert mpc.last_solution_rad is not None


def test_live_runner_defaults_to_mpc_when_the_solver_is_installed():
    live = default_controller()
    assert isinstance(live, MPCController)
    assert live.observed_preview and live.route_mpc and not live.curve_gate
    assert live.steering_filter_tau_s == 0.0


@pytest.mark.parametrize("speed", [float("nan"), float("inf"), -1])
def test_invalid_speed_stops_without_optimisation(speed):
    mpc = controller()
    cmd = mpc.step(lane(), follow(), speed, path=straight())
    assert cmd.brake == 1 and cmd.throttle == 0
    assert mpc.last_mpc_status == "invalid_input_stop"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"horizon": 2},
        {"horizon": 3.5},
        {"horizon": True},
        {"prediction_dt_s": 0},
        {"max_steering_rate_rad_s": float("nan")},
        {"rate_weight": -1},
        {"preview_rate_weight": float("nan")},
    ],
)
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        controller(**kwargs)


def test_live_runner_supplies_adapter_geometry_and_telemetry():
    args = SimpleNamespace(**dict.fromkeys(PLUGIN_OPTIONS), detector_weights=None)
    args.controller = "avnav.core.control.mpc_controller:MPCController"
    mpc = build_plugins(args)["controller"]
    assert mpc.wheelbase_m == GEOMETRY["wheelbase_m"]
    assert mpc.camera_forward_m == GEOMETRY["camera_forward_m"]
    assert mpc.observed_preview and mpc.route_mpc and not mpc.curve_gate
    assert mpc.preview_rate_weight == 200.0 and mpc.solve_period_s == 0.1
    # Check runtime defaults separately from this functional telemetry assertion.
    assert mpc.budget_s == 0.02 and mpc.solver_time_limit_s == 0.005
    mpc.budget_s, mpc.solver_time_limit_s = 2.0, 1.0
    cmd = mpc.step(lane(), follow(), 8, path=straight())
    frame = SensorFrame(frame_id=1, timestamp=1.0, rgb=np.zeros((20, 20, 3), np.uint8), speed=8)
    row = telemetry_row(frame, Pipeline(controller=mpc), cmd)
    assert row["mpc_status"] in {"solved", "fallback:budget_exceeded"}
    assert row["mpc_solve_ms"] != ""


def test_pipeline_passes_timestamp_only_to_opted_in_controller():
    mpc = controller()
    pipeline = Pipeline(
        controller=mpc,
        detector=SimpleNamespace(detect=lambda rgb: []),
        sign_recogniser=SimpleNamespace(recognise=lambda rgb: []),
    )
    pipeline._lane_from_rgb = lambda frame: lane()
    for t in [1.0, 1.02]:
        frame = SensorFrame(
            frame_id=1,
            timestamp=t,
            rgb=np.zeros((20, 20, 3), np.uint8),
            speed=8,
            camera=webots_camera_intrinsics(20, 20),
        )
        pipeline.process(frame)
        assert mpc._timestamp == t


@pytest.mark.parametrize("values", [np.full(15, np.nan), np.full(15, 0.8)])
def test_bad_solver_result_is_rejected_even_when_status_says_solved(monkeypatch, values):
    mpc = controller()
    fake = SimpleNamespace(
        setup=lambda **kwargs: None,
        solve=lambda **kwargs: SimpleNamespace(info=SimpleNamespace(status="solved"), x=values),
    )
    monkeypatch.setattr(mpc._osqp, "OSQP", lambda: fake)
    cmd = mpc.step(lane(), follow(), 8, path=straight(0.5))
    assert mpc.last_mpc_status.startswith("fallback:")
    assert math.isfinite(cmd.steering) and abs(cmd.steering) <= 1
    assert mpc.last_solution_rad is None


def test_osqp_setup_error_is_a_reported_fallback(monkeypatch):
    mpc = controller()

    def fail(**kwargs):
        raise mpc._osqp.OSQPException(4)

    monkeypatch.setattr(mpc._osqp, "OSQP", lambda: SimpleNamespace(setup=fail))
    cmd = mpc.step(lane(), follow(), 8, path=straight(0.5))
    assert mpc.last_mpc_status.startswith("fallback:")
    assert mpc.fallback_count == 1
    assert math.isfinite(cmd.steering)


def test_late_successful_solution_is_discarded(monkeypatch):
    mpc = controller()
    ticks = iter([0.0, 3.0])
    monkeypatch.setattr("avnav.core.control.mpc_controller.perf_counter", lambda: next(ticks))
    mpc.step(lane(), follow(), 8, path=straight(0.5))
    assert mpc.last_mpc_status == "fallback:budget_exceeded"
    assert mpc.last_solution_rad is None
    assert mpc._warm_start is None


def test_runtime_budget_rejects_30ms_solution_without_losing_braking(monkeypatch):
    mpc = MPCController(**GEOMETRY)
    ticks = iter([0.0, 0.03])
    monkeypatch.setattr("avnav.core.control.mpc_controller.perf_counter", lambda: next(ticks))
    monkeypatch.setattr(mpc, "_optimise", lambda *args, **kwargs: np.zeros(mpc.horizon))
    cmd = mpc.step(lane(), follow(1), 8, path=straight())
    assert mpc.last_mpc_status == "fallback:budget_exceeded"
    assert mpc.last_solution_rad is None and mpc._warm_start is None
    assert mpc.fallback_count == 1
    assert cmd.throttle == 0 and cmd.brake == 1


def test_solver_time_limit_status_uses_fallback(monkeypatch):
    mpc = controller()
    fake = SimpleNamespace(
        setup=lambda **kwargs: None,
        solve=lambda **kwargs: SimpleNamespace(
            info=SimpleNamespace(status="run time limit reached"), x=np.zeros(mpc.horizon)
        ),
    )
    monkeypatch.setattr(mpc._osqp, "OSQP", lambda: fake)
    cmd = mpc.step(lane(), follow(1), 8, path=straight())
    assert mpc.last_mpc_status == "fallback:solver_run time limit reached"
    assert mpc.last_solution_rad is None and mpc.fallback_count == 1
    assert cmd.throttle == 0 and cmd.brake == 1


def test_near_duplicate_fused_points_do_not_create_extreme_reference_heading():
    mpc = controller()
    points = []
    for i, x in enumerate(np.arange(-2.0, 31.0, 0.5)):
        points.extend([(x, 0.0), (x + 0.001, 0.02 * (-1) ** i)])
    reference = mpc._reference(points, 8)
    assert np.max(np.abs(reference[:, 1])) < 0.02
    assert np.max(np.abs(reference[:, 2])) < 0.02
    cmd = mpc.step(lane(), follow(), 8, path=LocalLanePath(points=tuple(points), valid=True))
    assert mpc.last_mpc_status == "solved"
    assert abs(cmd.steering) < 0.02


def test_stationary_speed_roundoff_does_not_reset_diagnostics():
    mpc = controller()
    mpc.fallback_count = 2
    mpc.step(lane(), follow(), -1e-8, path=straight())
    assert mpc.last_mpc_status == "baseline:low_speed"
    assert mpc.fallback_count == 2
    mpc.step(lane(), follow(), float("nan"), path=straight())
    assert mpc.fallback_count == 2
    assert mpc.last_target_mps == 0


def test_sparse_reference_does_not_fit_across_unobserved_gaps():
    mpc = controller()
    with pytest.raises(ValueError, match="sparse_path"):
        mpc._reference([(0, 0), (10, 0), (30, 0)], 8)

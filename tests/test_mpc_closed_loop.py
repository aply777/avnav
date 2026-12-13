"""Ideal-path lateral regression using nonlinear plant integration, not QP predictions."""

from itertools import count

import pytest

pytest.importorskip("osqp")
pytest.importorskip("scipy")

from avnav.core.control.mpc_controller import MPCController
from tools.evaluate_mpc import GEOMETRY, run_case


@pytest.mark.parametrize("kind", ["left", "right"])
def test_bend_tracking_reduces_error_without_departures_or_excessive_slew(kind, monkeypatch):
    # Functional CI must not depend on a shared runner meeting the live 20 ms budget.
    # Simulate 30 ms optimisation time while still executing the real QP each tick.
    clock = count(0.0, 0.03)
    monkeypatch.setattr("avnav.core.control.mpc_controller.perf_counter", lambda: next(clock))
    controller = MPCController(**GEOMETRY, budget_s=2.0, solver_time_limit_s=1.0)
    _, baseline = run_case(kind, 8.0, 0.3, "pure_pursuit", seconds=10)
    _, mpc = run_case(kind, 8.0, 0.3, "mpc", seconds=10, controller=controller)
    assert mpc["outside_075m_ticks"] == 0
    assert mpc["max_steering_rate_rad_s"] <= 0.600001
    assert mpc["rms_error_m"] < baseline["rms_error_m"] * 0.7
    # A passing path run must actually have exercised MPC, not only its fallback.
    assert mpc["statuses"].get("solved", 0) > 900

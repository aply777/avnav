"""Checks for the offline lateral comparison's motion and gap handling."""

import pytest

from tools.compare_road14_lateral import metrics


def test_motion_metrics_ignore_stops_and_do_not_bridge_gaps():
    def row(t, steering, speed, x, offset):
        return {
            "t": t,
            "steering": str(steering),
            "speed_mps": str(speed),
            "x": x,
            "y": 0.0,
            "true_offset": offset,
        }

    rows = [
        row(0.00, 0.10, 3, 0.0, 0.1),
        row(0.01, -0.10, 3, 0.1, 0.3),
        row(0.02, 0.00, 0, 0.1, 10.0),
        row(5.00, 0.10, 3, 0.1, 0.1),
        row(5.01, 0.20, 3, 0.2, 0.3),
    ]
    result = metrics(rows)
    assert result["moving_ticks"] == 4
    assert result["lane_rms_m"] == pytest.approx((0.05) ** 0.5)
    assert result["steering_variation_per_m"] == pytest.approx(1.5)
    assert result["steering_sign_reversals"] == 1

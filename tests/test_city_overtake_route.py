"""The city check's overtaking route: past the parked car on road(12), to the red signal."""

from __future__ import annotations

import pytest

from avnav.core.navigation.overtaker import OvertakePlan
from tests.test_city_showcase_route import ROADS, _lane, _lane_change, _row, _towards
from tools.city_acceptance import (
    BODY_LIMIT_M,
    EGO_FRONT_M,
    LANE_WIDTH_M,
    MIN_CLEARANCE_M,
    MIN_GAP_M,
    SHOWCASE,
    SHOWCASE_OVERTAKE,
    score_run,
)

PARKED_REAR_ALONG_M = 35.0  # the parked car's rear, along road(12) from its start
STOP_LINE_X = 7.2  # the signal's stop line's near edge on road(14), heading west
STOP_X = STOP_LINE_X + EGO_FRONT_M + 3.0  # the rear axle with the front 3 m short


def _overtake(shift_m: float = LANE_WIDTH_M, late_m: float = 0.0):
    """The overtaker's path along road(12), ``shift_m`` to the side, coming back ``late_m``
    later than it does."""
    plan = OvertakePlan(
        shift_start_m=PARKED_REAR_ALONG_M - EGO_FRONT_M - 1.5 - 18.0,
        shift_m=18.0,
        hold_end_m=PARKED_REAR_ALONG_M + 5.0 + 1.2 + 1.5 + late_m,
        lane_width_m=shift_m,
        tail_m=0.0,
    )
    return plan.lateral_m


def _overtaking_run(
    road_12_shift=None, stop_x: float = STOP_X, held_by: str = "red_light_hold"
) -> list[dict]:
    """The whole showcase route with an overtake, to a stop at the red signal, where
    ``held_by`` is the decision's reason."""
    road_8 = _lane("road(8)", forwards=False)
    road_7 = _lane("road(7)", forwards=True, shift=_lane_change)
    road_6 = _lane("road(6)", forwards=False)
    road_5 = _lane("road(5)", forwards=True)
    road_11 = _lane("road(11)", forwards=True)
    road_12 = _lane("road(12)", forwards=True, shift=road_12_shift or _overtake())
    road_13 = _lane("road(13)", forwards=True)
    road_14 = [p for p in _lane("road(14)", forwards=True) if p[0] >= stop_x]
    turn_17 = (road_8[-1][0], road_7[0][1])
    turn_16 = (road_5[-1][0], road_11[0][1])
    points = [
        *road_8,
        *_towards(road_8[-1], turn_17),
        turn_17,
        *_towards(turn_17, road_7[0]),
        *road_7,
        *road_6[1:],
        *road_5[1:],
        *_towards(road_5[-1], turn_16),
        turn_16,
        *_towards(turn_16, road_11[0]),
        *road_11,
        *road_12[1:],
        *road_13[1:],
        *road_14[1:],
    ]
    rows = [_row(0.1 * k, x, y) for k, (x, y) in enumerate(points)]
    last = rows[-1]
    rows += [
        {
            **last,
            "t": last["t"] + 0.1 * (k + 1),
            "speed_mps": "0.000",
            "brake": "1.0",
            "reason": held_by,
        }
        for k in range(20)
    ]
    return rows


def test_an_overtake_past_the_parked_car_to_the_red_signal_succeeds() -> None:
    result = score_run(ROADS, _overtaking_run(), spec=SHOWCASE_OVERTAKE)

    assert result["success"], result
    assert result["route"].endswith("road(11) > road(12) > road(13) > road(14)")
    # Beside it, 5.375 m out: 5.375 - 0.74 - 1.0 between the bodies.
    assert result["min_clearance_m"] == pytest.approx(LANE_WIDTH_M - 0.74 - 1.0, abs=0.05)
    assert result["final_gap_m"] == pytest.approx(3.0, abs=0.5)


def test_the_same_run_fails_the_route_that_stops_behind_the_parked_car() -> None:
    """The stage-1 showcase route needs the stop behind the car: it was overtaken."""
    assert not score_run(ROADS, _overtaking_run(), spec=SHOWCASE)["success"]


@pytest.mark.parametrize(
    ("shift_m", "why"),
    [
        (2.0, "only 2 m out: the bodies come within 0.26 m"),
        (9.0, "9 m out: the body crosses the centre line into the oncoming lanes"),
    ],
)
def test_an_overtake_too_close_or_too_wide_fails(shift_m, why) -> None:
    result = score_run(
        ROADS, _overtaking_run(road_12_shift=_overtake(shift_m)), spec=SHOWCASE_OVERTAKE
    )

    assert not result["success"], why


@pytest.mark.parametrize(
    ("late_m", "why"),
    [
        (10.0, "20 m past the parked car it is still 3.5 m out, coming back"),
        (69.0, "it stays in the left lane to road(12)'s end and is back only on road(13)"),
    ],
)
def test_an_overtake_that_comes_back_late_fails(late_m, why) -> None:
    run = _overtaking_run(road_12_shift=_overtake(late_m=late_m))

    result = score_run(ROADS, run, spec=SHOWCASE_OVERTAKE)

    assert result["max_lane_offset_m"] > BODY_LIMIT_M, why
    assert result["lane_change_errors"] == 0  # it never left our two lanes
    assert not result["success"], why


def test_too_close_an_overtake_is_measured_as_such() -> None:
    result = score_run(ROADS, _overtaking_run(road_12_shift=_overtake(2.0)), spec=SHOWCASE_OVERTAKE)

    assert result["min_clearance_m"] < MIN_CLEARANCE_M


def test_stopping_almost_on_the_stop_line_fails() -> None:
    """Fixes are 0.5 m apart: aimed at the line itself, the car stops within 0.5 m of it."""
    run = _overtaking_run(stop_x=STOP_LINE_X + EGO_FRONT_M)

    result = score_run(ROADS, run, spec=SHOWCASE_OVERTAKE)

    assert result["final_gap_m"] < MIN_GAP_M
    assert not result["success"]


def test_a_stop_at_the_line_that_the_signal_does_not_hold_fails() -> None:
    """Stopped there for the pedestrian alone, the car would go on once they are across:
    the run must end held by the red-light rule."""
    result = score_run(ROADS, _overtaking_run(held_by="safety_stop"), spec=SHOWCASE_OVERTAKE)

    assert result["final_gap_m"] == pytest.approx(3.0, abs=0.5)
    assert not result["success"]


def test_the_overtaking_route_asks_the_runner_for_the_overtaker() -> None:
    args = SHOWCASE_OVERTAKE.runner_args()

    assert (
        args[args.index("--overtaker") + 1] == "avnav.core.navigation.overtaker:LaneChangeOvertaker"
    )
    assert "--overtaker" not in SHOWCASE.runner_args()


def test_the_overtaking_route_runs_the_red_light_rule_on_yolo26() -> None:
    """The rule reads the boxes only YOLO26 reports, through the colour classifier."""
    args = SHOWCASE_OVERTAKE.runner_args()

    assert args[args.index("--detector") + 1].endswith(":YoloDetector")
    assert args[args.index("--red-light-rule") + 1].endswith(":RedLightRuleState")
    assert "--traffic-light-classifier-weights" in args
    assert "--red-light-rule" not in SHOWCASE.runner_args()

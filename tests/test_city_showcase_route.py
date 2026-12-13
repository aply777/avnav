"""The city check's showcase route: its places, its STOP line and a right turn's lane change."""

from __future__ import annotations

import csv
import dataclasses
import math
from pathlib import Path

import pytest

from tools.city_acceptance import (
    BODY_LIMIT_M,
    DEMO,
    EGO_FRONT_M,
    LANE_CHANGE_M,
    LANE_WIDTH_M,
    ROUTE_FILE,
    ROUTES,
    SHOWCASE,
    STARTS,
    score_folder,
    score_run,
    stop_approach,
    world_roads,
)

ROADS = world_roads(SHOWCASE)
SEGMENTS = {segment.name: segment for segment in ROADS.segments}
LANE_CENTRE_M = 8.0625  # The right-hand lane's centre from a 21.5 m road's centre line.
PARKED_REAR_Y = 30.5  # The parked car's rear on road(12), heading north.
STOP_Y = PARKED_REAR_Y - EGO_FRONT_M - 3.0  # the rear axle's y with the front 3 m behind it


def _lane(name: str, forwards: bool, shift=None) -> list[tuple[float, float]]:
    """Points 0.5 m apart along a road's right-hand lane in the driving direction,
    ``shift(distance driven)`` metres to its left."""
    segment = SEGMENTS[name]
    curved = segment.radius is not None
    total = segment.radius * segment.total_angle if curved else segment.length
    steps = round(total / 0.5)
    points = []
    for k in range(steps + 1):
        driven = total * k / steps
        along = driven if forwards else total - driven
        if curved:
            angle = segment.heading + along / segment.radius
            centre = (
                segment.x + segment.radius * math.cos(angle),
                segment.y + segment.radius * math.sin(angle),
            )
            tangent = angle + math.pi / 2.0
        else:
            centre = (
                segment.x + along * math.cos(segment.heading),
                segment.y + along * math.sin(segment.heading),
            )
            tangent = segment.heading
        if not forwards:
            tangent += math.pi
        right = LANE_CENTRE_M - (shift(driven) if shift else 0.0)
        points.append(
            (centre[0] + right * math.sin(tangent), centre[1] - right * math.cos(tangent))
        )
    return points


def _towards(start: tuple[float, float], end: tuple[float, float]) -> list[tuple[float, float]]:
    """Points 0.5 m apart from ``start`` to ``end``, both excluded."""
    steps = max(1, round(math.dist(start, end) / 0.5))
    return [
        (start[0] + (end[0] - start[0]) * k / steps, start[1] + (end[1] - start[1]) * k / steps)
        for k in range(1, steps)
    ]


def _lane_change(driven: float) -> float:
    """The navigator's right-turn exit: from the inner lane to the right over 20 m."""
    return LANE_WIDTH_M * (1.0 + math.cos(math.pi * min(driven, 20.0) / 20.0)) / 2.0


def _showcase_run(road_7_shift=_lane_change, stop_y: float = STOP_Y) -> list[dict]:
    """The showcase route as it should go today, up to the parked car on road(12)."""
    road_8 = _lane("road(8)", forwards=False)
    road_7 = _lane("road(7)", forwards=True, shift=road_7_shift)
    road_6 = _lane("road(6)", forwards=False)
    road_5 = _lane("road(5)", forwards=True)
    road_11 = _lane("road(11)", forwards=True)
    road_12 = [p for p in _lane("road(12)", forwards=True) if p[1] <= stop_y]
    # Through each intersection by the corner where the lanes in and out cross.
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
    ]
    rows = [_row(0.1 * k, x, y) for k, (x, y) in enumerate(points)]
    last = rows[-1]
    rows += [
        {**last, "t": last["t"] + 0.1 * (k + 1), "speed_mps": "0.000", "brake": "1.0"}
        for k in range(20)
    ]
    return rows


def _row(t: float, x: float, y: float) -> dict:
    return {
        "t": round(t, 2),
        "x": x,
        "y": y,
        "speed_mps": "5.000",
        "brake": "0.0",
        "route": "idle road=0.80",
        "stop_phase": "",
        "reason": "default_cruise",
    }


def test_the_showcase_route_as_it_should_go_succeeds() -> None:
    result = score_run(ROADS, _showcase_run(), spec=SHOWCASE)

    assert result["success"], result
    assert result["route"] == (
        "road(8) > intersection(17) > road(7) > road(6) > road(5) > intersection(16)"
        " > road(11) > road(12)"
    )
    assert result["lane_change_errors"] == 0
    assert result["max_lane_offset_m"] < 0.15  # road(7) is judged once its lane change is over
    assert result["final_gap_m"] == pytest.approx(3.0, abs=0.5)  # fixes 0.5 m apart


def test_without_its_exit_road_the_right_turns_lane_change_would_fail_the_lane() -> None:
    """The lane change is what road(7) is exempt for: score it like any other road."""
    strict = dataclasses.replace(SHOWCASE, lane_change_roads=frozenset())

    result = score_run(ROADS, _showcase_run(), spec=strict)

    assert result["max_lane_offset_m"] == pytest.approx(LANE_WIDTH_M, abs=0.1)
    assert not result["success"]


def _bump(driven: float, start: float, end: float, height: float) -> float:
    """A smooth rise to ``height`` and back between ``start`` and ``end`` metres."""
    if not start <= driven <= end:
        return 0.0
    return height * math.sin(math.pi * (driven - start) / (end - start))


def _into_the_oncoming_lanes(driven: float) -> float:
    return _lane_change(driven) + _bump(driven, 0.0, 10.0, 4.0)


def _back_out_of_the_lane_later(driven: float) -> float:
    return _lane_change(driven) + _bump(driven, 22.0, 29.0, 2.5)


@pytest.mark.parametrize(
    ("shift", "why"),
    [
        (_into_the_oncoming_lanes, "the lane change runs into the oncoming lanes"),
        (_back_out_of_the_lane_later, "back in the lane, it drifts out again on road(7)"),
    ],
    ids=["oncoming", "after_the_lane"],
)
def test_a_lane_change_that_goes_wrong_fails(shift, why: str) -> None:
    assert score_run(ROADS, _showcase_run(), spec=SHOWCASE)["success"]

    result = score_run(ROADS, _showcase_run(road_7_shift=shift), spec=SHOWCASE)

    assert not result["success"], why


def _over(length_m: float):
    """A lane change from the inner lane to the right over ``length_m``."""
    return lambda driven: (
        LANE_WIDTH_M * (1.0 + math.cos(math.pi * min(driven / length_m, 1.0))) / 2.0
    )


@pytest.mark.parametrize(
    ("length_m", "passes"),
    [
        (20.0, True),  # the navigator's path
        (30.0, True),  # 1.34 m from the lane's centre at 20 m: the body is in the lane
        (40.0, False),  # 2.69 m from it at 20 m
        (float("inf"), False),  # it never moves out of the inner lane
    ],
)
def test_the_lane_change_must_be_over_lane_change_m_into_the_exit_road(length_m, passes) -> None:
    run = _showcase_run(road_7_shift=_over(length_m))

    assert score_run(ROADS, run, spec=SHOWCASE)["success"] == passes


def test_every_lane_change_road_is_longer_than_the_lane_change() -> None:
    for spec in ROUTES.values():
        roads = world_roads(spec)
        for name in spec.lane_change_roads:
            (segment,) = [s for s in roads.segments if s.name == name]
            assert segment.length_m() > LANE_CHANGE_M + 5.0, (spec.world, name)


def test_the_showcase_holds_at_road_8s_stop_line() -> None:
    first, arm = stop_approach(ROADS, SHOWCASE)

    assert (first.name, arm) == ("intersection(17)", (0, -1))


def test_the_demo_route_does_not_score_a_showcase_run() -> None:
    assert not score_run(ROADS, _showcase_run(), spec=DEMO)["drove_route"]


def _write_run(folder: Path, stem: str, rows: list[dict]) -> None:
    (folder / f"{stem}.status").write_text("ok\n", encoding="utf-8")
    fields = ["t_s", "speed_mps", "brake", "route", "stop_phase", "reason"]
    with open(folder / f"{stem}_telemetry.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**row, "t_s": f"{row['t']:.3f}"} for row in rows)
    with open(folder / f"{stem}_gps.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["t_s", "x", "y"])
        writer.writeheader()
        writer.writerows({"t_s": f"{row['t']:.3f}", "x": row["x"], "y": row["y"]} for row in rows)


def test_a_folder_is_scored_against_the_route_run_recorded(tmp_path: Path) -> None:
    for tag in STARTS:
        _write_run(tmp_path, f"{SHOWCASE.world}__{tag}", _showcase_run())

    _, as_demo = score_folder(tmp_path, ROADS)
    (tmp_path / ROUTE_FILE).write_text("showcase\n", encoding="utf-8")
    results, as_showcase = score_folder(tmp_path, ROADS)

    assert not as_demo  # no avnav_city_demo runs here
    assert as_showcase
    assert all(r["lane_change_errors"] == 0 for r in results)


def test_the_body_limit_leaves_the_lane_change_room_in_our_two_lanes() -> None:
    """Both lanes of our direction, and no more: the band's edges are lane centres
    plus or minus the body limit."""
    assert LANE_WIDTH_M + BODY_LIMIT_M < 2.0 * LANE_WIDTH_M - 1.0  # short of the centre line

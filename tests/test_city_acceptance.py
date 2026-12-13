"""The city acceptance tool's pure parts: the world's roads and the scoring of a run."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import pytest

from tools.city_acceptance import (
    BODY_LIMIT_M,
    EGO_FRONT_M,
    MIN_GAP_M,
    REPO_ROOT,
    ROUTES,
    RUNNER_ARGS_FILE,
    STARTS,
    WORLD,
    load_roads,
    score_folder,
    score_run,
    stop_approach,
    write_start_worlds,
)

TEXT = (REPO_ROOT / "worlds" / f"{WORLD}.wbt").read_text(encoding="utf-8")
ROADS = load_roads(TEXT)
LANE_CENTRE_M = 8.0625  # The right-hand lane's centre from a 21.5 m road's centre line.
PARKED_REAR_Y = -44.63  # The parked car's rear on road(1), heading south.


def test_every_road_end_meets_another_road_or_an_intersection() -> None:
    """A rotation read with the wrong sign, as road(8)'s ``0 0 -1`` once was, breaks this."""
    ends = [(segment.name, end) for segment in ROADS.segments for end in segment.ends()]

    for name, end in ends:
        to_road = min(math.dist(end, other) for n, other in ends if n != name)
        to_arm = min(
            abs(max(abs(end[0] - i.x), abs(end[1] - i.y)) - i.outer) for i in ROADS.intersections
        )
        assert min(to_road, to_arm) < 0.15, (name, end)
    assert len(ROADS.segments) == 16
    assert [i.name for i in ROADS.intersections] == ["intersection(16)", "intersection(17)"]


def test_the_start_and_the_parked_car_are_on_their_right_hand_lane_centres() -> None:
    for x, y, heading, road in [
        (-36.94, 0.0, math.pi / 2.0, "road(8)"),  # the ego, heading north
        (-113.0625, -45.0, -math.pi / 2.0, "road(1)"),  # the parked car, heading south
    ]:
        segment, (_, left, tangent) = ROADS.place(x, y)
        forwards = math.cos(heading - tangent) > 0.0
        assert segment.name == road
        assert segment.lane_offset(left, forwards) == pytest.approx(0.0, abs=0.1)


def test_a_rotation_off_the_vertical_axis_is_refused() -> None:
    world = 'StraightRoadSegment {\n  rotation 1 0 0 0.1\n  id "0"\n}\n'

    with pytest.raises(ValueError, match="vertical"):
        load_roads(world)


def _row(t: float, x: float, y: float, speed: float = 5.0, **extra) -> dict:
    return {
        "t": t,
        "x": x,
        "y": y,
        "speed_mps": f"{speed:.3f}",
        "brake": "0.0",
        "route": "idle road=0.80",
        "stop_phase": "",
        "reason": "default_cruise",
        **extra,
    }


def _demo_run(
    *,
    stop_y: float = PARKED_REAR_Y + EGO_FRONT_M + 3.0,
    drift=None,
    hold=None,
    exit_hold_x=None,
):
    """The demonstration route as it should go, 0.5 m between GPS fixes.

    ``drift`` moves the car this far to its left on road(0); ``hold`` is the rear axle's
    y at which the STOP rule holds the car before the first intersection, and
    ``exit_hold_x`` its x if the rule holds it on the west exit after the turn instead.
    """
    rows: list[dict] = []

    def add(x, y, **extra):
        rows.append(_row(round(0.1 * len(rows), 2), x, y, **extra))

    x8 = -45.0 + LANE_CENTRE_M  # road(8) north, in its right-hand lane
    y = 0.0
    while y < 34.0:
        add(x8, y)
        if hold is not None and abs(y - hold) < 0.25:
            for _ in range(30):
                add(x8, y, speed=0.0, stop_phase="hold")
        y += 0.5
    radius = 18.8  # the navigator's left turn, into the west arm's right-hand lane
    centre = (x8 - radius, 34.25)
    for k in range(40):
        a = math.pi / 2.0 * k / 39
        add(centre[0] + radius * math.cos(a), centre[1] + radius * math.sin(a), route="left")
    x = centre[0]
    while x > -64.5:
        add(x, 45.0 + LANE_CENTRE_M)
        if exit_hold_x is not None and abs(x - exit_hold_x) < 0.25:
            for _ in range(30):
                add(x, 45.0 + LANE_CENTRE_M, speed=0.0, stop_phase="hold")
        x -= 0.5
    r0 = 40.5 + LANE_CENTRE_M + (drift or 0.0)  # road(0), turning left about (-64.5, 4.5)
    for k in range(120):
        a = math.pi / 2.0 + math.pi / 2.0 * k / 119
        add(-64.5 + r0 * math.cos(a), 4.5 + r0 * math.sin(a))
    x1 = -105.0 - LANE_CENTRE_M  # road(1) south
    y = 4.5
    while y > stop_y:
        add(x1, y)
        y -= 0.5
    for _ in range(20):
        add(x1, stop_y, speed=0.0, brake="1.0", reason="safety_stop")
    return rows


def _stopped(rows: list[dict]) -> list[dict]:
    """``rows``, then standing still with full brake where they end."""
    last = rows[-1]
    return rows + [
        {**last, "t": last["t"] + 0.1 * (k + 1), "speed_mps": "0.000", "brake": "1.0"}
        for k in range(20)
    ]


def test_the_route_as_it_should_go_succeeds() -> None:
    result = score_run(ROADS, _demo_run())

    assert result["success"], result
    assert result["route"] == "road(8) > intersection(17) > road(0) > road(1)"
    assert result["final_gap_m"] == pytest.approx(3.0, abs=0.01)
    assert result["max_lane_offset_m"] < 0.15
    assert result["stop_line_m"] is None


@pytest.mark.parametrize(
    ("run", "why"),
    [
        (_demo_run(stop_y=PARKED_REAR_Y + EGO_FRONT_M + 0.2), "stopped 0.2 m from the parked car"),
        (_demo_run(stop_y=PARKED_REAR_Y + EGO_FRONT_M + 12.0), "stopped 12 m short of it"),
        (_demo_run(drift=BODY_LIMIT_M + 0.2), "out of its lane in road(0)'s bend"),
        (_stopped(_demo_run()[:150]), "stopped for good in the first intersection"),
        (_demo_run()[:-20], "still moving at the end"),
        (_demo_run(hold=31.5), "the STOP rule held it with its front past the line"),
        (_demo_run(hold=15.0), "the STOP rule held it 15.6 m before the line"),
    ],
)
def test_a_run_that_misses_any_criterion_fails(run: list[dict], why: str) -> None:
    assert not score_run(ROADS, run)["success"], why


def test_a_hold_before_the_line_succeeds_and_reports_the_distance() -> None:
    result = score_run(ROADS, _demo_run(hold=29.0))

    assert result["success"], result
    assert result["stop_line_m"] == pytest.approx(34.25 - (29.0 + EGO_FRONT_M), abs=0.3)


@pytest.mark.parametrize(
    ("x", "y", "on_road"),
    [
        (-45.0, 45.0, True),  # the first intersection's centre
        (-60.0, 53.0, True),  # its west arm, in the right-hand lane
        (-61.3, 61.5, False),  # the pavement between its west and north arms
    ],
)
def test_an_intersection_is_its_square_and_four_arms_not_its_corners(x, y, on_road) -> None:
    """With #47 alone, one run ended on the corner at (-61.3, 61.5)."""
    assert (ROADS.place(x, y) is not None) == on_road


def test_with_the_stop_rule_a_run_it_never_held_fails() -> None:
    """Qihao's case on #55: a STOP rule that never triggers must not pass the check."""
    assert score_run(ROADS, _demo_run())["success"], "without the rule no hold is needed"
    assert not score_run(ROADS, _demo_run(), stop_rule=True)["success"]
    assert score_run(ROADS, _demo_run(hold=29.0), stop_rule=True)["success"]


def _write_run(folder: Path, tag: str, rows: list[dict]) -> None:
    stem = folder / f"{WORLD}__{tag}"
    (folder / f"{stem.name}.status").write_text("ok\n", encoding="utf-8")
    fields = ["t_s", "speed_mps", "brake", "route", "stop_phase", "reason"]
    with open(f"{stem}_telemetry.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**row, "t_s": f"{row['t']:.3f}"} for row in rows)
    with open(f"{stem}_gps.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["t_s", "x", "y"])
        writer.writeheader()
        writer.writerows({"t_s": f"{row['t']:.3f}", "x": row["x"], "y": row["y"]} for row in rows)


@pytest.mark.parametrize(
    "recorded",
    ["--stop-rule\nsome.module:Rule\n", "--stop-rule=some.module:Rule\n"],
    ids=["--stop-rule MODULE", "--stop-rule=MODULE"],
)
def test_a_folder_run_with_the_stop_rule_is_scored_with_it(tmp_path: Path, recorded) -> None:
    """``run`` records the runner's options, so ``score`` knows the STOP rule was on,
    in either of the forms argparse accepts (Weiyi, #55)."""
    for tag in STARTS:
        _write_run(tmp_path, tag, _demo_run())

    _, without_rule = score_folder(tmp_path, ROADS)
    (tmp_path / RUNNER_ARGS_FILE).write_text(recorded, encoding="utf-8")
    results, with_rule = score_folder(tmp_path, ROADS)

    assert without_rule
    assert not with_rule
    assert all(r["stop_rule"] for r in results)


SOUTH, WEST = (0, -1), (-1, 0)


@pytest.mark.parametrize(
    ("front", "facing", "arm", "short"),
    [
        ((-36.94, 30.0), (0.0, 1.0), SOUTH, 4.25),  # on the south arm, facing in: 4.25 m short
        ((-36.94, 30.0), (0.0, -1.0), SOUTH, None),  # the same place, facing away
        ((-36.94, 35.0), (0.0, 1.0), SOUTH, None),  # past the stop line, in the square
        ((-32.4, 33.6), (-0.7071, 0.7071), SOUTH, None),  # between the south and east arms
        ((-60.92, 53.06), (-1.0, 0.0), SOUTH, None),  # Weiyi's hold, on the west exit
        ((-57.5, 53.06), (1.0, 0.0), SOUTH, None),  # on the west arm, facing in
        ((-57.5, 53.06), (1.0, 0.0), WEST, 1.75),  # the same, were the west arm the one
    ],
)
def test_short_of_the_line_only_on_the_arm_facing_in(front, facing, arm, short) -> None:
    first = next(i for i in ROADS.intersections if i.name == "intersection(17)")

    result = first.short_of_line(front, facing, arm)

    assert result == (None if short is None else pytest.approx(short))


def test_the_stop_approach_is_road_8s_arm_where_the_stop_sign_stands() -> None:
    """The arm comes from the route; the world's one STOP sign must stand at its line."""
    first, arm = stop_approach(ROADS)
    signs = re.findall(r"^StopSign \{\n  translation (\S+) (\S+) ", TEXT, re.M)

    assert (first.name, arm) == ("intersection(17)", SOUTH)
    assert len(signs) == 1
    sx, sy = float(signs[0][0]) - first.x, float(signs[0][1]) - first.y
    out, right = sx * arm[0] + sy * arm[1], sx * -arm[1] + sy * arm[0]  # right of the way in
    assert out == pytest.approx(first.inner, abs=0.5)
    assert 0.0 < right <= first.inner


def test_a_hold_on_another_arm_facing_in_fails() -> None:
    """Weiyi's second case on #55: after the turn, the car comes back east on the west arm
    and is held there, front 1.75 m short of that arm's line, never at the STOP line. It
    passed, as any arm facing in counted."""
    run = _demo_run()
    at = next(i for i, row in enumerate(run) if row["x"] < -63.18 and row["y"] > 50.0)
    y = run[at]["y"]
    back = [_row(0.0, -63.18 + 0.5 * k, y) for k in range(1, 5)]  # east, to x = -61.18
    held = [_row(0.0, back[-1]["x"], y, speed=0.0, stop_phase="hold") for _ in range(30)]
    on = [_row(0.0, back[-1]["x"] - 0.5 * k, y) for k in range(1, 5)]  # and west again
    run[at:at] = [*back, *held, *on]

    result = score_run(ROADS, run, stop_rule=True)

    assert result["stop_line_m"] is None
    assert result["holds_elsewhere"] == 30
    assert not result["success"]


def _reversing(rows: list[dict], start: int, end: int, speed: float = -3.0) -> list[dict]:
    """``rows`` with the speed of rows ``start`` to ``end`` read as ``speed``, backwards."""
    return [
        {**row, "speed_mps": f"{speed:.3f}"} if start <= i < end else row
        for i, row in enumerate(rows)
    ]


def test_ending_at_minus_3_mps_is_not_a_stop() -> None:
    """Weiyi's case on #55: a final speed of -3 m/s read as stopped, as only < 0.1 m/s
    was checked."""
    run = _demo_run()
    assert score_run(ROADS, run)["success"]

    result = score_run(ROADS, _reversing(run, len(run) - 1, len(run)))

    assert not result["stopped"]
    assert not result["success"]


def test_a_hold_at_minus_3_mps_is_not_a_hold() -> None:
    """The car must stand to be held: a hold read at -3 m/s does not count."""
    run = _demo_run(hold=29.0)
    first = next(i for i, row in enumerate(run) if row["stop_phase"] == "hold")

    result = score_run(ROADS, _reversing(run, first, first + 30), stop_rule=True)

    assert result["stop_line_m"] is None
    assert not result["success"]


@pytest.mark.parametrize(
    ("run", "why"),
    [
        (_demo_run(exit_hold_x=-57.24), "held only on the west exit, past the intersection"),
        (_demo_run(hold=29.0, exit_hold_x=-57.24), "held before the line, then on the exit too"),
    ],
)
def test_a_stop_rule_hold_anywhere_but_the_approach_fails(run, why) -> None:
    """Weiyi's case on #55: a hold on the west exit, about (-57.24, 53.06), read as 5.17 m
    short of the line, because only the distance to the square was checked."""
    result = score_run(ROADS, run, stop_rule=True)

    assert result["holds_elsewhere"] > 0
    assert not result["success"], why


def test_a_fix_off_the_road_fails_the_run() -> None:
    run = _demo_run()
    run[10] = {**run[10], "x": -20.0}

    result = score_run(ROADS, run)

    assert result["off_road_ticks"] == 1
    assert not result["success"]


def test_touching_the_parked_car_fails_even_when_pushed_back_off_it() -> None:
    run = _demo_run()
    *driving, last = run[:-20]
    near = PARKED_REAR_Y + EGO_FRONT_M + MIN_GAP_M / 2.0
    touched = [{**last, "y": last["y"] - (last["y"] - near) * k / 5} for k in range(1, 6)]
    pushed = [{**touched[-1], "y": near + 0.5 * k, "speed_mps": "-0.500"} for k in range(1, 6)]
    run = _stopped([*driving, last, *touched, *pushed])

    result = score_run(ROADS, run)

    assert result["min_gap_m"] < MIN_GAP_M
    assert MIN_GAP_M <= result["final_gap_m"]
    assert not result["success"]


def test_a_run_that_did_not_drive_the_route_fails_even_behind_the_parked_car() -> None:
    """As from a world edited to start on road(1): everything else is as it should be."""
    run = [row for row in _demo_run() if row["x"] < -110.0 and row["y"] < 4.0]

    result = score_run(ROADS, run)

    assert result["route"] == "road(1)"
    assert result["final_gap_m"] == pytest.approx(3.0, abs=0.01)
    assert not result["success"]


def test_the_lane_is_judged_on_the_exit_road_while_the_route_still_runs() -> None:
    """Weiyi's case on #55: 1.888 m off the lane on road(0), with the route still ``left``,
    passed when a running route exempted the lane. Only an intersection is exempt."""
    run = _demo_run()
    start = next(i for i, row in enumerate(run) if row["x"] < -66.0)
    for row in run[start : start + 10]:
        row.update(y=row["y"] + 1.888, route="left 20.0m left")

    result = score_run(ROADS, run)

    assert result["max_lane_offset_m"] == pytest.approx(1.888, abs=0.05)
    assert not result["success"]


def test_inside_the_intersection_the_route_is_not_judged_against_a_lane() -> None:
    """The left turn's arc crosses the lanes of the crossing road: no lane there."""
    result = score_run(ROADS, _demo_run())

    assert result["success"]
    assert result["max_lane_offset_m"] < 0.15


def test_a_missing_or_crashed_run_is_a_failure_and_five_starts_need_four(tmp_path: Path) -> None:
    for tag in STARTS:
        (tmp_path / f"{WORLD}__{tag}.status").write_text("ok\n", encoding="utf-8")
    (tmp_path / f"{WORLD}__authored.status").write_text("exited with code 1\n", encoding="utf-8")

    results, passed = score_folder(tmp_path, ROADS)

    assert not passed
    assert [r["success"] for r in results] == [False] * 5
    assert results[0]["end"].startswith("controller exited with code 1")
    assert results[1]["end"].startswith("not scored")


def test_the_start_worlds_move_only_the_ego(tmp_path: Path) -> None:
    paths = write_start_worlds(tmp_path / "worlds")

    assert [p.name for p in paths] == [f"{WORLD}__{tag}.wbt" for tag in STARTS]
    moved = paths[1].read_text(encoding="utf-8")
    changed = [a for a, b in zip(TEXT.splitlines(), moved.splitlines(), strict=True) if a != b]
    assert [line.split()[0] for line in changed] == ["translation", "rotation"]


def test_the_start_worlds_find_the_worlds_own_controllers(tmp_path: Path) -> None:
    """The showcase's pedestrian runs controllers/avnav_pedestrian, which Webots looks
    for beside the world's folder."""
    write_start_worlds(tmp_path / "worlds", ROUTES["showcase_overtake"])

    assert (tmp_path / "controllers" / "avnav_pedestrian" / "avnav_pedestrian.py").is_file()

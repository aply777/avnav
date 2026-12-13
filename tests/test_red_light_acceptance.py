"""The red-light acceptance: its start worlds and its scoring, without Webots."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.city_acceptance import EGO_FRONT_M
from tools.red_light_acceptance import (
    RED_LIGHT_ARGS,
    REPO_ROOT,
    STARTS,
    STOP_LINE_X_M,
    WORLD,
    controller_command,
    load_run,
    score_run,
    start_world,
    write_start_worlds,
)

TEXT = (REPO_ROOT / "worlds" / f"{WORLD}.wbt").read_text(encoding="utf-8")


def _ego_x(text: str) -> float:
    block = text[text.index("DEF EGO BmwX5 {") :]
    return float(block.split("translation ", 1)[1].split()[0])


def test_the_red_start_is_the_world_as_authored() -> None:
    assert _ego_x(start_world(TEXT, STARTS["red"])) == pytest.approx(_ego_x(TEXT))


def test_a_start_puts_the_front_that_far_before_the_line() -> None:
    x = _ego_x(start_world(TEXT, 40.0))

    assert STOP_LINE_X_M - (x + EGO_FRONT_M) == pytest.approx(40.0)


def test_the_start_worlds_move_only_the_ego(tmp_path: Path) -> None:
    paths = write_start_worlds(tmp_path)

    assert [p.name for p in paths] == [f"{WORLD}__{tag}.wbt" for tag in STARTS]
    moved = paths[-1].read_text(encoding="utf-8").splitlines()
    changed = [a for a, b in zip(TEXT.splitlines(), moved, strict=True) if a != b]
    assert [line.split()[0] for line in changed] == ["translation"]


def test_the_run_adds_the_red_light_options_and_logs_the_truth(tmp_path: Path) -> None:
    command = controller_command(Path("webots-controller"), tmp_path / "run", 32.0, [], 1234)

    assert command[command.index("--truth-out") + 1] == f"{tmp_path / 'run'}_truth.csv"
    assert "--red-light-rule" in RED_LIGHT_ARGS
    assert "--traffic-light-classifier-weights" in RED_LIGHT_ARGS
    assert all(arg in command for arg in RED_LIGHT_ARGS)


def test_the_truth_log_names_amber_as_the_rule_does(tmp_path: Path) -> None:
    (tmp_path / "t.csv").write_text(
        "t_s,speed_mps,red_light_rule\n0.010,1.0,no_confirmed_red_light\n", encoding="utf-8"
    )
    (tmp_path / "g.csv").write_text("t_s,x,y,light\n0.010,2.0,-1.75,orange\n", encoding="utf-8")

    (row,) = load_run(tmp_path / "t.csv", tmp_path / "g.csv")

    assert row["light"] == "amber"


def _rows(events: list[tuple[float, float, float, str]]) -> list[dict]:
    """Rows every 0.1 s from (t, front-to-line, speed, light) waypoints, held between."""
    rows = []
    for (t0, gap0, speed0, light0), (t1, gap1, _, _) in zip(events, events[1:], strict=False):
        t = t0
        while t < t1 - 1e-9:
            ratio = (t - t0) / (t1 - t0)
            gap = gap0 + ratio * (gap1 - gap0)
            x = STOP_LINE_X_M - gap - EGO_FRONT_M
            rows.append({"t": round(t, 3), "x": x, "speed": speed0, "light": light0})
            t += 0.1
    return rows


# Moving in, standing 2.5 m short through red and amber, off on green, across on green.
STOP_AND_GO = [
    (0.0, 100.0, 0.0, "green"),
    (0.5, 100.0, 5.0, "green"),
    (15.0, 2.5, 0.0, "red"),
    (18.2, 2.5, 0.0, "amber"),
    (19.8, 2.5, 0.0, "green"),
    (20.3, 2.5, 1.0, "green"),
    (22.0, -3.0, 4.0, "green"),
    (22.1, -3.5, 4.0, "green"),
]


def test_stopping_for_red_and_going_on_green_passes() -> None:
    result = score_run("red", _rows(STOP_AND_GO))

    assert result["success"], result["why"]
    assert result["stop_gap_m"] == pytest.approx(2.5)
    assert result["release_delay_s"] == pytest.approx(0.5, abs=0.11)
    assert result["light_at_crossing"] == "green"


def test_moving_off_on_red_and_crossing_fails() -> None:
    events = [
        (0.0, 100.0, 0.0, "green"),
        (0.5, 100.0, 5.0, "green"),
        (15.0, 1.7, 0.0, "red"),
        (16.2, 1.7, 1.0, "red"),
        (17.3, -1.0, 3.0, "red"),
        (17.4, -1.5, 3.0, "red"),
    ]

    result = score_run("red", _rows(events))

    assert not result["success"]
    assert "before green" in result["why"]
    assert "crossed the line on red" in result["why"]


def test_waiting_too_long_after_green_fails() -> None:
    events = [*STOP_AND_GO[:4], (19.8, 2.5, 0.0, "green"), (23.0, 2.5, 1.0, "green")]
    events += [(25.0, -3.0, 4.0, "green"), (25.1, -3.5, 4.0, "green")]

    result = score_run("red", _rows(events))

    assert not result["success"]
    assert "after green" in result["why"]


def test_the_red_start_must_stop_and_the_green_start_must_not() -> None:
    straight_through = [(0.0, 40.0, 0.0, "green"), (0.5, 40.0, 6.0, "green")]
    straight_through += [(7.0, -1.0, 8.0, "green"), (7.1, -1.8, 8.0, "green")]

    assert score_run("green", _rows(straight_through))["success"]
    assert "did not stop for red" in score_run("red", _rows(straight_through))["why"]
    assert "stopped at" in score_run("green", _rows(STOP_AND_GO))["why"]


def test_a_run_that_never_reaches_the_line_fails() -> None:
    result = score_run("amber", _rows([(0.0, 55.0, 0.0, "green"), (5.0, 30.0, 5.0, "amber")]))

    assert result["why"] == "never crossed the line"

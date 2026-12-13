"""The bend acceptance tool's pure parts: start-pose worlds and scoring."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest

from tools.bend_acceptance import (
    BODY_LIMIT_M,
    REPO_ROOT,
    STARTS,
    WORLDS,
    controller_command,
    run_status,
    score_folder,
    score_run,
    start_world,
    webots_binaries,
)


@pytest.mark.parametrize("world", WORLDS)
def test_a_start_pose_moves_only_the_ego(world: str) -> None:
    text = (REPO_ROOT / "worlds" / f"{world}.wbt").read_text(encoding="utf-8")

    moved = start_world(text, 0.3, 2.0)

    changed = [(a, b) for a, b in zip(text.splitlines(), moved.splitlines(), strict=True) if a != b]
    assert [a.split()[0] for a, _ in changed] == ["translation", "rotation"]


def test_sideways_is_to_the_ego_s_left_in_both_directions() -> None:
    """Forwards the ego faces +X, so left is +Y; driving back it faces -Y, so left is +X."""

    def pose(world: str) -> tuple[float, ...]:
        text = (REPO_ROOT / "worlds" / f"{world}.wbt").read_text(encoding="utf-8")
        block = start_world(text, 0.3, 2.0).split("DEF EGO BmwX5 {")[1]
        translation = block.split("translation ")[1].split("\n")[0].split()
        rotation = block.split("rotation ")[1].split("\n")[0].split()
        return (float(translation[0]), float(translation[1]), float(rotation[3]))

    assert pose("avnav_baseline") == pytest.approx((2.0, -1.45, math.radians(2.0)), abs=1e-4)
    assert pose("avnav_right_bend") == pytest.approx(
        (78.55, 70.0, -1.5708 + math.radians(2.0)), abs=1e-4
    )


def test_a_world_without_the_ego_is_refused() -> None:
    with pytest.raises(ValueError, match="DEF EGO"):
        start_world("WorldInfo {\n}\n", 0.3, 0.0)


def _forward_drive(*, offset_m: float = 0.0, end_y: float = 78.0, stop: bool = True) -> list:
    """Ticks along the forward route's lane centre, shifted ``offset_m`` to the ego's left."""
    points = [(x, -1.75 + offset_m) for x in range(2, 61)]
    radius = 21.75 - offset_m
    points += [
        (60.0 + radius * math.cos(math.radians(a)), 20.0 + radius * math.sin(math.radians(a)))
        for a in range(-89, 0)
    ]
    points += [(81.75 - offset_m, float(y)) for y in range(20, int(end_y) + 1)]
    rows = []
    for i, (x, y) in enumerate(points):
        last = i == len(points) - 1
        rows.append(
            {
                "t": i * 0.2,
                "t_s": f"{i * 0.2:.3f}",
                "x": x,
                "y": y,
                "speed_mps": "0.0" if last and stop else "5.0",
                "brake": "1.0" if last and stop else "0.0",
                "reason": "default_cruise",
                "steer_source": "lane_map",
            }
        )
    return rows


def test_a_drive_in_lane_through_the_bend_to_a_stop_succeeds() -> None:
    result = score_run("avnav_baseline", _forward_drive(offset_m=0.3))

    assert result["success"] is True
    assert result["bend_max_offset_m"] == pytest.approx(0.3, abs=0.01)
    assert result["past_road_end_m"] == pytest.approx(-2.0)


@pytest.mark.parametrize(
    ("drive", "why"),
    [
        ({"offset_m": BODY_LIMIT_M + 0.05}, "body over the lane line"),
        ({"end_y": 81.0}, "stopped past the road's end"),
        ({"stop": False}, "never stopped"),
    ],
)
def test_a_run_that_breaks_one_criterion_fails(drive: dict, why: str) -> None:
    assert score_run("avnav_baseline", _forward_drive(**drive))["success"] is False, why


def test_a_run_that_never_leaves_the_first_straight_fails() -> None:
    rows = [row for row in _forward_drive() if row["x"] < 50.0]
    rows[-1].update(speed_mps="0.0", brake="1.0")

    result = score_run("avnav_baseline", rows)

    assert result["passed_bend"] is False
    assert result["success"] is False


def _reversed_drive(*, offset_m: float = 0.0) -> list[dict]:
    """Ticks along the reversed route's lane centre, down the second straight and round."""
    points = [(78.25 + offset_m, float(y)) for y in range(70, 19, -1)]
    radius = 18.25 + offset_m
    points += [
        (60.0 + radius * math.cos(math.radians(a)), 20.0 + radius * math.sin(math.radians(a)))
        for a in range(-1, -90, -1)
    ]
    points += [(float(x), 1.75 + offset_m) for x in range(60, 47, -1)]
    rows = _forward_drive()[: len(points)]
    return [dict(row, x=x, y=y) for row, (x, y) in zip(rows, points, strict=True)] + [
        dict(rows[-1], x=points[-1][0], y=points[-1][1], speed_mps="0.0", brake="1.0")
    ]


def _write_run(
    folder: Path, world: str, tag: str, rows: list[dict], status: str | None = "ok"
) -> None:
    stem = folder / f"{world}__{tag}"
    Path(f"{stem}.log").write_text("", encoding="utf-8")
    if status is not None:
        Path(f"{stem}.status").write_text(status + "\n", encoding="utf-8")
    telemetry_fields = ["t_s", "speed_mps", "brake", "reason", "steer_source"]
    with open(f"{stem}_telemetry.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=telemetry_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with open(f"{stem}_gps.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["t_s", "x", "y"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_all(folder: Path, starts=STARTS, **statuses: str) -> None:
    """Write a successful run for every world and start, with chosen controller statuses."""
    for tag in starts:
        _write_run(folder, "avnav_baseline", tag, _forward_drive(), statuses.get(tag, "ok"))
        _write_run(folder, "avnav_right_bend", tag, _reversed_drive())


def test_a_reversed_drive_through_the_right_bend_succeeds() -> None:
    assert score_run("avnav_right_bend", _reversed_drive(offset_m=0.3))["success"] is True


@pytest.mark.parametrize(("failures", "verdict"), [(1, True), (2, False)])
def test_four_of_five_runs_in_a_direction_pass(
    tmp_path: Path, failures: int, verdict: bool
) -> None:
    _write_all(tmp_path)
    for tag in list(STARTS)[:failures]:
        _write_run(tmp_path, "avnav_baseline", tag, _forward_drive(end_y=81.0))

    results, passed = score_folder(tmp_path)

    assert len(results) == 10
    assert passed is verdict


def test_a_missing_run_fails_and_one_start_cannot_pass_the_protocol(tmp_path: Path) -> None:
    """Weiyi's case on #25: a quick check must not read as the 4-of-5 verdict."""
    _write_all(tmp_path, starts=("authored",))

    results, passed = score_folder(tmp_path)
    quick, quick_passed = score_folder(tmp_path, ("authored",))

    assert passed is False
    assert sum(r["end"].startswith("missing") for r in results) == 8
    assert (len(quick), quick_passed) == (2, True)


def test_a_quick_check_needs_every_run_to_succeed(tmp_path: Path) -> None:
    _write_all(tmp_path, starts=("authored", "left_0.3m"))
    _write_run(tmp_path, "avnav_baseline", "authored", _forward_drive(end_y=81.0))

    _, passed = score_folder(tmp_path, ("authored", "left_0.3m"))

    assert passed is False


@pytest.mark.parametrize("status", ["exited with code 1", "timed out after 600 s"])
def test_a_controller_that_failed_fails_the_run_despite_good_logs(
    tmp_path: Path, status: str
) -> None:
    """Old or partial logs beside a failed controller must not be scored as a success."""
    _write_all(tmp_path, authored=status, **{"left_0.3m": status})

    results, passed = score_folder(tmp_path)

    failed = [r for r in results if not r["success"]]
    assert [(r["world"], r["start"]) for r in failed] == [
        ("avnav_baseline", "authored"),
        ("avnav_baseline", "left_0.3m"),
    ]
    assert all(status in r["end"] for r in failed)
    assert passed is False


def test_a_clean_exit_with_both_logs_is_ok_and_a_non_zero_one_is_not(tmp_path: Path) -> None:
    _write_run(tmp_path, "avnav_baseline", "authored", _forward_drive())
    stem = tmp_path / "avnav_baseline__authored"

    assert run_status(0, stem, 70.0) == "ok"
    assert run_status(3, stem, 70.0) == "exited with code 3"


def test_a_clean_exit_without_the_gps_log_fails_with_how_far_the_run_got(tmp_path: Path) -> None:
    """Jiaxing's Windows runs on #28: Webots crashed, the controller still exited 0."""
    _write_all(tmp_path, starts=("authored",))
    stem = tmp_path / "avnav_baseline__authored"
    rows = [row for row in _forward_drive() if row["t"] <= 8.0]
    _write_run(tmp_path, "avnav_baseline", "authored", rows)
    Path(f"{stem}_gps.csv").unlink()

    status = run_status(0, stem, 70.0)
    Path(f"{stem}.status").write_text(status + "\n", encoding="utf-8")
    results, passed = score_folder(tmp_path, ("authored",))

    assert status == "ended at t = 8 s of 70 s without its GPS log: Webots closed or crashed"
    assert results[0]["end"].startswith(f"controller {status}")
    assert passed is False


def test_a_run_with_no_logs_at_all_says_so_without_a_time(tmp_path: Path) -> None:
    assert run_status(0, tmp_path / "avnav_baseline__authored", 70.0) == (
        "ended without its GPS log: Webots closed or crashed"
    )


@pytest.mark.parametrize(
    ("platform", "webots", "controller"),
    [
        ("darwin", "Contents/MacOS/webots", "Contents/MacOS/webots-controller"),
        ("win32", "msys64/mingw64/bin/webots.exe", "msys64/mingw64/bin/webots-controller.exe"),
        ("linux", "webots", "webots-controller"),
    ],
)
def test_the_webots_executables_are_found_under_webots_home(
    platform: str, webots: str, controller: str
) -> None:
    home = Path("/opt/webots")

    assert webots_binaries(home, platform) == (home / webots, home / controller)


def test_a_relative_out_folder_reaches_the_controller_as_absolute_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """webots-controller runs the script from tools/, so a relative --out sent the GPS log
    to tools/runs/... while run scored runs/... (Weiyi, #25)."""
    monkeypatch.chdir(tmp_path)
    stem = Path("runs/acceptance/cruise8/avnav_baseline__authored")

    command = controller_command(Path("webots-controller"), stem, 70.0, ["--demo-cruise-mps", "15"])

    gps = Path(command[command.index("--gps-out") + 1])
    telemetry = Path(command[command.index("--telemetry") + 1])
    expected = tmp_path.resolve() / "runs/acceptance/cruise8"
    assert gps == expected / "avnav_baseline__authored_gps.csv"
    assert telemetry == expected / "avnav_baseline__authored_telemetry.csv"
    assert command[-2:] == ["--demo-cruise-mps", "15"]


def test_alternate_port_reaches_the_extern_controller(tmp_path: Path) -> None:
    command = controller_command(Path("webots-controller"), tmp_path / "run", 70, [], port=22346)
    assert "--port=22346" in command[:3]

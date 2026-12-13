"""Closed-loop bend acceptance in Webots: the failure report's protocol as one command.

Drives the left bend (``avnav_baseline.wbt``) and the right bend
(``avnav_right_bend.wbt``) from five start poses each, with the live runner unchanged,
and reports whether at least four of the five runs pass in each direction::

    python tools/bend_acceptance.py run --out runs/acceptance

Run it before pushing a change that can move the car: perception, navigation, control,
the pipeline, the adapter, the runner or the worlds. It starts and closes Webots itself,
so close Webots first. Ten runs take about 15 minutes on an M3 MacBook.

How it works:

- ``worlds`` writes copies of the two worlds with only the ego's start pose changed: as
  authored, 0.3 m to the ego's left and right, and 2 degrees of yaw either way. A run
  from an unchanged start repeats exactly, so these poses are what makes five runs
  differ.
- ``drive`` is the extern controller of one run. It calls the live runner's ``main()``
  with the given options and its ``--telemetry``. After each command is produced it also
  reads the ego GPS through the adapter's evaluation-only methods into a separate log.
  Nothing from the GPS reaches the pipeline, as in ``tools/validate_ego_motion.py``.
- ``score`` joins each telemetry file to its GPS log by ``t_s`` and applies the
  criteria in :func:`score_run`.
- ``run`` does all three: it opens each world in Webots, drives it, closes Webots, and
  scores the result. Every ``run`` starts from an empty output folder, and records each
  controller's exit; a run that is missing, exits non-zero, ends without its GPS log or
  times out is a failure.
  It exits non-zero unless every direction passes. With ``--starts`` it is a quick
  check, which every run must pass and which never reports the acceptance verdict.

A run succeeds when all of these hold:

- the body stays in its 3.5 m lane: at most :data:`BODY_LIMIT_M` from the lane centre;
- the car drives through the bend to the straight after it;
- it spends at least :data:`MIN_IN_LANE_S` inside the lane;
- it ends in a controlled stop: speed under 0.1 m/s with full brake;
- on the forward route, whose road ends at y = :data:`ROAD_END_Y_M`, the rear axle stops
  on the road.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from avnav.core.evaluation.route import (  # noqa: E402
    LANE_OFFSET_M,
    REVERSED_WORLDS,
    lane_offset_for_world,
    segment_at,
)

WORLDS = ("avnav_baseline", "avnav_right_bend")
"""The left bend, driven forwards, and the right bend, the same corner driven backwards."""

STARTS = {
    "authored": (0.0, 0.0),
    "left_0.3m": (0.3, 0.0),
    "right_0.3m": (-0.3, 0.0),
    "yaw_left_2deg": (0.0, 2.0),
    "yaw_right_2deg": (0.0, -2.0),
}
"""Start-pose changes: metres to the ego's left, and degrees of yaw counter-clockwise."""

EGO_WIDTH_M = 2.0
"""The BMW X5's body width, rounded up."""

BODY_LIMIT_M = LANE_OFFSET_M - EGO_WIDTH_M / 2.0
"""Largest offset from the lane centre that keeps the whole body inside the lane."""

MIN_IN_LANE_S = 30.0
ROAD_END_Y_M = 80.0
"""Where the forward route's second straight ends (see :mod:`avnav.core.evaluation.route`)."""

PASS_RUNS = 4
"""Successful runs out of five that the protocol asks for in each direction."""

DEMO_RUNNER_ARGS = (
    "--lane-map",
    "avnav.core.navigation.local_lane_map:LocalLaneMap",
    "--ego-motion",
    "avnav.core.localisation.ego_motion:GyroOdometryEgoMotion",
    "--async-perception",
    "--no-windows",
    "--log-every",
    "100000",
)
"""The demonstration configuration. Options after ``--`` on the command line add to it."""

DEFAULT_WEBOTS_HOME = {
    "darwin": "/Applications/Webots.app",
    "win32": r"C:\Program Files\Webots",
    "linux": "/usr/local/webots",
}


# --- start-pose worlds -------------------------------------------------------------------

_EGO_POSE = re.compile(
    r"(DEF EGO BmwX5 \{\n  translation )(\S+) (\S+) (\S+)\n  rotation 0 0 1 (\S+)"
)


def start_world(text: str, lateral_m: float, yaw_deg: float) -> str:
    """Return a world's text with the ego moved sideways and turned, and nothing else.

    Raises:
        ValueError: If the world has no ``DEF EGO BmwX5`` turned about the vertical axis.
    """
    match = _EGO_POSE.search(text)
    if match is None:
        raise ValueError("no 'DEF EGO BmwX5' with a 'rotation 0 0 1 <angle>' in the world")
    x, y, z, yaw = (float(value) for value in match.group(2, 3, 4, 5))
    # The ego's left is its heading turned by +90 degrees.
    x += lateral_m * math.cos(yaw + math.pi / 2.0)
    y += lateral_m * math.sin(yaw + math.pi / 2.0)
    yaw += math.radians(yaw_deg)
    pose = f"{match.group(1)}{x:.4f} {y:.4f} {z:g}\n  rotation 0 0 1 {yaw:.5f}"
    return text[: match.start()] + pose + text[match.end() :]


def write_start_worlds(out: Path) -> list[Path]:
    """Write every world at every start pose into ``out``; return the paths."""
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for world in WORLDS:
        text = (REPO_ROOT / "worlds" / f"{world}.wbt").read_text(encoding="utf-8")
        for tag, (lateral_m, yaw_deg) in STARTS.items():
            path = out / f"{world}__{tag}.wbt"
            path.write_text(start_world(text, lateral_m, yaw_deg), encoding="utf-8")
            paths.append(path)
    return paths


# --- scoring -------------------------------------------------------------------------------


def _exit_segment(world: str) -> str:
    return "first_straight" if f"{world}.wbt" in REVERSED_WORLDS else "second_straight"


def score_run(world: str, rows: list[dict]) -> dict:
    """Score one run from its telemetry rows joined to GPS ``x`` and ``y`` (floats).

    Args:
        world: World name without ``.wbt``, which chooses the route direction.
        rows: One dict per control tick with the runner's telemetry columns plus ``x``
            and ``y`` from the evaluation-only GPS log.

    Returns:
        The run's numbers, and ``success`` against the criteria in the module docstring.
    """
    for row in rows:
        row["offset"] = lane_offset_for_world(row["x"], row["y"], f"{world}.wbt")
        row["segment"] = segment_at(row["x"], row["y"])
    segments = [row["segment"] for row in rows]
    first_bend = segments.index("bend") if "bend" in segments else None
    passed_bend = first_bend is not None and _exit_segment(world) in segments[first_bend:]
    bend = [row for row in rows if row["segment"] == "bend"]
    tick_s = (rows[-1]["t"] - rows[0]["t"]) / max(1, len(rows) - 1)
    in_lane_s = tick_s * sum(abs(row["offset"]) <= BODY_LIMIT_M for row in rows)
    max_offset = max(abs(row["offset"]) for row in rows)
    last = rows[-1]
    stopped = float(last["speed_mps"]) < 0.1 and float(last["brake"]) >= 0.99
    forward = f"{world}.wbt" not in REVERSED_WORLDS
    past_end = last["y"] - ROAD_END_Y_M if forward else None
    result = {
        "max_offset_m": round(max_offset, 3),
        "bend_max_offset_m": round(max(abs(r["offset"]) for r in bend), 3) if bend else None,
        "bend_rms_offset_m": round(math.sqrt(sum(r["offset"] ** 2 for r in bend) / len(bend)), 3)
        if bend
        else None,
        "bend_min_speed_mps": round(min(float(r["speed_mps"]) for r in bend), 1) if bend else None,
        "bend_steer_sources": dict(Counter(r.get("steer_source") or "-" for r in bend)),
        "passed_bend": passed_bend,
        "in_lane_s": round(in_lane_s, 1),
        "stopped": stopped,
        "past_road_end_m": round(past_end, 2) if past_end is not None else None,
        "end": f"{last['segment']} at ({last['x']:.1f}, {last['y']:.1f}), "
        f"reason {last.get('reason')}",
    }
    result["success"] = (
        passed_bend
        and max_offset <= BODY_LIMIT_M
        and in_lane_s >= MIN_IN_LANE_S
        and stopped
        and (past_end is None or past_end <= 0.0)
    )
    return result


def load_run(telemetry: Path, gps: Path) -> list[dict]:
    """Join a run's telemetry to its GPS log on ``t_s``."""
    with telemetry.open(newline="", encoding="utf-8") as handle:
        by_time = {row["t_s"]: row for row in csv.DictReader(handle)}
    rows = []
    with gps.open(newline="", encoding="utf-8") as handle:
        for fix in csv.DictReader(handle):
            row = by_time.get(fix["t_s"])
            if row is not None:
                rows.append(
                    {**row, "t": float(fix["t_s"]), "x": float(fix["x"]), "y": float(fix["y"])}
                )
    if not rows:
        raise ValueError(f"no tick of {telemetry.name} has a GPS fix in {gps.name}")
    return rows


def _read_status(stem: Path) -> str | None:
    """The controller's outcome for one run, as ``run`` recorded it; ``None`` if absent."""
    path = Path(f"{stem}.status")
    return path.read_text(encoding="utf-8").strip() if path.exists() else None


def score_folder(folder: Path, starts: Sequence[str] = tuple(STARTS)) -> tuple[list[dict], bool]:
    """Score the expected runs in a folder written by ``run``; return the rows and verdict.

    Every world is expected at every start in ``starts``. A run is a failure, never
    skipped, when it is missing, when its controller did not exit cleanly (the ``.status``
    file ``run`` writes), or when its logs cannot be scored. With all five starts the
    verdict is the protocol's: at least :data:`PASS_RUNS` successes in each direction.
    With fewer, a quick check, every run must succeed, and :func:`print_report` says
    that this is not the acceptance verdict.
    """
    results = []
    for world in WORLDS:
        for tag in starts:
            stem = folder / f"{world}__{tag}"
            status = _read_status(stem)
            if status is None:
                result = {"success": False, "end": "missing: no record of this run"}
            elif status != "ok":
                result = {"success": False, "end": f"controller {status}, see {stem.name}.log"}
            else:
                try:
                    rows = load_run(Path(f"{stem}_telemetry.csv"), Path(f"{stem}_gps.csv"))
                    result = score_run(world, rows)
                except (FileNotFoundError, ValueError) as error:
                    result = {"success": False, "end": f"not scored: {error}"}
            results.append({"world": world, "start": tag, **result})
    needed = PASS_RUNS if set(starts) == set(STARTS) else len(starts)
    passed = all(
        sum(r["success"] for r in results if r["world"] == world) >= needed for world in WORLDS
    )
    return results, passed


def print_report(
    folder: Path, results: list[dict], passed: bool, starts: Sequence[str] = tuple(STARTS)
) -> None:
    print(f"\n== {folder}")
    for world in WORLDS:
        runs = [r for r in results if r["world"] == world]
        print(f"{world}: {sum(r['success'] for r in runs)}/{len(runs)} succeed")
        for r in runs:
            print(
                f"  {'PASS' if r['success'] else 'FAIL'} {r['start']:15s} "
                f"bend max/RMS {r.get('bend_max_offset_m')}/{r.get('bend_rms_offset_m')} m, "
                f"run max {r.get('max_offset_m')} m, through bend {r.get('passed_bend')}, "
                f"stopped {r.get('stopped')}, past road end {r.get('past_road_end_m')} m; "
                f"{r['end']}"
            )
    if set(starts) == set(STARTS):
        verdict = "PASS" if passed else "FAIL"
        print(f"verdict: {verdict} (needs {PASS_RUNS} of 5 in each direction)")
    else:
        outcome = "every run succeeded" if passed else "FAIL"
        print(
            f"quick check: {outcome} ({len(starts)} of 5 starts per direction). "
            "This is not the acceptance verdict: run all five starts before pushing."
        )


def write_summary(path: Path, results: list[dict]) -> None:
    fields = [
        "world",
        "start",
        "success",
        "max_offset_m",
        "bend_max_offset_m",
        "bend_rms_offset_m",
        "bend_min_speed_mps",
        "passed_bend",
        "in_lane_s",
        "stopped",
        "past_road_end_m",
        "end",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


# --- one run: the extern controller -----------------------------------------------------------


class _RunOver(Exception):
    """Raised from the control loop once the run has lasted long enough."""


def drive(seconds: float, gps_out: Path, runner_args: list[str]) -> None:
    """Run the live runner for ``seconds`` of simulated time, logging the GPS beside it."""
    import tools.run_webots_pipeline as runner
    from avnav.adapters.webots_adapter import WebotsAdapter

    fixes: list[dict] = []

    class _ScoredAdapter(WebotsAdapter):
        def connect(self) -> None:
            super().connect()
            self.enable_ground_truth()

        def run(self, process) -> None:
            def scored(frame):
                if frame.timestamp > seconds:
                    raise _RunOver
                command = process(frame)
                position = self.ground_truth_position()  # evaluation only, after the command
                if position is not None:
                    fixes.append(
                        {"t_s": f"{frame.timestamp:.3f}", "x": position[0], "y": position[1]}
                    )
                return command

            super().run(scored)

    # The runner builds its own adapter; this one adds the GPS log and the time limit.
    runner.WebotsAdapter = _ScoredAdapter
    sys.argv = ["run_webots_pipeline.py", *runner_args]
    try:
        runner.main()
    except _RunOver:
        pass
    finally:
        with gps_out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["t_s", "x", "y"])
            writer.writeheader()
            writer.writerows(fixes)


# --- the whole protocol ---------------------------------------------------------------------


def webots_binaries(home: Path, platform: str = sys.platform) -> tuple[Path, Path]:
    """Return the Webots and ``webots-controller`` executables under ``WEBOTS_HOME``."""
    if platform == "darwin":
        base = home / "Contents" / "MacOS"
        return base / "webots", base / "webots-controller"
    if platform == "win32":
        base = home / "msys64" / "mingw64" / "bin"
        return base / "webots.exe", base / "webots-controller.exe"
    return home / "webots", home / "webots-controller"


def _last_time(telemetry: Path) -> float | None:
    """The last ``t_s`` in a telemetry log, or ``None`` when it is missing or empty."""
    if not telemetry.exists():
        return None
    with telemetry.open(newline="", encoding="utf-8") as handle:
        times = [row["t_s"] for row in csv.DictReader(handle)]
    return float(times[-1]) if times else None


def run_status(returncode: int, stem: Path, seconds: float) -> str:
    """One run's outcome as ``run`` records it in its ``.status`` file: ``"ok"`` or why not.

    When Webots closes or crashes under it, the controller exits with code 0 and without
    writing its GPS log. On Windows that read as ten "not scored: No such file" lines
    instead of a crash (Jiaxing, #28), so a clean exit without the GPS log fails too, with
    how far the run got.
    """
    if returncode != 0:
        return f"exited with code {returncode}"
    if not Path(f"{stem}_gps.csv").exists():
        reached = _last_time(Path(f"{stem}_telemetry.csv"))
        at = "" if reached is None else f" at t = {reached:g} s of {seconds:g} s"
        return f"ended{at} without its GPS log: Webots closed or crashed"
    return "ok"


def _close_webots(process: subprocess.Popen) -> None:
    if sys.platform == "darwin":
        # A killed app makes macOS offer to reopen its windows next time, and that dialog
        # blocks the next launch; quitting it the normal way does not.
        # In --batch mode Webots answers the quit with "user cancelled" (-128) yet exits.
        subprocess.run(
            ["osascript", "-e", 'tell application "Webots" to quit'],
            check=False,
            capture_output=True,
        )
    else:
        process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def controller_command(
    controller: Path,
    stem: Path,
    seconds: float,
    runner_args: Sequence[str],
    port: int = 1234,
    *,
    show: bool = False,
) -> list[str]:
    """The extern controller's command line for one run, with every path absolute.

    ``webots-controller`` starts the script from its own folder, ``tools/``. A relative
    path would land there rather than where ``run`` writes and scores. ``show`` keeps the
    OpenCV display windows and adds the noisy GPS fix the minimap needs.
    """
    stem = stem.resolve()
    base_args = (
        tuple(arg for arg in DEMO_RUNNER_ARGS if arg != "--no-windows")
        if show
        else DEMO_RUNNER_ARGS
    )
    display_args = ("--gps-hz", "5") if show else ()
    return [
        str(controller),
        f"--port={port}",
        "--robot-name=vehicle",
        str(Path(__file__).resolve()),
        "drive",
        "--seconds",
        f"{seconds:g}",
        "--gps-out",
        f"{stem}_gps.csv",
        "--",
        *base_args,
        *display_args,
        "--telemetry",
        f"{stem}_telemetry.csv",
        *runner_args,
    ]


def run_protocol(args: argparse.Namespace) -> bool:
    home = Path(
        args.webots_home
        or os.environ.get("WEBOTS_HOME")
        or DEFAULT_WEBOTS_HOME.get(sys.platform, "/usr/local/webots")
    )
    webots, controller = webots_binaries(home)
    for binary in (webots, controller):
        if not binary.exists():
            raise SystemExit(f"{binary} not found: set WEBOTS_HOME or --webots-home")
    env = dict(os.environ)
    env["WEBOTS_HOME"] = str(home)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")])
    # webots-controller starts the Python it finds first on PATH: make it this one.
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")])

    # Resolved once, before anything is created, against the caller's working directory.
    out = args.out.expanduser().resolve()
    worlds = write_start_worlds(out / "worlds")
    starts = tuple(tag for tag in STARTS if tag in (args.starts or STARTS))
    passed = True
    for cruise in args.cruise:
        folder = out / f"cruise{cruise:g}"
        # Fresh outputs: a file left by an earlier run must never be scored as this one.
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        cruise_args = [] if cruise == 8 else ["--demo-cruise-mps", f"{cruise:g}"]
        for world in worlds:
            name, tag = world.stem.split("__")
            if tag not in starts:
                continue
            stem = folder / f"{name}__{tag}"
            print(f"{time.strftime('%H:%M:%S')} {stem.name} at {cruise:g} m/s", flush=True)
            mode = "--mode=fast" if args.fast else "--mode=realtime"
            webots_process = subprocess.Popen(
                [str(webots), f"--port={args.port}", "--batch", mode, str(world)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            status = "ok"
            try:
                with open(f"{stem}.log", "w", encoding="utf-8") as log:
                    completed = subprocess.run(
                        controller_command(
                            controller,
                            stem,
                            args.seconds,
                            [*cruise_args, *args.runner_args],
                            args.port,
                        ),
                        cwd=REPO_ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=args.timeout,
                        check=False,
                    )
                status = run_status(completed.returncode, stem, args.seconds)
            except subprocess.TimeoutExpired:
                status = f"timed out after {args.timeout:g} s"
            finally:
                _close_webots(webots_process)
            # score_folder() fails any run whose status is not "ok", whatever it logged.
            Path(f"{stem}.status").write_text(status + "\n", encoding="utf-8")
            if status != "ok":
                print(f"  {stem.name}: {status}, see {stem}.log", flush=True)
        results, folder_passed = score_folder(folder, starts)
        write_summary(folder / "summary.csv", results)
        print_report(folder, results, folder_passed, starts)
        passed &= folder_passed
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="open, drive and score every world and start pose")
    run.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "acceptance")
    run.add_argument(
        "--cruise",
        type=float,
        nargs="+",
        default=[8.0],
        help="cruise speeds in m/s; 8 is the runner's default (default: 8)",
    )
    run.add_argument(
        "--starts",
        nargs="+",
        choices=sorted(STARTS),
        help="only these start poses, for a quick check (default: all five)",
    )
    run.add_argument("--seconds", type=float, default=70.0)
    run.add_argument("--timeout", type=float, default=600.0, help="seconds per run")
    run.add_argument("--webots-home", help="default: $WEBOTS_HOME, else the usual install path")
    run.add_argument("--fast", action="store_true", help="run Webots in fast mode")
    run.add_argument("--port", type=int, default=1234, help="Webots and extern-controller port")
    run.add_argument(
        "runner_args",
        nargs=argparse.REMAINDER,
        help="after '--': more options for the runner, e.g. -- --controller ...",
    )

    worlds = commands.add_parser("worlds", help="only write the start-pose worlds")
    worlds.add_argument("--out", type=Path, required=True)

    drive_cmd = commands.add_parser("drive", help="one run, as the extern controller")
    drive_cmd.add_argument("--seconds", type=float, required=True)
    drive_cmd.add_argument("--gps-out", type=Path, required=True)
    drive_cmd.add_argument("runner_args", nargs=argparse.REMAINDER)

    score = commands.add_parser("score", help="score a folder written by 'run'")
    score.add_argument("folder", type=Path)
    score.add_argument(
        "--starts",
        nargs="+",
        choices=sorted(STARTS),
        help="score a quick check of only these starts (default: all five)",
    )

    args = parser.parse_args()
    if args.command == "run" and not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if getattr(args, "runner_args", None) and args.runner_args[0] == "--":
        args.runner_args = args.runner_args[1:]
    if args.command == "run":
        sys.exit(0 if run_protocol(args) else 1)
    if args.command == "worlds":
        for path in write_start_worlds(args.out):
            print(path)
    elif args.command == "drive":
        drive(args.seconds, args.gps_out, args.runner_args)
    elif args.command == "score":
        starts = tuple(tag for tag in STARTS if tag in (args.starts or STARTS))
        results, passed = score_folder(args.folder, starts)
        print_report(args.folder, results, passed, starts)
        sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()

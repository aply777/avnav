"""Closed-loop red-light acceptance in Webots: stop for red, go on green (#62, #82).

Drives ``avnav_traffic_light.wbt`` with the red-light rule from three starts, chosen so
that the car reaches the stop line while the light is red, amber and green, and checks
that it never crosses the line on red::

    python tools/red_light_acceptance.py run --out runs/red_light_acceptance

It needs the red-light wiring of #82 (the runner's ``--traffic-light-classifier-weights``
and ``--red-light-rule``) and the two checkpoints in ``models/``. It starts and closes
Webots itself, so close Webots first. Three runs take about two minutes with ``--fast``.

How it works:
- ``run`` writes the world once per start, with only the ego moved along its lane, so
  that its front is :data:`STARTS` metres before the stop line. The light's controller
  runs its fixed cycle from the start of every run, so the start alone sets the colour
  the car meets: green 8.32 s, amber 1.56 s, red 8.32 s, amber 1.56 s (the world's
  header).
- ``drive`` is one run's extern controller. It runs the live runner with
  :data:`RED_LIGHT_ARGS` and, after each command, reads the ego GPS and the light's
  ``state`` field through the supervisor into a separate log. That is ground truth for
  scoring only; the pipeline reads the light from the camera.
- ``score`` joins each telemetry file to its log by ``t_s`` and applies
  :func:`score_run`. ``run`` drives, closes Webots and scores; it exits non-zero unless
  every start succeeds.

A run succeeds when all of these hold:
- the front crosses the stop line within the run, and the light is not red at the tick
  it does;
- if the car stops before the line, it stops with its front before the line, does not
  move off before the light turns green, and moves off within :data:`RELEASE_LIMIT_S`
  of it turning green;
- the ``red`` start stops, and the ``green`` start does not.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.bend_acceptance import (  # noqa: E402
    DEFAULT_WEBOTS_HOME,
    DEMO_RUNNER_ARGS,
    _close_webots,
    webots_binaries,
)
from tools.city_acceptance import EGO_FRONT_M  # noqa: E402

WORLD = "avnav_traffic_light"

STOP_LINE_X_M = 106.0
"""The stop line's near edge, where a car must stop with its front (the world's header)."""

STARTS = {"red": 100.0, "amber": 55.0, "green": 40.0}
"""Metres from the front to the stop line at the start, by the colour the car meets
there. ``red`` is the world as authored."""

EXPECT_STOP = {"red": True, "amber": None, "green": False}
"""Whether the car must stop before the line: ``None`` when either is right. The rule acts
on red only, and a car that meets the change to red too close to stop may go on."""

SECONDS = 32.0
"""Simulated time per run: past the red start's release on the next green."""

RELEASE_LIMIT_S = 2.0
"""Longest wait from the light turning green to the car moving off: two confirming green
frames at 5 Hz, plus perception latency and the controller's start."""

STOPPED_MPS = 0.1
MOVING_MPS = 0.3

RED_LIGHT_ARGS = (
    "--detector",
    "avnav.core.perception.yolo_detector:YoloDetector",
    "--detector-weights",
    str(REPO_ROOT / "models" / "avnav_det_v3b_y26s_640.pt"),
    "--traffic-light-classifier-weights",
    str(REPO_ROOT / "models" / "avnav_traffic_light_colour_epoch5.pt"),
    "--red-light-rule",
    "avnav.core.navigation.red_light_rule_state:RedLightRuleState",
)
"""What the run adds to the demonstration configuration: YOLO26, Member C's colour
classifier and red-light rule. Options after ``--`` on the command line add to these."""

LIGHT_NAMES = {"orange": "amber"}
"""Webots calls the amber lamp ``orange``."""

RUN_FOLDER = "red_light_route"


# --- start worlds -----------------------------------------------------------------------------

_EGO_X = re.compile(r"(DEF EGO BmwX5 \{\n  translation )(\S+)( \S+ \S+\n)")


def start_world(text: str, front_to_line_m: float) -> str:
    """Return the world with the ego moved along +x so its front is that far from the line.

    Raises:
        ValueError: If the world has no ``DEF EGO BmwX5`` with a translation.
    """
    match = _EGO_X.search(text)
    if match is None:
        raise ValueError("no 'DEF EGO BmwX5' with a translation in the world")
    x = STOP_LINE_X_M - EGO_FRONT_M - front_to_line_m
    return text[: match.start()] + f"{match.group(1)}{x:.4f}{match.group(3)}" + text[match.end() :]


def write_start_worlds(out: Path) -> list[Path]:
    """Write the world at every start into ``out``; return the paths."""
    out.mkdir(parents=True, exist_ok=True)
    text = (REPO_ROOT / "worlds" / f"{WORLD}.wbt").read_text(encoding="utf-8")
    paths = []
    for tag, distance in STARTS.items():
        path = out / f"{WORLD}__{tag}.wbt"
        path.write_text(start_world(text, distance), encoding="utf-8")
        paths.append(path)
    return paths


# --- scoring ----------------------------------------------------------------------------------


def load_run(telemetry: Path, truth: Path) -> list[dict]:
    """Join a run's telemetry to its ground-truth log on ``t_s``, keeping the light."""
    with telemetry.open(newline="", encoding="utf-8") as handle:
        by_time = {row["t_s"]: row for row in csv.DictReader(handle)}
    rows = []
    with truth.open(newline="", encoding="utf-8") as handle:
        for fix in csv.DictReader(handle):
            row = by_time.get(fix["t_s"])
            if row is not None:
                light = fix["light"]
                rows.append(
                    {
                        "t": float(fix["t_s"]),
                        "x": float(fix["x"]),
                        "speed": float(row["speed_mps"]),
                        "light": LIGHT_NAMES.get(light, light),
                        "rule": row.get("red_light_rule", ""),
                    }
                )
    if not rows:
        raise ValueError(f"no tick of {telemetry.name} has a fix in {truth.name}")
    return rows


def score_run(tag: str, rows: Sequence[dict]) -> dict:
    """Score one run from its joined rows: ``t``, ``x`` (rear axle), ``speed``, ``light``.

    Returns:
        The run's numbers, ``success``, and ``why`` when it failed.
    """
    rows = sorted(rows, key=lambda row: row["t"])
    crossing = next((r for r in rows if r["x"] + EGO_FRONT_M >= STOP_LINE_X_M), None)
    before = [r for r in rows if crossing is None or r["t"] < crossing["t"]]
    moved = [r for r in before if r["speed"] >= MOVING_MPS]
    hold = next(
        (r for r in before if moved and r["t"] > moved[0]["t"] and r["speed"] < STOPPED_MPS),
        None,
    )
    result = {
        "start": tag,
        "front_to_line_m": STARTS.get(tag),
        "crossed_s": None if crossing is None else crossing["t"],
        "light_at_crossing": None if crossing is None else crossing["light"],
        "stopped": hold is not None,
        "stop_s": None if hold is None else hold["t"],
        "stop_gap_m": None,
        "green_s": None,
        "moved_off_s": None,
        "release_delay_s": None,
    }
    why = []
    if hold is not None:
        held = [r for r in before if r["t"] >= hold["t"]]
        off = next((r for r in held if r["speed"] >= MOVING_MPS), None)
        standing = [r for r in held if off is None or r["t"] < off["t"]]
        result["stop_gap_m"] = STOP_LINE_X_M - max(r["x"] for r in standing) - EGO_FRONT_M
        green = next((r for r in held if r["light"] == "green"), None)
        result["moved_off_s"] = None if off is None else off["t"]
        result["green_s"] = None if green is None else green["t"]
        if off is not None and green is not None:
            result["release_delay_s"] = off["t"] - green["t"]
        if result["stop_gap_m"] < 0.0:
            why.append("stopped past the line")
        if off is not None and (green is None or off["t"] < green["t"]):
            why.append(f"moved off at {off['t']:.2f} s on {off['light']}, before green")
        elif green is not None and (off is None or off["t"] - green["t"] > RELEASE_LIMIT_S):
            why.append(f"still stopped {RELEASE_LIMIT_S:g} s after green at {green['t']:.2f} s")
    if crossing is None:
        why.append("never crossed the line")
    elif crossing["light"] == "red":
        why.append(f"crossed the line on red at {crossing['t']:.2f} s")
    expected = EXPECT_STOP.get(tag)
    if expected is True and hold is None:
        why.append("did not stop for red")
    if expected is False and hold is not None:
        why.append(f"stopped at {hold['t']:.2f} s on {hold['light']}")
    result["success"] = not why
    result["why"] = "; ".join(why)
    return result


def describe(result: dict) -> str:
    """One run's line in the report."""
    verdict = "PASS" if result["success"] else "FAIL"
    text = f"  {verdict} {result['start']:<6} start {result['front_to_line_m']:g} m: "
    if result["stopped"]:
        gap = result["stop_gap_m"]
        text += f"stopped at {result['stop_s']:.2f} s, front {gap:.2f} m before the line"
        if result["green_s"] is not None:
            text += f"; green at {result['green_s']:.2f} s"
        if result["moved_off_s"] is not None:
            text += f", moving at {result['moved_off_s']:.2f} s"
        if result["release_delay_s"] is not None:
            text += f" ({result['release_delay_s']:+.2f} s)"
        text += "; "
    else:
        text += "no stop; "
    if result["crossed_s"] is None:
        text += "never crossed"
    else:
        text += f"crossed at {result['crossed_s']:.2f} s on {result['light_at_crossing']}"
    if not result["success"]:
        text += f" [{result['why']}]"
    return text


def score_folder(folder: Path, starts: Sequence[str] = tuple(STARTS)) -> tuple[list[dict], bool]:
    """Score every start in a folder ``run`` wrote; a missing or broken run fails."""
    results = []
    for tag in starts:
        stem = folder / f"{WORLD}__{tag}"
        status_file = Path(f"{stem}.status")
        status = status_file.read_text(encoding="utf-8").strip() if status_file.exists() else None
        try:
            if status not in (None, "ok"):
                raise ValueError(status)
            rows = load_run(Path(f"{stem}_telemetry.csv"), Path(f"{stem}_truth.csv"))
            result = score_run(tag, rows)
        except (OSError, ValueError, KeyError) as error:
            result = {"start": tag, "front_to_line_m": STARTS.get(tag), "success": False}
            result["why"] = f"not scored: {error}"
        results.append(result)
    return results, all(result["success"] for result in results)


def print_report(folder: Path, results: Sequence[dict], passed: bool) -> None:
    print(f"== {folder}")
    for result in results:
        if "crossed_s" in result:
            print(describe(result))
        else:
            print(f"  FAIL {result['start']:<6} {result['why']}")
    print(f"verdict: {'PASS' if passed else 'FAIL'} (needs every start)")


# --- one run: the extern controller ---------------------------------------------------------


class _RunOver(Exception):
    """Raised from the control loop once the run has lasted long enough."""


def drive(seconds: float, truth_out: Path, runner_args: list[str]) -> None:
    """Run the live runner for ``seconds``, logging the GPS and the light's state beside it."""
    import tools.run_webots_pipeline as runner
    from avnav.adapters.webots_adapter import WebotsAdapter

    fixes: list[dict] = []

    class _ScoredAdapter(WebotsAdapter):
        def connect(self) -> None:
            super().connect()
            self.enable_ground_truth()
            # The ego is a supervisor in this world only so that this log can read the
            # light (the world's header). Evaluation only, after each command.
            light = self._robot.getFromDef("TRAFFIC_LIGHT")
            if light is None:
                raise RuntimeError("the world has no DEF TRAFFIC_LIGHT")
            self._light_state = light.getField("state")

        def run(self, process) -> None:
            def scored(frame):
                if frame.timestamp > seconds:
                    raise _RunOver
                command = process(frame)
                position = self.ground_truth_position()
                if position is not None:
                    fixes.append(
                        {
                            "t_s": f"{frame.timestamp:.3f}",
                            "x": position[0],
                            "y": position[1],
                            "light": self._light_state.getSFString(),
                        }
                    )
                return command

            super().run(scored)

    runner.WebotsAdapter = _ScoredAdapter
    sys.argv = ["run_webots_pipeline.py", *runner_args]
    try:
        runner.main()
    except _RunOver:
        pass
    finally:
        with truth_out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["t_s", "x", "y", "light"])
            writer.writeheader()
            writer.writerows(fixes)


def run_status(returncode: int, stem: Path) -> str:
    """One run's outcome, ``"ok"`` or why not. A controller that exits cleanly without its
    ground-truth log lost Webots under it, as in ``bend_acceptance.run_status``."""
    if returncode != 0:
        return f"exited with code {returncode}"
    if not Path(f"{stem}_truth.csv").exists():
        return "ended without its ground-truth log: Webots closed or crashed"
    return "ok"


def controller_command(
    controller: Path, stem: Path, seconds: float, runner_args: Sequence[str], port: int
) -> list[str]:
    """The extern controller's command line for one run, with every path absolute."""
    stem = stem.resolve()
    return [
        str(controller),
        f"--port={port}",
        "--robot-name=vehicle",
        str(Path(__file__).resolve()),
        "drive",
        "--seconds",
        f"{seconds:g}",
        "--truth-out",
        f"{stem}_truth.csv",
        "--",
        *DEMO_RUNNER_ARGS,
        *RED_LIGHT_ARGS,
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

    out = args.out.expanduser().resolve()
    worlds = write_start_worlds(out / "worlds")
    folder = out / RUN_FOLDER
    # Fresh outputs: a file left by an earlier run must never be scored as this one.
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    starts = tuple(tag for tag in STARTS if tag in (args.starts or STARTS))
    for world in worlds:
        tag = world.stem.split("__")[1]
        if tag not in starts:
            continue
        stem = folder / world.stem
        print(f"{time.strftime('%H:%M:%S')} {stem.name}", flush=True)
        mode = "--mode=fast" if args.fast else "--mode=realtime"
        webots_process = subprocess.Popen(
            [str(webots), f"--port={args.port}", "--batch", mode, str(world)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            with open(f"{stem}.log", "w", encoding="utf-8") as log:
                completed = subprocess.run(
                    controller_command(controller, stem, args.seconds, args.runner_args, args.port),
                    cwd=REPO_ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                    check=False,
                )
            status = run_status(completed.returncode, stem)
        except subprocess.TimeoutExpired:
            status = f"timed out after {args.timeout:g} s"
        finally:
            _close_webots(webots_process)
        Path(f"{stem}.status").write_text(status + "\n", encoding="utf-8")
        if status != "ok":
            print(f"  {stem.name}: {status}, see {stem}.log", flush=True)
    results, passed = score_folder(folder, starts)
    print_report(folder, results, passed)
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="open, drive and score every start")
    run.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "red_light_acceptance")
    run.add_argument(
        "--starts", nargs="+", choices=list(STARTS), help="only these starts (default: all)"
    )
    run.add_argument("--seconds", type=float, default=SECONDS, help="simulated time per run")
    run.add_argument("--timeout", type=float, default=600.0, help="seconds per run")
    run.add_argument("--webots-home", help="default: $WEBOTS_HOME, else the usual install path")
    run.add_argument("--fast", action="store_true", help="run Webots in fast mode")
    run.add_argument("--port", type=int, default=1234, help="Webots and extern-controller port")
    run.add_argument(
        "runner_args", nargs=argparse.REMAINDER, help="after '--': more options for the runner"
    )

    score = commands.add_parser("score", help="score a folder 'run' wrote")
    score.add_argument("folder", type=Path)
    score.add_argument("--starts", nargs="+", choices=list(STARTS))

    drive_cmd = commands.add_parser("drive", help="one run's extern controller (used by run)")
    drive_cmd.add_argument("--seconds", type=float, required=True)
    drive_cmd.add_argument("--truth-out", type=Path, required=True)
    drive_cmd.add_argument("runner_args", nargs=argparse.REMAINDER)

    args = parser.parse_args()
    if getattr(args, "runner_args", None) and args.runner_args[0] == "--":
        args.runner_args = args.runner_args[1:]
    if args.command == "run":
        if not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535")
        sys.exit(0 if run_protocol(args) else 1)
    if args.command == "score":
        results, passed = score_folder(args.folder, tuple(args.starts or STARTS))
        print_report(args.folder, results, passed)
        sys.exit(0 if passed else 1)
    drive(args.seconds, args.truth_out, args.runner_args or [])


if __name__ == "__main__":
    main()

"""Generate isolated Webots worlds for numeric speed-limit data collection.

The checked-in baseline and cluttered worlds use Webots' default speed-limit panel.
This tool copies selected worlds into the ignored ``data/`` directory and replaces
only that panel with an explicit 45, 55, or 65 km/h texture.  Each generated copy keeps
the source filename so the existing route-ground-truth code and dataset recorder
continue to recognise its road geometry.  ``--held-out-test`` uses the two scenes that
are excluded from the numeric classifier's development data and labels their provenance
accordingly.

Where the sign stands depends on which way the world's ego drives the route
(:data:`avnav.core.evaluation.route.REVERSED_WORLDS`). In a forward world it stands on the
first straight at ``--sign-x``, 3.75 m right of the ego lane, facing the ego, as the
checked-in sign does. A reversed world (``avnav_right_bend.wbt``) drives the route
backwards: that position would put the sign across the road, on the ego's left, facing
away. There it stands on the second straight instead, at ``--reversed-sign-y``, 3.75 m
right of the reversed lane and facing the approaching ego, so the car drives up to and
past it before the bend.

Example::

    python -m tools.prepare_sign_recording_worlds \
        --output data/sign_recording_worlds --speed 55 --speed 65 --sign-x 35

Open a generated ``.wbt`` file in Webots and record it with
``tools/record_dataset.py``. Generated worlds and their recordings should not be
committed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from avnav.core.evaluation.route import REVERSED_WORLDS

SUPPORTED_SPEED_LIMITS = frozenset({45, 55, 65})
DEFAULT_SIGN_X_M = 20.0
REVERSED_SIGN_X_M = 74.5
"""The reversed lane's right shoulder on the second straight.

The reversed ego drives -Y in the lane centred on x = 78.25; its right is -X, and 3.75 m
to that side, as the forward sign stands 3.75 m right of the forward lane (y = -1.75).
"""
DEFAULT_REVERSED_SIGN_Y_M = 30.0
"""40 m ahead of the reversed ego's start (y = 70) and 10 m before the bend (y = 20)."""
REVERSED_SIGN_Y_RANGE_M = (20.0, 70.0)
"""Where a reversed sign can stand: on the second straight, ahead of the ego's start."""
DEFAULT_DEVELOPMENT_SOURCE_WORLDS = (
    Path("worlds/avnav_baseline.wbt"),
    Path("worlds/avnav_cluttered.wbt"),
)
DEFAULT_HELD_OUT_SOURCE_WORLDS = (
    Path("worlds/avnav_lead_vehicle.wbt"),
    Path("worlds/avnav_right_bend.wbt"),
)
SPEED_LIMIT_PROTO = (
    'EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/'
    'projects/objects/traffic/protos/SpeedLimitSign.proto"'
)
PANEL_PROTO = (
    'EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/'
    'projects/objects/traffic/protos/SpeedLimitPanel.proto"'
)
ORIGINAL_SIGN_BLOCK = """DEF SPEED_SIGN SpeedLimitSign {
  translation 20 -5.5 0
  rotation 0 0 1 3.14159
  name \"speed limit sign\"
}"""


def parse_speed(value: str) -> int:
    """Parse and validate a supported numeric speed-limit class."""
    try:
        speed_kmh = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"speed must be an integer, got {value!r}") from exc
    if speed_kmh not in SUPPORTED_SPEED_LIMITS:
        choices = ", ".join(str(speed) for speed in sorted(SUPPORTED_SPEED_LIMITS))
        raise argparse.ArgumentTypeError(f"speed must be one of {choices}, got {speed_kmh}")
    return speed_kmh


def parse_sign_x(value: str) -> float:
    """Parse a finite longitudinal sign position for a generated development world."""
    try:
        sign_x_m = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"sign x must be numeric, got {value!r}") from exc
    if not math.isfinite(sign_x_m):
        raise argparse.ArgumentTypeError("sign x must be finite")
    return sign_x_m


def sign_pose(world_name: str, position_m: float) -> tuple[float, float, str]:
    """Return the sign's world ``(x, y)`` and its Webots rotation angle for one world.

    Args:
        world_name: The source world's file name, which says the route direction.
        position_m: ``x`` on the first straight for a forward world; ``y`` on the second
            straight for a reversed one.

    Raises:
        ValueError: If a reversed sign would not stand on the second straight ahead of
            the ego.
    """
    if world_name not in REVERSED_WORLDS:
        return position_m, -5.5, "3.14159"  # Faces -X, towards the ego driving +X.
    low, high = REVERSED_SIGN_Y_RANGE_M
    if not low < position_m < high:
        raise ValueError(
            f"a reversed-route sign must stand on the second straight between the bend "
            f"(y = {low:g}) and the ego's start (y = {high:g}), got y = {position_m:g}"
        )
    return REVERSED_SIGN_X_M, position_m, "1.5708"  # Faces +Y, towards the ego driving -Y.


def _position_slug(sign_x_m: float) -> str:
    """Return a stable directory component for one sign position."""
    return format(sign_x_m, ".8g").replace("-", "minus_").replace(".", "p")


def rewrite_speed_limit_panel(
    world_text: str,
    speed_kmh: int,
    *,
    sign_x_m: float | None = None,
    held_out_test: bool = False,
    world_name: str = "avnav_baseline.wbt",
) -> str:
    """Return a world with its single dataset sign set to ``speed_kmh``.

    ``sign_x_m`` is the sign's position along the ego's approach, as :func:`sign_pose`
    reads it for ``world_name``: ``x`` in a forward world, ``y`` in a reversed one. ``None``
    takes the route's default.
    """
    if sign_x_m is None:
        sign_x_m = DEFAULT_REVERSED_SIGN_Y_M if world_name in REVERSED_WORLDS else DEFAULT_SIGN_X_M
    if speed_kmh not in SUPPORTED_SPEED_LIMITS:
        raise ValueError(f"unsupported speed limit: {speed_kmh}")
    if isinstance(sign_x_m, bool) or not math.isfinite(sign_x_m):
        raise ValueError("sign_x_m must be finite")
    if world_text.count(SPEED_LIMIT_PROTO) != 1:
        raise ValueError("source world must import SpeedLimitSign.proto exactly once")
    if world_text.count(ORIGINAL_SIGN_BLOCK) != 1:
        raise ValueError("source world must contain exactly one standard SPEED_SIGN block")

    panel_url = (
        "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/"
        f"projects/objects/traffic/protos/textures/signs/us/speed_limit_{speed_kmh}.jpg"
    )
    sign_x, sign_y, rotation = sign_pose(world_name, sign_x_m)
    replacement = f"""DEF SPEED_SIGN SpeedLimitSign {{
  translation {sign_x:g} {sign_y:g} 0
  rotation 0 0 1 {rotation}
  name \"speed limit {speed_kmh} sign\"
  signBoards [
    SpeedLimitPanel {{
      translation 0.023 0 0
      signImage [
        \"{panel_url}\"
      ]
    }}
  ]
}}"""
    where = (
        f"x={sign_x:g} m" if world_name not in REVERSED_WORLDS else f"x={sign_x:g}, y={sign_y:g} m"
    )
    if held_out_test:
        generated_note = (
            f"# Generated numeric speed-limit held-out test world: {speed_kmh} km/h "
            f"at {where}.\n"
            "# Keep every recording from this world out of training and validation.\n"
        )
    else:
        generated_note = (
            f"# Generated numeric speed-limit development world: {speed_kmh} km/h "
            f"at {where}.\n"
            "# Do not use this generated development scene as held-out test evidence.\n"
        )
    world_text = world_text.replace(SPEED_LIMIT_PROTO, f"{SPEED_LIMIT_PROTO}\n{PANEL_PROTO}")
    world_text = world_text.replace(ORIGINAL_SIGN_BLOCK, replacement)
    return world_text.replace(
        "#VRML_SIM R2025a utf8\n", f"#VRML_SIM R2025a utf8\n\n{generated_note}", 1
    )


def prepare_worlds(
    source_worlds: list[Path] | tuple[Path, ...],
    output: Path,
    speeds: list[int],
    *,
    held_out_test: bool = False,
    sign_x_positions: list[float] | tuple[float, ...] = (DEFAULT_SIGN_X_M,),
    reversed_sign_y_positions: list[float] | tuple[float, ...] = (DEFAULT_REVERSED_SIGN_Y_M,),
) -> dict:
    """Generate one copy of every source world for every requested speed.

    Forward worlds get a copy for every ``sign_x_positions`` entry, reversed worlds one
    for every ``reversed_sign_y_positions`` entry (see :func:`sign_pose`).
    """
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    if len(set(speeds)) != len(speeds):
        raise ValueError("each speed may be requested only once")
    if not speeds:
        raise ValueError("at least one speed is required")
    for name, positions in (
        ("x", sign_x_positions),
        ("reversed y", reversed_sign_y_positions),
    ):
        if not positions:
            raise ValueError(f"at least one sign {name} position is required")
        if any(isinstance(value, bool) or not math.isfinite(value) for value in positions):
            raise ValueError(f"every sign {name} position must be finite")
        if len(set(positions)) != len(positions):
            raise ValueError(f"each sign {name} position may be requested only once")
    if any(source.name in REVERSED_WORLDS for source in source_worlds):
        # Checked before any file is written, so a bad position leaves no partial output.
        for position in reversed_sign_y_positions:
            sign_pose(next(iter(REVERSED_WORLDS)), position)

    resolved_names: set[str] = set()
    generated: list[dict] = []
    for source in source_worlds:
        if source.name in resolved_names:
            raise ValueError(f"source world filename is duplicated: {source.name}")
        resolved_names.add(source.name)
        if not source.is_file():
            raise FileNotFoundError(source)
        source_text = source.read_text(encoding="utf-8")
        reversed_route = source.name in REVERSED_WORLDS
        positions = reversed_sign_y_positions if reversed_route else sign_x_positions
        default_position = DEFAULT_REVERSED_SIGN_Y_M if reversed_route else DEFAULT_SIGN_X_M
        axis = "y" if reversed_route else "x"
        for speed_kmh in speeds:
            for sign_x_m in positions:
                pose_x, pose_y, rotation = sign_pose(source.name, sign_x_m)
                speed_directory = output / f"speed_{speed_kmh}"
                if len(positions) > 1 or sign_x_m != default_position:
                    speed_directory /= f"sign_{axis}_{_position_slug(sign_x_m)}"
                destination = speed_directory / "worlds" / source.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(
                    rewrite_speed_limit_panel(
                        source_text,
                        speed_kmh,
                        sign_x_m=sign_x_m,
                        held_out_test=held_out_test,
                        world_name=source.name,
                    ),
                    encoding="utf-8",
                )
                generated.append(
                    {
                        "speed_limit_kmh": speed_kmh,
                        "sign_x_m": pose_x,
                        "sign_pose": {"x_m": pose_x, "y_m": pose_y, "rotation_rad": rotation},
                        "route": "reversed" if reversed_route else "forward",
                        "source": source.as_posix(),
                        "world": destination.relative_to(output).as_posix(),
                        "recommended_split": "test" if held_out_test else "development",
                    }
                )

    manifest = {
        "purpose": (
            "numeric speed-limit held-out test collection"
            if held_out_test
            else "numeric speed-limit development-data collection"
        ),
        "held_out_test": held_out_test,
        "generated_worlds": generated,
        "notes": [
            "Generated worlds keep the source filename for route-ground-truth compatibility.",
            "Record each run into a separate directory.",
            "Use several sign positions so training and validation cover small distant panels.",
            "Declare each recording's numeric class when exporting the dataset.",
            (
                "Keep these recordings in the test split; never use them for model selection."
                if held_out_test
                else "Do not treat generated development scenes as held-out test evidence."
            ),
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/sign_recording_worlds"),
        help="Empty output directory (default: data/sign_recording_worlds)",
    )
    parser.add_argument(
        "--source-world",
        type=Path,
        action="append",
        default=None,
        help="Source world to vary; repeat for multiple worlds",
    )
    parser.add_argument(
        "--speed",
        type=parse_speed,
        action="append",
        required=True,
        help="Numeric class to generate (45, 55, or 65); repeat as needed",
    )
    parser.add_argument(
        "--held-out-test",
        action="store_true",
        help="Use held-out source worlds by default and label every generated run as test-only",
    )
    parser.add_argument(
        "--sign-x",
        type=parse_sign_x,
        action="append",
        default=None,
        help=(
            "Sign x on the first straight of a forward world, in metres; repeat for several "
            f"distance profiles (default: {DEFAULT_SIGN_X_M:g})"
        ),
    )
    parser.add_argument(
        "--reversed-sign-y",
        type=parse_sign_x,
        action="append",
        default=None,
        help=(
            "Sign y on the second straight of a reversed world (avnav_right_bend.wbt), in "
            f"metres, between {REVERSED_SIGN_Y_RANGE_M[0]:g} and "
            f"{REVERSED_SIGN_Y_RANGE_M[1]:g}; repeat as needed "
            f"(default: {DEFAULT_REVERSED_SIGN_Y_M:g})"
        ),
    )
    return parser


def main() -> None:
    """Generate the requested recording worlds."""
    parser = build_parser()
    args = parser.parse_args()
    defaults = (
        DEFAULT_HELD_OUT_SOURCE_WORLDS if args.held_out_test else DEFAULT_DEVELOPMENT_SOURCE_WORLDS
    )
    sources = args.source_world or list(defaults)
    try:
        manifest = prepare_worlds(
            sources,
            args.output,
            args.speed,
            held_out_test=args.held_out_test,
            sign_x_positions=args.sign_x or [DEFAULT_SIGN_X_M],
            reversed_sign_y_positions=args.reversed_sign_y or [DEFAULT_REVERSED_SIGN_Y_M],
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    print(f"prepared {len(manifest['generated_worlds'])} worlds in {args.output}")
    for item in manifest["generated_worlds"]:
        print(f"  {item['speed_limit_kmh']} km/h: {args.output / item['world']}")


if __name__ == "__main__":
    main()

"""Write ``worlds/avnav_sign_route.wbt``: one long straight road past many signs.

Extra demonstration material, not part of the live demonstration or of any dataset. The
speed limit changes 45, 65, 55 and 45 again along the road, with a yield sign, two caution
signs and a STOP among them, so that a recording shows the speedometer's limit switching
and the detector boxing several kinds of sign.

The world is ``worlds/avnav_traffic_light.wbt`` (the same car, sensors and camera) without
its light and stop line, and with the road made 440 m long. Every sign stands on the right
verge at y = -4.5 m, 2.75 m right of the lane centre and 1 m outside the road edge, facing
the approaching car, as in the 2 Nov near-sign recordings.

Example::

    python -m tools.build_sign_route_world

Drive it with the speed-limit classifier, and with ``--demo-cruise-mps 15`` so that the 45
signs lower the target speed::

    tools/run_webots_pipeline.py ... --signs-from-detector \\
        --stop-rule avnav.core.navigation.sign_rule_state:StopSignRuleState \\
        --speed-limit-classifier-weights models/avnav_speed_limit_value_calibrated.pt \\
        --demo-cruise-mps 15
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "worlds" / "avnav_traffic_light.wbt"
OUTPUT = ROOT / "worlds" / "avnav_sign_route.wbt"

_PROTOS = (
    "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/objects/traffic/protos/"
)
_US_SIGNS = _PROTOS + "textures/signs/us/"
_SIGN_PROTOS = (
    "SpeedLimitSign",
    "SpeedLimitPanel",
    "StopSign",
    "StopPanel",
    "YieldSign",
    "CautionSign",
    "CautionPanel",
)

ROAD_M = 440
SIGN_Y_M = -4.5
FACING_RAD = 3.14159  # turned 180 degrees, so that the panel looks down -X at the car

SIGNS: tuple[tuple[str, int | str | None, float], ...] = (
    ("speed", 45, 50.0),
    ("yield", None, 100.0),
    ("speed", 65, 150.0),
    ("caution", "bump", 200.0),
    ("speed", 55, 250.0),
    ("caution", "cross_roads", 280.0),
    ("speed", 45, 310.0),
    ("stop", None, 370.0),
)
"""Each sign: its kind, its value or panel, and x along the road (the car starts at 2.32)."""


def _describe(kind: str, value: int | str | None) -> str:
    return {
        "speed": f"speed limit {value}",
        "yield": "yield",
        "caution": f"caution ({value})",
        "stop": "STOP",
    }[kind]


def _header() -> str:
    signs = "".join(f"#   x = {x:5.0f} m: {_describe(kind, value)}\n" for kind, value, x in SIGNS)
    return (
        "#VRML_SIM R2025a utf8\n"
        "# avnav sign route: extra demonstration material for Assignment 2, not shown live.\n"
        "#\n"
        f"# The traffic-light world's straight two-lane road along +X, made {ROAD_M} m long, "
        "without its\n"
        "# light and stop line. The ego starts in the right-hand lane (y = -1.75) heading "
        "+X, with the\n"
        "# same BmwX5, sensors and camera as avnav_baseline.wbt.\n"
        "#\n"
        f"# Signs, all on the right verge at y = {SIGN_Y_M:g}, 2.75 m right of the lane "
        "centre and 1 m\n"
        "# outside the road edge, facing the approaching car:\n"
        f"{signs}"
        "#\n"
        "# With Member C's classifier the speedometer shows 45, then 65, 55 and 45 again. "
        "Run with\n"
        "# --demo-cruise-mps 15 (54 km/h) so that the 45 signs also lower the target speed, "
        "to 12.5 m/s.\n"
        "# Written by tools/build_sign_route_world.py from worlds/avnav_traffic_light.wbt.\n"
        "\n"
    )


def sign_node(kind: str, value: int | str | None, x: float, index: int) -> str:
    """One sign's node, on the right verge at ``x``, facing the approaching car."""
    pose = f"  translation {x:g} {SIGN_Y_M:g} 0\n  rotation 0 0 1 {FACING_RAD}\n"
    if kind == "speed":
        return (
            f"DEF SIGN_{index:02d} SpeedLimitSign {{\n{pose}"
            f'  name "speed limit {value} at x {x:g}"\n'
            "  signBoards [\n    SpeedLimitPanel {\n      translation 0.023 0 0\n"
            f'      signImage [\n        "{_US_SIGNS}speed_limit_{value}.jpg"\n'
            "      ]\n    }\n  ]\n}\n"
        )
    if kind == "caution":
        return (
            f"DEF SIGN_{index:02d} CautionSign {{\n{pose}"
            f'  name "caution {value} at x {x:g}"\n'
            "  signBoards [\n    CautionPanel {\n      translation 0 0 -0.17\n"
            f'      signImage [\n        "{_US_SIGNS}{value}.jpg"\n      ]\n    }}\n  ]\n}}\n'
        )
    if kind == "yield":
        return f'DEF SIGN_{index:02d} YieldSign {{\n{pose}  name "yield at x {x:g}"\n}}\n'
    if kind == "stop":
        return (
            f"DEF SIGN_{index:02d} StopSign {{\n{pose}"
            f'  name "stop at x {x:g}"\n'
            "  signBoards [\n    StopPanel {\n      translation 0 0 -0.097\n    }\n  ]\n}\n"
        )
    raise ValueError(f"unknown sign kind {kind!r}")


def build(source: str) -> str:
    """The sign route, from the text of ``worlds/avnav_traffic_light.wbt``.

    Raises:
        ValueError: If the source no longer has a part this edit expects.
    """
    body = source[source.index("EXTERNPROTO") :]
    replacements = (
        (
            f'EXTERNPROTO "{_PROTOS}GenericTrafficLight.proto"\n',
            "".join(f'EXTERNPROTO "{_PROTOS}{name}.proto"\n' for name in _SIGN_PROTOS),
        ),
        (
            '    "avnav traffic-light world for avnav Assignment 2, '
            "Member C's recognition data.\"\n"
            '    "One straight road and one red-amber-green light facing the ego lane at '
            'a stop line."\n',
            '    "avnav sign route for avnav Assignment 2: extra demonstration material."\n'
            '    "One straight road past speed limits 45, 65, 55 and 45, a yield, two caution '
            'signs and a STOP."\n',
        ),
        ('  title "avnav traffic light"\n', '  title "avnav sign route"\n'),
        (
            "DEF GROUND Solid {\n  boundingObject Plane {\n    size 400 400\n",
            "DEF GROUND Solid {\n  translation 220 0 0\n  boundingObject Plane {\n"
            "    size 600 600\n",
        ),
        (
            "      geometry Plane {\n        size 400 400\n",
            "      geometry Plane {\n        size 600 600\n",
        ),
        ("  length 200\n", f"  length {ROAD_M}\n"),
        (
            "# --- Road: one straight, long enough to approach the light from 100 m and "
            "pass it. ---\n",
            f"# --- Road: one straight, {ROAD_M} m. ---\n",
        ),
    )
    for before, after in replacements:
        if body.count(before) != 1:
            raise ValueError(f"the source world changed: {before[:60]!r}")
        body = body.replace(before, after)
    start = body.index("# --- The stop line and the light")
    end = body.index("# --- Ego vehicle")
    signs = "# --- Signs, in the order the car meets them. ---\n" + "".join(
        sign_node(kind, value, x, i + 1) for i, (kind, value, x) in enumerate(SIGNS)
    )
    return _header() + body[:start] + signs + body[end:]


def main() -> None:
    """Write the world from the traffic-light world."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=OUTPUT, help="where to write it")
    args = parser.parse_args()
    args.output.write_text(build(SOURCE.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

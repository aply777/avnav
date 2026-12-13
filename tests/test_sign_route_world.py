"""The sign route world: what tools/build_sign_route_world.py writes, and where its signs are."""

from __future__ import annotations

import math
import re

from tools.build_sign_route_world import OUTPUT, SIGN_Y_M, SIGNS, SOURCE, build


def _signs(text: str) -> list[tuple[str, float, float, float, str]]:
    """Each DEF SIGN_ node: its PROTO, x, y, rotation, and the panel image if any."""
    found = []
    for match in re.finditer(r"DEF SIGN_\d+ (\w+) \{\n(.*?)\n\}\n", text, re.S):
        block = match.group(2)
        x, y, _ = (float(v) for v in re.search(r"translation (\S+) (\S+) (\S+)", block).groups())
        rotation = float(re.search(r"rotation 0 0 1 (\S+)", block).group(1))
        image = re.search(r'signImage \[\s*"([^"]+)"', block)
        found.append((match.group(1), x, y, rotation, image.group(1) if image else ""))
    return found


def test_the_committed_world_is_what_the_tool_writes() -> None:
    assert OUTPUT.read_text(encoding="utf-8") == build(SOURCE.read_text(encoding="utf-8"))


def test_the_signs_stand_in_order_on_the_right_verge_facing_the_car() -> None:
    signs = _signs(OUTPUT.read_text(encoding="utf-8"))

    assert len(signs) == len(SIGNS)
    xs = [x for _, x, _, _, _ in signs]
    assert xs == sorted(xs)
    assert all(
        y == SIGN_Y_M and math.isclose(rotation, math.pi, abs_tol=1e-4)
        for _, _, y, rotation, _ in signs
    )
    limits = [
        int(re.search(r"speed_limit_(\d+)", image).group(1))
        for proto, *_, image in signs
        if proto == "SpeedLimitSign"
    ]
    assert limits == [45, 65, 55, 45]
    assert [proto for proto, *_ in signs].count("StopSign") == 1


def test_the_traffic_light_and_its_stop_line_are_gone() -> None:
    text = OUTPUT.read_text(encoding="utf-8")

    assert "GenericTrafficLight" not in text
    assert "STOP_LINE" not in text
    assert "  length 440\n" in text

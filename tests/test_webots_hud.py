"""The speedometer overlay: the needle reads the speed, and it draws without Webots."""

from __future__ import annotations

import math

import pytest

from avnav.adapters.webots_adapter import WebotsAdapter
from avnav.adapters.webots_hud import HudReading, draw_hud, gauge_angle_rad, prepare_hud


class _Display:
    """Records Webots Display calls."""

    def __init__(self, width: int = 320, height: int = 160) -> None:
        self.width, self.height = width, height
        self.calls: list[tuple] = []
        self.colour = None

    def getWidth(self) -> int:
        return self.width

    def getHeight(self) -> int:
        return self.height

    def setColor(self, colour: int) -> None:
        self.colour = colour

    def imageCopy(self, *args) -> tuple[str, int]:
        """An image of the last text drawn, as (text, colour)."""
        self.calls.append(("imageCopy", self.colour, *args))
        return next((call[2], call[1]) for call in reversed(self.calls) if call[0] == "drawText")

    def __getattr__(self, name: str):
        def record(*args):
            self.calls.append((name, self.colour, *args))

        return record

    def texts(self) -> dict[str, int]:
        return {call[2]: call[1] for call in self.calls if call[0] == "drawText"}

    def numbers(self) -> dict[str, int]:
        """Numbers pasted from images, with their colour."""
        return {call[2][0]: call[2][1] for call in self.calls if call[0] == "imagePaste"}

    def coordinates(self) -> list[int]:
        values: list[int] = []
        for call in self.calls:
            if call[0] in ("drawLine", "fillOval", "drawOval", "drawText", "fillRectangle"):
                values += [v for v in call[2:] if isinstance(v, int)]
            elif call[0] == "imagePaste":
                values += call[3:5]
            elif call[0] == "fillPolygon":
                values += call[2] + call[3]
        return values


def _drawn(reading: HudReading, width: int = 320, height: int = 160) -> _Display:
    """A display prepared once, with only the drawing of ``reading`` recorded."""
    display = _Display(width, height)
    numbers = prepare_hud(display)
    display.calls.clear()
    draw_hud(display, reading, numbers)
    return display


@pytest.mark.parametrize(
    ("kmh", "degrees"), [(0.0, 225.0), (40.0, 90.0), (80.0, -45.0), (-5.0, 225.0), (120.0, -45.0)]
)
def test_the_needle_sweeps_clockwise_from_lower_left_and_stops_at_the_ends(kmh, degrees) -> None:
    assert math.degrees(gauge_angle_rad(kmh)) == pytest.approx(degrees)


def test_the_overlay_shows_speed_target_limit_and_status() -> None:
    reading = HudReading(speed_mps=10.0, target_mps=12.5, limit_kmh=45, status="LANE FOLLOW")
    display = _drawn(reading)

    assert {"target 45 km/h", "LANE FOLLOW"} <= set(display.texts())
    assert {"36", "45"} <= set(display.numbers())
    # An opaque panel replaces the previous frame before anything else is drawn.
    assert (display.calls[0][0], display.calls[0][2]) == ("setAlpha", 1.0)
    assert display.calls[1] == ("fillRectangle", 0x14181E, 0, 0, 320, 160)


@pytest.mark.parametrize(
    "reading",
    [
        HudReading(speed_mps=10.0, target_mps=12.5, limit_kmh=45, status="LANE FOLLOW"),
        HudReading(speed_mps=14.0, limit_kmh=45, status="OBSTACLE: SLOW", tone="caution"),
        HudReading(speed_mps=0.0),
    ],
)
def test_drawing_never_changes_the_font(reading: HudReading) -> None:
    """Each font-size change keeps ~17 MB in Webots on Windows: the crash in #28."""
    assert not [call for call in _drawn(reading).calls if call[0] == "setFont"]


def test_preparing_changes_the_font_size_three_times_and_ends_on_the_label_size() -> None:
    display = _Display()
    prepare_hud(display)

    assert [call[3] for call in display.calls if call[0] == "setFont"] == [24, 22, 11]


def test_the_speed_is_pasted_where_its_centred_text_started() -> None:
    """As text, "36" at 24 px started at x = 80 - 2 * 0.56 * 24 / 2 = 66.6, y = 104."""
    display = _drawn(HudReading(speed_mps=10.0))

    pastes = [call[3:5] for call in display.calls if call[0] == "imagePaste"]
    assert pastes == [(67, 104)]


def test_the_needle_points_straight_up_at_40_kmh() -> None:
    display = _drawn(HudReading(speed_mps=40.0 / 3.6))

    needle = next(call for call in display.calls if call[0] == "fillPolygon")
    xs, ys = needle[2], needle[3]
    tip_x, tip_y = xs[1], ys[1]
    assert tip_x == pytest.approx(80, abs=1)
    assert tip_y < min(ys[0], ys[2]) - 40


def test_no_limit_is_shown_as_such_and_overspeed_turns_the_digits_amber() -> None:
    none = _drawn(HudReading(speed_mps=8.0))
    assert "no limit" in none.texts()
    assert "target -- km/h" in none.texts()

    fast = _drawn(HudReading(speed_mps=14.0, limit_kmh=45))  # 50.4 km/h
    on_limit = _drawn(HudReading(speed_mps=46.0 / 3.6, limit_kmh=45))
    assert fast.numbers()["50"] == 0xF2B233
    assert on_limit.numbers()["46"] == 0xFFFFFF


@pytest.mark.parametrize("speed_mps", [250.0 / 3.6, math.inf])
def test_a_speed_with_no_image_is_left_out_rather_than_raised(speed_mps: float) -> None:
    display = _drawn(HudReading(speed_mps=speed_mps))

    assert display.numbers() == {}


def test_a_smaller_display_gets_the_layout_scaled_inside_it() -> None:
    display = _drawn(
        HudReading(speed_mps=30.0, target_mps=15.0, limit_kmh=65, status="X"), width=160, height=80
    )

    assert max(display.coordinates()) <= 160
    assert min(display.coordinates()) >= 0


def test_a_long_status_is_cut_to_fit_beside_the_dial() -> None:
    display = _drawn(HudReading(speed_mps=0.0, status="A" * 40))

    assert "A" * 18 in display.texts()


def test_the_adapter_draws_only_when_the_world_has_the_display() -> None:
    adapter = WebotsAdapter()
    assert adapter.show_hud(HudReading(speed_mps=1.0)) is False

    adapter._hud = _Display()
    assert adapter.show_hud(HudReading(speed_mps=1.0)) is True
    assert adapter.show_hud(HudReading(speed_mps=2.0)) is True
    # The number images, 0 to 199 in three styles, are made by the first draw only.
    assert sum(call[0] == "imageCopy" for call in adapter._hud.calls) == 600


def test_the_reason_goes_on_a_quieter_line_under_the_status_cut_to_fit() -> None:
    display = _drawn(
        HudReading(speed_mps=0.0, status="OBSTACLE: STOP", tone="alert", detail="b" * 40)
    )
    lines = {call[2]: call for call in display.calls if call[0] == "drawText"}

    assert "b" * 19 in lines and "b" * 20 not in lines
    status, detail = lines["OBSTACLE: STOP"], lines["b" * 19]
    assert detail[1] == 0x9AA3AD  # The label grey, not the status's alert red.
    assert status[4] < detail[4] <= 160 - 11  # Under the status, inside the panel.


def test_no_reason_draws_no_second_line() -> None:
    count = lambda reading: sum(call[0] == "drawText" for call in _drawn(reading).calls)  # noqa: E731

    plain = HudReading(speed_mps=5.0, status="LANE FOLLOW")
    explained = HudReading(speed_mps=5.0, status="LANE FOLLOW", detail="why")

    assert count(explained) == count(plain) + 1

"""The speedometer overlay drawn in the Webots 3D view. Workstream E.

Each project world mounts a ``Display`` named :data:`HUD_DEVICE_NAME` on the ego, and
Webots shows a robot's displays as overlays on the 3D view, so the audience sees the
car's speed beside the car. The BmwX5's own dashboard display is only visible from inside
the cabin. Cameras do not see overlays, so the overlay never reaches perception or a
recording.

What it shows comes from Pipeline outputs only: the measured speed the core received, the
planner's target, the speed limit it is applying, a status line and, under it, a shorter
line saying why (which obstacle and how far, the STOP hold left, the crossing). Nothing here reads
simulator ground truth. The drawing functions take any object with the Webots
``Display`` drawing methods, so they are tested without Webots.

Drawing never changes the font. Webots R2025a on Windows keeps about 17 MB in
``webots-bin.exe`` every time ``Display.setFont`` changes the font size, and redrawing
labels at five sizes ten times a second crashed Webots with ``std::bad_alloc`` within a
minute (Jiaxing, #28). So :func:`prepare_hud` renders the two big numbers once, at their
own sizes, and sets the one label size; :func:`draw_hud` then pastes those images and
writes every label at that size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

HUD_DEVICE_NAME = "hud"
"""Name of the ``Display`` node on the ego in every project world."""

HUD_FULL_SCALE_KMH = 80.0
"""Top of the speedometer scale: above the 45/55/65 km/h demo limits and the 54 km/h cap."""

DESIGN_WIDTH_PX = 320
DESIGN_HEIGHT_PX = 160
"""The layout's own size; a display of another size scales it."""

Tone = Literal["normal", "caution", "alert"]

TEXT_SIZE = 11
"""Design size of every label: the only font size :func:`draw_hud` writes in."""

_FONT = "Arial"
_COLOURS = {
    "panel": 0x14181E,
    "dial": 0xC8CDD4,
    "label": 0x9AA3AD,
    "needle": 0xFF8A1F,
    "target": 0x37C871,
    "limit_ring": 0xD62828,
    "limit_face": 0xFFFFFF,
    "limit_text": 0x111111,
    "speed": 0xFFFFFF,
    "normal": 0xC8CDD4,
    "caution": 0xF2B233,
    "alert": 0xFF4D4D,
    "absent": 0x59616B,
}
_DIAL_CENTRE = (80.0, 84.0)
_DIAL_RADIUS = 66.0
_LIMIT_CENTRE = (252.0, 50.0)
_LIMIT_RADIUS = 34.0
_CHARACTER_WIDTH_EM = 0.56  # Arial's digit advance; Webots cannot measure text.
_STATUS_CHARACTERS = 18  # Capitals that fit beside the dial at the status font size.
_DETAIL_CHARACTERS = 19  # Measured in Webots: "pedestrian 27 m ahead" lost its 21st.
_SPEED_SIZE = 24  # Design size of the speed digits.
_LIMIT_SIZE = 22  # Design size of the limit digits in the roundel.
_NUMBER_IMAGES = (  # (design size, digit colour, background colour) for prepare_hud.
    (_SPEED_SIZE, "speed", "panel"),
    (_SPEED_SIZE, "caution", "panel"),
    (_LIMIT_SIZE, "limit_text", "limit_face"),
)
_NUMBERS = range(200)  # The speeds and limits, in km/h, that have an image.
_RENDERED_DIGIT_EM = 0.75  # Measured: Webots draws Arial digits about 0.74 font sizes apart.
_NUMBER_HEIGHT_EM = 1.25  # From the top of the text to just under its baseline.
OVERSPEED_MARGIN_KMH = 2.0
"""How far over the limit the speed digits turn amber, so noise at the limit does not."""


@dataclass(frozen=True)
class HudReading:
    """One frame of the overlay, built from Pipeline outputs only."""

    speed_mps: float  # The vehicle speed the core received, in m/s.
    target_mps: float | None = None  # The planner's target, in m/s; None before a plan.
    limit_kmh: float | None = None  # The speed limit being applied, in km/h; None if none.
    status: str = ""  # What the car is doing, in a short line; cut to 18 characters.
    tone: Tone = "normal"  # How the status line is coloured.
    detail: str = ""  # Why, on a quieter line under the status; cut to 19 characters.


def gauge_angle_rad(speed_kmh: float, full_scale_kmh: float = HUD_FULL_SCALE_KMH) -> float:
    """Return the needle angle for a speed, counter-clockwise from the +x axis, y up.

    Zero sits at 225 degrees (lower left) and full scale at -45 degrees (lower right),
    sweeping clockwise through the top, as on a car's speedometer. Speeds outside the
    scale pin the needle at its end.
    """
    fraction = min(max(speed_kmh / full_scale_kmh, 0.0), 1.0)
    return math.radians(225.0 - 270.0 * fraction)


HudNumbers = dict[tuple[int, str, str], object]
"""Number images from :func:`prepare_hud`, keyed by design size, colour name and text."""


def _scale(display) -> float:
    """How much the layout is scaled to fit inside ``display``."""
    return min(display.getWidth() / DESIGN_WIDTH_PX, display.getHeight() / DESIGN_HEIGHT_PX)


def prepare_hud(display) -> HudNumbers:
    """Render the big numbers once and set the label font; call before :func:`draw_hud`.

    Every number in :data:`_NUMBERS` is written on its own background in the top-left
    corner and copied into an image that Webots keeps, so the font size changes three
    times here and never again. Whole numbers, not single digits, so that each looks
    exactly as ``drawText`` writes it. The first :func:`draw_hud` paints over the corner.

    Args:
        display: A Webots ``Display``, or any object with its drawing methods.

    Returns:
        The number images, for every :func:`draw_hud` on this display.
    """
    scale = _scale(display)

    def px(value: float) -> int:
        return round(value * scale)

    numbers: HudNumbers = {}
    size_set = None
    for size, colour, background in _NUMBER_IMAGES:
        if size != size_set:
            display.setFont(_FONT, max(1, px(size)), True)
            size_set = size
        for value in map(str, _NUMBERS):
            width = px(len(value) * size * _RENDERED_DIGIT_EM) + 2
            height = px(size * _NUMBER_HEIGHT_EM)
            display.setAlpha(1.0)
            display.setColor(_COLOURS[background])
            display.fillRectangle(0, 0, width, height)
            display.setColor(_COLOURS[colour])
            display.drawText(value, 0, 0)
            numbers[(size, colour, value)] = display.imageCopy(0, 0, width, height)
    display.setFont(_FONT, max(1, px(TEXT_SIZE)), True)
    return numbers


def draw_hud(display, reading: HudReading, numbers: HudNumbers) -> None:
    """Draw ``reading`` on a Webots ``Display``, replacing what was there.

    Args:
        display: A Webots ``Display``, or any object with its drawing methods.
        reading: What to show.
        numbers: What :func:`prepare_hud` returned for this display.
    """
    scale = _scale(display)

    def px(value: float) -> int:
        return round(value * scale)

    def on_dial(radius: float, angle: float) -> tuple[float, float]:
        centre_x, centre_y = _DIAL_CENTRE
        return centre_x + radius * math.cos(angle), centre_y - radius * math.sin(angle)

    def point(radius: float, angle: float) -> tuple[int, int]:
        x, y = on_dial(radius, angle)
        return px(x), px(y)

    def text(value: str, x: float, y: float, colour: str, *, centred=False) -> None:
        display.setColor(_COLOURS[colour])
        if centred:
            x -= len(value) * TEXT_SIZE * _CHARACTER_WIDTH_EM / 2.0
        display.drawText(value, px(x), px(y))

    def number(value: str, x: float, y: float, size: int, colour: str) -> None:
        # Pasted where the centred text would start. A number without an image, 200 km/h
        # and over or "inf", is left out rather than raised.
        image = numbers.get((size, colour, value))
        if image is not None:
            x -= len(value) * size * _CHARACTER_WIDTH_EM / 2.0
            display.imagePaste(image, px(x), px(y), False)

    # An opaque panel: through a translucent one the road markings and other cars made
    # the digits hard to read in Webots.
    display.setAlpha(1.0)
    display.setColor(_COLOURS["panel"])
    display.fillRectangle(0, 0, display.getWidth(), display.getHeight())

    # The dial: an arc with a tick every 10 km/h and a label every 20.
    display.setColor(_COLOURS["dial"])
    steps = 54
    for step in range(steps):
        start = gauge_angle_rad(HUD_FULL_SCALE_KMH * step / steps)
        end = gauge_angle_rad(HUD_FULL_SCALE_KMH * (step + 1) / steps)
        display.drawLine(*point(_DIAL_RADIUS, start), *point(_DIAL_RADIUS, end))
    for kmh in range(0, round(HUD_FULL_SCALE_KMH) + 1, 10):
        angle = gauge_angle_rad(kmh)
        display.setColor(_COLOURS["dial"])
        display.drawLine(
            *point(_DIAL_RADIUS - (10.0 if kmh % 20 == 0 else 5.0), angle),
            *point(_DIAL_RADIUS, angle),
        )
        if kmh % 20 == 0:
            label_x, label_y = on_dial(_DIAL_RADIUS - 21.0, angle)
            text(str(kmh), label_x, label_y - 6.0, "label", centred=True)

    # The speed as digits in the dial's open bottom, before the needle: the image's
    # background is opaque, and the needle passes its corner at low speed.
    speed_kmh = reading.speed_mps * 3.6
    shown = f"{max(0.0, speed_kmh):.0f}"
    over = reading.limit_kmh is not None and speed_kmh > reading.limit_kmh + OVERSPEED_MARGIN_KMH
    number(
        shown, _DIAL_CENTRE[0], _DIAL_CENTRE[1] + 20.0, _SPEED_SIZE, "caution" if over else "speed"
    )
    text("km/h", _DIAL_CENTRE[0], _DIAL_CENTRE[1] + 48.0, "label", centred=True)

    # The limit as a red stroke across the dial, the target as a green notch outside it.
    if reading.limit_kmh is not None:
        angle = gauge_angle_rad(reading.limit_kmh)
        display.setColor(_COLOURS["limit_ring"])
        for offset in (-0.012, 0.0, 0.012):
            display.drawLine(
                *point(_DIAL_RADIUS - 12.0, angle + offset),
                *point(_DIAL_RADIUS + 4.0, angle + offset),
            )
    if reading.target_mps is not None:
        angle = gauge_angle_rad(reading.target_mps * 3.6)
        display.setColor(_COLOURS["target"])
        tip, left, right = (
            point(_DIAL_RADIUS + 2.0, angle),
            point(_DIAL_RADIUS + 10.0, angle + 0.07),
            point(_DIAL_RADIUS + 10.0, angle - 0.07),
        )
        display.fillPolygon([tip[0], left[0], right[0]], [tip[1], left[1], right[1]])

    # The needle, a thin triangle from the hub, then the hub over its base.
    angle = gauge_angle_rad(speed_kmh)
    across = angle + math.pi / 2.0
    base_left, base_right = point(4.0, across), point(-4.0, across)
    tip = point(_DIAL_RADIUS - 8.0, angle)
    display.setColor(_COLOURS["needle"])
    display.fillPolygon(
        [base_left[0], tip[0], base_right[0]], [base_left[1], tip[1], base_right[1]]
    )
    display.fillOval(px(_DIAL_CENTRE[0]), px(_DIAL_CENTRE[1]), px(6.0), px(6.0))

    # The limit as a road-sign roundel, greyed out when no limit applies.
    centre_x, centre_y = _LIMIT_CENTRE
    if reading.limit_kmh is None:
        display.setColor(_COLOURS["absent"])
        display.drawOval(px(centre_x), px(centre_y), px(_LIMIT_RADIUS), px(_LIMIT_RADIUS))
        text("no limit", centre_x, centre_y - 6.0, "absent", centred=True)
    else:
        display.setColor(_COLOURS["limit_ring"])
        display.fillOval(px(centre_x), px(centre_y), px(_LIMIT_RADIUS), px(_LIMIT_RADIUS))
        display.setColor(_COLOURS["limit_face"])
        face = _LIMIT_RADIUS - 7.0
        display.fillOval(px(centre_x), px(centre_y), px(face), px(face))
        number(f"{reading.limit_kmh:.0f}", centre_x, centre_y - 12.0, _LIMIT_SIZE, "limit_text")

    target = "--" if reading.target_mps is None else f"{reading.target_mps * 3.6:.0f}"
    text(f"target {target} km/h", 180.0, 100.0, "target")
    text(reading.status[:_STATUS_CHARACTERS], 180.0, 126.0, reading.tone)
    if reading.detail:
        text(reading.detail[:_DETAIL_CHARACTERS], 180.0, 143.0, "label")

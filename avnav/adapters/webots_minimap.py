"""The minimap drawn in the Webots 3D view (#62, V3). Workstream E.

The three city worlds mount a second ``Display`` on the ego, :data:`MINIMAP_DEVICE_NAME`,
which Webots shows as an overlay beside the speedometer; cameras do not see it. North-up,
it shows the road map, the roads the A* plan takes, and the car with its heading.

**What it reads.** The road map is ``maps/<world>.json``, built offline from the world file
(README, "Navigating on a road map"); its ``road_shapes`` let a curved road be drawn as a
curve. The plan is the runner's, from ``--road-map``, ``--start`` and ``--destination``.

**Where the car is.** Until #62's N4 reports the car's position on the map, the minimap
uses a stand-in, :class:`MinimapPose`: the adapter's noisy GPS fix (``SensorFrame.gps``,
#67, 2.5 m per axis), carried between fixes by the ego-motion and pulled part of the way
to each new fix. That is Week 7's predict and correct (slide 18) in its simplest form, a
fixed gain rather than a Kalman gain. #62 section 0 allows the fix for where the car is on
the map only, and this is that use: nothing here reaches the planner or the controller.
Without ``--gps-hz`` there are no fixes, and the minimap shows the map and the route only.

**Drawing.** The map and the route do not change during a run, so :func:`render_background`
draws them once, with OpenCV, and :func:`prepare_minimap` hands that image to the display.
Each :func:`draw_minimap` pastes it and draws the car as one filled polygon. There is no
text, so no font is ever set (:mod:`avnav.adapters.webots_hud` says why that matters on
Windows). The drawing functions take any object with the Webots ``Display`` methods, so
they are tested without Webots.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from avnav.core.common import EgoMotion, GpsFix

MINIMAP_DEVICE_NAME = "minimap"
"""Name of the minimap ``Display`` on the ego in the city worlds."""

MARGIN_PX = 10
"""Space left around the road network inside the display."""

_BGR = {
    "panel": (0x1E, 0x18, 0x14),
    "road": (0x6B, 0x61, 0x59),
    "route": (0xF2, 0x8C, 0x2E),
    "node": (0xAD, 0xA3, 0x9A),
}
_ROAD_PX = 5
_ROUTE_PX = 3
_NODE_PX = 4
_JOINED_M = 1.0  # road ends nearer than this meet directly, not through an intersection
_CAR_COLOUR = 0xFF8A1F  # the speedometer needle's orange
_CAR_LENGTH_PX = 9.0
_CAR_HALF_WIDTH_PX = 5.0


@dataclass(frozen=True)
class MinimapLayout:
    """North-up placement of world metres in the display's pixels."""

    x_min: float
    y_max: float
    scale_px_per_m: float
    left_px: float
    top_px: float

    def pixel(self, x: float, y: float) -> tuple[float, float]:
        """The display pixel ``(column, row)`` of world point ``(x, y)``; north is up."""
        return (
            self.left_px + (x - self.x_min) * self.scale_px_per_m,
            self.top_px + (self.y_max - y) * self.scale_px_per_m,
        )


def road_lines(road_map: Mapping) -> dict[str, list[tuple[float, float]]]:
    """Each road's centre line by name, from the map's JSON data.

    A road's ``road_shapes`` entry when the map has one; otherwise the straight line
    between its two ends, as a map built before ``road_shapes`` holds.
    """
    lines: dict[str, list[tuple[float, float]]] = {}
    for chain in road_map["chains"]:
        shapes = chain.get("road_shapes")
        ends = chain["road_ends"]
        for k, road in enumerate(chain["roads"]):
            points = shapes[k] if shapes else (ends[k], ends[k + 1])
            lines[road] = [(float(x), float(y)) for x, y in points]
    return lines


def fit_layout(
    lines: Iterable[Sequence[tuple[float, float]]],
    width: int,
    height: int,
    margin_px: float = MARGIN_PX,
) -> MinimapLayout:
    """The largest north-up scale that fits every point inside the margin, centred."""
    points = [point for line in lines for point in line]
    if not points:
        raise ValueError("a minimap needs at least one road")
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    span_x, span_y = max(xs) - min(xs), max(ys) - min(ys)
    room_x, room_y = width - 2.0 * margin_px, height - 2.0 * margin_px
    if room_x <= 0.0 or room_y <= 0.0:
        raise ValueError(f"a {width}x{height} display leaves no room inside the margin")
    scale = min(room_x / max(span_x, 1e-6), room_y / max(span_y, 1e-6))
    return MinimapLayout(
        x_min=min(xs),
        y_max=max(ys),
        scale_px_per_m=scale,
        left_px=(width - span_x * scale) / 2.0,
        top_px=(height - span_y * scale) / 2.0,
    )


def render_background(
    road_map: Mapping, route_roads: Iterable[str], width: int, height: int
) -> tuple[np.ndarray, MinimapLayout]:
    """The minimap without the car: the roads in grey, each intersection's arms joined to
    its centre, and the route over them, through the intersections it crosses.

    Returns a ``height x width x 4`` BGRA image, opaque, and its layout.
    """
    lines = road_lines(road_map)
    layout = fit_layout(lines.values(), width, height)
    image = np.zeros((height, width, 4), dtype=np.uint8)
    image[..., :3] = _BGR["panel"]
    image[..., 3] = 255

    def polyline(points: Sequence[tuple[float, float]]) -> np.ndarray:
        pixels = [layout.pixel(x, y) for x, y in points]
        return np.round(np.asarray(pixels) * 16.0).astype(np.int32).reshape(-1, 1, 2)

    def draw(points: Sequence[tuple[float, float]], colour, thickness: int) -> None:
        cv2.polylines(
            image, [polyline(points)], False, (*colour, 255), thickness, cv2.LINE_AA, shift=4
        )

    nodes = [n for n in road_map["intersections"] if n.get("kind") == "intersection"]
    centres = [(float(n["x"]), float(n["y"])) for n in nodes]
    # A road begins at an intersection's edge; join each arm to the centre, so the
    # network reads as one.
    for node, centre in zip(nodes, centres, strict=True):
        for arm in node["arms"]:
            draw([(float(arm["x"]), float(arm["y"])), centre], _BGR["road"], _ROAD_PX)
    for points in lines.values():
        draw(points, _BGR["road"], _ROAD_PX)
    route = [road for road in route_roads if road in lines]
    for road in route:
        draw(lines[road], _BGR["route"], _ROUTE_PX)
    # Through each intersection the route crosses: from the end of one road, through the
    # centre, to the start of the next.
    for first, second in zip(route, route[1:], strict=False):
        a, b = min(
            (
                (p, q)
                for p in (lines[first][0], lines[first][-1])
                for q in (lines[second][0], lines[second][-1])
            ),
            key=lambda pair: math.dist(*pair),
        )
        if math.dist(a, b) > _JOINED_M and centres:
            middle = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
            centre = min(centres, key=lambda c: math.dist(c, middle))
            draw([a, centre, b], _BGR["route"], _ROUTE_PX)
    for centre in centres:
        column, row = layout.pixel(*centre)
        top_left = (round(column) - _NODE_PX, round(row) - _NODE_PX)
        bottom_right = (round(column) + _NODE_PX, round(row) + _NODE_PX)
        cv2.rectangle(image, top_left, bottom_right, (*_BGR["node"], 255), -1)
    return image, layout


@dataclass(frozen=True)
class PreparedMinimap:
    """The background, already handed to the display, and where it puts the world."""

    image: object
    layout: MinimapLayout


def prepare_minimap(display, road_map: Mapping, route_roads: Iterable[str]) -> PreparedMinimap:
    """Render the background once and hand it to the display as an image."""
    width, height = display.getWidth(), display.getHeight()
    image, layout = render_background(road_map, route_roads, width, height)
    reference = display.imageNew(image.tobytes(), display.BGRA, width, height)
    return PreparedMinimap(reference, layout)


def car_polygon(
    layout: MinimapLayout, x: float, y: float, heading_rad: float
) -> tuple[list[int], list[int]]:
    """The car's arrow: a tip ahead along ``heading_rad`` and two back corners, in pixels.

    ``heading_rad`` is counter-clockwise from east, as the world's; rows grow downwards.
    """
    column, row = layout.pixel(x, y)
    ahead = (math.cos(heading_rad), -math.sin(heading_rad))
    side = (-ahead[1], ahead[0])
    back = 0.55 * _CAR_LENGTH_PX
    tip = (column + 0.45 * _CAR_LENGTH_PX * ahead[0], row + 0.45 * _CAR_LENGTH_PX * ahead[1])
    corners = [
        (
            column - back * ahead[0] + sign * _CAR_HALF_WIDTH_PX * side[0],
            row - back * ahead[1] + sign * _CAR_HALF_WIDTH_PX * side[1],
        )
        for sign in (1.0, -1.0)
    ]
    points = [tip, *corners]
    return [round(p[0]) for p in points], [round(p[1]) for p in points]


def draw_minimap(
    display, prepared: PreparedMinimap, pose: tuple[float, float, float | None] | None
) -> None:
    """Paste the background and, when the car's position is known, draw the car.

    ``pose`` is ``(x, y, heading_rad)`` in world metres; a heading of ``None`` draws a dot.
    """
    display.imagePaste(prepared.image, 0, 0, False)
    if pose is None:
        return
    x, y, heading = pose
    display.setColor(_CAR_COLOUR)
    if heading is None:
        column, row = prepared.layout.pixel(x, y)
        display.fillOval(round(column), round(row), 4, 4)
        return
    display.fillPolygon(*car_polygon(prepared.layout, x, y, heading))


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class MinimapPose:
    """The stand-in for where the car is on the map, until #62's N4.

    Between fixes, the position moves with the ego-motion (forward and left in the car's
    frame, turned by the heading). Each new noisy GPS fix pulls the position ``gain`` of
    the way towards it; the first fix places the car.

    The heading starts at ``heading_rad``, the start road's direction when a route was
    planned, and turns with the ego-motion's yaw. Odometry heading drifts with the gyro's
    offset, so whenever the car has gone ``baseline_m`` along a straight line, turning less
    than ``straight_rad`` since the last check, the heading moves ``heading_gain`` of the
    way towards the course between the two fixes. Without a start heading, that first
    course gives it.

    It never reaches the core: it is only for drawing the minimap.
    """

    def __init__(
        self,
        heading_rad: float | None = None,
        *,
        gain: float = 0.25,
        heading_gain: float = 0.2,
        baseline_m: float = 12.0,
        straight_rad: float = 0.05,
    ) -> None:
        for name, value in (
            ("gain", gain),
            ("heading_gain", heading_gain),
            ("baseline_m", baseline_m),
            ("straight_rad", straight_rad),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive")
        if gain > 1.0 or heading_gain > 1.0:
            raise ValueError("gain and heading_gain are fractions, at most 1")
        if heading_rad is not None and not math.isfinite(heading_rad):
            raise ValueError("heading_rad must be finite")
        self.gain = gain
        self.heading_gain = heading_gain
        self.baseline_m = baseline_m
        self.straight_rad = straight_rad
        self._start_heading = heading_rad
        self.reset()

    def reset(self) -> None:
        """Forget the position, for a new run."""
        self._position: tuple[float, float] | None = None
        self._heading = self._start_heading
        self._anchor: tuple[float, float] | None = None
        self._turned_rad = 0.0
        self._last_fix_s: float | None = None

    @property
    def pose(self) -> tuple[float, float, float | None] | None:
        """``(x, y, heading_rad)``, the heading ``None`` until known; ``None`` before a fix."""
        if self._position is None:
            return None
        return (*self._position, self._heading)

    def update(self, motion: EgoMotion | None, fix: GpsFix | None) -> None:
        """Move with this tick's ego-motion, then take this tick's fix, if any."""
        if self._position is not None and motion is not None and motion.valid:
            if self._heading is not None:
                c, s = math.cos(self._heading), math.sin(self._heading)
                x, y = self._position
                self._position = (
                    x + motion.dx_m * c - motion.dy_m * s,
                    y + motion.dx_m * s + motion.dy_m * c,
                )
                self._heading = _wrap(self._heading + motion.dpsi_rad)
            self._turned_rad += motion.dpsi_rad
        if fix is None or fix.timestamp == self._last_fix_s:
            return
        self._last_fix_s = fix.timestamp
        if self._position is None:
            self._position = (fix.x_m, fix.y_m)
            self._anchor, self._turned_rad = (fix.x_m, fix.y_m), 0.0
            return
        x, y = self._position
        self._position = (x + self.gain * (fix.x_m - x), y + self.gain * (fix.y_m - y))
        if abs(self._turned_rad) > self.straight_rad:
            self._anchor, self._turned_rad = (fix.x_m, fix.y_m), 0.0
            return
        ax, ay = self._anchor
        if math.dist((ax, ay), (fix.x_m, fix.y_m)) < self.baseline_m:
            return
        course = math.atan2(fix.y_m - ay, fix.x_m - ax)
        if self._heading is None:
            self._heading = course
        else:
            self._heading = _wrap(self._heading + self.heading_gain * _wrap(course - self._heading))
        self._anchor, self._turned_rad = (fix.x_m, fix.y_m), 0.0

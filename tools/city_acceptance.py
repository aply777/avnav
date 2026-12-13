"""Closed-loop acceptance on the city's routes in Webots (#26).

Drives a city route from the five start poses of :mod:`tools.bend_acceptance`, and
checks each run against what the route should do::

    python tools/city_acceptance.py run --out runs/city_acceptance
    python tools/city_acceptance.py run --route showcase --out runs/city_showcase
    python tools/city_acceptance.py run --route showcase_overtake --out runs/city_overtake

- ``demo``, the default: the stage-1 demonstration route of
  ``worlds/avnav_city_demo.wbt`` (README, "City demo route"). Five 60 s runs take about
  seven minutes on an M3 MacBook.
- ``showcase``: ``worlds/avnav_city_showcase.wbt`` (README, "City showcase route"), up to
  its parked car on road(12), turning right and then left. Five 120 s runs take about
  twelve minutes.
- ``showcase_overtake``: the same with ``--overtaker``, past the parked car and on to the
  signal on road(14), which is red by then and stays red: the car must end held there by
  the red-light rule (#82), with YOLO26 and the traffic-light colour classifier, while the
  pedestrian crosses beyond the line. Five 130 s runs take about thirteen minutes.
- ``showcase_destination`` and ``showcase_overtake_destination``: the same two, but
  nobody gives the turns. The runner plans them by A* on
  ``maps/avnav_city_showcase.json``, from road(8) northbound to road(12) and road(14)
  westbound respectively (README, "Navigating on a road map").

Run the demo route, as well as ``bend_acceptance.py``, before pushing a change that can
move the car. It starts and closes Webots itself, so close Webots first.

The runner gets ``bend_acceptance``'s demonstration options, the navigator and the
route's ``--route-turns``. Options after ``--`` add to them, e.g. the STOP rule and its
sign checkpoints, or another ``--controller``.

**Lane centres come from the world's road segments,** read from the ``.wbt`` file, as the
city has no lane ground truth. Like the GPS log, they are used for scoring only, after
the run, and never reach the pipeline. Each straight or curved segment is a road of
``numberOfLanes`` equal lanes, ``numberOfForwardLanes`` of them on the right of its
direction; a car keeps to the right, and the lane it should hold is the right-hand one.

A run succeeds when all of these hold:

- **The route:** the car passes the route's places in order: for ``demo``, road(8)
  north, the first intersection, road(0)'s left bend and road(1) south.
- **In lane:** on every road segment, the rear axle stays within :data:`BODY_LIMIT_M` of
  the right-hand lane's centre, so the body stays in the lane. That holds where the
  navigator's path runs on past the intersection too; only inside an intersection, where
  there is no lane, is it not judged.
  - One exception, on a right turn's exit road (``RouteSpec.lane_change_roads``): the
    turn lands in the inner lane and moves one lane right. For the road's first
    :data:`LANE_CHANGE_M` the body only has to stay in our direction's two lanes; from
    there on the road is judged as any other, so the lane change must be over by then.
  - Where the car overtakes (``RouteSpec.overtake_roads``), the body only has to stay in
    our direction's two lanes, and it must keep :data:`MIN_CLEARANCE_M` from the parked
    car's body all the way past it. From :data:`RETURN_M` after its rear bumper has passed
    the parked car's front, the road is judged as any other again, so the car must be
    back in the right-hand lane by then.
- **On the road:** the rear axle never leaves the road segments and intersections.
- **The stop:** the car ends in a controlled stop (speed under :data:`STANDING_MPS`
  either way, with full brake) behind what the route ends at (``RouteSpec.stop_behind``:
  the parked car, or for ``showcase_overtake`` the signal's stop line), its front between
  :data:`MIN_GAP_M` and :data:`MAX_GAP_M` from it, and never nearer than
  :data:`MIN_GAP_M` before that.
- **The STOP sign,** when the runner's options include ``--stop-rule``: the rule holds
  the car standing at least once (``stop_phase`` ``hold``). Every hold must be on
  road(8)'s arm of the first intersection, where the STOP sign stands, facing in, with
  the front before the stop line and at most :data:`MAX_STOP_SHORT_M` short of it; a
  hold anywhere else, another arm included, fails the run. Without ``--stop-rule``, a
  hold is still checked if one shows up.

It exits non-zero unless at least four of the five runs succeed; with ``--starts`` it is
a quick check, which every run must pass and which never reports the verdict.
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
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.bend_acceptance import (  # noqa: E402
    DEFAULT_WEBOTS_HOME,
    EGO_WIDTH_M,
    PASS_RUNS,
    STARTS,
    _close_webots,
    controller_command,
    load_run,
    run_status,
    start_world,
    webots_binaries,
)


@dataclass(frozen=True)
class RouteSpec:
    """One world's route, as the check drives and scores it."""

    world: str
    turns: str
    """The runner's ``--route-turns``, one turn per intersection in order."""
    places: tuple[str, ...]
    """The places the route passes, in order, up to the parked car. The first two are
    the road the STOP sign's arm joins and its intersection."""
    seconds: float
    """How long a run lasts by default."""
    lane_change_roads: frozenset[str] = frozenset()
    """Exit roads of a right turn, which lands in the inner lane and then moves one lane
    to the right over :data:`LANE_CHANGE_M`. Each must be longer than that."""
    overtake_roads: frozenset[str] = frozenset()
    """Roads where the car overtakes the parked car: both lanes of our direction count,
    until :data:`RETURN_M` past it."""
    stop_behind: str = "PARKED_CAR"
    """The ``DEF`` of what the car must end stopped behind: ``PARKED_CAR``, ``PEDESTRIAN``
    or ``STOP_LINE``."""
    final_reason: str | None = None
    """When set, the decision reason the run must end on: what holds the car there."""
    extra_runner_args: tuple[str, ...] = ()
    """More options the route needs, after the navigator's."""
    start: str | None = None
    """With ``destination``, where the car starts, as ``road:node`` (``--start``)."""
    destination: str | None = None
    """When set, the runner plans the turns to this ``road:node`` on the world's road map
    (``--destination``) instead of being given ``turns``, which then only says what the
    plan should be."""

    def runner_args(self) -> tuple[str, ...]:
        """The route's options, added to ``bend_acceptance``'s."""
        navigator = (
            "--navigator",
            "avnav.core.navigation.intersection_navigator:IntersectionNavigator",
        )
        if self.destination is None:
            route = ("--route-turns", self.turns)
        else:
            route = (
                "--road-map",
                f"maps/{self.world}.json",
                "--start",
                self.start,
                "--destination",
                self.destination,
            )
        return (*navigator, *route, *self.extra_runner_args)


DEMO = RouteSpec(
    world="avnav_city_demo",
    turns="left",
    places=("road(8)", "intersection(17)", "road(0)", "road(1)"),
    seconds=60.0,
)
"""The stage-1 demonstration route (README, "City demo route")."""

SHOWCASE = RouteSpec(
    world="avnav_city_showcase",
    turns="right,left",
    places=(
        "road(8)",
        "intersection(17)",
        "road(7)",
        "road(6)",
        "road(5)",
        "intersection(16)",
        "road(11)",
        "road(12)",
    ),
    seconds=120.0,
    lane_change_roads=frozenset({"road(7)"}),
)
"""The showcase route up to its parked car, where the car stops until it can overtake
(README, "City showcase route")."""

RED_LIGHT_ARGS = (
    "--detector",
    "avnav.core.perception.yolo_detector:YoloDetector",
    "--detector-weights",
    "models/avnav_det_v3b_y26s_640.pt",
    "--traffic-light-classifier-weights",
    "models/avnav_traffic_light_colour_epoch5.pt",
    "--red-light-rule",
    "avnav.core.navigation.red_light_rule_state:RedLightRuleState",
)
"""What the showcase's signal needs: the rule reads the boxes of YOLO26, the only detector
that reports traffic lights, through Member C's colour classifier (#82)."""

SHOWCASE_OVERTAKE = RouteSpec(
    world="avnav_city_showcase",
    turns="right,left",
    places=(*SHOWCASE.places, "road(13)", "road(14)"),
    seconds=130.0,
    lane_change_roads=frozenset({"road(7)"}),
    overtake_roads=frozenset({"road(12)"}),
    stop_behind="STOP_LINE",
    final_reason="red_light_hold",
    extra_runner_args=(
        "--overtaker",
        "avnav.core.navigation.overtaker:LaneChangeOvertaker",
        *RED_LIGHT_ARGS,
    ),
)
"""The whole showcase route with ``--overtaker``: past the parked car on road(12), then
through road(13)'s bend, to stop at the red signal on road(14) while the pedestrian
crosses beyond it."""

SHOWCASE_DESTINATION = replace(SHOWCASE, start="road(8):17", destination="road(12):17")
"""The showcase route with its turns planned, not given (#62, N3)."""

SHOWCASE_OVERTAKE_DESTINATION = replace(
    SHOWCASE_OVERTAKE, start="road(8):17", destination="road(14):17"
)
"""The whole showcase route, overtaking included, with its turns planned (#62, N3)."""

ROUTES = {
    "demo": DEMO,
    "showcase": SHOWCASE,
    "showcase_overtake": SHOWCASE_OVERTAKE,
    "showcase_destination": SHOWCASE_DESTINATION,
    "showcase_overtake_destination": SHOWCASE_OVERTAKE_DESTINATION,
}

WORLD = DEMO.world
EXPECTED_ROUTE = DEMO.places
"""The demonstration route's world and places, the defaults."""

LANE_WIDTH_M = 5.375
"""Width of one lane of the city's 21.5 m, four-lane roads."""

BODY_LIMIT_M = LANE_WIDTH_M / 2.0 - EGO_WIDTH_M / 2.0
"""Largest offset from the lane centre that keeps the whole body inside the lane."""

EGO_FRONT_M = 3.68
"""The front of the BmwX5's collision box ahead of its rear axle, the GPS point (#44)."""

PARKED_REAR_M = 0.37
"""The rear of the CitroenCZero's collision box behind its origin (its LOWER_BOX)."""

PARKED_FRONT_M = 3.1
PARKED_HALF_WIDTH_M = 0.74
"""The front of the CitroenCZero's collision box ahead of its origin, and half its width."""

PEDESTRIAN_DEPTH_M = 0.3
"""How far the pedestrian's front lies before its origin, towards an oncoming car."""

EGO_REAR_M = 1.17
"""The rear of the BmwX5's collision box behind its rear axle."""

MIN_CLEARANCE_M = 0.5
"""The least gap between the bodies while the car overtakes the parked car."""

MIN_GAP_M = 0.5
MAX_GAP_M = 8.0
"""The car must stop with its front this far, at least and at most, from the parked car."""

MAX_STOP_SHORT_M = 10.0
"""How far before the stop line the STOP rule may hold the car."""

LANE_CHANGE_M = 20.0
"""How far into a right turn's exit road the car may still be changing lane: the
navigator's default ``lane_change_m``, which its path ends the lane change within."""

RETURN_M = 20.0
"""How far past the parked car the car may still be coming back from overtaking it,
measured from the parked car's front to the car's rear bumper. The overtaker's path is
back after 1.5 + 18 m; on 28 Oct every run was back in the lane by 16.3 m."""

STANDING_MPS = 0.1
"""Slower than this, forwards or backwards, the car stands."""

DIRECTION_STEP_M = 0.05
"""Distance the car must cover before its direction of travel is updated."""

END_TOLERANCE_M = 0.25
"""How far past its ends a segment still counts. The world's rotations are rounded, as
road(1)'s -90.09 degrees, so neighbouring ends leave slivers between them, up to 0.11 m."""


# --- the world's roads -------------------------------------------------------------------------


@dataclass(frozen=True)
class RoadSegment:
    """One ``StraightRoadSegment`` or ``CurvedRoadSegment`` of a world.

    ``x``, ``y`` and ``heading`` are its translation and rotation about the vertical axis.
    A straight road runs ``length`` along its heading; a curved one turns
    counter-clockwise by ``total_angle`` about ``(x, y)``, its centre line at ``radius``.
    """

    name: str
    x: float
    y: float
    heading: float
    width: float
    lanes: int
    forward_lanes: int
    length: float | None = None
    radius: float | None = None
    total_angle: float = math.pi / 2.0

    def locate(self, x: float, y: float) -> tuple[float, float, float] | None:
        """``(along, left, tangent)`` of a point on this road, or ``None`` off it.

        ``along`` is the distance along the centre line from its start, ``left`` the
        offset to the left of the road's direction, and ``tangent`` that direction there.
        """
        dx, dy = x - self.x, y - self.y
        cos_h, sin_h = math.cos(self.heading), math.sin(self.heading)
        u, v = dx * cos_h + dy * sin_h, -dx * sin_h + dy * cos_h
        if abs(v if self.radius is None else self.radius - math.hypot(u, v)) > self.width / 2.0:
            return None
        if self.radius is None:
            if not -END_TOLERANCE_M <= u <= self.length + END_TOLERANCE_M:
                return None
            return u, v, self.heading
        slack = END_TOLERANCE_M / self.radius
        angle = math.atan2(v, u)
        if angle < -slack:
            angle += 2.0 * math.pi
        if not -slack <= angle <= self.total_angle + slack:
            return None
        left = self.radius - math.hypot(u, v)
        return self.radius * angle, left, self.heading + angle + math.pi / 2.0

    def length_m(self) -> float:
        """The centre line's length, the ``along`` of its far end."""
        return self.length if self.radius is None else self.radius * self.total_angle

    def ends(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """The centre line's two ends."""
        if self.radius is None:
            far = (
                self.x + self.length * math.cos(self.heading),
                self.y + self.length * math.sin(self.heading),
            )
            return (self.x, self.y), far

        def at(angle: float) -> tuple[float, float]:
            return (
                self.x + self.radius * math.cos(self.heading + angle),
                self.y + self.radius * math.sin(self.heading + angle),
            )

        return at(0.0), at(self.total_angle)

    def lane_offset(self, left: float, forwards: bool) -> float:
        """Offset to the car's left from the centre of the right-hand lane of its side."""
        lane = self.width / self.lanes
        if forwards:
            return left + (self.forward_lanes - 0.5) * lane
        return (self.lanes - self.forward_lanes - 0.5) * lane - left


@dataclass(frozen=True)
class Intersection:
    """A ``RoadIntersection``: a square ``inner`` across each way, plus its arms to ``outer``.

    The arms run along the world's axes, as in the city. The corners between them are
    pavement, not road.
    """

    name: str
    x: float
    y: float
    inner: float
    outer: float

    def contains(self, x: float, y: float) -> bool:
        across, along = sorted((abs(x - self.x), abs(y - self.y)))
        return across <= self.inner and along <= self.outer

    def arm_of(self, point: tuple[float, float]) -> tuple[int, int]:
        """The arm a point lies along, as a unit vector out from the centre."""
        dx, dy = point[0] - self.x, point[1] - self.y
        if abs(dx) > abs(dy):
            return (1 if dx > 0.0 else -1, 0)
        return (0, 1 if dy > 0.0 else -1)

    def short_of_line(
        self, front: tuple[float, float], facing: tuple[float, float], arm: tuple[int, int]
    ) -> float | None:
        """How far a car's front is short of the square, on ``arm``, facing in along it.

        The stop line is the square's edge. ``None`` when the front is past it, between
        two arms or on another arm, or the car faces away from the square, as on an exit.
        """
        dx, dy = front[0] - self.x, front[1] - self.y
        if abs(dx) <= self.inner < abs(dy):
            along, towards = dy, facing[1]
        elif abs(dy) <= self.inner < abs(dx):
            along, towards = dx, facing[0]
        else:
            return None
        if along * towards >= 0.0 or self.arm_of(front) != arm:
            return None
        return abs(along) - self.inner


@dataclass(frozen=True)
class Roads:
    segments: tuple[RoadSegment, ...]
    intersections: tuple[Intersection, ...]
    parked_car: tuple[float, float, float] | None
    """The parked car's ``x``, ``y`` and heading, from ``DEF PARKED_CAR``."""
    pedestrian: tuple[float, float, float] | None = None
    """The pedestrian's ``x``, ``y`` and heading, from ``DEF PEDESTRIAN``."""
    stop_line: tuple[float, float, float] | None = None
    """The centre of the signal's stop line's near edge in our lane, from ``DEF STOP_LINE``,
    and its heading."""

    def place(self, x: float, y: float) -> tuple[RoadSegment | Intersection, tuple | None] | None:
        """The segment a point is on with its :meth:`RoadSegment.locate`, or the
        intersection it is in with ``None``, or ``None`` off the road."""
        for segment in self.segments:
            located = segment.locate(x, y)
            if located is not None:
                return segment, located
        for intersection in self.intersections:
            if intersection.contains(x, y):
                return intersection, None
        return None


_NODE = re.compile(
    r"^(?:DEF (\w+) )?(StraightRoadSegment|CurvedRoadSegment|RoadIntersection|\w+) \{\n(.*?)^\}",
    re.M | re.S,
)
_FIELD = re.compile(r"^  (\w+) (.+)$", re.M)


def _rotation_z(fields: dict[str, str]) -> float:
    """The rotation about +z of a field ``rotation 0 0 ±1 angle``."""
    if "rotation" not in fields:
        return 0.0
    ax, ay, az, angle = (float(value) for value in fields["rotation"].split())
    if abs(ax) > 1e-6 or abs(ay) > 1e-6:
        raise ValueError(f"rotation {fields['rotation']!r} is not about the vertical axis")
    return angle if az > 0.0 else -angle


def _xy(fields: dict[str, str]) -> tuple[float, float]:
    x, y, _ = (float(value) for value in fields.get("translation", "0 0 0").split())
    return x, y


def load_roads(text: str) -> Roads:
    """The road segments, intersections, parked car and pedestrian of a world's top-level
    nodes.

    An intersection's arms reach to the nearest segment end: there the roads begin.

    Raises:
        ValueError: For a rotation that is not about the vertical axis.
    """
    segments, centres, parked, pedestrian, stop_line = [], [], None, None, None
    for match in _NODE.finditer(text):
        name, kind, body = match.groups()
        fields = dict(_FIELD.findall(body))
        if kind in ("StraightRoadSegment", "CurvedRoadSegment"):
            x, y = _xy(fields)
            common = {
                "name": f"road({fields['id'].strip(chr(34))})",
                "x": x,
                "y": y,
                "heading": _rotation_z(fields),
                "width": float(fields.get("width", "7")),
                "lanes": int(fields.get("numberOfLanes", "2")),
                "forward_lanes": int(fields.get("numberOfForwardLanes", "1")),
            }
            if kind == "StraightRoadSegment":
                segments.append(RoadSegment(length=float(fields.get("length", "10")), **common))
            else:
                segments.append(
                    RoadSegment(
                        radius=float(fields.get("curvatureRadius", "10")),
                        total_angle=float(fields.get("totalAngle", str(math.pi / 2.0))),
                        **common,
                    )
                )
        elif kind == "RoadIntersection":
            x, y = _xy(fields)
            identifier = fields["id"].strip('"')
            centres.append((f"intersection({identifier})", x, y, float(fields["roadsWidth"])))
        elif name == "PARKED_CAR":
            parked = (*_xy(fields), _rotation_z(fields))
        elif name == "PEDESTRIAN":
            pedestrian = (*_xy(fields), _rotation_z(fields))
        elif name == "STOP_LINE":
            stop_line = (*_xy(fields), _rotation_z(fields))
    ends = [end for segment in segments for end in segment.ends()]
    intersections = []
    for name, x, y, roads_width in centres:
        reach = [max(abs(ex - x), abs(ey - y)) for ex, ey in ends]
        outer = min((r for r in reach if r >= roads_width / 2.0), default=roads_width / 2.0)
        intersections.append(Intersection(name, x, y, roads_width / 2.0, outer))
    return Roads(tuple(segments), tuple(intersections), parked, pedestrian, stop_line)


# --- scoring ---------------------------------------------------------------------------------


def _directions(rows: list[dict]) -> list[tuple[float, float] | None]:
    """The way the car faces at each row, from its GPS track, as a unit vector.

    Updated each time it has covered :data:`DIRECTION_STEP_M`; ``None`` before it moves.
    While its speed is negative, it is moving backwards, e.g. pushed back off something
    it hit, so it faces against its motion.
    """
    directions, last, direction = [], None, None
    for row in rows:
        here = (row["x"], row["y"])
        if last is None:
            last = here
        step = math.dist(last, here)
        if step >= DIRECTION_STEP_M:
            sign = -1.0 if float(row["speed_mps"]) < 0.0 else 1.0
            direction = (sign * (here[0] - last[0]) / step, sign * (here[1] - last[1]) / step)
            last = here
        directions.append(direction)
    return directions


def _standing(row: dict) -> bool:
    """Whether the car stands at this row: its speed, either way, under :data:`STANDING_MPS`."""
    return abs(float(row["speed_mps"])) < STANDING_MPS


def stop_approach(roads: Roads, spec: RouteSpec = DEMO) -> tuple[Intersection, tuple[int, int]]:
    """The route's first intersection and the arm it comes in on, road(8)'s.

    The world's STOP sign stands at that arm's stop line, on its right.
    """
    first = next(i for i in roads.intersections if i.name == spec.places[1])
    entry = next(s for s in roads.segments if s.name == spec.places[0])
    end = min(entry.ends(), key=lambda point: math.dist(point, (first.x, first.y)))
    return first, first.arm_of(end)


def _gap_to_parked(
    roads: Roads, x: float, y: float, direction, stop_behind: str = "PARKED_CAR"
) -> float | None:
    """How far the car's front is behind what it stops behind, when it is right behind it.

    That is the parked car's rear, the pedestrian's front towards the car, or the stop
    line's near edge. ``None`` unless it is ahead along the car's direction and their
    centres are less than a car's width apart across it.
    """
    obstacles = {"PEDESTRIAN": roads.pedestrian, "STOP_LINE": roads.stop_line}
    obstacle = obstacles.get(stop_behind, roads.parked_car)
    if obstacle is None or direction is None:
        return None
    px, py, heading = obstacle
    if stop_behind == "STOP_LINE":
        near = (px, py)
    elif stop_behind == "PEDESTRIAN":
        near = (px - PEDESTRIAN_DEPTH_M * direction[0], py - PEDESTRIAN_DEPTH_M * direction[1])
    else:
        near = (px - PARKED_REAR_M * math.cos(heading), py - PARKED_REAR_M * math.sin(heading))
    ahead = (near[0] - x) * direction[0] + (near[1] - y) * direction[1]
    across = -(px - x) * direction[1] + (py - y) * direction[0]
    if abs(across) > EGO_WIDTH_M or ahead < -2.0:
        return None
    return ahead - EGO_FRONT_M


def _clearance_to_parked(roads: Roads, x: float, y: float, direction) -> float | None:
    """The gap between the car's body and the parked car's, ``None`` without either.

    The car's body is its centre line from rear to front bumper, :data:`EGO_WIDTH_M` wide;
    the parked car's is its collision box. Close to parallel, as when overtaking, this is
    within a few centimetres of the true gap.
    """
    if roads.parked_car is None or direction is None:
        return None
    px, py, heading = roads.parked_car
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    gap = math.inf
    for k in range(21):
        along = -EGO_REAR_M + (EGO_REAR_M + EGO_FRONT_M) * k / 20
        dx, dy = x + along * direction[0] - px, y + along * direction[1] - py
        u, v = cos_h * dx + sin_h * dy, -sin_h * dx + cos_h * dy
        out_u = max(-PARKED_REAR_M - u, 0.0, u - PARKED_FRONT_M)
        out_v = max(abs(v) - PARKED_HALF_WIDTH_M, 0.0)
        gap = min(gap, math.hypot(out_u, out_v))
    return gap - EGO_WIDTH_M / 2.0


def _past_parked(roads: Roads, x: float, y: float, direction, road) -> float | None:
    """How far the car's rear bumper is past the parked car's front, along the road.

    ``direction`` is the car's, for where its rear bumper is; ``road`` the unit vector of
    the road the way the car drives it. ``None`` without a parked car or a direction.
    """
    if roads.parked_car is None or direction is None:
        return None
    px, py, heading = roads.parked_car
    front_x, front_y = (
        px + PARKED_FRONT_M * math.cos(heading),
        py + PARKED_FRONT_M * math.sin(heading),
    )
    rear_x, rear_y = x - EGO_REAR_M * direction[0], y - EGO_REAR_M * direction[1]
    return (rear_x - front_x) * road[0] + (rear_y - front_y) * road[1]


def score_run(
    roads: Roads, rows: list[dict], *, stop_rule: bool = False, spec: RouteSpec = DEMO
) -> dict:
    """Score one run from its telemetry rows joined to GPS ``x`` and ``y`` (floats).

    Args:
        roads: The world's roads, from :func:`load_roads`.
        rows: One dict per control tick, as :func:`~tools.bend_acceptance.load_run` joins.
        stop_rule: Whether the run had a STOP rule, which must then have held the car.
        spec: The route the run drove.

    Returns:
        The run's numbers, and ``success`` against the criteria in the module docstring.
    """
    route: list[str] = []
    off_road = 0
    lane_offsets: list[float] = []
    gaps: list[float] = []
    holds: list[float] = []
    holds_elsewhere = 0
    lane_change_errors = 0
    clearances: list[float] = []
    first, approach = stop_approach(roads, spec)
    directions = _directions(rows)
    for row, direction in zip(rows, directions, strict=True):
        where = roads.place(row["x"], row["y"])
        if where is None:
            off_road += 1
            continue
        place, located = where
        if not route or route[-1] != place.name:
            route.append(place.name)
        if located is not None and direction is not None:
            along, left, tangent = located
            forwards = direction[0] * math.cos(tangent) + direction[1] * math.sin(tangent) > 0.0
            offset = place.lane_offset(left, forwards)
            driven = along if forwards else place.length_m() - along
            changing = place.name in spec.lane_change_roads and driven < LANE_CHANGE_M
            if place.name in spec.overtake_roads:
                sign = 1.0 if forwards else -1.0
                road = (sign * math.cos(tangent), sign * math.sin(tangent))
                past = _past_parked(roads, row["x"], row["y"], direction, road)
                changing = past is None or past < RETURN_M
            if not changing:
                lane_offsets.append(offset)
            elif not -BODY_LIMIT_M <= offset <= LANE_WIDTH_M + BODY_LIMIT_M:
                lane_change_errors += 1  # the body left our direction's two lanes
        gap = _gap_to_parked(roads, row["x"], row["y"], direction, spec.stop_behind)
        if gap is not None:
            gaps.append(gap)
        if spec.overtake_roads:
            clearance = _clearance_to_parked(roads, row["x"], row["y"], direction)
            if clearance is not None:
                clearances.append(clearance)
        if row.get("stop_phase") == "hold" and _standing(row) and direction:
            front = (row["x"] + EGO_FRONT_M * direction[0], row["y"] + EGO_FRONT_M * direction[1])
            short = first.short_of_line(front, direction, approach)
            if short is None:
                holds_elsewhere += 1
            else:
                holds.append(short)
    last = rows[-1]
    stopped = _standing(last) and float(last["brake"]) >= 0.99
    final_gap = None
    if route and route[-1] == spec.places[-1]:
        final_gap = _gap_to_parked(roads, last["x"], last["y"], directions[-1], spec.stop_behind)
    max_offset = max((abs(o) for o in lane_offsets), default=None)
    result = {
        "route": " > ".join(route),
        "drove_route": tuple(route[: len(spec.places)]) == spec.places,
        "off_road_ticks": off_road,
        "max_lane_offset_m": None if max_offset is None else round(max_offset, 3),
        "lane_change_errors": lane_change_errors,
        "stopped": stopped,
        "final_gap_m": None if final_gap is None else round(final_gap, 2),
        "min_gap_m": round(min(gaps), 2) if gaps else None,
        "min_clearance_m": round(min(clearances), 2) if clearances else None,
        "stop_rule": stop_rule,
        "stop_line_m": round(min(holds), 2) if holds else None,
        "holds_elsewhere": holds_elsewhere,
        "end": f"{route[-1] if route else 'off the road'} at ({last['x']:.1f}, "
        f"{last['y']:.1f}), reason {last.get('reason')}",
    }
    if holds_elsewhere:
        stop_sign_ok = False
    elif holds:
        stop_sign_ok = 0.0 <= min(holds) and max(holds) <= MAX_STOP_SHORT_M
    else:
        # With a STOP rule, a run it never held fails rather than passes.
        stop_sign_ok = not stop_rule
    result["success"] = bool(
        result["drove_route"]
        and off_road == 0
        and max_offset is not None
        and max_offset <= BODY_LIMIT_M
        and lane_change_errors == 0
        and stopped
        and final_gap is not None
        and MIN_GAP_M <= final_gap <= MAX_GAP_M
        and min(gaps) >= MIN_GAP_M
        and (not spec.overtake_roads or (clearances and min(clearances) >= MIN_CLEARANCE_M))
        and stop_sign_ok
        and (spec.final_reason is None or last.get("reason") == spec.final_reason)
    )
    return result


RUNNER_ARGS_FILE = "runner_args.txt"
"""The runner's extra options, one per line, as ``run`` recorded them in its folder."""

ROUTE_FILE = "route.txt"
"""The name of the route in :data:`ROUTES` that ``run`` drove, as it recorded it."""


def route_recorded(folder: Path) -> RouteSpec:
    """The route ``run`` recorded for ``folder``; the demonstration route if none."""
    path = folder / ROUTE_FILE
    return ROUTES[path.read_text(encoding="utf-8").strip()] if path.exists() else DEMO


def world_roads(spec: RouteSpec) -> Roads:
    """The roads of the route's world, from the repository's ``worlds/``."""
    return load_roads((REPO_ROOT / "worlds" / f"{spec.world}.wbt").read_text(encoding="utf-8"))


def _read_status(stem: Path) -> str | None:
    path = Path(f"{stem}.status")
    return path.read_text(encoding="utf-8").strip() if path.exists() else None


def stop_rule_requested(folder: Path) -> bool:
    """Whether ``run`` gave the runner ``--stop-rule``, or ``--stop-rule=...``, for ``folder``."""
    path = folder / RUNNER_ARGS_FILE
    if not path.exists():
        return False
    args = path.read_text(encoding="utf-8").splitlines()
    return any(arg == "--stop-rule" or arg.startswith("--stop-rule=") for arg in args)


def score_folder(
    folder: Path,
    roads: Roads,
    starts: Sequence[str] = tuple(STARTS),
    stop_rule: bool | None = None,
    spec: RouteSpec | None = None,
) -> tuple[list[dict], bool]:
    """Score the expected runs in a folder written by ``run``; return the rows and verdict.

    A run is a failure, never skipped, when it is missing, when its controller did not
    exit cleanly, or when its logs cannot be scored. With all five starts the verdict
    asks for :data:`~tools.bend_acceptance.PASS_RUNS` successes; with fewer, a quick
    check, every run must succeed. ``stop_rule`` and ``spec`` default to what ``run``
    recorded.
    """
    if stop_rule is None:
        stop_rule = stop_rule_requested(folder)
    if spec is None:
        spec = route_recorded(folder)
    results = []
    for tag in starts:
        stem = folder / f"{spec.world}__{tag}"
        status = _read_status(stem)
        if status is None:
            result = {"success": False, "end": "missing: no record of this run"}
        elif status != "ok":
            result = {"success": False, "end": f"controller {status}, see {stem.name}.log"}
        else:
            try:
                rows = load_run(Path(f"{stem}_telemetry.csv"), Path(f"{stem}_gps.csv"))
                result = score_run(roads, rows, stop_rule=stop_rule, spec=spec)
            except (FileNotFoundError, ValueError) as error:
                result = {"success": False, "end": f"not scored: {error}"}
        results.append({"start": tag, **result})
    needed = PASS_RUNS if set(starts) == set(STARTS) else len(starts)
    return results, sum(r["success"] for r in results) >= needed


def print_report(
    folder: Path,
    results: list[dict],
    passed: bool,
    starts: Sequence[str] = tuple(STARTS),
    spec: RouteSpec = DEMO,
) -> None:
    print(f"\n== {folder}")
    print(f"{spec.world}: {sum(r['success'] for r in results)}/{len(results)} succeed")
    for r in results:
        passing = f"clearance {r.get('min_clearance_m')} m, " if spec.overtake_roads else ""
        change = ""
        if spec.lane_change_roads:
            change = f" (lane change errors {r.get('lane_change_errors')})"
        print(
            f"  {'PASS' if r['success'] else 'FAIL'} {r['start']:15s} "
            f"route {r.get('drove_route')}, lane max {r.get('max_lane_offset_m')} m{change}, "
            f"off road {r.get('off_road_ticks')}, stopped {r.get('stopped')}, "
            f"gap {r.get('final_gap_m')} m (min {r.get('min_gap_m')}), {passing}"
            f"stop line {r.get('stop_line_m')} m (held elsewhere {r.get('holds_elsewhere')}); "
            f"{r['end']}"
        )
    if set(starts) == set(STARTS):
        print(f"verdict: {'PASS' if passed else 'FAIL'} (needs {PASS_RUNS} of 5)")
    else:
        outcome = "every run succeeded" if passed else "FAIL"
        print(
            f"quick check: {outcome} ({len(starts)} of 5 starts). "
            "This is not the acceptance verdict: run all five starts before pushing."
        )


def write_summary(path: Path, results: list[dict]) -> None:
    fields = [
        "start",
        "success",
        "drove_route",
        "route",
        "off_road_ticks",
        "max_lane_offset_m",
        "lane_change_errors",
        "stopped",
        "final_gap_m",
        "min_gap_m",
        "min_clearance_m",
        "stop_line_m",
        "holds_elsewhere",
        "end",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


# --- the whole protocol -------------------------------------------------------------------------


def write_start_worlds(out: Path, spec: RouteSpec = DEMO) -> list[Path]:
    """Write the route's world at every start pose into ``out``; return the paths.

    Webots looks for a world's own controllers in ``controllers/`` beside its folder, so
    the repository's (the showcase's pedestrian) are copied there too. A copy rather than
    a link, which Windows may refuse.
    """
    out.mkdir(parents=True, exist_ok=True)
    text = (REPO_ROOT / "worlds" / f"{spec.world}.wbt").read_text(encoding="utf-8")
    controllers = REPO_ROOT / "controllers"
    if controllers.is_dir():
        shutil.copytree(controllers, out.parent / "controllers", dirs_exist_ok=True)
    paths = []
    for tag, (lateral_m, yaw_deg) in STARTS.items():
        path = out / f"{spec.world}__{tag}.wbt"
        path.write_text(start_world(text, lateral_m, yaw_deg), encoding="utf-8")
        paths.append(path)
    return paths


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

    spec = ROUTES[args.route]
    seconds = spec.seconds if args.seconds is None else args.seconds
    out = args.out.expanduser().resolve()
    worlds = write_start_worlds(out / "worlds", spec)
    folder = out / f"{args.route}_route"
    # Fresh outputs: a file left by an earlier run must never be scored as this one.
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    (folder / RUNNER_ARGS_FILE).write_text(
        "".join(f"{arg}\n" for arg in args.runner_args), encoding="utf-8"
    )
    (folder / ROUTE_FILE).write_text(f"{args.route}\n", encoding="utf-8")
    starts = tuple(tag for tag in STARTS if tag in (args.starts or STARTS))
    for world in worlds:
        tag = world.stem.split("__")[1]
        if tag not in starts:
            continue
        stem = folder / world.stem
        print(f"{time.strftime('%H:%M:%S')} {stem.name}", flush=True)
        mode = "--mode=fast" if args.fast else "--mode=realtime"
        show = getattr(args, "show", False)
        webots_args = [str(webots), f"--port={args.port}"]
        if not show:
            webots_args.append("--batch")
        webots_args.extend([mode, str(world)])
        webots_process = subprocess.Popen(
            webots_args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            with open(f"{stem}.log", "w", encoding="utf-8") as log:
                completed = subprocess.run(
                    controller_command(
                        controller,
                        stem,
                        seconds,
                        [*spec.runner_args(), *args.runner_args],
                        args.port,
                        show=show,
                    ),
                    cwd=REPO_ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                    check=False,
                )
            status = run_status(completed.returncode, stem, seconds)
        except subprocess.TimeoutExpired:
            status = f"timed out after {args.timeout:g} s"
        finally:
            _close_webots(webots_process)
        Path(f"{stem}.status").write_text(status + "\n", encoding="utf-8")
        if status != "ok":
            print(f"  {stem.name}: {status}, see {stem}.log", flush=True)
    results, passed = score_folder(folder, world_roads(spec), starts, spec=spec)
    write_summary(folder / "summary.csv", results)
    print_report(folder, results, passed, starts, spec)
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="open, drive and score the route from every start")
    run.add_argument(
        "--route",
        choices=sorted(ROUTES),
        default="demo",
        help=(
            "demo: the stage-1 route (default); showcase: the showcase world's route; "
            "showcase_overtake: on past the parked car with --overtaker; the *_destination "
            "routes: the same, their turns planned by A* on the road map"
        ),
    )
    run.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "city_acceptance")
    run.add_argument(
        "--starts",
        nargs="+",
        choices=sorted(STARTS),
        help="only these start poses, for a quick check (default: all five)",
    )
    run.add_argument("--seconds", type=float, help="default: 60 for demo, 120 for showcase")
    run.add_argument("--timeout", type=float, default=600.0, help="seconds per run")
    run.add_argument("--webots-home", help="default: $WEBOTS_HOME, else the usual install path")
    run.add_argument("--fast", action="store_true", help="run Webots in fast mode")
    run.add_argument("--port", type=int, default=1234, help="Webots and extern-controller port")
    run.add_argument(
        "--show",
        action="store_true",
        help=(
            "Open the Webots view and the two OpenCV windows, and pass --gps-hz 5 so the "
            "minimap shows the car. Use with --route showcase_destination for route planning."
        ),
    )
    run.add_argument(
        "runner_args",
        nargs=argparse.REMAINDER,
        help="after '--': more options for the runner, e.g. -- --stop-rule ...",
    )

    score = commands.add_parser("score", help="score a folder 'run' wrote, e.g. demo_route")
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
    spec = route_recorded(args.folder)
    starts = tuple(tag for tag in STARTS if tag in (args.starts or STARTS))
    results, passed = score_folder(args.folder, world_roads(spec), starts, spec=spec)
    print_report(args.folder, results, passed, starts, spec)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()

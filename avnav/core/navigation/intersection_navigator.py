"""Crossing an intersection from perception alone (issue #26). Workstream E.

Lane following needs lane markings, and an intersection has none: the lane is lost at its
edge and the controller stops the car. The navigator recognises that moment from
perception, picks a turn from a seeded random sequence, and supplies a path through the
intersection that the controller pursues without a lane. Once the lane is seen again on
the exit road, lane following takes over.

**Recognising an intersection.** All of these must hold on one tick:
- the car has averaged under ``start_speed_mps`` over the last ``settle_s``, which the
  lane-loss stop brings about, and it was following a lane within ``recent_lane_s`` of
  driving. An average, as the lane can come back for a moment at the edge, and the
  controller then drives on: with MPC the car crept to the edge in bursts of up to 1.4 m/s
  (#51). Driving time, as the clock stops while the car stands: a STOP rule's hold, or a
  wait at a red light, does not age the lane, nor the road's direction and bend (below);
- the lane is invalid on this tick. At an intersection's edge the lane comes and goes,
  a crossing's stripes now and then reading as one, so it is not required to stay lost;
- the semantic mask still shows road straight ahead, and lane markings on at least
  ``min_line_fraction`` of the ground in view. Where the road ends, the segmenter can label
  bare grass as road when no road is left in sight, but it never draws markings there:
  none on any of 5,000 ticks stopped at the bend worlds' road ends. Held by the STOP
  rule 1.2 to 1.6 m before the city's stop line, the car sees markings on only 0.2 to
  1.1% of the ground, so the threshold is 0.1%;
- the last lanes the car followed closely ran straight, their centre lines curving by
  no more than ``max_bend_curvature`` (see below). The lane is lost in bends too, and in
  a right-hand bend the road opens on the right as it curves. A bend still shows: the
  lane tracker sees it 8 to 25 m ahead, so most of the lanes before a loss in a bend are
  curved. So no crossing starts from an arm reached on a bend: in the city, 17's north
  and west arms and 16's east and south (measured after road(15)'s bend: 0.0097 1/m).
  The route planner plans no crossing from them
  (:meth:`~avnav.core.navigation.route_planner.RoadMap.approach_is_straight`);
- the road's direction is known (see below);
- the road opens on the right within ``max_approach_m``: that is the near edge of the
  crossing road.

**Where the crossing starts.** The lane is not lost only at an intersection's edge. In
the city, a zebra crossing 11 m before one hides the lane too, and a car stopped there
that turned at once would turn off the road. So the path starts where the road opens
on the right, measured in the mask projected onto the ground with the camera's
calibration (a flat road, as the lane tracker assumes): the share of road in a strip
``side_band_m`` to the right of the car, in ``_SIDE_BIN_M`` steps ahead of the rear
axle. Up to that point the path runs straight on.

**Into the blind zone.** The camera sees no ground nearer than about 8 m ahead of the
rear axle, and the lane-loss stop does not always leave the car at the edge: with #47's
lane tracking, the city car stopped 2.3 m earlier than on ``main``, with the edge 2.6 m
ahead and already in that blind zone. It turned at once and ended on the exit road's
kerb. So the strip is measured on every fresh mask, not only once the car has stopped.
Where the road opens beyond the nearest ground in view, that point is kept, the last one
seen before the road shows open at the nearest ground, and moved with the ego-motion
every tick, as the lane map moves its points, until it is behind the rear axle. When the
strip shows road at the nearest ground in view, the path runs straight up to the point
kept and turns there. Without one, the car is at the edge and the path turns at once.

**Aligned with the road.** The lane-loss stop can leave the car turned against the road:
in the city it stopped 13 degrees to the right, and a path drawn straight ahead of it led
into the barrier of the road it turned into. So the navigator keeps the road's direction
in the vehicle frame. Each fresh lane the car follows closely, within
``aligned_offset_m`` and ``aligned_heading_rad``, is one reading of it, minus the lane's
heading error, and of the road's bend, its centre line's curvature. Every tick the gyro's
heading change since is taken off the readings, as the lane map moves its points. The
road's direction is the median of the last ``road_lanes`` readings within
``recent_lane_s``, and its bend the median of the last ``road_lanes`` bends measured in
that time: a centre line spanning less than ``_MIN_BEND_SPAN_M`` measures none, as near
the city's zebra crossings. There, the crossing's stripes once read as a lane followed
closely, 7.7 degrees off the road and curved, and on its own that reading kept any
crossing from starting (#51's city run with MPC). The path and the strip on the right
are laid out along that direction. Without one, from a lane followed closely within
``recent_lane_s`` and unbroken ego-motion since, no crossing starts: laid out along the
car's own heading, the path could point into a barrier again. The car stays stopped
until a fresh lane, followed closely, gives the direction back.

**The path.** It is drawn in the vehicle frame (rear axle, x forward, y left) where the
crossing starts, and moved with the ego-motion every tick, as the lane map moves its
points. Along the road, it runs straight up to the crossing road, then:
- for a **straight** crossing, a further line of ``straight_m``;
- for a **turn**, a quarter circle followed by ``exit_m`` of straight road.
- **The radii.** No map is read. The radii come from the road standard of the Webots
  city (21.5 m wide roads of four ``lane_width_m`` lanes, intersections as wide as the
  roads) and from the car being in the right-hand lane at the intersection's edge:
  - a left turn of radius ``left_radius_m`` ends in the right-hand lane of the left road;
  - the right-hand lane of the right road would need a radius of about 2.6 m, tighter than
    the car can turn, so a right turn of ``right_radius_m`` ends in that road's inner lane.
    Its exit then moves one lane to the right over ``lane_change_m``, before the
    ``exit_m`` of straight road. Lane following could not take over in the inner lane:
    beside the double centre line the lane tracker finds no lane, in masks captured in
    the inner lanes of both roads the city's right turns lead into, while it does in the
    right-hand lane.

**Limitations, all deliberate for the demonstration:**
- Every intersection is assumed to have four arms, which is true of both in the city
  world. Where the road does not open on the right, no crossing starts; a missing left
  or straight-on arm is not detected.
- The camera sees no ground nearer than about 8 m ahead of the rear axle, so an edge
  first seen closer than that counts as reached.
- An intersection at the end of a bend is not recognised.
- Traffic lights are not read. The STOP rule and the obstacle safety still stop the car
  during a crossing, because the controller obeys a STOP decision before anything else.
"""

from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from avnav.core.common import CameraIntrinsics, EgoMotion, LaneResult, SegmentationClass

TURNS = ("left", "straight", "right")
"""The turns the navigator can take at a four-way intersection."""

MAX_BEND_CURVATURE = 0.008
"""The default ``max_bend_curvature``, in 1/m. The route planner applies the same limit to
the map's roads, so that it plans no crossing from an arm the navigator would not start
from (:meth:`~avnav.core.navigation.route_planner.RoadMap.approach_is_straight`)."""

_PATH_STEP_M = 0.5
_ROAD_CLASSES = (int(SegmentationClass.ROAD), int(SegmentationClass.LANE_LINE))
_SIDE_BIN_M = 0.5
"""Length of road ahead over which the right-hand strip's road share is measured."""
_MIN_BIN_PIXELS = 40
"""Fewer ground pixels than this in a step leave its road share unmeasured."""
_MIN_BEND_SPAN_M = 6.0
"""Shortest centre line whose bend is measured, as the lane tracker fits no curve below."""
_STANDING_MPS = 0.1
"""Slower than this the car stands, and the driving clock that ages its readings stops."""


@dataclass(frozen=True)
class RoutePath:
    """The navigator's path through an intersection, from the rear axle; empty when idle."""

    valid: bool
    points: tuple[tuple[float, float], ...] = ()
    turn: str | None = None


def turn_path(
    turn: str,
    *,
    straight_m: float,
    left_radius_m: float,
    right_radius_m: float,
    exit_m: float,
    approach_m: float = 0.0,
    lane_width_m: float = 0.0,
    lane_change_m: float = 0.0,
) -> list[tuple[float, float]]:
    """Points of one crossing in the vehicle frame where it starts, about ``_PATH_STEP_M`` apart.

    The first ``approach_m`` runs straight on, up to the crossing road; the turn follows.
    After a right turn's arc, the path moves ``lane_width_m`` to the right over
    ``lane_change_m`` along a half cosine, so that its heading stays continuous.

    Raises:
        ValueError: For a turn not in :data:`TURNS`, or a negative ``approach_m``.
    """
    if not (math.isfinite(approach_m) and approach_m >= 0.0):
        raise ValueError("approach_m must be finite and not negative")
    if turn not in TURNS:
        raise ValueError(f"unknown turn {turn!r}; expected one of {TURNS}")
    points = [(i * _PATH_STEP_M, 0.0) for i in range(math.ceil(approach_m / _PATH_STEP_M))]
    if turn == "straight":
        count = int(straight_m / _PATH_STEP_M) + 1
        return points + [(approach_m + i * _PATH_STEP_M, 0.0) for i in range(count)]
    radius = left_radius_m if turn == "left" else right_radius_m
    side = 1.0 if turn == "left" else -1.0
    arc_steps = max(2, math.ceil(radius * math.pi / 2.0 / _PATH_STEP_M))
    points += [
        (approach_m + radius * math.sin(a), side * radius * (1.0 - math.cos(a)))
        for a in np.linspace(0.0, math.pi / 2.0, arc_steps + 1)
    ]
    across = approach_m + radius
    along = radius
    if turn == "right" and lane_width_m > 0.0 and lane_change_m > 0.0:
        # Each step moves at most lane_change_m / steps along and pi * lane_width_m /
        # (2 * steps) across, so this many keep the points _PATH_STEP_M apart at most.
        steps = math.ceil(math.hypot(lane_change_m, math.pi * lane_width_m / 2.0) / _PATH_STEP_M)
        for i in range(1, steps + 1):
            u = i / steps
            shift = lane_width_m * (1.0 - math.cos(math.pi * u)) / 2.0
            points.append((across - shift, side * (along + u * lane_change_m)))
        across -= lane_width_m
        along += lane_change_m
    for i in range(1, int(exit_m / _PATH_STEP_M) + 1):
        points.append((across, side * (along + i * _PATH_STEP_M)))
    return points


def ground_grid(shape: tuple[int, int], camera: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray]:
    """Where every pixel of an image of ``shape`` meets a flat road, in the vehicle frame.

    The same pinhole and flat-ground model as the lane tracker's pixel projection, for a
    whole image at once. Returns ``(forward, left)`` arrays in metres, ``forward`` from the
    rear axle; both are NaN for pixels on or above the horizon.
    """
    rows, columns = np.mgrid[0 : shape[0], 0 : shape[1]].astype(float)
    image_x = (columns - camera.cx) / camera.fx
    image_y = (rows - camera.cy) / camera.fy
    sin_pitch = math.sin(camera.pitch_rad)
    cos_pitch = math.cos(camera.pitch_rad)
    denominator = sin_pitch + cos_pitch * image_y
    scale = np.full(denominator.shape, np.nan)
    np.divide(camera.height_m, denominator, out=scale, where=denominator > 0.0)
    forward = scale * (cos_pitch - sin_pitch * image_y)
    left = -scale * image_x
    behind = ~(forward > 0.0)
    forward[behind] = np.nan
    left[behind] = np.nan
    return forward + camera.forward_offset_m, left


class IntersectionNavigator:
    """Detects an intersection where the lane ends and supplies a path across it.

    Args:
        seed: Seeds the random choice of turns, so a run repeats exactly.
        turns: A fixed sequence of turns from :data:`TURNS`, taken in order and then
            repeated; ``None`` draws each turn at random from ``seed``.
        settle_s: How long the car must have averaged under ``start_speed_mps``.
        start_speed_mps: The car must have averaged under this over ``settle_s``, i.e.
            stopped by the lane loss or creeping at the edge of the intersection.
        recent_lane_s: The lane must have been valid within this much driving, so a car
            that never had a lane does not start crossing; also how long a reading of the
            road's direction and bend lasts. The clock stops while the car stands.
        road_ahead_fraction: Share of road pixels needed in the mask's band ahead.
        min_line_fraction: Share of lane-marking pixels needed on the ground in view.
        side_band_m: ``(near, far)`` distances to the right of the car between which the
            road must open: beyond the right-hand lane's edge, about 2.7 m away.
        side_road_fraction: Share of road at which that strip counts as open.
        max_approach_m: Farthest the crossing road may be from the rear axle; past this
            the road ahead is not taken for an intersection.
        aligned_offset_m: Largest lane offset at which a lane gives the road's direction.
        aligned_heading_rad: Largest lane heading error at which it does.
        road_lanes: How many of the last such lanes give the road's direction, and how
            many of their last bends its bend, by their medians.
        max_bend_curvature: Largest median curvature, in 1/m, of those lanes' centre lines
            at which the lane's end can be an intersection.
        straight_m: Length of a straight crossing.
        left_radius_m: Radius of a left turn.
        right_radius_m: Radius of a right turn.
        exit_m: Straight road after a turn's arc, and after a right turn's lane change.
        lane_width_m: Width of one lane, by which a right turn's exit moves to the right.
        lane_change_m: Length of road over which it does so.
        handover_frames: Consecutive valid-lane updates, late in the crossing, after which
            lane following takes over.
        handover_progress: Share of the path that must be behind the car before a valid
            lane can end the crossing.
        timeout_s: A crossing still unfinished after this long is abandoned, and the car
            then stops as on any lane loss.
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        turns: Sequence[str] | None = None,
        settle_s: float = 1.0,
        start_speed_mps: float = 1.0,
        recent_lane_s: float = 10.0,
        road_ahead_fraction: float = 0.35,
        min_line_fraction: float = 0.001,
        side_band_m: tuple[float, float] = (3.3, 6.0),
        side_road_fraction: float = 0.6,
        max_approach_m: float = 25.0,
        aligned_offset_m: float = 1.0,
        aligned_heading_rad: float = 0.15,
        road_lanes: int = 5,
        max_bend_curvature: float = MAX_BEND_CURVATURE,
        straight_m: float = 35.0,
        left_radius_m: float = 18.8,
        right_radius_m: float = 8.0,
        exit_m: float = 15.0,
        lane_width_m: float = 5.375,
        lane_change_m: float = 20.0,
        handover_frames: int = 10,
        handover_progress: float = 0.6,
        timeout_s: float = 40.0,
    ) -> None:
        for turn in turns or ():
            if turn not in TURNS:
                raise ValueError(f"unknown turn {turn!r}; expected one of {TURNS}")
        if turns is not None and not turns:
            raise ValueError("turns must not be empty; pass None for random turns")
        for name, value in (
            ("straight_m", straight_m),
            ("left_radius_m", left_radius_m),
            ("right_radius_m", right_radius_m),
            ("exit_m", exit_m),
            ("lane_width_m", lane_width_m),
            ("lane_change_m", lane_change_m),
            ("max_approach_m", max_approach_m),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive")
        if not 0.0 < side_band_m[0] < side_band_m[1]:
            raise ValueError("side_band_m must be (near, far) with 0 < near < far")
        if road_lanes < 1:
            raise ValueError("road_lanes must be at least 1")
        self.seed = seed
        self.turns = tuple(turns) if turns is not None else None
        self.settle_s = settle_s
        self.start_speed_mps = start_speed_mps
        self.recent_lane_s = recent_lane_s
        self.road_ahead_fraction = road_ahead_fraction
        self.min_line_fraction = min_line_fraction
        self.side_band_m = side_band_m
        self.side_road_fraction = side_road_fraction
        self.max_approach_m = max_approach_m
        self.aligned_offset_m = aligned_offset_m
        self.aligned_heading_rad = aligned_heading_rad
        self.road_lanes = road_lanes
        self.max_bend_curvature = max_bend_curvature
        self.straight_m = straight_m
        self.left_radius_m = left_radius_m
        self.right_radius_m = right_radius_m
        self.exit_m = exit_m
        self.lane_width_m = lane_width_m
        self.lane_change_m = lane_change_m
        self.handover_frames = handover_frames
        self.handover_progress = handover_progress
        self.timeout_s = timeout_s
        self.crossings: list[str] = []
        """Every turn taken, in order, for telemetry and tests."""
        self._grid_for: tuple[tuple[int, int], CameraIntrinsics] | None = None
        self._grid: tuple[np.ndarray, np.ndarray] | None = None
        self.reset()

    def reset(self) -> None:
        """Forget the crossing and restart the turn sequence, for a simulation reset."""
        self._rng = random.Random(self.seed)
        self._turn_index = 0
        self._points: list[tuple[float, float]] = []
        self._turn: str | None = None
        self._path_length_m = 0.0
        self._started_s: float | None = None
        self._travelled: deque[tuple[float, float]] = deque()
        # (time, metres travelled since the crossing ended) for each idle tick of the last
        # settle_s, and the one before them.
        self._driving_s = 0.0
        # Seconds driven, faster than _STANDING_MPS, over the idle ticks since the reset.
        self._last_idle_s: float | None = None
        self._last_valid_lane_driving_s: float | None = None
        self._valid_streak = 0
        self._yaw_rad = 0.0
        # The gyro's heading change since the readings below began.
        self._road_reads: deque[tuple[float, float]] = deque(maxlen=self.road_lanes)
        # (the road's direction plus _yaw_rad at the reading, _driving_s at the reading)
        self._road_bends: deque[tuple[float, float]] = deque(maxlen=self.road_lanes)
        # (the size of a bend measured, _driving_s at its reading)
        self._opening: tuple[float, float] | None = None
        # Where the road last opened on the right beyond the nearest ground in view.
        self._opening_reached = False
        # Whether a mask has since shown the road open at the nearest ground in view.
        self.crossings = []
        self.last_road_fraction: float | None = None
        """Share of road in the mask's band ahead at the last update, for telemetry."""
        self.last_line_fraction: float | None = None
        """Share of lane markings on the ground in view at the last update."""
        self.last_approach_m: float | None = None
        """How far ahead the road opened on the right when the crossing under way started,
        or at this idle tick; ``None`` when it did not open or was not measured."""
        self.last_side_measured = False
        """Whether this idle tick measured the right-hand strip, for telemetry."""
        self.last_road_heading_rad: float | None = None
        """The road's direction the crossing under way was laid out along, for telemetry."""
        self.last_junction_ahead = False
        """Whether this idle tick, with the lane lost, had everything a crossing needs but
        the wait: road and lane markings beyond the lane's end, soon after a straight lane
        was followed, with the road's direction known. Then the car is waiting at a
        junction, not lost mid-road or in a bend. Once it has stood long enough and the road
        does not open, it is cleared, as no crossing will start. For the overlay."""
        self.last_crossing_completed = False
        """Whether the crossing ended successfully on the most recent update.

        A route whose points were consumed, or a late valid lane handover, completes the
        crossing. A timeout or unavailable ego-motion merely abandons it and leaves this
        false, so map localisation does not advance to a road the car may never have
        reached (#62, N4).
        """

    @property
    def active(self) -> bool:
        """Whether a crossing is under way."""
        return self._turn is not None

    def path(self) -> RoutePath:
        """The rest of the crossing's path, or an invalid one when no crossing is under way."""
        if not self.active:
            return RoutePath(valid=False)
        return RoutePath(valid=True, points=tuple(self._points), turn=self._turn)

    def road_ahead(self, mask: np.ndarray | None) -> bool:
        """Whether the semantic mask shows road straight ahead of the car.

        The band is the middle third of the image's width, between 55% and 75% of its
        height: with the Webots camera level, the road about 15 to 65 m ahead.
        """
        self.last_road_fraction = None
        if mask is None or mask.ndim != 2 or mask.size == 0:
            return False
        height, width = mask.shape
        band = mask[int(0.55 * height) : int(0.75 * height), width // 3 : 2 * width // 3]
        if band.size == 0:
            return False
        self.last_road_fraction = float(np.isin(band, _ROAD_CLASSES).mean())
        return self.last_road_fraction >= self.road_ahead_fraction

    def _ground(
        self, shape: tuple[int, int], camera: CameraIntrinsics
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._grid is None or self._grid_for != (shape, camera):
            self._grid = ground_grid(shape, camera)
            self._grid_for = (shape, camera)
        return self._grid

    def markings_in_view(self, mask: np.ndarray, camera: CameraIntrinsics) -> bool:
        """Whether lane markings cover ``min_line_fraction`` of the ground in view."""
        forward, _ = self._ground(mask.shape, camera)
        ground = np.isfinite(forward)
        if not ground.any():
            self.last_line_fraction = None
            return False
        lines = mask[ground] == int(SegmentationClass.LANE_LINE)
        self.last_line_fraction = float(lines.mean())
        return self.last_line_fraction >= self.min_line_fraction

    def approach_distance(
        self, mask: np.ndarray, camera: CameraIntrinsics, road_heading_rad: float = 0.0
    ) -> float | None:
        """How far ahead of the rear axle the road opens on the right, or ``None``.

        Distances run along the road, which points ``road_heading_rad`` to the left of the
        car, and the strip lies to the right of that direction. Steps of ``_SIDE_BIN_M``
        from the nearest ground in view outwards. The road has
        opened at the first step whose strip, and the next measured one, are at least
        ``side_road_fraction`` road. When that is the nearest step, the edge is at or
        behind the nearest ground in view, so the distance is 0. ``None`` when the strip
        stays closed up to ``max_approach_m``.
        """
        forward, left = self._ground(mask.shape, camera)
        if road_heading_rad:
            cos_h, sin_h = math.cos(road_heading_rad), math.sin(road_heading_rad)
            forward, left = forward * cos_h + left * sin_h, left * cos_h - forward * sin_h
        near, far = self.side_band_m
        strip = np.isfinite(forward) & (left <= -near) & (left >= -far)
        strip &= forward < self.max_approach_m
        self.last_approach_m = None
        self.last_side_measured = True
        if not strip.any():
            return None
        start = float(forward[strip].min())
        steps = ((forward[strip] - start) / _SIDE_BIN_M).astype(int)
        road = np.isin(mask[strip], _ROAD_CLASSES)
        pixels = np.bincount(steps)
        shares = np.bincount(steps, weights=road) / np.maximum(pixels, 1)
        measured = [i for i in range(len(pixels)) if pixels[i] >= _MIN_BIN_PIXELS]
        for k, i in enumerate(measured):
            following = measured[k + 1] if k + 1 < len(measured) else None
            if shares[i] >= self.side_road_fraction and (
                following is None or shares[following] >= self.side_road_fraction
            ):
                self.last_approach_m = 0.0 if k == 0 else start + i * _SIDE_BIN_M
                return self.last_approach_m
        return None

    def _next_turn(self) -> str:
        if self.turns is not None:
            turn = self.turns[self._turn_index % len(self.turns)]
        else:
            turn = self._rng.choice(TURNS)
        self._turn_index += 1
        return turn

    def _start(self, timestamp: float, approach_m: float, road_heading_rad: float) -> None:
        self._turn = self._next_turn()
        along_the_road = turn_path(
            self._turn,
            straight_m=self.straight_m,
            left_radius_m=self.left_radius_m,
            right_radius_m=self.right_radius_m,
            exit_m=self.exit_m,
            approach_m=approach_m,
            lane_width_m=self.lane_width_m,
            lane_change_m=self.lane_change_m,
        )
        cos_h, sin_h = math.cos(road_heading_rad), math.sin(road_heading_rad)
        self._points = [(x * cos_h - y * sin_h, x * sin_h + y * cos_h) for x, y in along_the_road]
        self.last_road_heading_rad = road_heading_rad
        self.last_junction_ahead = False  # Crossing now, no longer waiting at the junction.
        self._path_length_m = _length(self._points)
        self._started_s = timestamp
        self._valid_streak = 0
        self.crossings.append(self._turn)

    def _finish(self) -> None:
        # The road's direction and bend, and its opening, belonged to the road before the
        # intersection.
        self._road_reads.clear()
        self._road_bends.clear()
        self._opening = None
        self._opening_reached = False
        self._turn = None
        self._points = []
        self._started_s = None
        self._travelled.clear()
        self._last_idle_s = None
        self._valid_streak = 0

    def update(
        self,
        *,
        lane: LaneResult,
        mask: np.ndarray | None,
        motion: EgoMotion | None,
        timestamp: float,
        speed: float,
        lane_fresh: bool,
        camera: CameraIntrinsics | None = None,
        since_capture: EgoMotion | None = None,
    ) -> None:
        """Advance by one control tick.

        Args:
            lane: The lane the pipeline would follow this tick.
            mask: The latest semantic mask, or ``None`` without one.
            camera: The calibration ``mask`` was taken with, to place it on the ground;
                without it no crossing starts.
            since_capture: The motion from the capture of a fresh ``mask`` to this tick,
                for a mask perceived asynchronously; ``None`` when it was captured on this
                tick. An invalid motion leaves the mask unused for the opening kept.
            motion: The ego-motion since the previous tick; ``None`` or invalid ends a
                crossing, since its path can no longer be placed.
            timestamp: Simulation time of this tick.
            speed: Ego speed.
            lane_fresh: Whether ``lane`` comes from a new semantic mask, not a lane held
                between refreshes, so that handover counts lane measurements rather than
                control ticks, and only measured lanes date the last valid lane.
        """
        self.last_crossing_completed = False
        if self.active:
            if motion is None or not motion.valid:
                self._finish()
                return
            moved = [motion.transform_point(f, left) for f, left in self._points]
            ahead = [p for p in moved if p[0] > -1.0]
            self._points = ahead
            remaining = _length([(0.0, 0.0), *ahead]) if ahead else 0.0
            progress = 1.0 - remaining / self._path_length_m if self._path_length_m else 1.0
            if lane_fresh:
                self._valid_streak = self._valid_streak + 1 if lane.valid else 0
            handed_over = (
                self._valid_streak >= self.handover_frames and progress >= self.handover_progress
            )
            timed_out = self._started_s is not None and timestamp - self._started_s > self.timeout_s
            if len(ahead) < 2 or handed_over or timed_out:
                completed = len(ahead) < 2 or handed_over
                self._finish()
                self.last_crossing_completed = completed
                if lane.valid and lane_fresh:
                    self._last_valid_lane_driving_s = self._driving_s
            return

        self._drive(timestamp, speed)
        settled = self._settled(timestamp, speed)
        self._follow_the_road(lane, motion, timestamp, lane_fresh)
        road_heading, road_bend = self._road()
        road_ahead = self.road_ahead(mask)
        self.last_line_fraction = None
        self.last_approach_m = None
        self.last_side_measured = False
        self.last_road_heading_rad = None
        self.last_junction_ahead = False
        if lane_fresh and mask is not None and camera is not None and road_heading is not None:
            self._keep_the_opening(mask, camera, road_heading, since_capture)
        markings = road_ahead and camera is not None and self.markings_in_view(mask, camera)
        if lane.valid:
            if lane_fresh:
                self._last_valid_lane_driving_s = self._driving_s
            return
        had_a_lane = (
            self._last_valid_lane_driving_s is not None
            and self._driving_s - self._last_valid_lane_driving_s <= self.recent_lane_s
        )
        straight = road_bend is not None and road_bend <= self.max_bend_curvature
        aligned = road_heading is not None
        # Everything a crossing needs short of having stood long enough: the car is
        # waiting at a junction, not lost mid-road or in a bend (for the overlay).
        self.last_junction_ahead = bool(had_a_lane and markings and straight and aligned)
        if settled and self.last_junction_ahead:
            approach = self.approach_distance(mask, camera, road_heading)
            if approach == 0.0:
                approach = self._opening_ahead(road_heading)
            if approach is not None:
                self.last_approach_m = approach
                self._start(timestamp, approach, road_heading)
            else:
                # Stood long enough and looked: the road does not open, so no crossing.
                self.last_junction_ahead = False

    def _follow_the_road(
        self, lane: LaneResult, motion: EgoMotion | None, timestamp: float, lane_fresh: bool
    ) -> None:
        """Keep readings of the road's direction and bend, and its opening, between crossings."""
        if motion is None or not motion.valid:
            self._road_reads.clear()
            self._road_bends.clear()
            self._opening = None
            self._opening_reached = False
        else:
            self._yaw_rad += motion.dpsi_rad
            if self._opening is not None:
                self._opening = motion.transform_point(*self._opening)
                if self._opening[0] < 0.0:  # Behind the rear axle: passed.
                    self._opening = None
                    self._opening_reached = False
        if (
            lane_fresh
            and lane.valid
            and abs(lane.lateral_offset) <= self.aligned_offset_m
            and abs(lane.heading_error) <= self.aligned_heading_rad
        ):
            self._road_reads.append((self._yaw_rad - lane.heading_error, self._driving_s))
            bend = _centre_line_curvature(lane.centreline)
            if bend is not None:
                self._road_bends.append((abs(bend), self._driving_s))

    def _drive(self, timestamp: float, speed: float) -> None:
        """Advance the driving clock by this tick, unless the car stands."""
        last = self._last_idle_s
        if last is not None and timestamp > last and abs(speed) >= _STANDING_MPS:
            self._driving_s += timestamp - last
        self._last_idle_s = timestamp

    def _road(self) -> tuple[float | None, float | None]:
        """The road's direction in the vehicle frame and the size of its bend, or ``None``.

        The medians of the readings, and of the bends, within ``recent_lane_s`` of driving.
        """
        now, recent = self._driving_s, self.recent_lane_s
        directions = [d for d, at in self._road_reads if now - at <= recent]
        bends = [b for b, at in self._road_bends if now - at <= recent]
        heading = float(np.median(directions)) - self._yaw_rad if directions else None
        return heading, float(np.median(bends)) if bends else None

    def _settled(self, timestamp: float, speed: float) -> bool:
        """Whether the car has averaged under ``start_speed_mps`` over the last ``settle_s``."""
        travelled = self._travelled
        if travelled:
            last_s, last_m = travelled[-1]
            travelled.append((timestamp, last_m + abs(speed) * max(0.0, timestamp - last_s)))
        else:
            travelled.append((timestamp, 0.0))
        start = timestamp - self.settle_s + 1e-9
        while len(travelled) > 1 and travelled[1][0] <= start:
            travelled.popleft()
        first_s, first_m = travelled[0]
        return (
            first_s <= start and travelled[-1][1] - first_m <= self.start_speed_mps * self.settle_s
        )

    def _keep_the_opening(
        self,
        mask: np.ndarray,
        camera: CameraIntrinsics,
        road_heading_rad: float,
        since_capture: EgoMotion | None,
    ) -> None:
        """Keep where the road opens on the right, when that is beyond the nearest ground.

        The mask was captured ``since_capture`` ago, when the road pointed that much
        further to the left of the car; the point is moved from then to now. It replaces
        the point kept, unless a mask since showed the road open at the nearest ground in
        view: the point kept is then in the blind zone, and an opening farther on, on a
        mask that missed the near one, would move the turn on by the whole blind zone.
        """
        if since_capture is not None and not since_capture.valid:
            return
        heading = road_heading_rad + (0.0 if since_capture is None else since_capture.dpsi_rad)
        distance = self.approach_distance(mask, camera, heading)
        if distance == 0.0:
            self._opening_reached = self._opening is not None
        if not distance or self._opening_reached:
            return
        point = (distance * math.cos(heading), distance * math.sin(heading))
        self._opening = point if since_capture is None else since_capture.transform_point(*point)

    def _opening_ahead(self, road_heading_rad: float) -> float:
        """How far ahead along the road the opening kept lies, or 0 without one ahead."""
        if self._opening is None:
            return 0.0
        return max(0.0, _along(self._opening, road_heading_rad))


def _centre_line_curvature(points: Sequence[tuple[float, float]]) -> float | None:
    """Curvature in 1/m of a quadratic fitted to a centre line, at its nearest point.

    ``None`` for fewer than three points or a span under ``_MIN_BEND_SPAN_M``, too short to
    tell a bend from a straight.
    """
    if len(points) < 3:
        return None
    forward, left = np.asarray(points, dtype=float).T
    if np.ptp(forward) < _MIN_BEND_SPAN_M:
        return None
    second, first, _ = np.polyfit(forward, left, 2)
    slope = 2.0 * second * forward.min() + first
    return float(2.0 * second / (1.0 + slope * slope) ** 1.5)


def _along(point: tuple[float, float], heading_rad: float) -> float:
    """How far ahead of the rear axle ``point`` lies along a road ``heading_rad`` to the left."""
    return point[0] * math.cos(heading_rad) + point[1] * math.sin(heading_rad)


def _length(points: Sequence[tuple[float, float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:], strict=False))

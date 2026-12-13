"""Distance estimation and time to collision. Workstream B.

Distance comes from a robust statistic over the valid depth samples inside a tracked
object's box. Invalid measurements are rejected rather than guessed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from avnav.core.common import (
    CameraIntrinsics,
    LaneResult,
    SafetyLevel,
    SafetyState,
    TrackedObject,
)

_MIN_VALID_SAMPLES = 20
"""Minimum valid depth pixels inside a box before a distance is reported.

Below this the box is mostly sky, mostly a surface glimpsed at the image edge, or
entirely out of the range finder's span; a median of a handful of stray pixels is not a
measurement. Tuning value, not measured on the real sensor -- pending team confirmation,
same caveat as the adapter's pedal-model constants.
"""


def _is_valid_distance(distance_m: float | None) -> bool:
    """A distance worth acting on: present, finite, and not behind the camera.

    ``distance_m is not None`` alone is not enough. ``min()`` treats ``NaN`` as
    incomparable rather than large, so a ``NaN`` reading sorts as the "nearest" object
    ahead of any real, finite one and every threshold check on it evaluates to
    ``False`` -- a hazard three metres away can lose to a NaN and report CLEAR. Infinity
    and negative values are rejected for the same reason: neither can come from
    :func:`estimate_distance` today, but this function must not silently trust a value
    it did not produce itself, from a future caller or a corrupted upstream reading.
    """
    return distance_m is not None and math.isfinite(distance_m) and distance_m >= 0.0


_STOP_DISTANCE_M = 5.0
_STOP_TTC_S = 1.5
_SLOW_DOWN_DISTANCE_M = 15.0
_SLOW_DOWN_TTC_S = 3.0
"""Baseline safety thresholds. Tuning values, not measurements calibrated on the real
vehicle -- pending team confirmation. The distances are from the front bumper when
:func:`assess_safety` knows where it is (``bumper_m``), and from the camera otherwise.
"""

_MAX_COAST_FRAMES = 2
"""Most consecutive missed detector frames for which a tracker's predicted distance is
still acted on. It counts detector frames, so the time span depends on ``--perception-hz``:
about 0.4 s at 5 Hz and 0.5 s at 4 Hz. That is long enough to bridge a single dropped
detection of a lead vehicle without reading CLEAR, short enough that a stale prediction
does not hold the ego back after the object has really gone.
"""

MIN_CLOSING_SPEED_MPS = 0.1
"""Closing speed below which the time to collision is undefined (the gap is not closing).
Shared by the tracker and :func:`assess_safety` so both agree on what "closing" means.
"""


def time_to_collision(
    distance_m: float | None,
    closing_speed_mps: float | None,
    min_closing_speed_mps: float,
) -> float | None:
    """Time to collision in seconds, or ``None`` unless the gap is measurably closing."""
    if distance_m is None or closing_speed_mps is None:
        return None
    if not (math.isfinite(distance_m) and math.isfinite(closing_speed_mps)):
        return None
    if closing_speed_mps < min_closing_speed_mps or distance_m < 0.0:
        return None
    return distance_m / closing_speed_mps


LANE_HALF_WIDTH_M = 1.75
"""Half the width of a lane in the project worlds, in metres."""

_PATH_MARGIN_M = 0.0
"""Extra lateral room on each side of the ego lane before an object stops counting.

Zero, because the lateral position is underestimated. The box's inner edge comes from a
point further down the car's side, but the lateral position is computed with the median
depth inside the box, so the edge is placed too close to the lane. A car parked in the
oncoming lane measured about 2.0 m to its inner edge where the true edge is about 2.8 m, so
any positive margin lets it into the ego lane. Zero is a compromise before the freeze; the
real fix is to compute the lateral extent from the depth of the columns at the box's inner
edge.
"""

EGO_HALF_WIDTH_M = 1.0
"""Half the BmwX5's width, in metres."""

_HEADING_MARGIN_M = 0.5
"""Extra lateral room each side of the ego's width in the straight-ahead corridor."""

_SEVERITY = {SafetyLevel.CLEAR: 0, SafetyLevel.SLOW_DOWN: 1, SafetyLevel.STOP: 2}


def _level_for(obj: TrackedObject, bumper_m: float = 0.0) -> SafetyLevel:
    """The safety level one object alone calls for, from its gap and ``ttc_s``.

    The gap is its distance less ``bumper_m``, the front bumper's distance ahead of the
    camera.
    """
    gap = obj.distance_m - bumper_m
    if gap <= _STOP_DISTANCE_M or (obj.ttc_s is not None and obj.ttc_s <= _STOP_TTC_S):
        return SafetyLevel.STOP
    if gap <= _SLOW_DOWN_DISTANCE_M or (obj.ttc_s is not None and obj.ttc_s <= _SLOW_DOWN_TTC_S):
        return SafetyLevel.SLOW_DOWN
    return SafetyLevel.CLEAR


def lateral_span_m(obj: TrackedObject, camera: CameraIntrinsics) -> tuple[float, float]:
    """The ``(right, left)`` edges of an object at its depth, left-positive from the camera axis.

    Pinhole geometry with the camera's zero pitch: a column ``u`` at planar depth ``d`` lies
    ``-(u - cx) * d / fx`` metres to the left. ``distance_m`` must be valid.
    """
    x_min, _, x_max, _ = obj.bbox
    depth = obj.distance_m
    return -(x_max - camera.cx) * depth / camera.fx, -(x_min - camera.cx) * depth / camera.fx


def lane_centre_left_m(lane: LaneResult, forward_m: float) -> float | None:
    """Where the lane centre is, left-positive, ``forward_m`` ahead of the camera.

    Interpolates the centreline (camera ground-point frame, as ``distance_m`` is), starting
    from the reported offset at the camera. Without centreline points the lane is the
    straight line of the reported offset and heading.

    Returns:
        ``None`` when the lane centre there is unknown: a non-finite value in the lane
        geometry, or ``forward_m`` beyond the farthest centreline point. The centreline is
        not extrapolated, because on a bend a held-last-value or straight-line guess
        puts the lane in the wrong place.
    """
    if not (math.isfinite(lane.lateral_offset) and math.isfinite(lane.heading_error)):
        return None
    if not lane.centreline:
        centre = -lane.lateral_offset - forward_m * math.tan(lane.heading_error)
        return centre if math.isfinite(centre) else None
    points = sorted([(0.0, -lane.lateral_offset), *lane.centreline])
    forwards = [forward for forward, _ in points]
    if not all(math.isfinite(forward) for forward in forwards) or forward_m > forwards[-1]:
        return None
    centre = float(np.interp(forward_m, forwards, [left for _, left in points]))
    return centre if math.isfinite(centre) else None


def _route_gap_m(right: float, left: float, forward: float, route) -> float:
    """Shortest distance from any route point to an object's lateral extent at ``forward``.

    The points are about 0.5 m apart along the route, so this overstates the distance to
    the route line by at most about 0.25 m.
    """
    gap = math.inf
    for along, side in route:
        across = 0.0 if right <= side <= left else min(abs(side - right), abs(side - left))
        gap = min(gap, math.hypot(along - forward, across))
    return gap


def _on_route(obj: TrackedObject, camera: CameraIntrinsics, route) -> bool:
    """Whether an object comes within half a lane of the route the car is following."""
    right, left = lateral_span_m(obj, camera)
    forward = obj.distance_m + camera.forward_offset_m  # from the rear axle, as the route
    reach = max(math.hypot(along, side) for along, side in route)
    if math.hypot(forward, (right + left) / 2.0) > reach:
        return True  # beyond the route's end: unknown, so it counts
    return _route_gap_m(right, left, forward, route) <= LANE_HALF_WIDTH_M + _PATH_MARGIN_M


def in_ego_path(
    obj: TrackedObject,
    camera: CameraIntrinsics | None,
    lane: LaneResult | None,
    route: Sequence[tuple[float, float]] | None = None,
) -> bool:
    """Whether an object is where the ego could drive: in its lane, or dead ahead.

    The lane follows the centreline, so a car ahead on a bend counts. Dead ahead is the
    ego's own width along its current heading, so an object in front of the car still
    counts if the car fails to turn with the lane. Without a calibration or a valid lane
    every object counts, as before: missing a hazard is worse than slowing for one beside
    the road.

    **Through an intersection** the lane is lost, so every object would count, among them
    the cones at a corner the car is turning away from. With a navigator's ``route`` (points
    from the rear axle, the car's path through the crossing) the path is that route
    instead. An object counts when it comes within half a lane of a route point, the same
    width the lane gives, or when it lies beyond the route's farthest point. Dead ahead is
    not a test of its own there, because a turning car is not heading where it will drive.
    The route starts along the car's heading, so an object just in front still counts.

    Limitations, both deliberate:

    * Only the object's current position is judged; lateral motion is not modelled. A
      pedestrian crossing towards the lane counts only once they are within the lane.
    * Where the lane centre is unknown (a non-finite value, or an object beyond the
      farthest centreline point) the object counts rather than being filtered. A distant
      oncoming car in the other lane can therefore trigger ``SLOW_DOWN`` when its TTC is
      under 3 s.
    """
    if camera is not None and route:
        return _on_route(obj, camera, route)
    if camera is None or lane is None or not lane.valid:
        return True
    right, left = lateral_span_m(obj, camera)
    ahead = EGO_HALF_WIDTH_M + _HEADING_MARGIN_M
    if left >= -ahead and right <= ahead:
        return True
    centre = lane_centre_left_m(lane, obj.distance_m)
    if centre is None:
        return True
    half = LANE_HALF_WIDTH_M + _PATH_MARGIN_M
    return left >= centre - half and right <= centre + half


def estimate_distance(bbox: tuple[float, float, float, float], depth: np.ndarray) -> float | None:
    """Estimate the range to an object from the depth samples inside its box.

    Args:
        bbox: Object box as ``(x_min, y_min, x_max, y_max)`` in pixels.
        depth: ``(H, W)`` depth image in metres, where ``NaN`` marks an invalid sample.

    Returns:
        The estimated distance in metres, or ``None`` when too few valid samples exist.
        The estimate is the median of the valid samples, which is robust to the stray
        background or foreground pixels a rectangular box inevitably includes at an
        object's silhouette.
    """
    x_min, y_min, x_max, y_max = bbox
    height, width = depth.shape
    col_start = max(0, int(np.floor(x_min)))
    col_end = min(width, int(np.ceil(x_max)))
    row_start = max(0, int(np.floor(y_min)))
    row_end = min(height, int(np.ceil(y_max)))
    if col_end <= col_start or row_end <= row_start:
        return None

    region = depth[row_start:row_end, col_start:col_end]
    valid = region[np.isfinite(region)]
    if valid.size < _MIN_VALID_SAMPLES:
        return None
    return float(np.median(valid))


def assess_safety(
    objects: list[TrackedObject],
    speed: float,
    *,
    camera: CameraIntrinsics | None = None,
    lane: LaneResult | None = None,
    route: Sequence[tuple[float, float]] | None = None,
    bumper_m: float = 0.0,
) -> SafetyState:
    """Derive the safety state from the most urgent object in the ego's path.

    Every eligible object is judged on its own distance and TTC, and the most severe level
    wins, the nearer object breaking a tie: with per-object closing speeds the nearest
    object need not be the most urgent. With ``camera`` and a valid ``lane``, only objects
    in the ego's path take part (:func:`in_ego_path`): its lane, which follows the
    centreline so a car ahead on a bend still counts, or dead ahead. Lateral motion is not
    modelled, and objects beyond the farthest centreline point are not filtered by lane.

    An object is eligible when it has a valid ``distance_m`` and ``time_since_update`` is at
    most :data:`_MAX_COAST_FRAMES`: a coasting track's predicted distance covers a brief
    missed detection, but an older prediction is ignored. Tentative tracks take part too.

    As a side effect, ``ttc_s`` is recomputed on every such object, including those the path
    filter then excludes, from the ``distance_m`` passed in; any ``ttc_s`` already on the
    object is ignored. The TTC always corresponds to that distance, so keeping ``distance_m``
    current for the ego's present position is the pipeline's responsibility, not this
    function's.

    * With ``closing_speed_mps`` set, ``ttc_s`` is :func:`time_to_collision` of the distance
      and that closing speed, and ``None`` when the gap is not closing.
    * With ``closing_speed_mps`` ``None`` (a new track whose speed is not yet observed),
      ``ttc_s`` is the distance over the ego speed, assuming the object is stationary. That
      is a simplification: it is conservative for a lead vehicle travelling the same way
      (the real closing speed is lower) and optimistic for an oncoming object (the real
      closing speed is higher).

    The distance thresholds apply either way.

    **From the bumper.** With ``bumper_m``, the front bumper's distance ahead of the camera,
    the thresholds and the TTC are measured from the bumper: the room the car has left.
    Without it they are measured from the camera, which leaves out the bonnet, 1.96 m in
    the Webots BMW: stopping at 5 m from the camera left it about 2 m behind a parked car.

    Args:
        objects: Tracked objects for the current frame, with distances populated.
        speed: Current ego speed in metres per second.
        camera: The frame's calibration, to place each object laterally.
        lane: The lane in the same frame as the objects, to know where the ego lane is.
        route: A navigator's route through an intersection, as points from the rear axle,
            while one is under way; it takes the lane's place (see :func:`in_ego_path`).
        bumper_m: How far the front bumper is ahead of the camera, in metres.

    Returns:
        The safety state; ``trigger_id`` and ``trigger_distance`` identify the object
        that triggered it. ``SafetyState()`` (``CLEAR``, no trigger) when no object has
        a valid distance (see :func:`_is_valid_distance`) -- this function cannot tell
        "clear" apart from "unmeasured" any other way, which is a real limitation, not
        a claim that the road is clear.

    Raises:
        ValueError: If ``bumper_m`` is negative or not finite.
    """
    if not (math.isfinite(bumper_m) and bumper_m >= 0.0):
        raise ValueError("bumper_m must be finite and not negative")
    fresh = [
        obj
        for obj in objects
        if _is_valid_distance(obj.distance_m) and obj.time_since_update <= _MAX_COAST_FRAMES
    ]
    for obj in fresh:
        gap = max(0.0, obj.distance_m - bumper_m)
        if obj.closing_speed_mps is None:
            obj.ttc_s = gap / speed if speed > 1e-3 else None
        else:
            obj.ttc_s = time_to_collision(gap, obj.closing_speed_mps, MIN_CLOSING_SPEED_MPS)

    measurable = [obj for obj in fresh if in_ego_path(obj, camera, lane, route)]
    if not measurable:
        return SafetyState()

    trigger = max(
        measurable, key=lambda obj: (_SEVERITY[_level_for(obj, bumper_m)], -obj.distance_m)
    )
    return SafetyState(
        level=_level_for(trigger, bumper_m),
        trigger_id=trigger.track_id,
        trigger_distance=trigger.distance_m,
    )

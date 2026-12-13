"""Moving a perception result from the moment its frame was captured to now.

With asynchronous perception (``Pipeline(async_perception=True)``) the simulation keeps
running while a frame is perceived, so each result arrives one perception period after
its frame was captured and is used until the next one arrives. At 5 Hz and 8 m/s the car
has moved 1.6 to 3.2 m by then. The functions here take the vehicle's motion from the
capture time to now, from
:meth:`~avnav.core.localisation.pose_history.PoseHistory.motion_between`, and return what
the same measurement would read from where the car is now, rather than use it as if it
were current. This is Week 7's predict step (slide 18, "predict through gaps") applied to
a measurement, in the way lidar de-skewing moves each return by the IMU-derived pose at
its own timestamp (slide 38). Workstream E.

The world is assumed static, as :func:`~avnav.core.perception.distance.assess_safety`
already assumes. A vehicle or pedestrian that moved since the capture is placed where it
was then, relative to the road, except that an object with a measured closing speed is
moved by that speed instead (:func:`transport_tracked_objects`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

from avnav.core.common import BBox, CameraIntrinsics, EgoMotion, LaneResult, TrackedObject

CURVATURE_SPAN_M = 6.0
"""Shortest centreline span a lane curvature is estimated from, in metres.

The lane tracker fits a straight line to anything shorter, so its reported offset and
heading then carry no curvature for the centreline points to agree with.
"""


class ObservationWithDepth(Protocol):
    """Frozen perception result that can be transported without a module dependency."""

    bbox: BBox
    distance_m: float | None


def transport_lane(lane: LaneResult, motion: EgoMotion, camera: CameraIntrinsics) -> LaneResult:
    """Return a lane measured at the capture time as it lies relative to the car now.

    The lane centre is modelled as a circular arc (a straight line at zero curvature)
    through the reported offset with the reported heading, its curvature fitted to the
    centreline. Webots roads are built from straight lines and arcs, so the model is
    exact on them. The arc is moved into the current vehicle frame and read again at the
    camera's ground point. Moving only the straight line would be wrong on a bend: after
    3 m on a 30 m bend the lane has turned by 0.1 rad, which the line misses while the
    car's own turn is still subtracted. A quadratic in the forward distance, the
    tracker's own model, is no better here: fitted over 5 to 20 m of that bend it
    overestimates the curvature near the car by 14 per cent, because the far points are
    already steep.

    Args:
        lane: The lane as measured from the captured frame.
        motion: The vehicle's motion from the capture time to now.
        camera: The calibration; its ``forward_offset_m`` places the camera ahead of the
            vehicle origin, about which ``motion`` turns.

    Returns:
        The moved lane. An invalid lane is returned unchanged, since its numbers are
        placeholders. With invalid motion, or a lane that no longer crosses the
        camera's lateral axis, the lane is returned as invalid: where it lies now is
        unknown. ``drivable_mask`` is image-space and stays as captured.
    """
    if not lane.valid:
        return lane
    if not motion.valid:
        return replace(lane, valid=False)

    # The arc passes through A = (0, -lateral_offset) from the camera's ground point,
    # heading at -heading_error, with unit normal n to its left. Every point P on it
    # satisfies curvature * |P - A|**2 == 2 * (P - A) . n, which stays well defined as
    # the curvature goes to zero.
    lever = camera.forward_offset_m
    direction = -lane.heading_error
    normal = (-math.sin(direction), math.cos(direction))
    curvature = _arc_curvature(lane.centreline, (0.0, -lane.lateral_offset), normal)

    # Move A and n into the current frame; A is moved via the vehicle origin.
    anchor_forward, anchor_left = motion.transform_point(lever, -lane.lateral_offset)
    cosine, sine = math.cos(motion.dpsi_rad), math.sin(motion.dpsi_rad)
    normal_forward = cosine * normal[0] + sine * normal[1]
    normal_left = -sine * normal[0] + cosine * normal[1]

    # Where the arc crosses the camera's lateral axis now: P - A = (a, b) with
    # a = lever - anchor_forward, solving curvature * b**2 - 2 * n_left * b + c = 0 for the
    # root that becomes the straight line's as the curvature goes to zero.
    a = lever - anchor_forward
    c = curvature * a * a - 2.0 * a * normal_forward
    discriminant = normal_left * normal_left - curvature * c
    if normal_left <= 0.0 or discriminant < 0.0:
        return replace(lane, valid=False)
    b = c / (normal_left + math.sqrt(discriminant))

    centreline = []
    for point_forward, point_left in lane.centreline:
        moved_forward, moved_left = motion.transform_point(point_forward + lever, point_left)
        centreline.append((moved_forward - lever, moved_left))
    # The arc's tangent there is perpendicular to the gradient of its equation.
    return replace(
        lane,
        lateral_offset=-(anchor_left + b),
        heading_error=-math.atan2(curvature * a - normal_forward, normal_left - curvature * b),
        centreline=centreline,
    )


def transport_observations[Observation: ObservationWithDepth](
    items: Sequence[Observation], motion: EgoMotion, camera: CameraIntrinsics
) -> list[Observation]:
    """Return copies of depth-bearing observations as they would appear from here now.

    Each item with a measured ``distance_m`` (planar depth from the camera) is placed
    in the captured vehicle frame from its box centre and depth, moved, and projected
    back. Its box keeps its physical size: it is rescaled about the new centre by the
    ratio of old to new depth, so a pinhole size check on the box and distance, such as
    the STOP rule's, reads the same physical size as at the capture.

    Args:
        items: Frozen objects, signs or traffic-light readings from the captured frame.
        motion: The vehicle's motion from the capture time to now.
        camera: The calibration of the captured frame.

    Returns:
        New observations; the inputs are not changed. Items without a usable
        distance, or every item when ``motion`` is invalid, are copied unchanged. An
        item that would now be at or behind the camera is kept at distance zero with its
        old box: a static obstacle the car has reached must still stop it.
    """
    moved = []
    for item in items:
        distance = item.distance_m
        if not motion.valid or distance is None or not math.isfinite(distance) or distance <= 0.0:
            moved.append(replace(item))
            continue
        x_min, y_min, x_max, y_max = item.bbox
        centre_u, centre_v = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
        left = -(centre_u - camera.cx) * distance / camera.fx
        new_forward, new_left = motion.transform_point(distance + camera.forward_offset_m, left)
        new_distance = new_forward - camera.forward_offset_m
        if new_distance <= 0.0:
            moved.append(replace(item, distance_m=0.0))
            continue
        scale = distance / new_distance
        new_u = camera.cx - new_left * camera.fx / new_distance
        new_v = camera.cy + (centre_v - camera.cy) * scale
        half_width, half_height = (x_max - x_min) * scale / 2.0, (y_max - y_min) * scale / 2.0
        moved.append(
            replace(
                item,
                bbox=(
                    new_u - half_width,
                    new_v - half_height,
                    new_u + half_width,
                    new_v + half_height,
                ),
                distance_m=new_distance,
            )
        )
    return moved


def transport_tracked_objects(
    objects: Sequence[TrackedObject], motion: EgoMotion, camera: CameraIntrinsics
) -> list[TrackedObject]:
    """Return tracked objects moved over ``motion``'s interval, by their own closing speed.

    An object with a finite ``closing_speed_mps`` has its distance shortened by that speed
    times the interval, to no less than zero (a receding object's distance grows). It
    already includes the ego's own speed, so the ego's translation is not applied again;
    only the ego's lateral displacement and heading change are kept, to place the box.
    With ``motion`` invalid there is nothing to keep, so it is placed straight ahead: the
    speed needs no pose, and a nearer estimate is the safe one. Objects without a closing
    speed are moved as :func:`transport_observations` moves them, by ``motion`` alone.

    Args:
        objects: Objects from the captured frame.
        motion: The vehicle's motion from the capture time to now.
        camera: The calibration of the captured frame.

    Returns:
        New objects in the same order; the inputs are not changed.
    """
    interval_s = motion.t_to_s - motion.t_from_s
    moved: list[TrackedObject] = []
    for item in objects:
        closing = item.closing_speed_mps
        if closing is None or not math.isfinite(closing):
            item_motion = motion
        else:
            item_motion = EgoMotion(
                motion.t_from_s,
                motion.t_to_s,
                closing * interval_s,
                motion.dy_m if motion.valid else 0.0,
                motion.dpsi_rad if motion.valid else 0.0,
                valid=True,
            )
        moved.extend(transport_observations([item], item_motion, camera))
    return moved


def _arc_curvature(
    centreline: Sequence[tuple[float, float]],
    anchor: tuple[float, float],
    normal: tuple[float, float],
) -> float:
    """Fit the curvature of the arc through ``anchor`` along the lane to the centreline.

    Least squares on the arc's equation, which is linear in the curvature, with the
    residuals weighted by ``1 / forward`` as in the lane tracker's own fit. Zero when the
    centreline is too short for the tracker to have fitted a curve.
    """
    points = [(forward, left) for forward, left in centreline if forward > 0.0]
    if len(points) < 3:
        return 0.0
    forwards = [forward for forward, _ in points]
    if max(forwards) - min(forwards) < CURVATURE_SPAN_M:
        return 0.0
    numerator = denominator = 0.0
    for forward, left in points:
        dx, dy = forward - anchor[0], left - anchor[1]
        squared = dx * dx + dy * dy
        numerator += 2.0 * (dx * normal[0] + dy * normal[1]) * squared / forward
        denominator += squared * squared / forward
    return numerator / denominator

"""Overtake a vehicle standing in the ego lane, with a full lane change (#26, stage 2).

Opt-in (the runner's ``--overtaker``); without it the car stops behind the vehicle as
before. :class:`LaneChangeOvertaker` watches the lane while the car follows it. When one
tracked vehicle stands in the lane ahead, it plans a path one lane to the left, past the
vehicle and back, and the pipeline hands that path to the controller and to the safety
check exactly as it does a navigator's route through an intersection: the controller
follows it at no more than its ``route_speed_mps`` (3 m/s), and obstacles are judged
against it.

**When it overtakes.** All of these, on fresh detector frames:

- One tracked vehicle stands in the lane: its centre within :attr:`in_lane_m` of the
  lane centre at its distance, and its closing speed within :attr:`stationary_mps` of the
  ego speed, so that it is not moving. The same track must qualify on
  :attr:`confirm_frames` fresh frames in a row.
- The lane is valid and straight, and the car is near its centre and aligned with it.
- Nothing else is under way: the pipeline's ``blocked`` is false while a crossing is under
  way, the STOP or zebra rule acts, or a zebra crossing is ahead.
- The left lane is road and empty in the semantic mask, from :attr:`corridor_m` ahead.
- No other tracked object comes within half a lane of the planned path.
- There is room: the lane change can end :attr:`clearance_m` before the vehicle's rear.

**The path,** in the lane's frame where the decision is taken: straight on, then one
:attr:`lane_width_m` to the left along a half cosine over :attr:`shift_m`, ending
:attr:`clearance_m` before the front bumper reaches the vehicle's rear. It stays there
until the rear bumper is :attr:`clearance_m` past the vehicle's front, then moves back the
same way. The vehicle's front is its measured rear plus :attr:`vehicle_length_m`; while
the vehicle is still ahead and measured, its rear is measured again and the return moves
later if it lies farther than planned. The path ends :attr:`tail_m` beyond the return.

**Limitations, all deliberate for the demonstration:**

- Only the front camera is used. Nothing behind or beside the car is seen, so a vehicle
  coming up the left lane from behind would not be. The left lane is assumed to run our
  way, as both lanes on the right of the city's centre lines do: the mask cannot tell a
  lane our way from one against us.
- Only a standing vehicle is overtaken. A pedestrian, an obstacle or a moving vehicle
  is stopped behind, as before.
- No map: whether the road stays straight for the whole manoeuvre is not known, only
  that the lane in view is straight. :attr:`lane_width_m` is the city's lane.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from avnav.core.common import (
    CameraIntrinsics,
    EgoMotion,
    LaneResult,
    ObjectClass,
    SegmentationClass,
    TrackedObject,
)
from avnav.core.navigation.intersection_navigator import RoutePath, ground_grid
from avnav.core.perception.distance import in_ego_path, lateral_span_m

_PATH_STEP_M = 0.5
_ROAD_CLASSES = (int(SegmentationClass.ROAD), int(SegmentationClass.LANE_LINE))
_OBJECT_CLASSES = (
    int(SegmentationClass.VEHICLE),
    int(SegmentationClass.PEDESTRIAN),
    int(SegmentationClass.OBSTACLE),
)


@dataclass(frozen=True)
class OvertakePlan:
    """A lane change past one standing vehicle, in the lane's frame at the decision.

    ``x`` runs along the lane from abeam the rear axle where the plan was made, ``y`` to the
    left of the lane centre.
    """

    shift_start_m: float
    shift_m: float
    hold_end_m: float
    lane_width_m: float
    tail_m: float

    @property
    def back_m(self) -> float:
        """Where the path is back in the lane."""
        return self.hold_end_m + self.shift_m

    def lateral_m(self, x: float) -> float:
        """The path's offset to the left of the lane centre at ``x``."""
        if x <= self.shift_start_m or x >= self.back_m:
            return 0.0
        if x < self.shift_start_m + self.shift_m:
            u = (x - self.shift_start_m) / self.shift_m
            return self.lane_width_m * (1.0 - math.cos(math.pi * u)) / 2.0
        if x <= self.hold_end_m:
            return self.lane_width_m
        u = (x - self.hold_end_m) / self.shift_m
        return self.lane_width_m * (1.0 + math.cos(math.pi * u)) / 2.0

    def points(self, from_m: float = 0.0) -> list[tuple[float, float]]:
        """The path from ``from_m`` to its end, about ``_PATH_STEP_M`` apart."""
        end = self.back_m + self.tail_m
        steps = max(1, math.ceil((end - from_m) / _PATH_STEP_M))
        xs = [from_m + (end - from_m) * k / steps for k in range(steps + 1)]
        return [(x, self.lateral_m(x)) for x in xs]


class LaneChangeOvertaker:
    """Overtakes a vehicle standing in the lane, one lane to the left and back.

    Args:
        lane_width_m: Width of a lane, the lane change's length to the side.
        shift_m: Length of road over which each lane change is made.
        clearance_m: Gap kept along the lane to the vehicle, before and after it.
        vehicle_length_m: Length assumed for the standing vehicle, measured from its rear.
        rear_overhang_m: The ego's rear bumper behind its rear axle.
        front_bumper_m: The ego's front bumper ahead of its rear axle, unless
            :meth:`update` is given one.
        max_distance_m: Farthest a vehicle is considered, from the rear axle.
        min_lead_m: Least straight road before the first lane change starts.
        stationary_mps: Largest difference between a vehicle's closing speed and the ego
            speed for it to count as standing.
        in_lane_m: Largest offset of a vehicle's centre from the lane centre.
        confirm_frames: Fresh frames in a row on which the same vehicle must qualify.
        max_lane_offset_m: Largest offset of the rear axle from the lane centre to start.
        max_heading_rad: Largest angle between the car and the lane to start.
        max_lane_bend_m: Largest deviation of the lane's centre line in view from a
            straight line, for the lane to count as straight.
        corridor_m: Near and far end of the left lane checked in the mask, from the rear
            axle.
        corridor_half_width_m: Half width of the strip checked along the left lane's centre.
        min_road_fraction: Least share of that strip's pixels that are road or lane line.
        max_object_fraction: Largest share that may be vehicle, pedestrian or obstacle.
        min_corridor_pixels: Fewest pixels in the strip for it to be judged at all.
        tail_m: Length of lane the path runs on after the return.
        timeout_s: A manoeuvre still unfinished after this long is abandoned.

    Raises:
        ValueError: For a length, speed, fraction or time that is not finite and positive,
            or a corridor that is not ``(near, far)`` with ``0 < near < far``.
    """

    def __init__(
        self,
        *,
        lane_width_m: float = 5.375,
        shift_m: float = 18.0,
        clearance_m: float = 1.5,
        vehicle_length_m: float = 5.0,
        rear_overhang_m: float = 1.2,
        front_bumper_m: float = 3.68,
        max_distance_m: float = 45.0,
        min_lead_m: float = 1.0,
        stationary_mps: float = 1.0,
        in_lane_m: float = 1.5,
        confirm_frames: int = 3,
        max_lane_offset_m: float = 1.0,
        max_heading_rad: float = 0.1,
        max_lane_bend_m: float = 0.5,
        corridor_m: tuple[float, float] = (12.0, 30.0),
        corridor_half_width_m: float = 1.0,
        min_road_fraction: float = 0.8,
        max_object_fraction: float = 0.02,
        min_corridor_pixels: int = 200,
        tail_m: float = 10.0,
        timeout_s: float = 60.0,
    ) -> None:
        for name, value in (
            ("lane_width_m", lane_width_m),
            ("shift_m", shift_m),
            ("clearance_m", clearance_m),
            ("vehicle_length_m", vehicle_length_m),
            ("rear_overhang_m", rear_overhang_m),
            ("front_bumper_m", front_bumper_m),
            ("max_distance_m", max_distance_m),
            ("min_lead_m", min_lead_m),
            ("stationary_mps", stationary_mps),
            ("in_lane_m", in_lane_m),
            ("max_lane_offset_m", max_lane_offset_m),
            ("max_heading_rad", max_heading_rad),
            ("max_lane_bend_m", max_lane_bend_m),
            ("corridor_half_width_m", corridor_half_width_m),
            ("min_road_fraction", min_road_fraction),
            ("max_object_fraction", max_object_fraction),
            ("tail_m", tail_m),
            ("timeout_s", timeout_s),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive")
        if confirm_frames < 1 or min_corridor_pixels < 1:
            raise ValueError("confirm_frames and min_corridor_pixels must be positive")
        if not 0.0 < corridor_m[0] < corridor_m[1]:
            raise ValueError("corridor_m must be (near, far) with 0 < near < far")
        self.lane_width_m = lane_width_m
        self.shift_m = shift_m
        self.clearance_m = clearance_m
        self.vehicle_length_m = vehicle_length_m
        self.rear_overhang_m = rear_overhang_m
        self.front_bumper_m = front_bumper_m
        self.max_distance_m = max_distance_m
        self.min_lead_m = min_lead_m
        self.stationary_mps = stationary_mps
        self.in_lane_m = in_lane_m
        self.confirm_frames = confirm_frames
        self.max_lane_offset_m = max_lane_offset_m
        self.max_heading_rad = max_heading_rad
        self.max_lane_bend_m = max_lane_bend_m
        self.corridor_m = corridor_m
        self.corridor_half_width_m = corridor_half_width_m
        self.min_road_fraction = min_road_fraction
        self.max_object_fraction = max_object_fraction
        self.min_corridor_pixels = min_corridor_pixels
        self.tail_m = tail_m
        self.timeout_s = timeout_s
        self.overtakes = 0
        """Manoeuvres started, for telemetry and tests."""
        self._grid_for: tuple[tuple[int, int], CameraIntrinsics] | None = None
        self._grid: tuple[np.ndarray, np.ndarray] | None = None
        self.reset()

    def reset(self) -> None:
        """Forget any manoeuvre and candidate, for a simulation reset or when the pipeline
        calls a start off."""
        self._plan: OvertakePlan | None = None
        self._pose = (0.0, 0.0, 0.0)  # rear axle (x, y, heading) in the plan's lane frame
        self._vehicle_rear_m = 0.0
        self._track_id: int | None = None
        self._started_s: float | None = None
        self._candidate: int | None = None
        self._candidate_frames = 0
        self.last_state = "idle"
        """What the overtaker is doing, for telemetry."""
        self.last_corridor: tuple[float, float] | None = None
        """The left lane's road and object shares when last checked, for telemetry."""

    @property
    def active(self) -> bool:
        """Whether a manoeuvre is under way."""
        return self._plan is not None

    @property
    def plan(self) -> OvertakePlan | None:
        """The manoeuvre under way, in the lane's frame where it was decided."""
        return self._plan

    def path(self) -> RoutePath:
        """The rest of the manoeuvre's path, from the rear axle; invalid when idle."""
        if self._plan is None:
            return RoutePath(valid=False)
        x, y, heading = self._pose
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        points = []
        for px, py in self._plan.points(from_m=max(0.0, x - 1.0)):
            dx, dy = px - x, py - y
            forward, left = cos_h * dx + sin_h * dy, -sin_h * dx + cos_h * dy
            if forward > -1.0:
                points.append((forward, left))
        return RoutePath(valid=len(points) >= 2, points=tuple(points), turn="overtake")

    def update(
        self,
        *,
        objects: Sequence[TrackedObject],
        lane: LaneResult,
        mask: np.ndarray | None,
        camera: CameraIntrinsics | None,
        motion: EgoMotion | None,
        timestamp: float,
        speed: float,
        fresh: bool,
        blocked: bool,
        front_bumper_m: float | None = None,
    ) -> None:
        """Advance by one control tick; may start or end a manoeuvre.

        Args:
            objects: The tracked objects, moved to this tick.
            lane: The lane, moved to this tick.
            mask: The latest semantic mask, or ``None`` without one.
            camera: The calibration of the objects and the mask; without it nothing starts.
            motion: The ego-motion since the previous tick; ``None`` or invalid ends a
                manoeuvre, since its path can no longer be placed.
            timestamp: Simulation time of this tick.
            speed: Ego speed.
            fresh: Whether ``objects`` come from a new detector frame, not a held one, so
                that confirmation counts frames rather than control ticks.
            blocked: Whether something else governs the car now (a crossing, a STOP rule,
                a zebra crossing), so that no manoeuvre starts.
            front_bumper_m: The front bumper ahead of the rear axle; the constructor's
                when ``None``.
        """
        bumper = self.front_bumper_m if front_bumper_m is None else front_bumper_m
        if self._plan is not None:
            self._advance(objects, camera, motion, timestamp, fresh, bumper)
            return
        if not fresh:
            return
        if blocked or camera is None:
            self._forget_candidate("blocked" if blocked else "idle")
            return
        vehicle = self._standing_vehicle(objects, lane, camera, speed)
        if vehicle is None:
            self._forget_candidate("idle")
            return
        if vehicle.track_id == self._candidate:
            self._candidate_frames += 1
        else:
            self._candidate, self._candidate_frames = vehicle.track_id, 1
        rear_m = vehicle.distance_m + camera.forward_offset_m
        self.last_state = (
            f"watching track {vehicle.track_id} {self._candidate_frames}/{self.confirm_frames} "
            f"at {rear_m:.1f}m"
        )
        if self._candidate_frames < self.confirm_frames:
            return
        why_not = self._why_not(vehicle, objects, lane, mask, camera, bumper)
        if why_not is not None:
            self.last_state = f"not overtaking track {vehicle.track_id}: {why_not}"
            return
        self._start(vehicle, lane, camera, timestamp, bumper)

    # --- deciding --------------------------------------------------------------------------

    def _forget_candidate(self, state: str) -> None:
        self._candidate, self._candidate_frames = None, 0
        self.last_state = state

    def _standing_vehicle(
        self,
        objects: Sequence[TrackedObject],
        lane: LaneResult,
        camera: CameraIntrinsics,
        speed: float,
    ) -> TrackedObject | None:
        """The nearest vehicle standing in the lane ahead, measured on this frame."""
        line = self._straight_lane(lane, camera)
        if line is None:
            return None
        slope, intercept = line
        found = None
        for obj in objects:
            if (
                obj.cls is not ObjectClass.VEHICLE
                or obj.distance_m is None
                or not math.isfinite(obj.distance_m)
                or obj.time_since_update != 0
                or obj.closing_speed_mps is None
                or abs(obj.closing_speed_mps - speed) > self.stationary_mps
                or obj.distance_m + camera.forward_offset_m > self.max_distance_m
            ):
                continue
            # The lane is straight, so its line holds beyond the centre line's last point.
            centre = slope * obj.distance_m + intercept
            right, left = lateral_span_m(obj, camera)
            if abs((right + left) / 2.0 - centre) > self.in_lane_m:
                continue
            if found is None or obj.distance_m < found.distance_m:
                found = obj
        return found

    def _straight_lane(
        self, lane: LaneResult, camera: CameraIntrinsics
    ) -> tuple[float, float] | None:
        """The lane centre's line ``left = slope * forward + intercept`` from the camera,
        when the lane is valid and straight, with the car on it and aligned."""
        if not lane.valid or len(lane.centreline) < 3:
            return None
        if abs(lane.lateral_offset_at_vehicle_origin(camera)) > self.max_lane_offset_m:
            return None
        if abs(lane.heading_error) > self.max_heading_rad:
            return None
        forward, left = np.asarray(lane.centreline, dtype=float).T
        if not (np.all(np.isfinite(forward)) and np.all(np.isfinite(left))):
            return None
        slope, intercept = np.polyfit(forward, left, 1)
        if float(np.max(np.abs(left - (slope * forward + intercept)))) > self.max_lane_bend_m:
            return None
        return float(slope), float(intercept)

    def _why_not(
        self,
        vehicle: TrackedObject,
        objects: Sequence[TrackedObject],
        lane: LaneResult,
        mask: np.ndarray | None,
        camera: CameraIntrinsics,
        bumper: float,
    ) -> str | None:
        """Why the confirmed vehicle cannot be overtaken now, or ``None`` if it can."""
        plan = self._plan_for(vehicle.distance_m + camera.forward_offset_m, bumper)
        if plan is None:
            return "too close to change lane before it"
        if mask is None:
            return "no mask to see the left lane"
        road, taken = self._left_lane(mask, lane, camera)
        if road is None:
            return "the left lane is out of view"
        if road < self.min_road_fraction:
            return f"the left lane is not road ({road:.2f})"
        if taken > self.max_object_fraction:
            return f"something is in the left lane ({taken:.2f})"
        offset = lane.lateral_offset_at_vehicle_origin(camera)
        route = _in_vehicle_frame(plan.points(), (0.0, offset, lane.heading_error))
        for obj in objects:
            if obj.track_id == vehicle.track_id or obj.distance_m is None:
                continue
            if in_ego_path(obj, camera, lane, route):
                return f"track {obj.track_id} is on the path"
        return None

    def _plan_for(self, rear_m: float, bumper: float) -> OvertakePlan | None:
        """The path past a vehicle whose rear is ``rear_m`` along the lane, if there is room."""
        shift_start = rear_m - bumper - self.clearance_m - self.shift_m
        if shift_start < self.min_lead_m:
            return None
        return OvertakePlan(
            shift_start_m=shift_start,
            shift_m=self.shift_m,
            hold_end_m=self._hold_end_m(rear_m),
            lane_width_m=self.lane_width_m,
            tail_m=self.tail_m,
        )

    def _hold_end_m(self, rear_m: float) -> float:
        """Where the rear axle may start back: its rear bumper clear of the vehicle's front."""
        return rear_m + self.vehicle_length_m + self.rear_overhang_m + self.clearance_m

    def _left_lane(
        self, mask: np.ndarray, lane: LaneResult, camera: CameraIntrinsics
    ) -> tuple[float | None, float]:
        """The shares of road and of objects in a strip along the left lane's centre."""
        line = self._straight_lane(lane, camera)
        if line is None:
            self.last_corridor = None
            return None, 0.0
        slope, intercept = line
        forward, left = self._ground(mask.shape, camera)
        near, far = self.corridor_m
        # The lane's centre beside each pixel; its line is from the camera.
        centre = slope * (forward - camera.forward_offset_m) + intercept
        strip = (
            (forward >= near)
            & (forward <= far)
            & (np.abs(left - (centre + self.lane_width_m)) <= self.corridor_half_width_m)
        )
        classes = mask[strip]
        if classes.size < self.min_corridor_pixels:
            self.last_corridor = None
            return None, 0.0
        road = float(np.isin(classes, _ROAD_CLASSES).mean())
        taken = float(np.isin(classes, _OBJECT_CLASSES).mean())
        self.last_corridor = (road, taken)
        return road, taken

    def _ground(
        self, shape: tuple[int, int], camera: CameraIntrinsics
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._grid is None or self._grid_for != (shape, camera):
            self._grid = ground_grid(shape, camera)
            self._grid_for = (shape, camera)
        return self._grid

    # --- driving the manoeuvre -------------------------------------------------------------

    def _start(
        self,
        vehicle: TrackedObject,
        lane: LaneResult,
        camera: CameraIntrinsics,
        timestamp: float,
        bumper: float,
    ) -> None:
        rear_m = vehicle.distance_m + camera.forward_offset_m
        self._plan = self._plan_for(rear_m, bumper)
        self._pose = (0.0, lane.lateral_offset_at_vehicle_origin(camera), lane.heading_error)
        self._vehicle_rear_m = rear_m
        self._track_id = vehicle.track_id
        self._started_s = timestamp
        self._candidate, self._candidate_frames = None, 0
        self.overtakes += 1
        self.last_state = f"out, track {vehicle.track_id} at {rear_m:.1f}m"

    def _advance(
        self,
        objects: Sequence[TrackedObject],
        camera: CameraIntrinsics | None,
        motion: EgoMotion | None,
        timestamp: float,
        fresh: bool,
        bumper: float,
    ) -> None:
        if motion is None or not motion.valid:
            self._finish("ended: no ego-motion")
            return
        if self._started_s is not None and timestamp - self._started_s > self.timeout_s:
            self._finish("ended: timed out")
            return
        x, y, heading = self._pose
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        x += cos_h * motion.dx_m - sin_h * motion.dy_m
        y += sin_h * motion.dx_m + cos_h * motion.dy_m
        self._pose = (x, y, heading + motion.dpsi_rad)
        if fresh and camera is not None and x + bumper < self._vehicle_rear_m:
            self._measure_again(objects, camera)
        plan = self._plan
        if x >= plan.back_m:
            self._finish("done")
            return
        phase = "out" if x < plan.shift_start_m + plan.shift_m else "passing"
        if x > plan.hold_end_m:
            phase = "back"
        self.last_state = f"{phase}, {plan.back_m - x:.1f}m to the lane"

    def _measure_again(self, objects: Sequence[TrackedObject], camera: CameraIntrinsics) -> None:
        """Move the return later if the vehicle, still ahead, lies farther than planned."""
        for obj in objects:
            if (
                obj.track_id != self._track_id
                or obj.distance_m is None
                or obj.time_since_update != 0
            ):
                continue
            x, _, heading = self._pose
            right, left = lateral_span_m(obj, camera)
            forward = obj.distance_m + camera.forward_offset_m
            rear_m = x + math.cos(heading) * forward - math.sin(heading) * (right + left) / 2.0
            if rear_m > self._vehicle_rear_m:
                self._vehicle_rear_m = rear_m
                self._plan = OvertakePlan(
                    shift_start_m=self._plan.shift_start_m,
                    shift_m=self._plan.shift_m,
                    hold_end_m=max(self._plan.hold_end_m, self._hold_end_m(rear_m)),
                    lane_width_m=self._plan.lane_width_m,
                    tail_m=self._plan.tail_m,
                )
            return

    def _finish(self, state: str) -> None:
        self._plan = None
        self._track_id = None
        self._started_s = None
        self.last_state = state


def _in_vehicle_frame(
    points: Sequence[tuple[float, float]], pose: tuple[float, float, float]
) -> list[tuple[float, float]]:
    """Lane-frame points in the frame of a rear axle at ``pose`` (x, y, heading)."""
    x, y, heading = pose
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    return [
        (cos_h * (px - x) + sin_h * (py - y), -sin_h * (px - x) + cos_h * (py - y))
        for px, py in points
    ]

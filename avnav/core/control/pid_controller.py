"""Low-level kinematic controller. Workstream D.

Lateral control is a simple, explainable geometric controller rather than a planner or
MPC baseline. Two steering laws are available.

**Pure pursuit** (used when the vehicle geometry is supplied). The target is the lane
centre ``lookahead_m`` ahead of the camera, taken from the local lane map's path when the
pipeline runs one and its path is valid, and otherwise from ``LaneResult.centreline``.
With that point at ``(x, y)`` relative to the rear axle and ``d = hypot(x, y)``, the
bicycle-model steering angle that drives the rear axle onto it is

``delta = atan(2 * wheelbase * y / d**2)``

which is then normalised by the maximum steering angle. The point is observed, not
extrapolated: the camera cannot see the road closer than about 6.6 m, and a centre-line
fit extrapolated back to the ego invents offset and heading at a straight-to-bend
transition (see ``docs/live_lane_following_failure.md``). Pure pursuit also holds a
bend without a standing error, because a point on an arc of radius ``R`` yields exactly
``delta = atan(wheelbase / R)``.

**Proportional fallback** (no geometry, or no usable centre line). Because ``steering``
is positive to the left while ``lateral_offset`` is positive when the ego is left of the
centre line, the correction is negated:

``steering ~= -(k_e * lateral_offset + k_h * heading_error)``
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

from avnav.core.common import ControlCommand, DrivingMode, LaneResult, NavigationDecision

GRACE_PERIOD_S = 0.30
"""How long a lane loss may last before the controller commits to a stop.

Agreed with the team as a time, not an arbitrary frame count: 0.30 s is 30 frames at
the 10 ms basic timestep shared by every world in ``worlds/``.
"""


CURVE_MIN_FORWARD_M = 5.0
"""Nearest point ahead of the camera that counts towards the curve speed limit, in metres.

The camera observes the lane from about 5 m on. A lane map also keeps points close to and
behind the car, where a few centimetres of lateral noise would read as a tight curve.
"""


class LanePath(Protocol):
    """The part of a local lane map's path the controller steers on."""

    valid: bool
    points: Sequence[tuple[float, float]]  # (forward_m, left_m) from the rear axle.


def _clamp(value: float, low: float, high: float) -> float:
    """Clip ``value`` into the inclusive interval ``[low, high]``."""
    return max(low, min(high, value))


class PIDController:
    """Converts lane geometry and a target speed into actuator commands.

    The mapping is deliberately simple and explainable for the demonstration:

    * steering is proportional to a negated combination of the lateral offset and the
      heading error, saturated to ``[-1, 1]``;
    * longitudinal control tracks ``decision.target_speed``: below it the controller
      throttles, above it (or on an explicit STOP) it brakes, saturated to ``[0, 1]``.

    Degraded mode when the lane is lost (``lane.valid`` is False) follows the policy
    the team agreed on: nothing is fabricated, and a *transient* loss gets a grace
    period. The controller steers on the lane map's path if it is valid and otherwise
    keeps the last valid steering command, releases the throttle and ramps the brake up
    over ``grace_frames`` consecutive invalid frames (``GRACE_PERIOD_S`` at the worlds'
    10 ms timestep); on the last frame of the grace period it commands straight steering
    and a full stop. An explicit STOP decision,
    or a controller that has never seen a valid lane, bypasses the grace period and
    stops immediately. The period is a constructor parameter so it can be validated
    across the worlds rather than tuned to the recorded evaluation runs.

    Steering uses pure pursuit when ``wheelbase_m`` and ``max_steering_rad`` are
    supplied: on the lane map's path when it is valid (also through the grace period of a
    frame whose lane is invalid), otherwise on the frame's observed centre line;
    without either it falls back to the proportional law. The proportional law alone cuts corners
    through bends by roughly 0.9 to 1.2 m (``tests/data/recordings`` README), because
    holding a curve requires a standing error, and it inherits any error in the
    extrapolated offset and heading. Vehicle geometry is a constructor argument, not a
    constant here, so the core stays independent of any one simulator's car.

    With pure pursuit the target speed has two more caps, both from the lane in view. The
    curve limit slows the car for a bend it can see. The sight-distance limit keeps the
    car able to stop on the lane it has seen, which matters where the lane ends: at the end
    of a road, or at an intersection.
    """

    def __init__(
        self,
        k_e: float = 0.3,
        k_h: float = 0.8,
        k_v: float = 0.5,
        grace_frames: int = 30,
        *,
        wheelbase_m: float | None = None,
        max_steering_rad: float | None = None,
        camera_forward_m: float = 0.0,
        lookahead_m: float = 8.0,
        max_lateral_accel_mps2: float = 1.0,
        stop_decel_mps2: float = 3.5,
        stop_margin_m: float = 6.0,
        route_lookahead_m: float = 4.0,
        route_speed_mps: float = 3.0,
    ) -> None:
        """Store the controller gains, vehicle geometry and lane-loss grace period.

        Args:
            k_e: Lateral offset gain for the proportional fallback.
            k_h: Heading error gain for the proportional fallback.
            k_v: Longitudinal speed gain.
            grace_frames: How many consecutive invalid-lane frames may pass before the
                controller stops. Defaults to 30, which is ``GRACE_PERIOD_S`` at the
                worlds' 10 ms timestep.
            wheelbase_m: Distance between the axles. Together with
                ``max_steering_rad`` it enables pure pursuit.
            max_steering_rad: Road-wheel angle that ``steering=±1`` maps to.
            camera_forward_m: Camera distance forward of the rear axle. Centre-line
                points are camera-referenced; pure pursuit steers the rear axle.
            lookahead_m: Forward distance, from the camera, of the pursued point.
            max_lateral_accel_mps2: Curve speed limit used with pure pursuit. The
                target speed is capped at ``sqrt(a / curvature)`` for the tightest
                arc from the rear axle through any observed centre-line point, so the
                vehicle slows for a bend it can already see. When it steers on the lane
                map, the frame's own centre line still counts towards the limit.
            stop_decel_mps2: Sight-distance limit used with pure pursuit. The target
                speed is capped at ``sqrt(2 * a * (d - stop_margin_m))``, where ``d`` is
                the farthest lane point seen, so the car can always stop on lane it has
                seen. The default is 90% of the 3.93 m/s² a full brake gives the Webots
                BMW X5.
            stop_margin_m: Room left between the rear axle's stop and the farthest
                lane point: 3.9 m to the front bumper plus what the speed loop takes to
                follow the falling limit.
            route_lookahead_m: Distance from the rear axle of the point pursued on a
                navigator's route through an intersection. It is shorter than
                ``lookahead_m`` so that an 8 m right turn is followed rather than cut.
            route_speed_mps: Speed limit while following a route through an intersection.

        Raises:
            ValueError: If only one of ``wheelbase_m`` and ``max_steering_rad`` is
                given, or if any geometry value is not finite and positive
                (``camera_forward_m`` may be zero).
        """
        if (wheelbase_m is None) != (max_steering_rad is None):
            raise ValueError("wheelbase_m and max_steering_rad must be given together")
        for name, value in (("wheelbase_m", wheelbase_m), ("max_steering_rad", max_steering_rad)):
            if value is not None and not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive")
        if not (math.isfinite(lookahead_m) and lookahead_m > 0.0):
            raise ValueError("lookahead_m must be finite and positive")
        if not (math.isfinite(max_lateral_accel_mps2) and max_lateral_accel_mps2 > 0.0):
            raise ValueError("max_lateral_accel_mps2 must be finite and positive")
        self.max_lateral_accel_mps2 = max_lateral_accel_mps2
        if not (math.isfinite(stop_decel_mps2) and stop_decel_mps2 > 0.0):
            raise ValueError("stop_decel_mps2 must be finite and positive")
        if not (math.isfinite(stop_margin_m) and stop_margin_m >= 0.0):
            raise ValueError("stop_margin_m must be finite and non-negative")
        self.stop_decel_mps2 = stop_decel_mps2
        self.stop_margin_m = stop_margin_m
        if not (math.isfinite(camera_forward_m) and camera_forward_m >= 0.0):
            raise ValueError("camera_forward_m must be finite and non-negative")
        for name, value in (
            ("route_lookahead_m", route_lookahead_m),
            ("route_speed_mps", route_speed_mps),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive")
        self.route_lookahead_m = route_lookahead_m
        self.route_speed_mps = route_speed_mps

        self.k_e = k_e
        self.k_h = k_h
        self.k_v = k_v
        self.wheelbase_m = wheelbase_m
        self.max_steering_rad = max_steering_rad
        self.camera_forward_m = camera_forward_m
        self.lookahead_m = lookahead_m
        self._grace_frames = max(1, int(grace_frames))
        self._invalid_frames = 0
        self._last_steering: float | None = None
        self.last_steering_source: str | None = None
        # "route", "lane_map", "centreline", "proportional", "held" or "stop", for telemetry.
        self.last_target_mps: float | None = None
        self.last_speed_cap: str | None = None
        # The speed the controller actually aimed for and what set it, for telemetry:
        # "planner" (its target, which carries any sign limit), "curve", "sight",
        # "route", "lane_lost" or "stop". A sign's limit appears in the planner's reason even when
        # a lower cap here is what holds the car back.

    def reset(self) -> None:
        """Forget the held steering and the lane-loss count, as on a fresh start.

        The pipeline calls this when the simulation clock goes backwards (a Webots world
        reset), so an invalid first lane of the new run stops the car instead of
        replaying a steering command held from the previous run.
        """
        self._invalid_frames = 0
        self._last_steering = None

    def _pursuit_points(
        self, lane: LaneResult, path: LanePath | None
    ) -> tuple[list[tuple[float, float]], str] | None:
        """The centre-line points to pursue, from the rear axle, and where they came from.

        The lane map's path comes first when it is valid: it is moved with the car every
        tick, so between perception refreshes the pursued point stays fixed on the road.
        Otherwise the frame's own centre line, observed from the camera, when the frame's
        lane is valid. ``None`` without vehicle geometry or two usable points.
        """
        if self.wheelbase_m is None or self.max_steering_rad is None:
            return None
        if path is not None and path.valid:
            points = sorted(
                (float(forward), float(left))
                for forward, left in path.points
                if math.isfinite(forward) and math.isfinite(left) and forward > 0.0
            )
            if len(points) >= 2:
                return points, "lane_map"
        frame_points = self._frame_points(lane)
        if frame_points is not None:
            return frame_points, "centreline"
        return None

    def _frame_points(self, lane: LaneResult) -> list[tuple[float, float]] | None:
        """The frame's observed centre line from the rear axle, or ``None`` without two."""
        if not lane.valid:
            return None
        points = sorted(
            (float(forward) + self.camera_forward_m, float(left))
            for forward, left in lane.centreline
            if math.isfinite(forward) and math.isfinite(left) and forward > 0.0
        )
        return points if len(points) >= 2 else None

    @property
    def follows_route(self) -> bool:
        """Whether :meth:`step` steers on a navigator's route: only with the vehicle geometry.

        Without ``wheelbase_m`` and ``max_steering_rad`` there is no pure pursuit, so a route
        is ignored and the car keeps to the lane. The pipeline then judges obstacles by the
        lane too, not by a route the car is not driving.
        """
        return self.wheelbase_m is not None and self.max_steering_rad is not None

    def _route_steering(self, points: list[tuple[float, float]]) -> tuple[float, float]:
        """Pure pursuit on a route, and the curvature it commands.

        A route through a turn runs sideways after its arc, so its points cannot be looked
        up by forward distance as a lane's can. The pursued point is the first point,
        in route order, at least ``route_lookahead_m`` from the rear axle; the route's
        last point when none is that far.
        """
        target = next((p for p in points if math.hypot(*p) >= self.route_lookahead_m), points[-1])
        forward, left = target
        distance_sq = forward * forward + left * left
        curvature = 2.0 * left / distance_sq if distance_sq > 0.0 else 0.0
        angle = math.atan(self.wheelbase_m * curvature)
        return _clamp(angle / self.max_steering_rad, -1.0, 1.0), abs(curvature)

    def _track_speed(self, steering: float, target_speed: float, speed: float) -> ControlCommand:
        """Throttle towards ``target_speed`` or brake down to it, keeping ``steering``."""
        speed_error = target_speed - speed
        if speed_error >= 0.0:
            throttle = _clamp(self.k_v * speed_error, 0.0, 1.0)
            return ControlCommand(steering=steering, throttle=throttle, brake=0.0)
        brake = _clamp(-self.k_v * speed_error, 0.0, 1.0)
        return ControlCommand(steering=steering, throttle=0.0, brake=brake)

    def _pursuit_steering(self, points: list[tuple[float, float]]) -> float:
        """Pure-pursuit steering towards the point ``lookahead_m`` ahead of the camera.

        ``points`` are sorted, from the rear axle. The pursued point is interpolated when
        they span it and is otherwise the nearest end. It is never extrapolated.
        """
        target = self.lookahead_m + self.camera_forward_m
        if target <= points[0][0]:
            forward, left = points[0]
        elif target >= points[-1][0]:
            forward, left = points[-1]
        else:
            for (f0, y0), (f1, y1) in zip(points, points[1:], strict=False):
                if f0 <= target <= f1:
                    ratio = 0.0 if f1 == f0 else (target - f0) / (f1 - f0)
                    forward, left = target, y0 + ratio * (y1 - y0)
                    break
        angle = math.atan2(2.0 * self.wheelbase_m * left, forward * forward + left * left)
        return _clamp(angle / self.max_steering_rad, -1.0, 1.0)

    def _curve_speed_limit(self, points: list[tuple[float, float]]) -> float:
        """Speed at which the tightest arc to a point in view stays within the lateral limit.

        Every point at least :data:`CURVE_MIN_FORWARD_M` ahead of the camera defines the
        arc from the rear axle, tangent to the current heading, that passes through it:
        curvature ``2 * y / (x**2 + y**2)``. The farthest points reach into a bend before
        the vehicle does, so the limit falls before the steering has to.
        """
        curvature = 0.0
        nearest = self.camera_forward_m + CURVE_MIN_FORWARD_M
        for forward, left in points:
            if forward >= nearest:
                curvature = max(curvature, 2.0 * abs(left) / (forward * forward + left * left))
        if curvature <= 0.0:
            return math.inf
        return math.sqrt(self.max_lateral_accel_mps2 / curvature)

    def _sight_speed_limit(self, *point_sets: list[tuple[float, float]] | None) -> float:
        """Speed from which the car can stop on the lane it has seen.

        The lane is known only as far as its farthest point, from the frame or remembered
        by the lane map. Beyond it the road may end, as it does at the end of the bend
        worlds or at an intersection, so the car must be able to stop
        :attr:`stop_margin_m` short of it at :attr:`stop_decel_mps2`. Using the farthest
        of the map and the frame means one frame that sees less does not dip the speed.
        """
        farthest = max((points[-1][0] for points in point_sets if points), default=None)
        if farthest is None:
            return math.inf
        room_m = max(0.0, farthest - self.stop_margin_m)
        return math.sqrt(2.0 * self.stop_decel_mps2 * room_m)

    def step(
        self,
        lane: LaneResult,
        decision: NavigationDecision,
        speed: float,
        path: LanePath | None = None,
        route: LanePath | None = None,
    ) -> ControlCommand:
        """Produce one bounded actuator command.

        Args:
            lane: Road geometry for the current frame. A lane with ``valid=False``
                enters the degraded-mode grace period described in the class docstring,
                or stops immediately when there is no valid lane history to hold onto.
                A valid lane-map path steers during the grace period; it does not
                stop the brake ramp.
            decision: Target behaviour from the speed planner. ``STOP`` commands an
                immediate straight-wheeled full stop, bypassing the grace period; any
                other mode tracks ``target_speed``.
            speed: Current ego speed in metres per second.
            path: The local lane map's path, from the rear axle, when the pipeline runs
                one. :attr:`last_steering_source` records what steering came from.
            route: A navigator's path through an intersection, from the rear axle, in
                route order. While it is valid the car follows it whether or not a lane
                is seen, at no more than ``route_speed_mps``; only a STOP decision
                comes first.

        Returns:
            A command with ``steering`` in ``[-1, 1]`` and ``throttle`` and ``brake``
            in ``[0, 1]``. Outputs are always clamped, whatever the inputs.
        """
        # An explicit STOP overrides everything, including the degraded-mode grace
        # period: the vehicle is commanded straight wheels and a full brake at once.
        # The held steering is cleared too, so a later invalid lane cannot resume
        # with stale geometry: the controller stays stopped until a new valid lane
        # is observed.
        if decision.mode == DrivingMode.STOP:
            self._invalid_frames = 0
            self._last_steering = None
            self.last_steering_source = "stop"
            self.last_target_mps, self.last_speed_cap = 0.0, "stop"
            return ControlCommand(steering=0.0, throttle=0.0, brake=1.0)

        if (
            route is not None
            and route.valid
            and self.wheelbase_m is not None
            and self.max_steering_rad is not None
        ):
            route_points = [
                (float(forward), float(left))
                for forward, left in route.points
                if math.isfinite(forward) and math.isfinite(left)
            ]
            if len(route_points) >= 2:
                steering, curvature = self._route_steering(route_points)
                self._last_steering = steering
                self._invalid_frames = 0
                self.last_steering_source = "route"
                limits = {
                    "planner": decision.target_speed,
                    "route": self.route_speed_mps,
                    "curve": (
                        math.sqrt(self.max_lateral_accel_mps2 / curvature)
                        if curvature > 0.0
                        else math.inf
                    ),
                }
                self.last_speed_cap = min(limits, key=limits.__getitem__)
                self.last_target_mps = limits[self.last_speed_cap]
                return self._track_speed(steering, self.last_target_mps, speed)

        pursuit = self._pursuit_points(lane, path)
        if lane.valid:
            if pursuit is not None:
                points, self.last_steering_source = pursuit
                steering = self._pursuit_steering(points)
                curve_limit = self._curve_speed_limit(points)
                frame_points = self._frame_points(lane)
                if self.last_steering_source == "lane_map" and frame_points is not None:
                    # The map fuses each frame into points it already holds, so its far end
                    # bends after the camera has seen the bend; at 15 m/s that braked too
                    # late. The speed follows whichever of the two sees the sharper curve.
                    curve_limit = min(curve_limit, self._curve_speed_limit(frame_points))
                sight_limit = self._sight_speed_limit(points, frame_points)
            else:
                steering = _clamp(
                    -(self.k_e * lane.lateral_offset + self.k_h * lane.heading_error),
                    -1.0,
                    1.0,
                )
                self.last_steering_source = "proportional"
                curve_limit = sight_limit = math.inf
            self._last_steering = steering
            self._invalid_frames = 0

            # The planner comes first, so it is named when a cap merely equals its target.
            limits = {"planner": decision.target_speed, "curve": curve_limit, "sight": sight_limit}
            self.last_speed_cap = min(limits, key=limits.__getitem__)
            target_speed = self.last_target_mps = limits[self.last_speed_cap]
            speed_error = target_speed - speed
            if speed_error >= 0.0:
                throttle = _clamp(self.k_v * speed_error, 0.0, 1.0)
                return ControlCommand(steering=steering, throttle=throttle, brake=0.0)
            brake = _clamp(-self.k_v * speed_error, 0.0, 1.0)
            return ControlCommand(steering=steering, throttle=0.0, brake=brake)

        # No lane this frame. With no prior valid lane there is nothing to hold onto,
        # so the grace period is bypassed and the vehicle stops immediately.
        self.last_target_mps, self.last_speed_cap = 0.0, "lane_lost"
        if self._last_steering is None:
            self.last_steering_source = "stop"
            return ControlCommand(steering=0.0, throttle=0.0, brake=1.0)

        self._invalid_frames += 1
        self.last_steering_source = "held"
        if self._invalid_frames >= self._grace_frames:
            self.last_steering_source = "stop"
            # Grace expired: commit to straight steering and a full stop.
            return ControlCommand(steering=0.0, throttle=0.0, brake=1.0)

        # Still within the grace period: release the throttle and ramp the brake up with
        # every consecutive invalid frame. A valid map path steers in place of the held
        # command, but never keeps the car at speed: at a road's end the map still holds
        # the last metres it saw, and driving on them took the car past the end.
        if pursuit is not None:
            points, self.last_steering_source = pursuit
            self._last_steering = self._pursuit_steering(points)
        brake = _clamp(self._invalid_frames / self._grace_frames, 0.0, 1.0)
        return ControlCommand(
            steering=self._last_steering,
            throttle=0.0,
            brake=brake,
        )

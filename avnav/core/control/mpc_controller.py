"""Constrained lateral MPC, with the existing speed and safety policy. Workstream D.

The reference is a measured/remembered lane path in the rear-axle frame. A kinematic
bicycle model is linearised along that reference, at the current measured speed. A
small convex QP chooses road-wheel angles, penalising position/heading error, departure
from reference steering and steering changes. Only its first action is applied.

No world geometry or simulator truth enters this module. The legacy mode uses pure
pursuit for unsupported geometry; observed-preview mode uses pursuit only for an
unsupported lane preview with a valid lane, and otherwise holds and brakes if needed.
A navigator or overtaker route is followed in path order, and lane following resumes
when it ends.
STOP and lane-loss braking retain precedence over optimisation. See
``docs/a2/member_d_mpc.md`` for the model, assumptions and evaluation protocol.
"""

from __future__ import annotations

import math
from dataclasses import replace
from time import perf_counter

import numpy as np

from avnav.core.common import ControlCommand, DrivingMode, LaneResult, NavigationDecision
from avnav.core.control.pid_controller import LanePath, PIDController


class MPCController(PIDController):
    """Lateral MPC steering behind the same controller plug-in interface.

    Geometry must be supplied by the caller (the Webots runner supplies its adapter's
    calibration). ``timestamp`` is simulation time, not wall time. Direct callers may
    omit it only when calling at ``control_dt_s`` intervals. Solver dependencies are
    imported at construction, so selecting MPC without the extra fails at startup.

    This is lateral control only: the baseline controller still chooses throttle,
    brake and speed caps. In observed-preview mode, a valid lane whose preview is too
    short uses the baseline lane pursuit; other failures hold and eventually brake.
    Solver failure is observable in ``last_mpc_status`` and ``fallback_count``.
    """

    def __init__(
        self,
        *,
        wheelbase_m: float,
        max_steering_rad: float,
        camera_forward_m: float = 0.0,
        horizon: int = 15,
        prediction_dt_s: float = 0.1,
        control_dt_s: float = 0.01,
        max_steering_rate_rad_s: float = 0.6,
        position_weight: float = 4.0,
        heading_weight: float = 2.0,
        steering_weight: float = 0.1,
        rate_weight: float = 1.0,
        preview_rate_weight: float | None = None,
        solver_time_limit_s: float = 0.005,
        budget_s: float = 0.02,
        minimum_lane_speed_mps: float = 5.0,
        lane_resume_speed_mps: float = 5.5,
        solve_period_s: float = 0.0,
        steering_filter_tau_s: float = 0.0,
        steering_filter_max_heading_rad: float = 0.15,
        curve_gate: bool = False,
        route_mpc: bool = True,
        observed_preview: bool = False,
        curve_threshold_per_m: float = 0.006,
        curve_enter_frames: int = 2,
        straight_exit_frames: int = 4,
        lane_blend_s: float = 0.2,
        **baseline_options: float,
    ) -> None:
        super().__init__(
            wheelbase_m=wheelbase_m,
            max_steering_rad=max_steering_rad,
            camera_forward_m=camera_forward_m,
            **baseline_options,
        )
        if isinstance(horizon, bool) or not isinstance(horizon, int) or not 3 <= horizon <= 60:
            raise ValueError("horizon must be an integer between 3 and 60")
        for name, value in (
            ("prediction_dt_s", prediction_dt_s),
            ("control_dt_s", control_dt_s),
            ("max_steering_rate_rad_s", max_steering_rate_rad_s),
            ("position_weight", position_weight),
            ("heading_weight", heading_weight),
            ("steering_weight", steering_weight),
            ("rate_weight", rate_weight),
            ("solver_time_limit_s", solver_time_limit_s),
            ("budget_s", budget_s),
            ("minimum_lane_speed_mps", minimum_lane_speed_mps),
            ("lane_resume_speed_mps", lane_resume_speed_mps),
            ("steering_filter_max_heading_rad", steering_filter_max_heading_rad),
            ("curve_threshold_per_m", curve_threshold_per_m),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if control_dt_s > prediction_dt_s or solver_time_limit_s > budget_s:
            raise ValueError("control interval / solver limit exceeds prediction interval / budget")
        if not math.isfinite(solve_period_s) or solve_period_s < 0.0:
            raise ValueError("solve_period_s must be finite and non-negative")
        if not math.isfinite(steering_filter_tau_s) or steering_filter_tau_s < 0.0:
            raise ValueError("steering_filter_tau_s must be finite and non-negative")
        if lane_resume_speed_mps < minimum_lane_speed_mps:
            raise ValueError("lane_resume_speed_mps must not be below minimum_lane_speed_mps")
        if preview_rate_weight is not None and (
            not math.isfinite(preview_rate_weight) or preview_rate_weight <= 0.0
        ):
            raise ValueError("preview_rate_weight must be finite and positive")
        for name, value in (
            ("curve_enter_frames", curve_enter_frames),
            ("straight_exit_frames", straight_exit_frames),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(lane_blend_s) or lane_blend_s < 0.0:
            raise ValueError("lane_blend_s must be finite and non-negative")
        if max_steering_rad >= math.pi / 2:
            raise ValueError("max_steering_rad must be below pi/2")
        try:
            import osqp
            from scipy import sparse
        except ImportError as error:
            raise RuntimeError('MPC needs the optional extra: pip install -e ".[mpc]"') from error
        self._osqp, self._sparse = osqp, sparse
        self.horizon = horizon
        self.prediction_dt_s = prediction_dt_s
        self.control_dt_s = control_dt_s
        self.max_steering_rate_rad_s = max_steering_rate_rad_s
        self.position_weight = position_weight
        self.heading_weight = heading_weight
        self.steering_weight = steering_weight
        self.rate_weight = rate_weight
        self.preview_rate_weight = preview_rate_weight
        self.solver_time_limit_s = solver_time_limit_s
        self.budget_s = budget_s
        self.minimum_lane_speed_mps = minimum_lane_speed_mps
        self.lane_resume_speed_mps = lane_resume_speed_mps
        self.solve_period_s = solve_period_s
        self.steering_filter_tau_s = steering_filter_tau_s
        self.steering_filter_max_heading_rad = steering_filter_max_heading_rad
        self.curve_gate = curve_gate
        self.route_mpc = route_mpc
        self.observed_preview = observed_preview
        self.curve_threshold_per_m = curve_threshold_per_m
        self.curve_enter_frames = curve_enter_frames
        self.straight_exit_frames = straight_exit_frames
        self.lane_blend_s = lane_blend_s
        self.reset()

    def reset(self) -> None:
        """Clear control history, including solver warm starts, on a simulation reset."""
        super().reset()
        self._previous_delta = 0.0
        self._timestamp: float | None = None
        self._invalid_frames_before_tick = 0
        self._warm_start: np.ndarray | None = None
        self._last_solve_timestamp: float | None = None
        self._last_solve_source: str | None = None
        self._lane_mpc_enabled = not self.curve_gate
        self._curve_frames = 0
        self._straight_frames = 0
        self._blend_remaining_s = 0.0
        self._filtered_delta = 0.0
        self._unavailable_s = 0.0
        self._last_mpc_command_solved = False
        self._last_fallback_pp = False
        self.last_mpc_status = "reset"
        self.last_solve_ms: float | None = None
        self.last_solution_rad: np.ndarray | None = None
        self.last_preview: tuple[float, float, float] | None = None
        self.last_preview_source: str | None = None
        self.fallback_count = 0

    def _lane_curvature(self, points: list[tuple[float, float]]) -> float:
        """Approximate curvature of the lane path between 4 and 14 m ahead, 1/m."""
        ordered = sorted(
            (float(forward), float(left))
            for forward, left in points
            if math.isfinite(forward) and math.isfinite(left) and 4.0 <= forward <= 14.0
        )
        if len(ordered) < 5 or ordered[-1][0] - ordered[0][0] < 4.0:
            return 0.0
        forward = np.array([point[0] for point in ordered])
        left = np.array([point[1] for point in ordered])
        coefficients = np.polyfit(forward, left, 2, w=1.0 / forward)
        curvature, slope, _ = coefficients
        return abs(2.0 * curvature) / (1.0 + slope * slope) ** 1.5

    def _reference(
        self,
        points: list[tuple[float, float]],
        speed: float,
        *,
        ordered: bool = False,
        prediction_dt_s: float | None = None,
    ) -> np.ndarray:
        """Sample only supported path, in arc length; never extend it into the blind zone.

        ``ordered`` keeps the caller's path order for a route, whose later points can have
        the same or a smaller forward coordinate than earlier ones. Lane points are sorted
        by forward distance and filtered here instead.
        """
        prediction_dt = self.prediction_dt_s if prediction_dt_s is None else prediction_dt_s
        xy = np.asarray(points, dtype=float)
        if len(xy) < 3 or not np.isfinite(xy).all():
            raise ValueError("insufficient_path")
        if ordered:
            # A fuse can repeat a point; a zero-length segment has no tangent.
            xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-6]]
        else:
            xy = xy[np.r_[True, np.diff(xy[:, 0]) > 1e-4]]
        if len(xy) < 3:
            raise ValueError("insufficient_path")
        segments = np.diff(xy, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        s = np.r_[0.0, np.cumsum(lengths)]
        fractions = np.clip(-np.sum(xy[:-1] * segments, axis=1) / lengths**2, 0.0, 1.0)
        projections = xy[:-1] + fractions[:, None] * segments
        nearest = int(np.argmin(np.linalg.norm(projections, axis=1)))
        # Projection at a distant first point is not evidence of the lane at the ego.
        if abs(projections[nearest, 0]) > 1.0 or np.linalg.norm(projections[nearest]) > 2.0:
            raise ValueError("near_field_gap")
        start_s = s[nearest] + fractions[nearest] * lengths[nearest]
        sample_s = start_s + speed * prediction_dt * np.arange(self.horizon + 1)
        if sample_s[-1] > s[-1]:
            raise ValueError("short_path")
        # Fusion produces uneven point spacing. Differencing adjacent near-duplicate
        # points turns centimetres of noise into extreme curvature, so estimate geometry
        # over a metric window. Each fit is evaluated INSIDE the measured support. A
        # route's points are already smooth and exact, so a shorter window avoids
        # anticipating a corner before the path reaches it.
        window_m = 1.0 if ordered else 3.0
        reference = []
        for location in sample_s:
            distances = s - location
            selected = np.abs(distances) <= window_m
            if selected.sum() < 3:
                raise ValueError("sparse_path")
            d = distances[selected]
            weights = np.exp(-0.5 * (d / (window_m / 2.0)) ** 2)
            design = np.column_stack((np.ones_like(d), d, d * d))
            coefficients = np.linalg.lstsq(
                design * weights[:, None], xy[selected] * weights[:, None], rcond=None
            )[0]
            tangent = math.atan2(coefficients[1, 1], coefficients[1, 0])
            reference.append([coefficients[0, 0], coefficients[0, 1], tangent])
        reference = np.asarray(reference)
        reference[:, 2] = np.unwrap(reference[:, 2])
        if abs(reference[0, 2]) > 0.6:
            raise ValueError("large_heading_error")
        return reference

    def _optimise(
        self,
        reference: np.ndarray,
        speed: float,
        dt: float,
        prediction_dt_s: float | None = None,
        *,
        cross_track_only: bool = False,
        supported: np.ndarray | None = None,
    ) -> np.ndarray:
        """Condense linearised bicycle dynamics into a steering-only convex QP."""
        n, h, length = self.horizon, self.prediction_dt_s, self.wheelbase_m
        if prediction_dt_s is not None:
            h = prediction_dt_s
        curvature = np.diff(reference[:, 2]) / (speed * h)
        # Linearising tan(delta) outside the feasible actuator range can give a wildly
        # wrong yaw gain even when the QP's eventual control is bounded.
        nominal_delta = np.clip(
            np.arctan(length * curvature), -self.max_steering_rad, self.max_steering_rad
        )
        # In the vehicle frame, weighting forward error can distort lateral tracking:
        # steering has little authority over progress at the fixed prediction speed.
        # This is a vehicle-frame approximation, not a path-normal projection.
        forward_weight = 0.0 if cross_track_only else self.position_weight
        heading_weight = self.heading_weight * (0.1 if supported is not None else 1.0)
        q_state = np.diag([forward_weight, self.position_weight, heading_weight])
        hessian = self.steering_weight * np.eye(n)
        gradient = -self.steering_weight * nominal_delta
        mapping = np.zeros((3, n))
        offset = np.zeros(3)  # The current rear axle is (0, 0, 0) in its own frame.
        for k in range(n):
            yaw, delta = reference[k, 2], nominal_delta[k]
            a = np.eye(3)
            a[0, 2], a[1, 2] = -speed * h * math.sin(yaw), speed * h * math.cos(yaw)
            b = speed * h / length / math.cos(delta) ** 2
            affine = np.array(
                [
                    speed * h * (math.cos(yaw) + yaw * math.sin(yaw)),
                    speed * h * (math.sin(yaw) - yaw * math.cos(yaw)),
                    speed * h / length * math.tan(delta) - b * delta,
                ]
            )
            mapping = a @ mapping
            mapping[2, k] += b
            offset = a @ offset + affine
            weight = q_state * (2.0 if k == n - 1 else 1.0)
            if supported is not None and not supported[k + 1]:
                weight = np.zeros((3, 3))
            hessian += mapping.T @ weight @ mapping
            gradient += mapping.T @ weight @ (offset - reference[k + 1])
        difference = np.eye(n) - np.eye(n, k=-1)
        prior = np.zeros(n)
        prior[0] = self._previous_delta
        rate_weight = (
            self.preview_rate_weight
            if supported is not None and self.preview_rate_weight is not None
            else self.rate_weight
        )
        hessian += rate_weight * difference.T @ difference
        gradient -= rate_weight * difference.T @ prior
        rate_bounds = np.full(n, self.max_steering_rate_rad_s * h)
        rate_bounds[0] = self.max_steering_rate_rad_s * dt
        lower = np.r_[np.full(n, -self.max_steering_rad), prior - rate_bounds]
        upper = np.r_[np.full(n, self.max_steering_rad), prior + rate_bounds]
        constraints = np.vstack((np.eye(n), difference))
        solver = self._osqp.OSQP()
        solver.setup(
            P=self._sparse.csc_matrix(2.0 * hessian),
            q=2.0 * gradient,
            A=self._sparse.csc_matrix(constraints),
            l=lower,
            u=upper,
            verbose=False,
            eps_abs=1e-5,
            eps_rel=1e-5,
            max_iter=2000,
            time_limit=self.solver_time_limit_s,
        )
        if self._warm_start is not None:
            solver.warm_start(x=self._warm_start)
        result = solver.solve(raise_error=False)
        if result.info.status != "solved" or result.x is None:
            raise RuntimeError(f"solver_{result.info.status}")
        solution = np.asarray(result.x)
        if solution.shape != (n,) or not np.isfinite(solution).all():
            raise RuntimeError("nonfinite_solution")
        values = constraints @ solution
        if np.any(values < lower - 1e-4) or np.any(values > upper + 1e-4):
            raise RuntimeError("constraint_residual")
        return solution

    def _observed_reference(
        self, points: list[tuple[float, float]], speed: float
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Build an MPC reference only where the forward lane is actually supported."""
        xy = np.asarray(
            sorted((x, y) for x, y in points if math.isfinite(x) and math.isfinite(y) and x >= 6),
            dtype=float,
        )
        if len(xy) < 3 or xy[-1, 0] - xy[0, 0] < 2.0 or np.unique(xy[:, 0]).size < 3:
            raise ValueError("insufficient_observed_preview")
        xy = xy[xy[:, 0] <= 14.0]
        if len(xy) < 3 or xy[-1, 0] - xy[0, 0] < 2.0 or np.unique(xy[:, 0]).size < 3:
            raise ValueError("insufficient_observed_preview")
        # At startup the nearest visible point may be nearly 9 m away. A 0.6 s
        # interval cannot reach it at walking speed, so retain slightly more preview
        # distance and allow a longer interval only below 1.5 m/s. The blend avoids a
        # discrete horizon jump as the vehicle accelerates.
        low_speed_blend = min(1.0, max(0.0, (1.5 - speed) / 0.5))
        preview_m = 9.0 + 1.5 * low_speed_blend
        h = max(self.prediction_dt_s, min(1.5, preview_m / (speed * self.horizon)))
        x = speed * h * np.arange(self.horizon + 1)
        supported = (x >= xy[0, 0]) & (x <= xy[-1, 0])
        if np.count_nonzero(supported) < 2:
            raise ValueError("insufficient_observed_horizon")
        # Fit the observed segment only; clipped positions are placeholders whose
        # tracking cost is disabled outside measured support.
        weights = 1.0 / np.maximum(xy[:, 0], 1.0)
        # A sparse observation supports a line, not a reliable quadratic curvature.
        degree = 2 if len(xy) >= 5 and np.unique(xy[:, 0]).size >= 5 else 1
        coeff = np.polyfit(xy[:, 0], xy[:, 1], degree, w=weights)
        if degree == 1:
            coeff = np.r_[0.0, coeff]
        sample = np.clip(x, xy[0, 0], xy[-1, 0])
        y = np.polyval(coeff, sample)
        heading = np.arctan(2.0 * coeff[0] * sample + coeff[1])
        return np.column_stack((x, y, heading)), supported, h

    def step(
        self,
        lane: LaneResult,
        decision: NavigationDecision,
        speed: float,
        path: LanePath | None = None,
        route: LanePath | None = None,
        *,
        timestamp: float | None = None,
    ) -> ControlCommand:
        """Apply MPC steering when supported; retain baseline braking and speed caps.

        A navigator or overtaker route is sampled in route order and optimised like a
        lane path; when the route ends, lane following resumes. Steering slew limits apply
        to tracking and its fallback. A safety stop may immediately straighten
        the wheels, as required by the baseline policy. Repeated timestamps hold steering
        and do not advance lane-loss time, but new speed caps and lane-loss braking still
        apply. STOP acts at once.
        """
        if (
            not math.isfinite(speed)
            or speed < -0.01
            or not math.isfinite(decision.target_speed)
            or decision.target_speed < 0.0
            or (timestamp is not None and not math.isfinite(timestamp))
        ):
            failures = self.fallback_count
            self.reset()
            self.fallback_count = failures
            self.last_mpc_status = "invalid_input_stop"
            self.last_steering_source = "stop"
            self.last_target_mps, self.last_speed_cap = 0.0, "stop"
            return ControlCommand(steering=0.0, throttle=0.0, brake=1.0)
        # A stationary Webots speedometer may report tiny negative round-off.
        speed = max(0.0, speed)
        if timestamp is not None and self._timestamp is not None and timestamp < self._timestamp:
            self.reset()
        dt = self.control_dt_s
        if timestamp is not None and self._timestamp is not None:
            dt = timestamp - self._timestamp
        self._timestamp = timestamp
        # Do not allow a paused/missing stream to justify a large steering jump.
        dt = min(dt, self.prediction_dt_s)
        if dt == 0:
            # Re-evaluate this tick's safety inputs without counting it twice towards
            # the inherited lane-loss grace period. Never replay cached pedals.
            self._invalid_frames = self._invalid_frames_before_tick
        else:
            self._invalid_frames_before_tick = self._invalid_frames
        command = super().step(lane, decision, speed, path, route)
        self.last_solution_rad = None
        self.last_preview = None
        self.last_preview_source = None
        self.last_solve_ms = None
        self.last_mpc_status = "baseline"
        delta = command.steering * self.max_steering_rad
        if self.last_steering_source == "stop":
            self._warm_start = None
            self._unavailable_s = 0.0
            self._last_mpc_command_solved = False
            self._last_fallback_pp = False
            self.last_mpc_status = "safety_stop"
            if decision.mode == DrivingMode.STOP:
                self._invalid_frames_before_tick = 0
        elif dt == 0:
            delta = self._previous_delta
            self._last_steering = delta / self.max_steering_rad
            self._warm_start = None
            self.last_mpc_status = "held:repeated_timestamp"
        else:
            source = self.last_steering_source
            baseline_delta = delta
            if source != self._last_solve_source:
                self._curve_frames = 0
                self._straight_frames = 0
                self._blend_remaining_s = 0.0
            elapsed = (
                None
                if timestamp is None or self._last_solve_timestamp is None
                else timestamp - self._last_solve_timestamp
            )
            due = (
                self.solve_period_s <= 0.0
                or timestamp is None
                or self._last_solve_timestamp is None
                or source != self._last_solve_source
                or elapsed >= self.solve_period_s
            )
            if not due:
                # Reuse the last solve between MPC periods; pedals, speed caps and lane
                # loss are still evaluated every tick by the baseline.
                delta = self._previous_delta
                self._last_steering = delta / self.max_steering_rad
                if self.observed_preview:
                    self.last_mpc_status = (
                        "held:mpc"
                        if self._last_mpc_command_solved
                        else "held:pure_pursuit"
                        if self._last_fallback_pp
                        else "held:unavailable"
                    )
                else:
                    self.last_mpc_status = "held:solve_period"
            else:
                solve_dt = dt if elapsed is None else min(elapsed, self.prediction_dt_s)
                prediction_dt = self.prediction_dt_s
                supported = None
                try:
                    if source == "route":
                        # A route's handover is driven by lane validity/progress; MPC's
                        # route tracking delayed that handover by about 4 s on the
                        # showcase left turn, so the demo keeps pure pursuit on routes.
                        if not self.route_mpc:
                            raise ValueError("route_pure_pursuit")
                        # A route can double back: sample it in its own order, not by x.
                        if route is None:
                            raise ValueError("no_geometric_path")
                        if speed < 0.5:
                            raise ValueError("low_speed")
                        points = [
                            (float(forward), float(left))
                            for forward, left in route.points
                            if math.isfinite(forward) and math.isfinite(left)
                        ]
                        reference = self._reference(
                            points, speed, ordered=True, prediction_dt_s=prediction_dt
                        )
                    else:
                        if not lane.valid:
                            raise ValueError("lane_lost")
                        if source == "lane_map" and path is not None:
                            points = sorted((float(x), float(y)) for x, y in path.points)
                        elif source == "centreline":
                            points = self._frame_points(lane)
                        else:
                            raise ValueError("no_geometric_path")
                        if self.curve_gate:
                            # MPC earns its place on curvature: it cuts the bend offset.
                            # On a straight its corrections are busy and less smooth than
                            # pure pursuit, so straight lane following stays baseline.
                            curve_points = self._frame_points(lane)
                            if curve_points is None:
                                curve_points = points
                            curve = self._lane_curvature(curve_points)
                            if curve >= self.curve_threshold_per_m:
                                self._curve_frames += 1
                                self._straight_frames = 0
                            else:
                                self._straight_frames += 1
                                self._curve_frames = 0
                            if (
                                not self._lane_mpc_enabled
                                and self._curve_frames >= self.curve_enter_frames
                            ):
                                self._lane_mpc_enabled = True
                                self._blend_remaining_s = self.lane_blend_s
                            if (
                                self._lane_mpc_enabled
                                and self._straight_frames >= self.straight_exit_frames
                            ):
                                self._lane_mpc_enabled = False
                                self._blend_remaining_s = 0.0
                            if not self._lane_mpc_enabled:
                                raise ValueError("straight_lane")
                        else:
                            # Legacy speed handover, kept for direct callers that do not
                            # opt into the curvature gate.
                            if speed < self.minimum_lane_speed_mps:
                                self._lane_mpc_enabled = False
                            if not self._lane_mpc_enabled:
                                if speed < self.lane_resume_speed_mps:
                                    raise ValueError("low_speed")
                                self._lane_mpc_enabled = True
                        if self.observed_preview:
                            try:
                                reference, supported, prediction_dt = self._observed_reference(
                                    points, speed
                                )
                                self.last_preview_source = source
                            except ValueError:
                                frame_points = self._frame_points(lane)
                                if source != "lane_map" or frame_points is None:
                                    raise
                                reference, supported, prediction_dt = self._observed_reference(
                                    frame_points, speed
                                )
                                self.last_preview_source = "centreline"
                            valid_indices = np.flatnonzero(supported)
                            index = valid_indices[np.argmin(abs(reference[valid_indices, 0] - 9.0))]
                            self.last_preview = tuple(float(value) for value in reference[index])
                        else:
                            reference = self._reference(
                                points, speed, prediction_dt_s=prediction_dt
                            )
                    started = perf_counter()
                    try:
                        solution = self._optimise(
                            reference,
                            speed,
                            solve_dt,
                            prediction_dt,
                            cross_track_only=source == "route" or self.observed_preview,
                            supported=supported,
                        )
                    finally:
                        self.last_solve_ms = (perf_counter() - started) * 1000.0
                    if self.last_solve_ms > self.budget_s * 1000.0:
                        raise RuntimeError("budget_exceeded")
                    delta = float(solution[0])
                    self.last_solution_rad = solution.copy()
                    self._warm_start = solution.copy()
                    self.last_mpc_status = "solved"
                    self._unavailable_s = 0.0
                    self._last_mpc_command_solved = True
                    self._last_fallback_pp = False
                except ValueError as error:
                    self._warm_start = None
                    if self.observed_preview:
                        self._last_mpc_command_solved = False
                        preview_missing = str(error) in {
                            "insufficient_observed_preview",
                            "insufficient_observed_horizon",
                        }
                        if lane.valid and source in ("lane_map", "centreline") and preview_missing:
                            delta = baseline_delta
                            self._unavailable_s = 0.0
                            self._last_fallback_pp = True
                            self.fallback_count += 1
                            self.last_mpc_status = f"fallback:pure_pursuit:{error}"
                        else:
                            delta = self._previous_delta
                            self._unavailable_s += solve_dt
                            self._last_fallback_pp = False
                            self.last_mpc_status = f"unavailable:{error}"
                    else:
                        self.last_mpc_status = f"baseline:{error}"
                except (RuntimeError, self._osqp.OSQPException) as error:
                    self._warm_start = None
                    self.fallback_count += 1
                    self.last_mpc_status = f"fallback:{error}"
                    if self.observed_preview:
                        delta = self._previous_delta
                        self._unavailable_s += solve_dt
                        self._last_mpc_command_solved = False
                        self._last_fallback_pp = False
                change = self.max_steering_rate_rad_s * solve_dt
                delta = float(
                    np.clip(delta, self._previous_delta - change, self._previous_delta + change)
                )
                delta = float(np.clip(delta, -self.max_steering_rad, self.max_steering_rad))
                if (
                    self.curve_gate
                    and source != "route"
                    and self._lane_mpc_enabled
                    and self.lane_blend_s > 0.0
                    and self._blend_remaining_s > 0.0
                ):
                    total = self.lane_blend_s
                    progress = max(0.0, min(1.0, 1.0 - self._blend_remaining_s / total))
                    delta = baseline_delta + progress * (delta - baseline_delta)
                    delta = float(np.clip(delta, -self.max_steering_rad, self.max_steering_rad))
                    self._blend_remaining_s = max(0.0, self._blend_remaining_s - solve_dt)
                self._last_steering = delta / self.max_steering_rad
                self._last_solve_timestamp = timestamp
                self._last_solve_source = source
        source = self.last_steering_source
        straight_enough = (
            lane.valid
            and math.isfinite(lane.heading_error)
            and abs(lane.heading_error) <= self.steering_filter_max_heading_rad
        )
        if (
            self.steering_filter_tau_s > 0.0
            and dt > 0.0
            and decision.mode != DrivingMode.STOP
            and source not in ("stop", None, "route")
            and straight_enough
        ):
            # A first-order filter on the applied angle, not on the reference: the lane
            # tracker's look-ahead point can oscillate by about a metre after a bend even
            # when the true offset is steady, and a raw command turns that into visible
            # left-right corrections. A stop still straightens immediately.
            alpha = dt / (self.steering_filter_tau_s + dt)
            delta = self._filtered_delta + alpha * (delta - self._filtered_delta)
            self._filtered_delta = delta
            self._last_steering = delta / self.max_steering_rad
        else:
            self._filtered_delta = delta
        self._previous_delta = delta
        command = replace(command, steering=delta / self.max_steering_rad)
        if self.observed_preview and self._unavailable_s > 0.3 and speed >= 1.0:
            self.last_target_mps, self.last_speed_cap = 0.0, "mpc_unavailable"
            command = replace(command, throttle=0.0, brake=1.0)
        return command

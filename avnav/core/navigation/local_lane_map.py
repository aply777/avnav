"""Short-horizon lane-centre memory for local path construction.

Lane observations arrive in the camera-ground frame, while retained points and
``EgoMotion`` use the ISO 8855 vehicle frame whose origin is the rear-axle centre.
Fresh observations are converted once with ``CameraIntrinsics.forward_offset_m``;
stored points are then transported with ``EgoMotion.transform_point``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite

from avnav.core.common import CameraIntrinsics, EgoMotion, LaneResult


@dataclass(frozen=True)
class LocalLanePath:
    """A local centreline expressed in the current vehicle coordinate frame."""

    points: tuple[tuple[float, float], ...] = ()
    confidence: float = 0.0
    valid: bool = False
    nearest_forward_m: float | None = None
    mean_residual_m: float | None = None


@dataclass
class _StoredLanePoint:
    """One retained centreline sample and its scalar position uncertainty."""

    forward_m: float
    left_m: float
    variance_m2: float
    age_s: float = 0.0
    unobserved_travel_m: float = 0.0


class LocalLaneMap:
    """Retain and fuse recent lane-centre observations across control ticks.

    :meth:`advance` is called every control tick and transports retained evidence with
    explicit ego-motion. :meth:`observe` is called only for a fresh lane result. This
    separation prevents a cached perception result from being fused repeatedly.

    Fusion follows a scalar predict--correct model. Transport increases each point's
    variance with elapsed time, distance travelled and heading change. A matched
    observation applies gain ``K = P / (P + R)``; its measurement variance grows with
    range and is inflated for residuals outside the Huber threshold. Confidence is the
    bounded inverse-variance score ``1 / (1 + P)``.

    Retention is primarily distance-aware: a point may travel far enough to reach the
    near field even when the vehicle is moving slowly. A generous elapsed-time cap still
    removes evidence that remains unobserved while the vehicle is stopped.
    """

    def __init__(
        self,
        *,
        minimum_observation_confidence: float = 0.25,
        minimum_path_confidence: float = 0.15,
        minimum_path_points: int = 3,
        minimum_near_path_points: int = 2,
        minimum_near_span_m: float = 0.50,
        minimum_point_confidence: float = 0.10,
        maximum_age_s: float = 10.0,
        maximum_unobserved_travel_m: float = 36.0,
        fusion_distance_m: float = 1.25,
        huber_threshold_m: float = 0.50,
        maximum_innovation_m: float = 1.50,
        observation_variance_m2: float = 0.04,
        range_variance_per_m: float = 0.01,
        process_variance_per_s: float = 0.05,
        process_variance_per_m: float = 0.02,
        process_variance_per_rad: float = 0.20,
        maximum_forward_m: float = 35.0,
        maximum_behind_m: float = 1.0,
        maximum_near_forward_m: float = 3.0,
    ) -> None:
        """Configure evidence acceptance, uncertainty growth, fusion, and bounds."""

        probabilities = {
            "minimum_observation_confidence": minimum_observation_confidence,
            "minimum_path_confidence": minimum_path_confidence,
            "minimum_point_confidence": minimum_point_confidence,
        }
        for name, value in probabilities.items():
            if isinstance(value, bool) or not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and between zero and one")

        integer_counts = {
            "minimum_path_points": minimum_path_points,
            "minimum_near_path_points": minimum_near_path_points,
        }
        for name, value in integer_counts.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        positive_values = {
            "maximum_age_s": maximum_age_s,
            "maximum_unobserved_travel_m": maximum_unobserved_travel_m,
            "fusion_distance_m": fusion_distance_m,
            "huber_threshold_m": huber_threshold_m,
            "maximum_innovation_m": maximum_innovation_m,
            "observation_variance_m2": observation_variance_m2,
            "maximum_forward_m": maximum_forward_m,
            "maximum_near_forward_m": maximum_near_forward_m,
        }
        for name, value in positive_values.items():
            if isinstance(value, bool) or not isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

        non_negative_values = {
            "range_variance_per_m": range_variance_per_m,
            "process_variance_per_s": process_variance_per_s,
            "process_variance_per_m": process_variance_per_m,
            "process_variance_per_rad": process_variance_per_rad,
            "maximum_behind_m": maximum_behind_m,
            "minimum_near_span_m": minimum_near_span_m,
        }
        for name, value in non_negative_values.items():
            if isinstance(value, bool) or not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")

        self.minimum_observation_confidence = minimum_observation_confidence
        self.minimum_path_confidence = minimum_path_confidence
        self.minimum_path_points = minimum_path_points
        self.minimum_near_path_points = minimum_near_path_points
        self.minimum_near_span_m = minimum_near_span_m
        self.minimum_point_confidence = minimum_point_confidence
        self.maximum_age_s = maximum_age_s
        self.maximum_unobserved_travel_m = maximum_unobserved_travel_m
        self.fusion_distance_m = fusion_distance_m
        self.huber_threshold_m = huber_threshold_m
        self.maximum_innovation_m = maximum_innovation_m
        self.observation_variance_m2 = observation_variance_m2
        self.range_variance_per_m = range_variance_per_m
        self.process_variance_per_s = process_variance_per_s
        self.process_variance_per_m = process_variance_per_m
        self.process_variance_per_rad = process_variance_per_rad
        self.maximum_forward_m = maximum_forward_m
        self.maximum_behind_m = maximum_behind_m
        self.maximum_near_forward_m = maximum_near_forward_m
        self._points: list[_StoredLanePoint] = []
        self._last_mean_residual_m: float | None = None
        self._motion_healthy = False

    def reset(self) -> None:
        """Discard all retained lane evidence and residual diagnostics."""

        self._points.clear()
        self._last_mean_residual_m = None
        self._motion_healthy = False

    def advance(self, motion: EgoMotion | None) -> None:
        """Move retained points into the current frame or reset on unknown motion.

        ``None`` is expected on the ego-motion source's first call. Invalid motion is
        equally unusable: retaining points in either case would silently mix frames.
        """

        if motion is None or not motion.valid:
            self.reset()
            return

        self._motion_healthy = True
        elapsed_s = motion.t_to_s - motion.t_from_s
        travelled_m = hypot(motion.dx_m, motion.dy_m)
        variance_growth = (
            self.process_variance_per_s * elapsed_s
            + self.process_variance_per_m * travelled_m
            + self.process_variance_per_rad * abs(motion.dpsi_rad)
        )
        for point in self._points:
            point.forward_m, point.left_m = motion.transform_point(point.forward_m, point.left_m)
            point.variance_m2 += variance_growth
            point.age_s += elapsed_s
            point.unobserved_travel_m += travelled_m
        self._prune()

    def observe(self, lane: LaneResult, camera: CameraIntrinsics) -> None:
        """Fuse one fresh camera-relative lane observation into the vehicle-frame map."""

        if not self._is_reliable_observation(lane):
            self._last_mean_residual_m = None
            return
        if not self._matches_retained_path(lane, camera):
            # A lane tracker can jump to an adjacent lane or a road edge at a junction or
            # on a sharp curve. Fusing that reading would draw a second lane through the
            # map; keep the established path until the tracker agrees with it again.
            self._last_mean_residual_m = None
            return

        residuals: list[float] = []
        unmatched_ids = {id(point) for point in self._points}
        for coordinates in lane.centreline:
            if len(coordinates) != 2:
                continue
            camera_forward_m, left_m = coordinates
            if (
                isinstance(camera_forward_m, bool)
                or isinstance(left_m, bool)
                or not isfinite(camera_forward_m)
                or not isfinite(left_m)
            ):
                continue

            forward_m = camera_forward_m + camera.forward_offset_m
            if not -self.maximum_behind_m <= forward_m <= self.maximum_forward_m:
                continue

            measurement_variance = self._measurement_variance(lane.confidence, camera_forward_m)
            candidates = [point for point in self._points if id(point) in unmatched_ids]
            nearest = self._nearest_point(forward_m, left_m, candidates)
            if nearest is None:
                self._points.append(
                    _StoredLanePoint(
                        forward_m=forward_m,
                        left_m=left_m,
                        variance_m2=measurement_variance,
                    )
                )
                continue

            unmatched_ids.remove(id(nearest))
            residual_forward = forward_m - nearest.forward_m
            residual_left = left_m - nearest.left_m
            residual_m = hypot(residual_forward, residual_left)
            residuals.append(residual_m)

            robust_scale = max(1.0, residual_m / self.huber_threshold_m)
            robust_variance = measurement_variance * robust_scale
            gain = nearest.variance_m2 / (nearest.variance_m2 + robust_variance)
            nearest.forward_m += gain * residual_forward
            nearest.left_m += gain * residual_left
            nearest.variance_m2 = (1.0 - gain) * nearest.variance_m2
            nearest.age_s = 0.0
            nearest.unobserved_travel_m = 0.0

        self._last_mean_residual_m = sum(residuals) / len(residuals) if residuals else None
        self._prune()

    def path(self) -> LocalLanePath:
        """Return an immutable snapshot ordered from nearest to furthest forward."""

        ordered = sorted(self._points, key=lambda point: point.forward_m)
        if not ordered:
            return LocalLanePath(mean_residual_m=self._last_mean_residual_m)

        confidences = [self._confidence(point) for point in ordered]
        confidence = sum(confidences) / len(confidences)
        points = tuple((point.forward_m, point.left_m) for point in ordered)
        forward_points = [point.forward_m for point in ordered if point.forward_m >= 0.0]
        nearest_forward_m = min(forward_points, default=None)
        near_forward_points = [
            forward_m for forward_m in forward_points if forward_m <= self.maximum_near_forward_m
        ]
        near_span_m = (
            max(near_forward_points) - min(near_forward_points)
            if len(near_forward_points) >= 2
            else 0.0
        )
        valid = (
            self._motion_healthy
            and len(points) >= self.minimum_path_points
            and confidence >= self.minimum_path_confidence
            and len(near_forward_points) >= self.minimum_near_path_points
            and near_span_m >= self.minimum_near_span_m
        )
        return LocalLanePath(
            points=points,
            confidence=confidence,
            valid=valid,
            nearest_forward_m=nearest_forward_m,
            mean_residual_m=self._last_mean_residual_m,
        )

    def _is_reliable_observation(self, lane: LaneResult) -> bool:
        return (
            lane.valid
            and not isinstance(lane.confidence, bool)
            and isfinite(lane.confidence)
            and lane.confidence >= self.minimum_observation_confidence
        )

    def _matches_retained_path(self, lane: LaneResult, camera: CameraIntrinsics) -> bool:
        """Whether a fresh lane is close enough to the lane the map already holds.

        The comparison is at a fixed forward distance, where both the retained points and
        the camera observation have support. Without enough retained or observed points
        there is no prior to test against, so the observation is accepted.
        """
        if len(self._points) < self.minimum_path_points:
            return True
        stored = sorted(self._points, key=lambda point: point.forward_m)
        retained_points = [(point.forward_m, point.left_m) for point in stored]
        observed_points = [
            (float(forward) + camera.forward_offset_m, float(left))
            for forward, left in lane.centreline
            if isfinite(forward) and isfinite(left)
        ]
        if len(observed_points) < 2:
            return True
        overlap_low = max(retained_points[0][0], observed_points[0][0])
        overlap_high = min(retained_points[-1][0], observed_points[-1][0])
        if overlap_low > overlap_high:
            return True
        forward_m = min(max(8.0, overlap_low), overlap_high)
        retained = self._left_at(retained_points, forward_m)
        observed = self._left_at(observed_points, forward_m)
        if retained is None or observed is None:
            return True
        if abs(retained - observed) > self.maximum_innovation_m:
            return False
        # The camera reports its offset at the camera ground point, while retained points
        # are in the rear-axle frame. Compare at the origin too: a tracker can report a
        # plausible line 8 m ahead and a wild offset under the car.
        near = self._left_at(retained_points, 0.0)
        if near is None:
            return True
        return abs(near + lane.lateral_offset_at_vehicle_origin(camera)) <= (
            self.maximum_innovation_m
        )

    @staticmethod
    def _left_at(points: list[tuple[float, float]], forward_m: float) -> float | None:
        """Interpolate a path's left coordinate at ``forward_m``; ``None`` without a bracket."""
        ordered = sorted(points)
        for (forward_0, left_0), (forward_1, left_1) in zip(ordered, ordered[1:], strict=False):
            if forward_0 <= forward_m <= forward_1:
                if forward_1 == forward_0:
                    return left_0
                ratio = (forward_m - forward_0) / (forward_1 - forward_0)
                return left_0 + ratio * (left_1 - left_0)
        return None

    def _measurement_variance(self, confidence: float, camera_forward_m: float) -> float:
        bounded_confidence = min(max(confidence, 1e-6), 1.0)
        return self.observation_variance_m2 / bounded_confidence + self.range_variance_per_m * max(
            camera_forward_m, 0.0
        )

    def _nearest_point(
        self,
        forward_m: float,
        left_m: float,
        candidates: list[_StoredLanePoint],
    ) -> _StoredLanePoint | None:
        maximum_squared_distance = self.fusion_distance_m**2
        nearest: _StoredLanePoint | None = None
        nearest_squared_distance = maximum_squared_distance
        for point in candidates:
            squared_distance = (point.forward_m - forward_m) ** 2 + (point.left_m - left_m) ** 2
            if squared_distance <= nearest_squared_distance:
                nearest = point
                nearest_squared_distance = squared_distance
        return nearest

    @staticmethod
    def _confidence(point: _StoredLanePoint) -> float:
        return 1.0 / (1.0 + point.variance_m2)

    def _prune(self) -> None:
        self._points = [
            point
            for point in self._points
            if point.age_s <= self.maximum_age_s
            and point.unobserved_travel_m <= self.maximum_unobserved_travel_m
            and self._confidence(point) >= self.minimum_point_confidence
            and -self.maximum_behind_m <= point.forward_m <= self.maximum_forward_m
        ]

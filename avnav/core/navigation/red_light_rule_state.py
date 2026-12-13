"""A conservative red-light rule for one relevant signal head.

The shared YOLO detector supplies a traffic-light housing, and Member C's colour
classifier reads its crop.  This module turns those raw, same-frame readings into a
persistent stop directive.  It is intentionally scoped to the project's straight,
single-light Webots acceptance world: a city intersection with several signal heads
needs route relevance before this rule may be enabled there.

Only fresh perception frames add evidence.  A red light needs consecutive accepted
readings.  Once active, a missed, tiny, ambiguous or image-border-clipped light is
unknown and cannot cancel the stop.  Proceeding needs consecutive green readings from
the same tracked image box, with a stricter size gate than red confirmation.  This
directly prevents an unrelated street-lamp or gantry false box from granting permission
after a real red light was confirmed.

The default size and confidence gates are candidate settings from the committed
validation diagnostics, not general safety acceptance criteria.  The current
three-class checkpoint also cannot explicitly label a correctly boxed but unlit head
as unknown.  Closed-loop stopping and green release have been tested only in the
dedicated, single-governing-head Webots world; keep this rule disabled in multi-head
city scenes until route relevance is supplied.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral, Real

from avnav.core.common import CameraIntrinsics, SafetyLevel
from avnav.core.navigation.stop_manoeuvre import StopDirective, StopPhase, approach_speed_cap
from avnav.core.perception.traffic_light_classifier import (
    TrafficLightReading,
    traffic_light_reading_is_usable,
)

_MAX_ASSOCIATION_CENTER_SHIFT_BOXES = 0.5
_MIN_VISIBLE_EXTENT_FRACTION = 0.7


class RedLightRuleState:
    """Confirm red, stop before its line approximation, and wait for green.

    The measured housing depth is used as a stop-line approximation.  In
    ``avnav_traffic_light.wbt`` the stop line is 1 m before the pole and the camera is
    1.96 m behind the front bumper.  The 6.1 m default includes the 0.8 m settling
    distance measured in the closed-loop Webots run.  The settled vehicle therefore
    keeps the housing about 5.3 m ahead of the camera and its front about 2.5 m before
    the line, so a later green can still release the hold.  This approximation must be
    re-measured before the rule is enabled in another world.
    """

    def __init__(
        self,
        *,
        confirmation_frames: int = 2,
        green_confirmation_frames: int = 2,
        red_min_short_side_px: float = 8.0,
        green_min_short_side_px: float = 10.0,
        red_colour_confidence: float = 0.8,
        green_colour_confidence: float = 0.9,
        association_iou_threshold: float = 0.2,
        activation_distance_m: float = 10.0,
        braking_deceleration_mps2: float = 3.0,
        reaction_time_s: float = 0.4,
        stopping_margin_m: float = 1.0,
        stop_position_distance_m: float = 6.1,
        stationary_speed_mps: float = 0.1,
        rearm_distance_m: float = 5.0,
        rearm_clear_frames: int = 3,
        visibility_border_margin_px: float = 2.0,
    ) -> None:
        self.confirmation_frames = self._positive_integer(
            confirmation_frames, "confirmation_frames"
        )
        self.green_confirmation_frames = self._positive_integer(
            green_confirmation_frames, "green_confirmation_frames"
        )
        self.rearm_clear_frames = self._positive_integer(rearm_clear_frames, "rearm_clear_frames")
        self.red_min_short_side_px = self._finite_positive(
            red_min_short_side_px, "red_min_short_side_px"
        )
        self.green_min_short_side_px = self._finite_positive(
            green_min_short_side_px, "green_min_short_side_px"
        )
        self.red_colour_confidence = self._closed_unit_interval(
            red_colour_confidence, "red_colour_confidence"
        )
        self.green_colour_confidence = self._closed_unit_interval(
            green_colour_confidence, "green_colour_confidence"
        )
        self.association_iou_threshold = self._open_unit_interval(
            association_iou_threshold, "association_iou_threshold"
        )
        self.activation_distance_m = self._finite_positive(
            activation_distance_m, "activation_distance_m"
        )
        self.braking_deceleration_mps2 = self._finite_positive(
            braking_deceleration_mps2, "braking_deceleration_mps2"
        )
        self.reaction_time_s = self._finite_nonnegative(reaction_time_s, "reaction_time_s")
        self.stopping_margin_m = self._finite_nonnegative(stopping_margin_m, "stopping_margin_m")
        self.stop_position_distance_m = self._finite_nonnegative(
            stop_position_distance_m, "stop_position_distance_m"
        )
        self.stationary_speed_mps = self._finite_nonnegative(
            stationary_speed_mps, "stationary_speed_mps"
        )
        self.rearm_distance_m = self._finite_nonnegative(rearm_distance_m, "rearm_distance_m")
        self.visibility_border_margin_px = self._finite_nonnegative(
            visibility_border_margin_px, "visibility_border_margin_px"
        )
        self.reset()

    @staticmethod
    def _positive_integer(value: int, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        return int(value)

    @staticmethod
    def _finite_positive(value: float, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or value <= 0.0
        ):
            raise ValueError(f"{name} must be finite and positive")
        return float(value)

    @staticmethod
    def _finite_nonnegative(value: float, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or value < 0.0
        ):
            raise ValueError(f"{name} must be finite and non-negative")
        return float(value)

    @staticmethod
    def _closed_unit_interval(value: float, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or not 0.0 <= value <= 1.0
        ):
            raise ValueError(f"{name} must be finite and in [0, 1]")
        return float(value)

    @staticmethod
    def _open_unit_interval(value: float, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or not 0.0 < value <= 1.0
        ):
            raise ValueError(f"{name} must be finite and in (0, 1]")
        return float(value)

    @property
    def phase(self) -> StopPhase:
        """Current lifecycle phase for telemetry and tests."""

        return self._phase

    @property
    def observation_status(self) -> str:
        """Visibility of the governing head on the latest fresh perception frame."""

        return self._observation_status

    @property
    def stop_target_distance_m(self) -> float:
        """Current camera-to-housing target, including the visibility margin."""

        return self._stop_target_distance_m

    def reset(self) -> None:
        """Forget evidence, timers and the active signal association."""

        self._phase = StopPhase.CRUISE
        self._red_count = 0
        self._red_confirmed = False
        self._green_count = 0
        self._candidate_bbox: tuple[float, float, float, float] | None = None
        self._confirmation_distance_m: float | None = None
        self._active_bbox: tuple[float, float, float, float] | None = None
        self._distance_m: float | None = None
        self._approach_entry_speed_mps: float | None = None
        self._last_timestamp_s: float | None = None
        self._last_speed_mps: float | None = None
        self._last_perception_token: tuple[str, int | float] | None = None
        self._proceed_distance_m = 0.0
        self._rearm_clear_count = 0
        self._reference_width_m: float | None = None
        self._reference_height_m: float | None = None
        self._visibility_distance_m: float | None = None
        self._stop_target_distance_m = self.stop_position_distance_m
        self._observation_status = "missing"

    def update(
        self,
        readings: Sequence[TrafficLightReading],
        *,
        timestamp_s: float,
        ego_speed_mps: float,
        safety_level: SafetyLevel,
        perception_fresh: bool,
        perception_frame_id: int | None = None,
        camera: CameraIntrinsics,
    ) -> StopDirective:
        """Advance the rule using raw readings from the latest perception frame."""

        timestamp = self._finite_nonnegative(timestamp_s, "timestamp_s")
        speed = abs(self._finite_number(ego_speed_mps, "ego_speed_mps"))
        if not isinstance(safety_level, SafetyLevel):
            raise TypeError("safety_level must be a SafetyLevel")
        if not isinstance(perception_fresh, bool):
            raise TypeError("perception_fresh must be a bool")
        if not isinstance(camera, CameraIntrinsics):
            raise TypeError("camera must be CameraIntrinsics")
        if perception_frame_id is not None:
            if isinstance(perception_frame_id, bool) or not isinstance(
                perception_frame_id, Integral
            ):
                raise TypeError("perception_frame_id must be None or an integer")
            if perception_frame_id < 0:
                raise ValueError("perception_frame_id must be non-negative")

        if self._last_timestamp_s is not None and timestamp < self._last_timestamp_s:
            self.reset()

        self._dead_reckon(timestamp, speed)
        self._last_timestamp_s = timestamp
        self._last_speed_mps = speed

        if perception_fresh:
            token: tuple[str, int | float] = (
                ("timestamp", timestamp)
                if perception_frame_id is None
                else ("frame", int(perception_frame_id))
            )
            if token != self._last_perception_token:
                self._consume_fresh(readings, safety_level, camera)
                self._last_perception_token = token

        if (
            self._phase == StopPhase.CRUISE
            and self._red_confirmed
            and self._confirmation_distance_m is not None
            and self._confirmation_distance_m <= self._activation_distance(speed)
        ):
            self._phase = StopPhase.APPROACH
            self._active_bbox = self._candidate_bbox
            self._distance_m = self._confirmation_distance_m
            self._approach_entry_speed_mps = speed
            self._green_count = 0

        if (
            self._phase == StopPhase.APPROACH
            and self._distance_m is not None
            and self._distance_m <= self._stop_target_distance_m
            and speed <= self.stationary_speed_mps
        ):
            self._phase = StopPhase.HOLD

        if (
            self._phase == StopPhase.PROCEED
            and self._proceed_distance_m >= self.rearm_distance_m
            and self._rearm_clear_count >= self.rearm_clear_frames
        ):
            self.reset()
            self._last_timestamp_s = timestamp
            self._last_speed_mps = speed

        return self._directive()

    @staticmethod
    def _finite_number(value: float, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"{name} must be finite")
        return float(value)

    def _dead_reckon(self, timestamp_s: float, speed_mps: float) -> None:
        if self._last_timestamp_s is None or self._last_speed_mps is None:
            return
        elapsed_s = timestamp_s - self._last_timestamp_s
        distance = (self._last_speed_mps + speed_mps) * 0.5 * elapsed_s
        if (
            self._phase == StopPhase.CRUISE
            and self._red_confirmed
            and self._confirmation_distance_m is not None
        ):
            self._confirmation_distance_m = max(0.0, self._confirmation_distance_m - distance)
        elif self._phase in {StopPhase.APPROACH, StopPhase.HOLD} and self._distance_m is not None:
            self._distance_m = max(0.0, self._distance_m - distance)
        elif self._phase == StopPhase.PROCEED:
            self._proceed_distance_m += distance

    def _consume_fresh(
        self,
        readings: Sequence[TrafficLightReading],
        safety_level: SafetyLevel,
        camera: CameraIntrinsics,
    ) -> None:
        if self._phase == StopPhase.CRUISE:
            if self._red_confirmed:
                associated = self._candidate_associated_readings(readings)
                if len(associated) != 1:
                    self._observation_status = "ambiguous" if associated else "missing"
                    self._green_count = 0
                    return
                reading = associated[0]
                if not self._reading_is_visible(reading, camera):
                    self._observation_status = "unknown"
                    self._green_count = 0
                    return
                self._observation_status = "visible"
                self._candidate_bbox = reading.bbox
                if self._measured(reading.distance_m):
                    self._confirmation_distance_m = float(reading.distance_m)
                    self._observe_visible_geometry(reading, camera)
                if self._usable_green(reading, camera):
                    self._green_count += 1
                    if self._green_count >= self.green_confirmation_frames:
                        self._clear_cruise_evidence()
                else:
                    self._green_count = 0
                return

            # Ignore non-red false boxes in the single-light acceptance world, but do
            # not guess between two plausible red heads.  Multi-head route relevance
            # must be supplied before this rule is enabled in the city world.
            candidates = [
                reading
                for reading in readings
                if self._usable_red(reading, camera) and self._measured(reading.distance_m)
            ]
            if len(candidates) != 1:
                self._observation_status = self._status_without_single_candidate(readings, camera)
                self._clear_cruise_evidence()
                return
            reading = candidates[0]
            self._observation_status = "visible"
            if self._candidate_bbox is None or not self._same_box(
                self._candidate_bbox, reading.bbox
            ):
                self._red_count = 1
            else:
                self._red_count += 1
            self._candidate_bbox = reading.bbox
            self._confirmation_distance_m = float(reading.distance_m)
            self._observe_visible_geometry(reading, camera)
            if self._red_count >= self.confirmation_frames:
                self._red_confirmed = True
                self._green_count = 0
            return

        if self._phase in {StopPhase.APPROACH, StopPhase.HOLD}:
            associated = self._associated_readings(readings)
            if len(associated) != 1:
                self._observation_status = "ambiguous" if associated else "missing"
                self._green_count = 0
                return
            reading = associated[0]
            if not self._reading_is_visible(reading, camera):
                self._observation_status = "unknown"
                self._green_count = 0
                return
            self._observation_status = "visible"
            self._active_bbox = reading.bbox
            if self._measured(reading.distance_m):
                self._distance_m = float(reading.distance_m)
                self._observe_visible_geometry(reading, camera)
            if self._usable_green(reading, camera):
                self._green_count += 1
                if (
                    self._green_count >= self.green_confirmation_frames
                    and safety_level == SafetyLevel.CLEAR
                ):
                    self._phase = StopPhase.PROCEED
                    self._proceed_distance_m = 0.0
                    self._rearm_clear_count = 0
            else:
                self._green_count = 0
            return

        if self._phase == StopPhase.PROCEED:
            if self._associated_readings(readings):
                self._observation_status = "visible"
                self._rearm_clear_count = 0
            else:
                self._observation_status = "missing"
                self._rearm_clear_count += 1

    def _associated_readings(
        self,
        readings: Sequence[TrafficLightReading],
    ) -> list[TrafficLightReading]:
        if self._active_bbox is None:
            return []
        return [reading for reading in readings if self._same_box(self._active_bbox, reading.bbox)]

    def _candidate_associated_readings(
        self,
        readings: Sequence[TrafficLightReading],
    ) -> list[TrafficLightReading]:
        if self._candidate_bbox is None:
            return []
        return [
            reading for reading in readings if self._same_box(self._candidate_bbox, reading.bbox)
        ]

    def _clear_cruise_evidence(self) -> None:
        self._red_count = 0
        self._red_confirmed = False
        self._green_count = 0
        self._candidate_bbox = None
        self._confirmation_distance_m = None
        self._reference_width_m = None
        self._reference_height_m = None
        self._visibility_distance_m = None
        self._stop_target_distance_m = self.stop_position_distance_m

    def _status_without_single_candidate(
        self, readings: Sequence[TrafficLightReading], camera: CameraIntrinsics
    ) -> str:
        if any(not self._reading_is_visible(reading, camera) for reading in readings):
            return "unknown"
        return "ambiguous" if readings else "missing"

    def _usable_red(self, reading: TrafficLightReading, camera: CameraIntrinsics) -> bool:
        return self._reading_is_visible(reading, camera) and traffic_light_reading_is_usable(
            reading,
            state="red",
            min_short_side_px=self.red_min_short_side_px,
            min_confidence=self.red_colour_confidence,
        )

    def _usable_green(self, reading: TrafficLightReading, camera: CameraIntrinsics) -> bool:
        return self._reading_is_visible(reading, camera) and traffic_light_reading_is_usable(
            reading,
            state="green",
            min_short_side_px=self.green_min_short_side_px,
            min_confidence=self.green_colour_confidence,
        )

    def _reading_is_visible(self, reading: TrafficLightReading, camera: CameraIntrinsics) -> bool:
        """Reject edge crops and tracked fragments before colour can affect state."""

        if reading.touches_image_border or not self._measured(reading.distance_m):
            return False
        x1, y1, x2, y2 = reading.bbox
        width_px, height_px = x2 - x1, y2 - y1
        if width_px <= 0.0 or height_px <= 0.0:
            return False
        distance = float(reading.distance_m)
        width_m = width_px * distance / camera.fx
        height_m = height_px * distance / camera.fy
        if (
            self._reference_width_m is not None
            and width_m < _MIN_VISIBLE_EXTENT_FRACTION * self._reference_width_m
        ):
            return False
        if (
            self._reference_height_m is not None
            and height_m < _MIN_VISIBLE_EXTENT_FRACTION * self._reference_height_m
        ):
            return False
        if self._reference_width_m is not None and self._reference_height_m is not None:
            reference_ratio = self._reference_height_m / self._reference_width_m
            ratio = height_m / width_m
            if not (
                _MIN_VISIBLE_EXTENT_FRACTION * reference_ratio
                <= ratio
                <= reference_ratio / _MIN_VISIBLE_EXTENT_FRACTION
            ):
                return False
        return True

    def _observe_visible_geometry(
        self, reading: TrafficLightReading, camera: CameraIntrinsics
    ) -> None:
        """Learn the housing envelope and keep the stop where it remains visible."""

        if not self._measured(reading.distance_m):
            return
        distance = float(reading.distance_m)
        x1, y1, x2, y2 = reading.bbox
        width_m = (x2 - x1) * distance / camera.fx
        height_m = (y2 - y1) * distance / camera.fy
        self._reference_width_m = max(self._reference_width_m or 0.0, width_m)
        self._reference_height_m = max(self._reference_height_m or 0.0, height_m)

        if reading.image_size_px is None:
            image_width, image_height = round(2.0 * camera.cx), round(2.0 * camera.cy)
        else:
            image_width, image_height = reading.image_size_px
        margin = self.visibility_border_margin_px
        denominators = (
            camera.cx - margin,
            image_width - margin - camera.cx,
            camera.cy - margin,
            image_height - margin - camera.cy,
        )
        if any(value <= 0.0 for value in denominators):
            return

        left_m = (x1 - camera.cx) * distance / camera.fx
        right_m = (x2 - camera.cx) * distance / camera.fx
        top_m = (camera.cy - y1) * distance / camera.fy
        bottom_m = (camera.cy - y2) * distance / camera.fy
        required = [0.0]
        if left_m < 0.0:
            required.append(camera.fx * -left_m / denominators[0])
        if right_m > 0.0:
            required.append(camera.fx * right_m / denominators[1])
        if top_m > 0.0:
            required.append(camera.fy * top_m / denominators[2])
        if bottom_m < 0.0:
            required.append(camera.fy * -bottom_m / denominators[3])
        visibility_distance = max(required)
        self._visibility_distance_m = max(self._visibility_distance_m or 0.0, visibility_distance)
        self._stop_target_distance_m = max(
            self.stop_position_distance_m,
            self._visibility_distance_m + self.stopping_margin_m,
        )

    @staticmethod
    def _measured(distance_m: float | None) -> bool:
        return (
            distance_m is not None
            and not isinstance(distance_m, bool)
            and isinstance(distance_m, Real)
            and math.isfinite(float(distance_m))
            and distance_m >= 0.0
        )

    def _activation_distance(self, speed_mps: float) -> float:
        braking = speed_mps * speed_mps / (2.0 * self.braking_deceleration_mps2)
        delayed = speed_mps * self.reaction_time_s
        return max(
            self.activation_distance_m,
            braking + delayed + self.stopping_margin_m,
        )

    def _same_box(
        self,
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> bool:
        return (
            self._bbox_iou(first, second) >= self.association_iou_threshold
            or self._bbox_center_shift_ratio(first, second) <= _MAX_ASSOCIATION_CENTER_SHIFT_BOXES
        )

    @staticmethod
    def _bbox_center_shift_ratio(
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> float:
        first_centre = ((first[0] + first[2]) * 0.5, (first[1] + first[3]) * 0.5)
        second_centre = ((second[0] + second[2]) * 0.5, (second[1] + second[3]) * 0.5)
        scale = max(
            first[2] - first[0],
            first[3] - first[1],
            second[2] - second[0],
            second[3] - second[1],
            1.0,
        )
        return (
            math.hypot(
                second_centre[0] - first_centre[0],
                second_centre[1] - first_centre[1],
            )
            / scale
        )

    @staticmethod
    def _bbox_iou(
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> float:
        width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
        height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
        intersection = width * height
        first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
        union = first_area + second_area - intersection
        return intersection / union if union > 0.0 else 0.0

    def _directive(self) -> StopDirective:
        if self._phase == StopPhase.APPROACH:
            distance = max(
                0.0,
                (self._distance_m or 0.0) - self._stop_target_distance_m,
            )
            cap = approach_speed_cap(distance, self.braking_deceleration_mps2)
            if self._approach_entry_speed_mps is not None:
                cap = min(cap, self._approach_entry_speed_mps)
            return StopDirective(
                phase=self._phase,
                must_stop=cap <= self.stationary_speed_mps,
                reason="red_light_approach",
                target_speed_mps=cap,
            )
        if self._phase == StopPhase.HOLD:
            return StopDirective(
                phase=self._phase,
                must_stop=True,
                reason="red_light_hold",
            )
        if self._phase == StopPhase.PROCEED:
            return StopDirective(
                phase=self._phase,
                must_stop=False,
                reason="red_light_proceed",
            )
        return StopDirective(
            phase=self._phase,
            must_stop=False,
            reason="no_confirmed_red_light",
        )

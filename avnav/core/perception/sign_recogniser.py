"""Traffic sign detection and classification. Workstream C.

This module combines an optional learned localiser with a lightweight OpenCV
fallback for detecting traffic signs from RGB images. The implementation is
simulator-agnostic and does not depend on Webots-specific APIs.

Both paths detect:
- red STOP-sign candidates;
- bright, low-saturation SPEED_LIMIT-sign candidates.

A configured speed-limit value can be attached to detected speed-limit
signs when the demo environment contains a known sign value.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from avnav.core.common import CameraIntrinsics, SignClass, TrafficSign
from avnav.core.perception.speed_limit_classifier import (
    SpeedLimitValueClassifier,
    classify_speed_limit_values,
)
from avnav.core.perception.yolo_sign_detector import (
    SignDetectionBackend,
    YoloSignDetector,
)

# Distant panels are too small for their lettering to be a reliable discriminator.  Once
# the panel is large enough, measure white border/letter pixels inside the red contour's
# footprint rather than in its background-containing bounding rectangle.
_STOP_DETAIL_MIN_SHORT_SIDE_PX = 16
_STOP_MIN_WHITE_DETAIL_FRACTION = 0.01
_STOP_MAX_BOTTOM_FRACTION = 0.75
_STOP_MIN_PHYSICAL_SHORT_SIDE_M = 0.4
_STOP_MAX_PHYSICAL_SHORT_SIDE_M = 1.0


def filter_stop_signs_by_physical_size(
    signs: list[TrafficSign],
    camera: CameraIntrinsics,
) -> list[TrafficSign]:
    """Remove depth-ranged STOP candidates whose apparent size is implausible.

    This post-recognition check runs only after aligned depth has populated
    ``TrafficSign.distance_m``.  It estimates both physical box dimensions with the
    pinhole-camera relation ``pixel_size * distance / focal_length`` and checks the
    shorter dimension against the project sign's tolerant 0.4--1.0 m range.  The wide
    interval allows perspective and loose boxes while rejecting small vehicle-body
    fragments such as the 0.11 m patch observed in recording 04.

    Non-STOP and unmeasured detections are preserved.  The temporal rule deliberately
    ignores unmeasured STOP signs, so this helper never fabricates a metric decision
    when depth is unavailable.
    """

    filtered: list[TrafficSign] = []
    for sign in signs:
        if sign.cls != SignClass.STOP or sign.distance_m is None:
            filtered.append(sign)
            continue

        distance_m = float(sign.distance_m)
        if not math.isfinite(distance_m) or distance_m < 0.0:
            filtered.append(sign)
            continue

        x_min, y_min, x_max, y_max = sign.bbox
        physical_width_m = max(0.0, x_max - x_min) * distance_m / camera.fx
        physical_height_m = max(0.0, y_max - y_min) * distance_m / camera.fy
        physical_short_side_m = min(physical_width_m, physical_height_m)
        if (
            _STOP_MIN_PHYSICAL_SHORT_SIDE_M
            <= physical_short_side_m
            <= _STOP_MAX_PHYSICAL_SHORT_SIDE_M
        ):
            filtered.append(sign)

    return filtered


class SignRecogniser:
    """Detect and classify traffic signs from an RGB image."""

    def __init__(
        self,
        weights: str | Path | None = None,
        speed_limit_value_kmh: float | None = None,
        min_area: float = 80.0,
        speed_limit_classifier: SpeedLimitValueClassifier | None = None,
        learned_detector: SignDetectionBackend | None = None,
        use_classical_fallback: bool = True,
    ) -> None:
        """Initialise the traffic-sign recogniser.

        Args:
            weights:
                Optional local YOLO checkpoint for learned STOP and generic
                speed-limit localisation. The model is loaded lazily on first use.
            speed_limit_value_kmh:
                Optional known speed-limit value attached to detected
                speed-limit signs. This is useful for a controlled demo
                scenario where the displayed sign value is known.
            min_area:
                Minimum visible candidate area in pixels. Contour-based paths use
                contour area; the post-supported path uses its estimated panel area.
            speed_limit_classifier:
                Optional second-stage classifier that reads 45, 55 or 65 from a
                sufficiently large panel localised by the learned detector. Classical
                fallback boxes remain generic signs because their looser crops are
                outside the classifier's validated input path. It is mutually exclusive
                with the controlled-demo ``speed_limit_value_kmh`` fallback.
            learned_detector:
                Optional injected detector implementing ``detect(rgb)``. This keeps
                tests independent of Ultralytics and permits another learned backend.
                It is mutually exclusive with ``weights``.
            use_classical_fallback:
                If true, retain non-overlapping OpenCV detections and use OpenCV when
                the learned detector returns no result or cannot load. Set false only
                for a learned-detector ablation.

        Raises:
            ValueError: If ``speed_limit_value_kmh`` is not ``None`` or a finite
                positive number, or if ``min_area`` is not a finite non-negative
                number.
        """
        numeric_types = (int, float, np.integer, np.floating)
        if speed_limit_value_kmh is not None and (
            isinstance(speed_limit_value_kmh, bool)
            or not isinstance(speed_limit_value_kmh, numeric_types)
            or not math.isfinite(float(speed_limit_value_kmh))
            or speed_limit_value_kmh <= 0.0
        ):
            raise ValueError("speed_limit_value_kmh must be None or a finite positive number")
        if (
            isinstance(min_area, bool)
            or not isinstance(min_area, numeric_types)
            or not math.isfinite(float(min_area))
            or min_area < 0.0
        ):
            raise ValueError("min_area must be a finite non-negative number")
        if speed_limit_classifier is not None and speed_limit_value_kmh is not None:
            raise ValueError(
                "speed_limit_classifier and speed_limit_value_kmh are mutually exclusive"
            )
        if weights is not None and learned_detector is not None:
            raise ValueError("weights and learned_detector are mutually exclusive")
        if not isinstance(use_classical_fallback, bool):
            raise ValueError("use_classical_fallback must be a bool")

        self.weights = weights
        self.speed_limit_value_kmh = (
            None if speed_limit_value_kmh is None else float(speed_limit_value_kmh)
        )
        self.min_area = float(min_area)
        self.speed_limit_classifier = speed_limit_classifier
        self.learned_detector = (
            YoloSignDetector(weights) if weights is not None else learned_detector
        )
        self.use_classical_fallback = use_classical_fallback
        self.learned_detector_error: str | None = None
        self._learned_detector_failed = False
        self.speed_limit_classifier_error: str | None = None
        self._speed_limit_classifier_failed = False

    def recognise(self, rgb: np.ndarray) -> list[TrafficSign]:
        """Detect traffic signs in an RGB image.

        Args:
            rgb:
                RGB image with shape ``(H, W, 3)``.

        Returns:
            Detected traffic signs. Returning an empty list when no sign is
            visible is normal behaviour.

        Raises:
            ValueError:
                If the supplied image does not have shape ``(H, W, 3)`` or dtype
                ``uint8``.
        """
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("rgb must have shape (H, W, 3)")
        if rgb.dtype != np.uint8:
            raise ValueError("rgb must have dtype uint8")

        if rgb.size == 0:
            return []

        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        detections, learned_detection_ids = self._recognise_with_configured_backends(rgb, hsv)
        if self.speed_limit_value_kmh is not None:
            detections = [
                replace(sign, value=self.speed_limit_value_kmh)
                if sign.cls == SignClass.SPEED_LIMIT
                else sign
                for sign in detections
            ]
        if self.speed_limit_classifier is not None:
            detections = self._classify_learned_speed_limit_values(
                rgb,
                detections,
                learned_detection_ids,
            )
        return detections

    def _classify_learned_speed_limit_values(
        self,
        rgb: np.ndarray,
        detections: list[TrafficSign],
        learned_detection_ids: set[int],
    ) -> list[TrafficSign]:
        """Classify learned boxes only and fail safely to generic speed signs."""
        generic = [
            replace(sign, value=None) if sign.cls is SignClass.SPEED_LIMIT else sign
            for sign in detections
        ]
        if self._speed_limit_classifier_failed or self.speed_limit_classifier is None:
            return generic

        learned = [sign for sign in detections if id(sign) in learned_detection_ids]
        if not learned:
            return generic
        try:
            classified = classify_speed_limit_values(
                rgb,
                learned,
                self.speed_limit_classifier,
            )
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            # Numeric inference is optional. A broken checkpoint or unavailable device
            # must leave a generic sign, never crash the live driving loop or invent a
            # speed value.
            self.speed_limit_classifier_error = f"{type(error).__name__}: {error}"
            self._speed_limit_classifier_failed = True
            return generic

        replacements = {
            id(original): updated for original, updated in zip(learned, classified, strict=True)
        }
        return [
            replacements.get(id(sign), fallback)
            for sign, fallback in zip(detections, generic, strict=True)
        ]

    def _recognise_with_configured_backends(
        self,
        rgb: np.ndarray,
        hsv: np.ndarray,
    ) -> tuple[list[TrafficSign], set[int]]:
        """Return merged detections and identities originating from the learned path."""
        if self.learned_detector is None:
            return self._recognise_opencv(hsv), set()
        if self._learned_detector_failed:
            fallback = self._recognise_opencv(hsv) if self.use_classical_fallback else []
            return fallback, set()

        try:
            learned = self.learned_detector.detect(rgb)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            # A missing checkpoint, optional dependency or unavailable inference
            # device must not disable sign recognition while the vehicle is running.
            self.learned_detector_error = f"{type(error).__name__}: {error}"
            self._learned_detector_failed = True
            fallback = self._recognise_opencv(hsv) if self.use_classical_fallback else []
            return fallback, set()

        learned = self._suppress_same_class_overlaps(learned)
        learned_detection_ids = {id(sign) for sign in learned}
        if not self.use_classical_fallback:
            return learned, learned_detection_ids
        merged = self._merge_learned_and_classical(learned, self._recognise_opencv(hsv))
        return merged, learned_detection_ids

    def _recognise_opencv(self, hsv: np.ndarray) -> list[TrafficSign]:
        """Run the dependency-light OpenCV baseline."""
        detections = self._detect_stop_signs(hsv)
        detections.extend(self._detect_speed_limit_signs(hsv))
        return self._remove_overlaps(detections)

    def _merge_learned_and_classical(
        self,
        learned: list[TrafficSign],
        classical: list[TrafficSign],
    ) -> list[TrafficSign]:
        """Keep learned boxes primary and add unmatched same-class fallbacks."""
        merged = list(learned)
        for candidate in classical:
            overlaps_same_class = any(
                candidate.cls == existing.cls
                and self._intersection_over_union(candidate, existing) >= 0.5
                for existing in merged
            )
            if not overlaps_same_class:
                merged.append(candidate)
        return merged

    def _suppress_same_class_overlaps(
        self,
        detections: list[TrafficSign],
    ) -> list[TrafficSign]:
        """Remove residual same-class duplicates without hiding another sign class."""
        kept: list[TrafficSign] = []
        for candidate in sorted(detections, key=lambda item: item.score, reverse=True):
            duplicate = any(
                candidate.cls == existing.cls
                and self._intersection_over_union(candidate, existing) >= 0.5
                for existing in kept
            )
            if not duplicate:
                kept.append(candidate)
        return kept

    def _detect_stop_signs(self, hsv: np.ndarray) -> list[TrafficSign]:
        """Detect red STOP-sign candidates."""
        lower_red_1 = np.array([0, 80, 70], dtype=np.uint8)
        upper_red_1 = np.array([10, 255, 255], dtype=np.uint8)

        lower_red_2 = np.array([170, 80, 70], dtype=np.uint8)
        upper_red_2 = np.array([179, 255, 255], dtype=np.uint8)

        mask_1 = cv2.inRange(hsv, lower_red_1, upper_red_1)
        mask_2 = cv2.inRange(hsv, lower_red_2, upper_red_2)
        mask = cv2.bitwise_or(mask_1, mask_2)

        mask = self._clean_mask(mask)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        detections: list[TrafficSign] = []

        for contour in contours:
            area = cv2.contourArea(contour)

            if area < self.min_area:
                continue

            x, y, width, height = cv2.boundingRect(contour)

            if height == 0:
                continue

            # With the fixed forward-facing camera, mounted traffic signs remain above
            # the lower road band. Red fragments below this line come from vehicles or
            # road clutter and must not be promoted when distant-detail checks are
            # deliberately relaxed.
            if y + height > hsv.shape[0] * _STOP_MAX_BOTTOM_FRACTION:
                continue

            aspect_ratio = width / height

            # STOP signs should appear approximately square.
            if not 0.65 <= aspect_ratio <= 1.35:
                continue

            perimeter = cv2.arcLength(contour, True)

            if perimeter <= 0:
                continue

            polygon = cv2.approxPolyDP(
                contour,
                0.04 * perimeter,
                True,
            )

            # The true sign is octagonal, but perspective and low resolution
            # can change the number of visible polygon corners.
            if not 5 <= len(polygon) <= 10:
                continue

            box_area = width * height

            if box_area <= 0:
                continue

            fill_ratio = area / box_area

            if fill_ratio < 0.45:
                continue

            if not self._has_stop_panel_detail(
                hsv,
                contour=contour,
                x=x,
                y=y,
                width=width,
                height=height,
            ):
                continue

            score = min(
                1.0,
                0.6 + 0.4 * fill_ratio,
            )

            detections.append(
                TrafficSign(
                    cls=SignClass.STOP,
                    bbox=(
                        float(x),
                        float(y),
                        float(x + width),
                        float(y + height),
                    ),
                    score=float(score),
                    value=None,
                    distance_m=None,
                )
            )

        return detections

    @staticmethod
    def _has_stop_panel_detail(
        hsv: np.ndarray,
        *,
        contour: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
    ) -> bool:
        """Reject resolvable red panels that lack STOP-sign white detail.

        The white border and ``STOP`` lettering distinguish the panel from red vehicle
        bodywork.  Distant candidates below the resolution threshold retain the coarse
        polygon classification; temporal and distance gating decide whether they become
        actionable.  For larger candidates, only pixels inside the red contour footprint
        contribute so bright road or sky outside an octagonal panel cannot satisfy the
        check.
        """

        if min(width, height) < _STOP_DETAIL_MIN_SHORT_SIDE_PX:
            return True

        crop = hsv[y : y + height, x : x + width]
        if crop.size == 0:
            return False

        shifted_contour = contour.copy()
        shifted_contour[:, :, 0] -= x
        shifted_contour[:, :, 1] -= y
        panel_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(panel_mask, [shifted_contour], -1, 255, thickness=cv2.FILLED)
        panel_pixels = panel_mask > 0
        if not np.any(panel_pixels):
            return False

        white_detail = (crop[:, :, 1] <= 80) & (crop[:, :, 2] >= 140)
        return float(np.mean(white_detail[panel_pixels])) >= _STOP_MIN_WHITE_DETAIL_FRACTION

    def _detect_speed_limit_signs(
        self,
        hsv: np.ndarray,
    ) -> list[TrafficSign]:
        """Detect bright rectangular panels with sign-like internal detail.

        A plain white-mask contour is not sufficient in the Webots worlds: the
        speed-limit panel and the pale ground often touch in the thresholded image,
        producing one enormous connected component.  The rendered sign has a more
        useful invariant: dark border/text on a bright compact panel, normally with a
        narrow post continuing below it.  A black-hat transform isolates that detail
        from the slowly varying background.

        The simpler white-component path is retained for clean, isolated panels (and
        keeps the baseline useful outside the supplied worlds).
        """
        detections = self._detect_post_supported_speed_panels(hsv)
        detections.extend(self._detect_isolated_bright_panels(hsv))
        return detections

    def _detect_post_supported_speed_panels(self, hsv: np.ndarray) -> list[TrafficSign]:
        """Find Webots-style text panels immediately above a narrow post.

        Perspective makes the visible post length a useful scale estimate: in the
        supplied camera geometry the panel is about one third as wide and two fifths
        as tall as its post.  Those ratios remain stable while the vehicle approaches
        the sign, unlike a fixed pixel-size threshold.
        """
        value = hsv[:, :, 2]
        blackhat = cv2.morphologyEx(
            value,
            cv2.MORPH_BLACKHAT,
            cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)),
        )
        dark_detail = cv2.threshold(blackhat, 20, 255, cv2.THRESH_BINARY)[1]
        vertical = cv2.morphologyEx(
            dark_detail,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)),
        )
        contours, _ = cv2.findContours(
            vertical,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        detections: list[TrafficSign] = []
        image_height, image_width = hsv.shape[:2]

        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            if height < 12 or height < 4 * width:
                continue
            if not 0.45 <= y / image_height <= 0.80:
                continue

            panel_width = max(6, round(0.34 * height))
            panel_height = max(8, round(0.42 * height))
            centre_x = round(x + width / 2)
            detection = self._make_speed_panel_detection(
                hsv,
                dark_detail,
                (
                    centre_x - panel_width // 2,
                    y - panel_height,
                    centre_x + (panel_width + 1) // 2,
                    y + 1,
                ),
                require_post=True,
            )
            if detection is not None:
                detections.append(detection)

        return detections

    def _detect_isolated_bright_panels(self, hsv: np.ndarray) -> list[TrafficSign]:
        """Find self-contained bright panels that do not need text or a post."""
        lower_white = np.array([0, 0, 120], dtype=np.uint8)
        upper_white = np.array([179, 110, 255], dtype=np.uint8)

        mask = cv2.inRange(
            hsv,
            lower_white,
            upper_white,
        )

        mask = self._clean_mask(mask)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        detections: list[TrafficSign] = []

        image_height, image_width = hsv.shape[:2]
        image_area = image_height * image_width

        for contour in contours:
            area = cv2.contourArea(contour)

            if area < self.min_area:
                continue
            if area < 150.0:
                continue

            # Very large bright regions are more likely to be background,
            # road, sky, or another object rather than a traffic sign.
            if area > image_area * 0.08:
                continue

            x, y, width, height = cv2.boundingRect(contour)

            if height == 0 or width == 0:
                continue

            # Speed-limit signs are expected in the upper/middle part of the image.
            if y > image_height * 0.75:
                continue

            aspect_ratio = width / height

            # Webots speed-limit panels are approximately vertical
            # rectangles. The limits are relaxed for perspective distortion.
            if not 0.55 <= aspect_ratio <= 1.15:
                continue
            box_area = width * height

            if box_area <= 0:
                continue

            fill_ratio = area / box_area

            if fill_ratio < 0.35:
                continue

            # This fallback handles a plain, isolated panel.  Requiring a strong
            # vertical aspect prevents square highlights and cone bands from being
            # promoted to speed-limit signs.
            if aspect_ratio > 0.85:
                continue

            # Ignore candidates that touch the image border because they are
            # more likely to be large background regions.
            if x <= 1 or y <= 1 or x + width >= image_width - 1 or y + height >= image_height - 1:
                continue

            panel_value = hsv[y : y + height, x : x + width, 2]
            panel_saturation = hsv[y : y + height, x : x + width, 1]
            if (
                float(np.mean(panel_value >= 120)) < 0.90
                or float(np.mean(panel_value)) < 210.0
                or float(np.mean(panel_saturation)) > 30.0
            ):
                continue

            # Require strong contrast with the immediate surround.  This rejects
            # window panes in the cluttered world without using an image location.
            padding = max(3, width // 3)
            outer_x1 = max(0, x - padding)
            outer_y1 = max(0, y - padding)
            outer_x2 = min(image_width, x + width + padding)
            outer_y2 = min(image_height, y + height + padding)
            surround = hsv[outer_y1:outer_y2, outer_x1:outer_x2, 2]
            surround_mask = np.ones(surround.shape, dtype=bool)
            surround_mask[
                y - outer_y1 : y + height - outer_y1,
                x - outer_x1 : x + width - outer_x1,
            ] = False
            surrounding_values = surround[surround_mask]
            if (
                surrounding_values.size == 0
                or float(np.mean(panel_value) - np.mean(surrounding_values)) < 60.0
            ):
                continue

            detection = self._make_speed_panel_detection(
                hsv,
                mask,
                (x, y, x + width, y + height),
                require_post=False,
                base_score=0.55 + 0.4 * fill_ratio,
            )
            if detection is not None:
                detections.append(detection)

        return detections

    def _make_speed_panel_detection(
        self,
        hsv: np.ndarray,
        feature_mask: np.ndarray,
        candidate: tuple[int, int, int, int],
        *,
        require_post: bool,
        base_score: float | None = None,
    ) -> TrafficSign | None:
        """Validate and convert one rectangular speed-panel candidate."""
        image_height, image_width = hsv.shape[:2]
        x1 = max(0, candidate[0])
        y1 = max(0, candidate[1])
        x2 = min(image_width, candidate[2])
        y2 = min(image_height, candidate[3])
        width = x2 - x1
        height = y2 - y1

        if width <= 0 or height <= 0:
            return None
        if width * height < self.min_area:
            return None
        if width * height > image_width * image_height * 0.08:
            return None
        if y1 > image_height * 0.75:
            return None

        aspect_ratio = width / height
        if not 0.50 <= aspect_ratio <= 1.20:
            return None

        panel_value = hsv[y1:y2, x1:x2, 2]
        panel_saturation = hsv[y1:y2, x1:x2, 1]
        bright_fraction = float(np.mean(panel_value >= 120))
        low_saturation_fraction = float(np.mean(panel_saturation <= 120))
        if bright_fraction < 0.30 or low_saturation_fraction < 0.55:
            return None

        post_support = 1.0
        if require_post:
            strip_half_width = max(1, round(width * 0.12))
            centre_x = (x1 + x2) // 2
            post_x1 = max(0, centre_x - strip_half_width)
            post_x2 = min(image_width, centre_x + strip_half_width + 1)
            post_y1 = y2
            post_y2 = min(image_height, y2 + max(10, 2 * height))
            if post_y2 <= post_y1:
                return None
            post = feature_mask[post_y1:post_y2, post_x1:post_x2]
            post_support = float(np.mean(np.any(post > 0, axis=1)))
            if post_support < 0.35:
                return None

            # Reject generic vertical scene structure.  A real speed-limit panel is
            # achromatic and contains dark glyphs in its upper, middle and lower
            # bands ("SPEED", "LIMIT", and the displayed number).  Counting small
            # connected components is deliberately OCR-free: the assignment only
            # requires sign classification, not reading the posted number.
            if not 0.55 <= aspect_ratio <= 1.10:
                return None
            if bright_fraction < 0.50 or low_saturation_fraction < 0.95:
                return None
            if float(np.mean(panel_value)) < 140.0:
                return None
            if float(np.std(panel_value)) < 35.0:
                return None

            normalised = cv2.resize(panel_value, (24, 32))
            dark_threshold = max(
                100.0,
                float(np.mean(normalised) - 0.35 * np.std(normalised)),
            )
            dark_glyphs = normalised < dark_threshold
            thirds = (
                dark_glyphs[:11],
                dark_glyphs[11:22],
                dark_glyphs[22:],
            )
            if any(float(np.mean(section)) < 0.10 for section in thirds):
                return None

            inner = dark_glyphs[3:-3, 3:-3].astype(np.uint8)
            _, _, stats, _ = cv2.connectedComponentsWithStats(inner)
            glyph_components = sum(1 for area in stats[1:, cv2.CC_STAT_AREA] if 1 <= area <= 40)
            if glyph_components < 4:
                return None

        detail_fraction = float(np.mean(feature_mask[y1:y2, x1:x2] > 0))
        score = base_score
        if score is None:
            score = 0.45 + 0.25 * bright_fraction + 0.15 * detail_fraction + 0.15 * post_support

        return TrafficSign(
            cls=SignClass.SPEED_LIMIT,
            bbox=(float(x1), float(y1), float(x2), float(y2)),
            score=float(min(1.0, score)),
            value=self.speed_limit_value_kmh,
            distance_m=None,
        )

    @staticmethod
    def _clean_mask(mask: np.ndarray) -> np.ndarray:
        """Remove small mask noise while preserving sign-shaped regions."""
        kernel = np.ones((3, 3), dtype=np.uint8)

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel,
        )

        return cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel,
        )

    @staticmethod
    def _intersection_over_union(
        first: TrafficSign,
        second: TrafficSign,
    ) -> float:
        """Return the intersection-over-union of two sign detections."""
        ax1, ay1, ax2, ay2 = first.bbox
        bx1, by1, bx2, by2 = second.bbox

        intersection_x1 = max(ax1, bx1)
        intersection_y1 = max(ay1, by1)
        intersection_x2 = min(ax2, bx2)
        intersection_y2 = min(ay2, by2)

        intersection_width = max(
            0.0,
            intersection_x2 - intersection_x1,
        )
        intersection_height = max(
            0.0,
            intersection_y2 - intersection_y1,
        )

        intersection_area = intersection_width * intersection_height

        first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)

        second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

        union_area = first_area + second_area - intersection_area

        if union_area <= 0.0:
            return 0.0

        return intersection_area / union_area

    def _remove_overlaps(
        self,
        detections: list[TrafficSign],
    ) -> list[TrafficSign]:
        """Suppress strongly overlapping duplicate detections."""
        ordered = sorted(
            detections,
            key=lambda detection: detection.score,
            reverse=True,
        )

        kept: list[TrafficSign] = []

        for candidate in ordered:
            overlaps_existing = any(
                self._intersection_over_union(
                    candidate,
                    existing,
                )
                >= 0.5
                for existing in kept
            )

            if not overlaps_existing:
                kept.append(candidate)

        return kept

"""Classical computer-vision lane extraction. Workstream A.

The week-three pipeline (HSV, Canny, ROI, Hough, inverse perspective mapping) kept
behind the same interface as :mod:`avnav.core.perception.lane_tracker`. It serves as the
report's alternative-design comparison and as the fallback if the segmentation domain
gap proves too large.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from avnav.core.common import CameraIntrinsics, LaneResult, SegmentationClass
from avnav.core.perception.lane_tracker import LaneTracker

_MIN_ROAD_SEED_PIXELS = 16
_ROAD_COLOUR_DISTANCE = 65.0
_MIN_CLASSICAL_CONFIDENCE = 0.55
_MAX_CLASSICAL_OFFSET_M = 1.75


def _horizon_row(camera: CameraIntrinsics) -> float:
    """Return the image row of the flat-ground horizon."""
    return camera.cy - camera.fy * math.tan(camera.pitch_rad)


def _road_mask(rgb: np.ndarray, camera: CameraIntrinsics) -> np.ndarray:
    """Extract the road component connected to the bottom-centre ego region."""
    height, width = rgb.shape[:2]
    roi = np.zeros((height, width), dtype=bool)
    first_road_row = max(0, min(height, int(math.floor(_horizon_row(camera))) + 1))
    roi[first_road_row:] = True

    seed_rows = slice(height * 4 // 5, height)
    seed_columns = slice(width * 2 // 5, width * 3 // 5)
    seed_pixels = rgb[seed_rows, seed_columns]
    if seed_pixels.shape[0] * seed_pixels.shape[1] < _MIN_ROAD_SEED_PIXELS:
        return np.zeros((height, width), dtype=bool)

    flattened = seed_pixels.reshape(-1, 3)
    luminance = flattened.astype(np.float32).mean(axis=1)
    darker_pixels = flattened[luminance <= np.median(luminance)]
    reference = np.median(darker_pixels, axis=0)
    colour_distance = np.max(np.abs(rgb.astype(np.float32) - reference), axis=2)
    candidates = (colour_distance <= _ROAD_COLOUR_DISTANCE) & roi

    candidates_uint8 = candidates.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidates_uint8 = cv2.morphologyEx(candidates_uint8, cv2.MORPH_CLOSE, kernel)

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidates_uint8, connectivity=8
    )
    if component_count <= 1:
        return np.zeros((height, width), dtype=bool)

    seed_labels = labels[seed_rows, seed_columns]
    foreground_labels = seed_labels[seed_labels != 0]
    if foreground_labels.size:
        values, counts = np.unique(foreground_labels, return_counts=True)
        road_label = int(values[np.argmax(counts)])
    else:
        areas = stats[1:, cv2.CC_STAT_AREA]
        road_label = int(np.argmax(areas)) + 1
    return labels == road_label


def _lane_line_mask(rgb: np.ndarray, road: np.ndarray, camera: CameraIntrinsics) -> np.ndarray:
    """Detect white/yellow markings with HSV, Canny edges and Hough segments."""
    height, width = road.shape
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    white = cv2.inRange(hsv, np.array([0, 0, 170]), np.array([179, 70, 255]))
    yellow = cv2.inRange(hsv, np.array([12, 70, 130]), np.array([42, 255, 255]))
    colour_mask = cv2.bitwise_or(white, yellow)

    road_uint8 = road.astype(np.uint8) * 255
    road_neighbourhood = cv2.dilate(road_uint8, np.ones((9, 9), dtype=np.uint8))
    colour_mask = cv2.bitwise_and(colour_mask, road_neighbourhood)
    first_road_row = max(0, min(height, int(math.floor(_horizon_row(camera))) + 1))
    colour_mask[:first_road_row] = 0

    edges = cv2.Canny(colour_mask, 50, 150)
    segments = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(8, height // 30),
        minLineLength=max(8, height // 24),
        maxLineGap=max(12, height // 12),
    )
    lines = np.zeros((height, width), dtype=np.uint8)
    if segments is None:
        return lines.astype(bool)

    thickness = max(2, width // 240)
    for segment in np.asarray(segments).reshape(-1, 4):
        x1, y1, x2, y2 = (int(value) for value in segment)
        cv2.line(lines, (x1, y1), (x2, y2), 255, thickness=thickness)
    lines = cv2.bitwise_and(lines, road_neighbourhood)
    marking_neighbourhood = cv2.dilate(colour_mask, np.ones((7, 7), dtype=np.uint8))
    lines = cv2.bitwise_and(lines, marking_neighbourhood)
    return lines.astype(bool)


def _classical_mask(rgb: np.ndarray, camera: CameraIntrinsics) -> np.ndarray:
    """Create the shared class-index mask using only classical vision."""
    road = _road_mask(rgb, camera)
    lane_lines = _lane_line_mask(rgb, road, camera)
    mask = np.full(road.shape, SegmentationClass.BACKGROUND, dtype=np.uint8)
    mask[road] = SegmentationClass.ROAD
    mask[lane_lines] = SegmentationClass.LANE_LINE
    return mask


class ClassicalLaneExtractor:
    """Extract lane geometry from RGB without learned segmentation.

    Classical colour and edge processing first builds the shared class-index
    mask. ``LaneTracker`` then applies the same calibrated pixel-to-ground
    projection and robust geometry fit used by the learned path.
    """

    def __init__(self, camera: CameraIntrinsics) -> None:
        """Store the calibration needed by the inverse perspective mapping.

        Args:
            camera: Intrinsics plus the camera's height and pitch above the road. The
                same calibration :class:`~avnav.core.perception.lane_tracker.LaneTracker`
                takes, so the two remain interchangeable.
        """
        self.camera = camera

    def extract(self, rgb: np.ndarray) -> LaneResult:
        """Measure lane geometry using classical image processing.

        Args:
            rgb: ``(H, W, 3)`` ``uint8`` image in RGB channel order.

        Returns:
            A :class:`~avnav.core.common.LaneResult`. Missing or ambiguous lane
            evidence is reported with ``valid=False``.

        Raises:
            ValueError: If ``rgb`` is not an ``(H, W, 3)`` ``uint8`` image.
        """
        if not isinstance(rgb, np.ndarray):
            raise ValueError("rgb must be a numpy array")
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"rgb must have shape (H, W, 3), got {rgb.shape}")
        if rgb.dtype != np.uint8:
            raise ValueError(f"rgb must have dtype uint8, got {rgb.dtype}")
        if rgb.shape[0] == 0 or rgb.shape[1] == 0:
            raise ValueError("rgb image dimensions must be non-zero")

        mask = _classical_mask(rgb, self.camera)
        result = LaneTracker(self.camera).extract(mask)
        unreliable = result.valid and (
            result.confidence < _MIN_CLASSICAL_CONFIDENCE
            or abs(result.lateral_offset) > _MAX_CLASSICAL_OFFSET_M
        )
        if unreliable:
            return LaneResult(
                lateral_offset=0.0,
                heading_error=0.0,
                drivable_mask=result.drivable_mask,
                confidence=0.0,
                valid=False,
            )
        return result

"""Behaviour tests for Stream A's classical lane fallback."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import CameraIntrinsics
from avnav.core.perception.classical_lane import ClassicalLaneExtractor


def _camera() -> CameraIntrinsics:
    return webots_camera_intrinsics()


def _synthetic_lane(*, ego_offset_m: float = 0.0, road_to_border: bool = False) -> np.ndarray:
    """Project a metric straight road into a calibrated RGB image."""
    height, width = 320, 640
    camera = _camera()
    image = np.full((height, width, 3), [140, 153, 137], dtype=np.uint8)
    for row in range(int(camera.cy) + 1, height):
        distance_m = camera.fy * camera.height_m / (row - camera.cy)
        road_shift_m = -ego_offset_m
        road_left_m = 5.25 + road_shift_m
        divider_m = 1.75 + road_shift_m
        road_right_m = -1.75 + road_shift_m
        road_left = max(0, round(camera.cx - camera.fx * road_left_m / distance_m))
        divider = round(camera.cx - camera.fx * divider_m / distance_m)
        road_right = (
            width - 1
            if road_to_border
            else min(width - 1, round(camera.cx - camera.fx * road_right_m / distance_m))
        )
        image[row, road_left : road_right + 1] = [43, 44, 47]
        image[row, max(0, divider - 2) : min(width, divider + 3)] = [225, 225, 225]
    return image


@pytest.mark.parametrize(
    "rgb",
    [
        np.zeros((12, 16), dtype=np.uint8),
        np.zeros((12, 16, 4), dtype=np.uint8),
        np.zeros((12, 16, 3), dtype=np.float32),
        np.zeros((0, 16, 3), dtype=np.uint8),
    ],
)
def test_invalid_rgb_inputs_are_rejected(rgb: np.ndarray) -> None:
    """The fallback obeys the same strict RGB contract as Segmenter."""
    with pytest.raises(ValueError):
        ClassicalLaneExtractor(_camera()).extract(rgb)


def test_an_image_without_lane_evidence_is_invalid() -> None:
    """The fallback must not invent geometry from a blank frame."""
    result = ClassicalLaneExtractor(_camera()).extract(np.zeros((320, 640, 3), dtype=np.uint8))

    assert result.valid is False
    assert result.confidence == 0.0


def test_a_centred_synthetic_lane_has_near_zero_pose_error() -> None:
    """HSV, Canny, Hough and IPM recover a calibrated straight lane."""
    result = ClassicalLaneExtractor(_camera()).extract(_synthetic_lane())

    assert result.valid is True
    assert result.lateral_offset == pytest.approx(0.0, abs=0.15)
    assert result.heading_error == pytest.approx(0.0, abs=0.08)
    assert result.confidence > 0.1


def test_horizontal_lane_shift_changes_the_offset_sign() -> None:
    """A shifted road produces a directional metric error rather than zero."""
    left = ClassicalLaneExtractor(_camera()).extract(_synthetic_lane(ego_offset_m=-0.5))
    right = ClassicalLaneExtractor(_camera()).extract(_synthetic_lane(ego_offset_m=0.5))

    assert left.valid is True
    assert right.valid is True
    assert left.lateral_offset < 0.0 < right.lateral_offset


def test_a_missing_outer_road_edge_is_invalid() -> None:
    """The image border is not accepted as a measured lane boundary."""
    result = ClassicalLaneExtractor(_camera()).extract(_synthetic_lane(road_to_border=True))

    assert result.valid is False


def test_cluttered_recording_does_not_become_a_wrong_metric_offset() -> None:
    """Clutter must not become a plausible but wrong metric offset.

    The frame is compared with its labelled ``lane_offset_true``, which is evaluation data
    and never reaches the extractor. Rejecting the frame satisfies the requirement; so
    does a measurement within 0.10 m of the label. Before lane rows ignored road pixels
    detached from the road, this frame was rejected; it now measures -0.013 m against a
    labelled 0.000 m.
    """
    recording = Path(__file__).parent / "data" / "recordings" / "05_cluttered_left_bend"
    bgr = cv2.imread(str(recording / "rgb" / "000000.png"))
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    labels = json.loads((recording / "labels.json").read_text(encoding="utf-8"))
    true_offset = labels["frames"][0]["lane_offset_true"]

    result = ClassicalLaneExtractor(_camera()).extract(rgb)

    if result.valid:
        assert result.lateral_offset == pytest.approx(true_offset, abs=0.10)
    else:
        assert result.lateral_offset == 0.0
        assert result.heading_error == 0.0


def test_clear_recording_produces_near_zero_lane_error() -> None:
    """The classical fallback works on a real clear Webots frame."""
    path = Path(__file__).parent / "data" / "recordings" / "01_left_bend_clear" / "rgb"
    bgr = cv2.imread(str(path / "000000.png"))
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    result = ClassicalLaneExtractor(_camera()).extract(rgb)

    assert result.valid is True
    assert result.lateral_offset == pytest.approx(0.0, abs=0.1)
    assert result.heading_error == pytest.approx(0.0, abs=0.05)

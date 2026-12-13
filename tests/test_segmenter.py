"""Fast, model-free behaviour tests for Stream A's semantic segmenter."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import SegmentationClass
from avnav.core.evaluation.route import lane_offset_for_world
from avnav.core.perception.lane_tracker import LaneTracker
from avnav.core.perception.segmenter import Segmenter


@pytest.mark.parametrize(
    "rgb",
    [
        np.zeros((12, 16), dtype=np.uint8),
        np.zeros((12, 16, 4), dtype=np.uint8),
        np.zeros((12, 16, 3), dtype=np.float32),
        np.zeros((0, 16, 3), dtype=np.uint8),
    ],
)
def test_invalid_rgb_inputs_are_rejected_before_model_loading(rgb: np.ndarray) -> None:
    """Malformed images should fail locally rather than inside the model backend."""
    with pytest.raises(ValueError):
        Segmenter().segment(rgb)


def test_cityscapes_classes_are_mapped_to_the_shared_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Road, people and vehicles use the class indices expected by downstream code."""
    prediction = np.array([[0, 11, 12], [13, 15, 2]], dtype=np.int64)
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    segmenter = Segmenter()
    monkeypatch.setattr(segmenter, "_predict_cityscapes", lambda _rgb: prediction)

    mask = segmenter.segment(rgb)

    assert mask.dtype == np.uint8
    assert mask.tolist() == [
        [SegmentationClass.ROAD, SegmentationClass.PEDESTRIAN, SegmentationClass.PEDESTRIAN],
        [SegmentationClass.VEHICLE, SegmentationClass.VEHICLE, SegmentationClass.BACKGROUND],
    ]


def test_white_and_yellow_markings_are_separated_from_predicted_road(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cityscapes road pixels retain the lane evidence needed by LaneTracker."""
    prediction = np.zeros((2, 4), dtype=np.int64)
    rgb = np.array(
        [
            [[70, 70, 70], [230, 230, 225], [220, 180, 40], [50, 180, 220]],
            [[80, 80, 80], [169, 169, 169], [160, 129, 20], [220, 220, 220]],
        ],
        dtype=np.uint8,
    )
    segmenter = Segmenter()
    monkeypatch.setattr(segmenter, "_predict_cityscapes", lambda _rgb: prediction)

    mask = segmenter.segment(rgb)

    assert mask.tolist() == [
        [
            SegmentationClass.ROAD,
            SegmentationClass.LANE_LINE,
            SegmentationClass.LANE_LINE,
            SegmentationClass.ROAD,
        ],
        [
            SegmentationClass.ROAD,
            SegmentationClass.ROAD,
            SegmentationClass.ROAD,
            SegmentationClass.LANE_LINE,
        ],
    ]


def test_bright_pixels_outside_predicted_road_are_not_lane_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A white vehicle or sky region must not become lane evidence."""
    prediction = np.array([[13, 10]], dtype=np.int64)
    rgb = np.full((1, 2, 3), 255, dtype=np.uint8)
    segmenter = Segmenter()
    monkeypatch.setattr(segmenter, "_predict_cityscapes", lambda _rgb: prediction)

    mask = segmenter.segment(rgb)

    assert mask.tolist() == [[SegmentationClass.VEHICLE, SegmentationClass.BACKGROUND]]


def test_webots_verge_is_removed_from_a_broad_road_prediction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-frame asphalt appearance corrects the expected Cityscapes domain gap."""
    height, width = 40, 60
    prediction = np.zeros((height, width), dtype=np.int64)
    rgb = np.full((height, width, 3), [140, 153, 137], dtype=np.uint8)
    for row in range(height):
        half_width = 8 + row // 2
        rgb[row, width // 2 - half_width : width // 2 + half_width] = [43, 44, 47]
    rgb[:, width // 2] = [220, 220, 220]
    segmenter = Segmenter()
    monkeypatch.setattr(segmenter, "_predict_cityscapes", lambda _rgb: prediction)

    mask = segmenter.segment(rgb)

    assert mask[-1, 0] == SegmentationClass.BACKGROUND
    assert mask[-1, width // 2 - 5] == SegmentationClass.ROAD
    assert mask[-1, width // 2] == SegmentationClass.LANE_LINE


def test_asphalt_in_the_bottom_corner_of_a_bend_is_not_replaced_by_verge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a tight left bend the asphalt is bottom-left and the bottom centre is verge.

    Colours are the medians sampled from a live baseline bend frame. The network calls
    both road; the verge must be removed and the asphalt kept, not the other way round.
    """
    height, width = 40, 60
    prediction = np.zeros((height, width), dtype=np.int64)
    rgb = np.full((height, width, 3), [140, 153, 137], dtype=np.uint8)
    for row in range(height // 2, height):
        rgb[row, : row - 16] = [43, 44, 47]  # at most 23 of 60 columns: left of centre
    segmenter = Segmenter()
    monkeypatch.setattr(segmenter, "_predict_cityscapes", lambda _rgb: prediction)

    mask = segmenter.segment(rgb)

    assert mask[-1, 2] == SegmentationClass.ROAD
    assert mask[-1, width // 2] == SegmentationClass.BACKGROUND
    assert mask[-1, width - 1] == SegmentationClass.BACKGROUND


def test_backend_prediction_must_match_the_input_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale or incorrectly resized backend output should fail clearly."""
    rgb = np.zeros((8, 10, 3), dtype=np.uint8)
    segmenter = Segmenter()
    monkeypatch.setattr(
        segmenter, "_predict_cityscapes", lambda _rgb: np.zeros((4, 5), dtype=np.int64)
    )

    with pytest.raises(ValueError, match="match the image size"):
        segmenter.segment(rgb)


@pytest.mark.inference
def test_pinned_model_produces_lane_geometry_on_a_recorded_frame() -> None:
    """The real Cityscapes backend and Webots domain adapter work end to end."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    path = Path(__file__).parent / "data" / "recordings" / "01_left_bend_clear" / "rgb"
    bgr = cv2.imread(str(path / "000000.png"))
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    mask = Segmenter().segment(rgb)
    height, width = rgb.shape[:2]
    camera = webots_camera_intrinsics(width=width, height=height)
    lane = LaneTracker(camera).extract(mask)

    assert mask.shape == rgb.shape[:2]
    assert mask.dtype == np.uint8
    assert np.count_nonzero(mask == SegmentationClass.ROAD) > 10_000
    assert np.count_nonzero(mask == SegmentationClass.LANE_LINE) > 100
    assert lane.valid is True
    assert lane.lateral_offset == pytest.approx(0.0, abs=0.1)


@pytest.mark.inference
def test_recorded_bends_and_offsets_preserve_metric_lane_geometry() -> None:
    """Selected Webots frames preserve offset sign and calibrated metre scale.

    On the two straight-road drifts the offset is measured where the lane is seen, so it
    is checked directly. In the 20 m bends it is not: the offset is the centre line seen
    6.5 m and more ahead, extrapolated back to the car, and a small error in the fitted
    curvature grows past a metre on the way (0.80 and 1.64 m on these frames). Steering
    has not used that offset since pure pursuit (#22): it steers on the centre line
    ``PIDController.lookahead_m`` (8 m) ahead of the camera. So in the bends that point is
    checked against the true lane centre, from the world's road geometry.
    """
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    segmenter = Segmenter()

    # The deliberate straight-road offsets isolate the metre conversion.
    for recording, frame_id in [
        ("02_left_bend_drift_left", 75),
        ("03_left_bend_drift_right_SLOWED", 100),
    ]:
        lane, _, labels = _recorded_lane(segmenter, recording, frame_id)
        truth = float(labels["frames"][frame_id]["lane_offset_true"])

        assert lane.valid is True, f"{recording} frame {frame_id} produced no lane"
        assert lane.lateral_offset * truth > 0.0, (
            f"{recording} frame {frame_id}: predicted {lane.lateral_offset:.3f} m, "
            f"truth {truth:.3f} m"
        )
        assert abs(lane.lateral_offset - truth) < 0.10, (
            f"{recording} frame {frame_id}: offset error {abs(lane.lateral_offset - truth):.3f} m"
        )

    lookahead_m = 8.0
    for recording, frame_id in [("01_left_bend_clear", 175), ("06_right_bend", 125)]:
        lane, camera, labels = _recorded_lane(segmenter, recording, frame_id)
        assert lane.valid is True, f"{recording} frame {frame_id} produced no lane"
        forward = [point[0] for point in lane.centreline]
        assert min(forward) <= lookahead_m <= max(forward)
        order = np.argsort(forward)
        left = float(
            np.interp(
                lookahead_m,
                np.asarray(forward)[order],
                np.asarray([point[1] for point in lane.centreline])[order],
            )
        )
        # The recorder logs no heading; the car's is the direction between the
        # neighbouring frames, since it does not slip sideways at these speeds.
        frames = labels["frames"]
        x, y = frames[frame_id]["ego_position"][:2]
        (x0, y0), (x1, y1) = (
            frames[frame_id - 1]["ego_position"][:2],
            frames[frame_id + 1]["ego_position"][:2],
        )
        heading = math.atan2(y1 - y0, x1 - x0)
        ahead = lookahead_m + camera.forward_offset_m  # ego_position is the rear axle
        point_x = x + ahead * math.cos(heading) - left * math.sin(heading)
        point_y = y + ahead * math.sin(heading) + left * math.cos(heading)
        error = lane_offset_for_world(point_x, point_y, Path(labels["world"]).name)

        assert abs(error) < 0.25, (
            f"{recording} frame {frame_id}: the centre line {lookahead_m:.0f} m ahead is "
            f"{error:+.3f} m from the lane centre"
        )


def _recorded_lane(segmenter: Segmenter, recording: str, frame_id: int):
    """The lane in a committed recording's frame, its camera, and the recording's labels."""
    folder = Path(__file__).parent / "data" / "recordings" / recording
    labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    bgr = cv2.imread(str(folder / "rgb" / f"{frame_id:06d}.png"))
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mask = segmenter.segment(rgb)
    height, width = rgb.shape[:2]
    camera = webots_camera_intrinsics(width=width, height=height)
    return LaneTracker(camera).extract(mask), camera, labels

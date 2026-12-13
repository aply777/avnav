"""Behaviour tests for Stream A's mask-based lane tracker."""

from __future__ import annotations

import base64
import json
import math
import zlib
from pathlib import Path

import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import CameraIntrinsics, SegmentationClass
from avnav.core.perception.lane_tracker import LaneTracker


def _camera() -> CameraIntrinsics:
    """Return the nominal calibration used by the Webots recordings."""
    return webots_camera_intrinsics()


def _straight_lane_mask(
    ego_offset_m: float = 0.0,
    heading_error_rad: float = 0.0,
    curvature_per_m: float = 0.0,
    *,
    lane_width_m: float = 3.5,
    dashed_divider: bool = False,
    include_divider: bool = True,
) -> np.ndarray:
    """Render a two-lane road at a chosen ego offset and relative heading."""
    height, width = 320, 640
    camera = _camera()
    mask = np.full((height, width), SegmentationClass.BACKGROUND, dtype=np.uint8)

    for row in range(int(camera.cy) + 1, height):
        distance_m = camera.fy * camera.height_m / (row - camera.cy)
        road_shift_m = (
            -ego_offset_m
            + math.tan(-heading_error_rad) * distance_m
            + 0.5 * curvature_per_m * distance_m**2
        )
        road_left_m = 1.5 * lane_width_m + road_shift_m
        divider_m = 0.5 * lane_width_m + road_shift_m
        road_right_m = -0.5 * lane_width_m + road_shift_m
        road_left = max(0, round(camera.cx - camera.fx * road_left_m / distance_m))
        divider = round(camera.cx - camera.fx * divider_m / distance_m)
        road_right = min(width - 1, round(camera.cx - camera.fx * road_right_m / distance_m))
        mask[row, road_left : road_right + 1] = SegmentationClass.ROAD
        divider_is_visible = include_divider and (not dashed_divider or (row // 12) % 2 == 0)
        if divider_is_visible:
            marking = slice(max(0, divider - 1), max(0, min(width, divider + 2)))
            mask[row, marking] = SegmentationClass.LANE_LINE

    return mask


def test_an_empty_mask_returns_an_invalid_lane() -> None:
    """Missing lane evidence must be reported honestly rather than guessed."""
    mask = np.full((48, 64), SegmentationClass.BACKGROUND, dtype=np.uint8)

    result = LaneTracker(_camera()).extract(mask)

    assert result.valid is False
    assert result.confidence == 0.0
    assert result.centreline == []


def test_an_rgb_image_is_rejected_instead_of_treated_as_a_mask() -> None:
    """The mask interface must fail clearly when it receives a three-channel image."""
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="2-D"):
        LaneTracker(_camera()).extract(rgb)


def test_unknown_segmentation_classes_are_rejected() -> None:
    """A broken segmenter-to-tracker schema must not be hidden as background."""
    mask = np.full((48, 64), SegmentationClass.BACKGROUND, dtype=np.uint8)
    mask[0, 0] = 255

    with pytest.raises(ValueError, match="unknown segmentation class"):
        LaneTracker(_camera()).extract(mask)


def test_a_centred_straight_lane_has_near_zero_geometry_error() -> None:
    """A calibrated, centred lane should produce metric errors near zero."""
    result = LaneTracker(_camera()).extract(_straight_lane_mask())

    assert result.valid is True
    assert result.confidence > 0.0
    assert result.lateral_offset == pytest.approx(0.0, abs=0.05)
    assert result.heading_error == pytest.approx(0.0, abs=0.02)
    assert len(result.centreline) >= 2


@pytest.mark.parametrize("ego_offset_m", [-0.6, 0.6])
def test_lateral_offset_uses_the_shared_left_positive_sign(ego_offset_m: float) -> None:
    """An ego left of centre is positive; an ego right of centre is negative."""
    result = LaneTracker(_camera()).extract(_straight_lane_mask(ego_offset_m))

    assert result.valid is True
    assert result.lateral_offset == pytest.approx(ego_offset_m, abs=0.05)


@pytest.mark.parametrize("heading_error_rad", [-0.08, 0.08])
def test_heading_error_uses_the_shared_counter_clockwise_positive_sign(
    heading_error_rad: float,
) -> None:
    """An ego pointing left of its lane is positive; pointing right is negative."""
    result = LaneTracker(_camera()).extract(
        _straight_lane_mask(heading_error_rad=heading_error_rad)
    )

    assert result.valid is True
    assert result.heading_error == pytest.approx(heading_error_rad, abs=0.02)


def test_a_dashed_divider_still_produces_a_valid_lane() -> None:
    """Missing rows between painted dashes must not make the whole frame invalid."""
    result = LaneTracker(_camera()).extract(_straight_lane_mask(dashed_divider=True))

    assert result.valid is True
    assert result.lateral_offset == pytest.approx(0.0, abs=0.05)
    assert result.heading_error == pytest.approx(0.0, abs=0.02)


def test_sparse_low_confidence_geometry_is_reported_as_invalid() -> None:
    """A solvable but weak fit must not send guessed metre geometry to control."""
    full_mask = _straight_lane_mask()
    sparse_mask = full_mask.copy()
    divider = full_mask == SegmentationClass.LANE_LINE
    sparse_mask[divider] = SegmentationClass.ROAD
    for row in range(0, sparse_mask.shape[0], 12):
        sparse_mask[row, divider[row]] = SegmentationClass.LANE_LINE

    result = LaneTracker(_camera()).extract(sparse_mask)

    assert result.valid is False
    assert 0.0 < result.confidence < 0.10
    assert result.lateral_offset == 0.0
    assert result.heading_error == 0.0


def _rows_between(near_m: float, far_m: float) -> range:
    """Rows of the 320-row test image whose flat-ground distance lies in ``[near_m, far_m]``."""
    camera = _camera()
    first = math.ceil(camera.cy + camera.fy * camera.height_m / far_m)
    last = min(319, math.floor(camera.cy + camera.fy * camera.height_m / near_m))
    return range(first, last + 1)


def _row_distance_m(row: int) -> float:
    camera = _camera()
    return camera.fy * camera.height_m / (row - camera.cy)


def _shift_row(labels: np.ndarray, lateral_m: float, distance_m: float) -> np.ndarray:
    """Move one mask row sideways by a metric amount, filling with background."""
    pixels = round(_camera().fx * lateral_m / distance_m)
    shifted = np.full_like(labels, SegmentationClass.BACKGROUND)
    if pixels >= 0:
        shifted[pixels:] = labels[: labels.size - pixels]
    else:
        shifted[:pixels] = labels[-pixels:]
    return shifted


def _frame_227_mask() -> np.ndarray:
    """The exact learned mask from PR #20 frame 227, without loading neural weights."""
    fixture_path = Path(__file__).parent / "data" / "lane_frame_227_mask_rle.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    decoded = zlib.decompress(base64.b64decode(fixture["data"]))
    return np.frombuffer(decoded, dtype=np.uint8).reshape(fixture["shape"])


def _recorded_mask(fixture_name: str) -> np.ndarray:
    """Decode a recorded semantic-mask fixture without loading neural weights."""
    fixture_path = Path(__file__).parent / "data" / fixture_name
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    decoded = zlib.decompress(base64.b64decode(fixture["data"]))
    return np.frombuffer(decoded, dtype=np.uint8).reshape(fixture["shape"])


def test_pr20_frame_227_saved_mask_never_reports_the_old_valid_failure() -> None:
    """The recorded failure was a valid -6.336 m, +0.866 rad result that saturated steering.

    Whatever else changes, this mask must not again yield valid geometry near it.
    """
    result = LaneTracker(_camera()).extract(_frame_227_mask())

    if result.valid:
        assert result.lateral_offset != pytest.approx(-6.336, abs=1.0)
        assert result.heading_error != pytest.approx(0.866, abs=0.3)


def test_pr20_frame_227_cross_checks_with_the_historical_classical_result() -> None:
    """A consistency cross-check, not ground-truth proof.

    This live frame has no ``lane_offset_true``. When the evidence was captured, the
    classical extractor measured the same RGB frame through a separate HSV/Hough path
    and reported +0.477 m and +0.113 rad at confidence 0.644 (``classical_lane`` in
    ``docs/evidence/lane_baseline_5hz_20260912/frame_000227/telemetry.json``). Agreement
    shows the two estimators now see the same lane; accuracy against the approved truth
    is evaluated on labelled recordings in ``tests/test_analyse_lane_evidence.py``.
    """
    result = LaneTracker(_camera()).extract(_frame_227_mask())

    assert result.valid is True
    assert result.lateral_offset == pytest.approx(0.477, abs=0.05)
    assert result.heading_error == pytest.approx(0.113, abs=0.02)


def test_stray_road_and_marking_pixels_beside_the_lane_are_not_lane_evidence() -> None:
    """Detached road pixels and stray markings must not move the measured centre line."""
    mask = _straight_lane_mask(ego_offset_m=0.4)
    for row in _rows_between(12.0, 20.0):
        road_columns = np.flatnonzero(mask[row] == SegmentationClass.ROAD)
        divider = int(np.flatnonzero(mask[row] == SegmentationClass.LANE_LINE).mean())
        right_edge = int(road_columns[-1])
        mask[row, 618:622] = SegmentationClass.ROAD  # A sign post, detached from the road.
        mask[row, right_edge + 20 : right_edge + 23] = SegmentationClass.LANE_LINE
        if row % 3 == 0:
            middle = (divider + right_edge) // 2
            mask[row, middle : middle + 2] = SegmentationClass.LANE_LINE

    result = LaneTracker(_camera()).extract(mask)

    assert result.valid is True
    assert result.lateral_offset == pytest.approx(0.4, abs=0.05)
    assert result.heading_error == pytest.approx(0.0, abs=0.02)


def test_a_minority_cluster_of_displaced_centre_points_is_rejected() -> None:
    """A quarter of the rows smeared 2 m sideways must not bend the fitted centre line.

    A least-squares quadratic passes through such a cluster and turns it into a
    metre-scale offset at the ego. The lane width in those rows is unchanged, so only the
    residual gate can reject them.
    """
    mask = _straight_lane_mask(ego_offset_m=0.4)
    for row in _rows_between(12.0, 20.0):
        mask[row] = _shift_row(mask[row], lateral_m=2.0, distance_m=_row_distance_m(row))

    result = LaneTracker(_camera()).extract(mask)

    assert result.valid is True
    assert result.lateral_offset == pytest.approx(0.4, abs=0.05)
    assert result.heading_error == pytest.approx(0.0, abs=0.02)


def test_centre_points_without_a_clear_majority_are_reported_invalid() -> None:
    """When most rows disagree with each other, no centre line may be chosen."""
    mask = _straight_lane_mask()
    for row in _rows_between(5.0, 30.0):
        if row % 5 < 3:
            lateral_m = 2.0 if (row // 5) % 2 == 0 else -2.0
            mask[row] = _shift_row(mask[row], lateral_m, _row_distance_m(row))

    result = LaneTracker(_camera()).extract(mask)

    assert result.valid is False
    assert result.lateral_offset == 0.0
    assert result.heading_error == 0.0


def test_a_vehicle_in_the_ego_lane_does_not_truncate_the_lane_edge() -> None:
    """Objects standing on the road neither end the surface nor stand in for its edge."""
    mask = _straight_lane_mask()
    for row in _rows_between(15.0, 25.0):
        divider = int(np.flatnonzero(mask[row] == SegmentationClass.LANE_LINE).max())
        right_edge = int(np.flatnonzero(mask[row] == SegmentationClass.ROAD)[-1])
        quarter = (right_edge - divider) // 4
        mask[row, divider + quarter : right_edge - quarter] = SegmentationClass.VEHICLE
    for row in _rows_between(25.0, 30.0):
        divider = int(np.flatnonzero(mask[row] == SegmentationClass.LANE_LINE).max())
        right_edge = int(np.flatnonzero(mask[row] == SegmentationClass.ROAD)[-1])
        mask[row, divider + 3 : right_edge + 1] = SegmentationClass.VEHICLE  # Edge hidden.

    result = LaneTracker(_camera()).extract(mask)

    assert result.valid is True
    assert result.lateral_offset == pytest.approx(0.0, abs=0.05)
    assert result.heading_error == pytest.approx(0.0, abs=0.02)


def test_a_road_with_no_divider_is_reported_as_invalid() -> None:
    """A two-lane road alone does not identify which half is the ego's lane."""
    result = LaneTracker(_camera()).extract(_straight_lane_mask(include_divider=False))

    assert result.valid is False
    assert result.confidence == 0.0


def test_a_lane_with_its_outer_edge_outside_the_image_is_invalid() -> None:
    """The image border must not be mistaken for a measured road boundary."""
    mask = _straight_lane_mask()
    for row in range(mask.shape[0]):
        road_columns = np.flatnonzero(mask[row] == SegmentationClass.ROAD)
        if road_columns.size:
            mask[row, road_columns[-1] :] = SegmentationClass.ROAD

    result = LaneTracker(_camera()).extract(mask)

    assert result.valid is False
    assert result.confidence == 0.0


@pytest.mark.parametrize("curvature_per_m", [-0.004, 0.004])
def test_road_curvature_is_not_mistaken_for_ego_pose(curvature_per_m: float) -> None:
    """A centred, aligned ego stays near zero on both left and right bends."""
    result = LaneTracker(_camera()).extract(_straight_lane_mask(curvature_per_m=curvature_per_m))

    assert result.valid is True
    assert result.lateral_offset == pytest.approx(0.0, abs=0.08)
    assert result.heading_error == pytest.approx(0.0, abs=0.03)


def _true_centre_left(forward_m: float, offset: float, heading: float, curvature: float) -> float:
    """Lane-centre lateral position that ``_straight_lane_mask`` renders at a distance."""
    return -offset + math.tan(-heading) * forward_m + 0.5 * curvature * forward_m**2


_BASELINE_BEND_CURVATURE = 1.0 / 21.75
"""The ego lane of the project worlds' left bend."""


@pytest.mark.parametrize(
    "curvature_per_m", [_BASELINE_BEND_CURVATURE, -_BASELINE_BEND_CURVATURE], ids=["left", "right"]
)
def test_dashed_centre_points_on_a_tight_bend_are_not_rejected_as_outliers(
    curvature_per_m: float,
) -> None:
    """Each dash yields a cluster of rows; the far clusters on a bend are the curve.

    Live baseline frame 1494 was rejected because a straight line through the nearest
    dashes won the robust search and the curving far dashes became "outliers". Every
    centre point reported must still lie on the rendered bend, in either direction.
    """
    mask = _straight_lane_mask(curvature_per_m=curvature_per_m, dashed_divider=True)

    result = LaneTracker(_camera()).extract(mask)

    assert result.valid is True
    for forward, left in result.centreline:
        expected = _true_centre_left(forward, 0.0, 0.0, curvature_per_m)
        assert left == pytest.approx(expected, abs=0.1)


def _right_bend_clipped_edge_mask() -> np.ndarray:
    fixture_path = Path(__file__).parent / "data" / "lane_right_bend_clipped_edge_mask_rle.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    decoded = zlib.decompress(base64.b64decode(fixture["data"]))
    return np.frombuffer(decoded, dtype=np.uint8).reshape(fixture["shape"])


def test_a_right_edge_beyond_the_right_border_on_a_live_right_bend_keeps_the_lane() -> None:
    """The mirror of the left bend: the right edge leaves past the right border.

    A learned mask from the reversed-route world just before its right bend, the car
    still in its lane. Only a 0.6 m run of rows showed both boundaries; the rows whose
    road runs on past the right border, next to rows whose edge already reached it,
    restore the lane from the divider.
    """
    result = LaneTracker(_camera()).extract(_right_bend_clipped_edge_mask())

    assert result.valid is True
    ordered = sorted(result.centreline)
    assert ordered[-1][0] - ordered[0][0] > 3.0
    # A right bend: the centre line ahead curves right.
    assert ordered[-1][1] < ordered[0][1]


def _edge_out_of_view(mask: np.ndarray) -> np.ndarray:
    """The same road with its right edge beyond the right border in every row."""
    edited = mask.copy()
    for row in range(edited.shape[0]):
        road = np.flatnonzero(edited[row] == SegmentationClass.ROAD)
        if road.size:
            edited[row, road[-1] :] = SegmentationClass.ROAD
    return edited


def test_a_remembered_lane_width_measures_a_frame_with_only_the_divider() -> None:
    """The right-bend mirror of carrying the lane width across a lost boundary."""
    tracker = LaneTracker(_camera())
    assert tracker.extract(_straight_lane_mask()).valid is True

    result = tracker.extract(_edge_out_of_view(_straight_lane_mask(ego_offset_m=-0.4)))

    assert result.valid is True
    assert result.lateral_offset == pytest.approx(-0.4, abs=0.1)


@pytest.mark.parametrize(
    ("fixture_name", "expected_left_at_8m"),
    [
        ("lane_city_road9_bend_pre_mask_rle.json", -1.8),
        ("lane_city_road9_bend_mask_rle.json", -2.2),
        ("lane_city_road6_bend_mask_rle.json", -1.8),
    ],
)
def test_remembered_width_recovers_city_right_bends_with_only_the_divider(
    fixture_name: str, expected_left_at_8m: float
) -> None:
    """Real city masks keep the lane and its pursuit point when the right edge leaves."""
    tracker = LaneTracker(_camera())
    assert tracker.extract(_straight_lane_mask(lane_width_m=5.375)).valid is True

    result = tracker.extract(_recorded_mask(fixture_name))

    assert result.valid is True
    forward, left = zip(*sorted(result.centreline), strict=True)
    assert np.interp(8.0, forward, left) == pytest.approx(expected_left_at_8m, abs=0.75)


@pytest.mark.parametrize(
    "fixture_name",
    [
        "lane_city_intersection_approach_y32_mask_rle.json",
        "lane_city_intersection_approach_y33_mask_rle.json",
        "lane_city_intersection_approach_y35_mask_rle.json",
    ],
)
def test_city_intersection_opening_is_not_recovered_as_a_lane(fixture_name: str) -> None:
    """A distant opening cannot jump the pursued centre into an adjacent lane."""
    tracker = LaneTracker(_camera())
    assert tracker.extract(_straight_lane_mask(lane_width_m=5.375)).valid is True

    result = tracker.extract(_recorded_mask(fixture_name))

    assert result.valid is False


def test_temporal_gate_uses_the_pursuit_point_not_the_unsupported_intercept() -> None:
    """A bend-like fit may move at x=0 while remaining continuous where we steer."""
    tracker = LaneTracker(_camera())
    assert tracker.extract(_straight_lane_mask(lane_width_m=5.375)).valid is True

    result = tracker.extract(_straight_lane_mask(3.0, -0.35, lane_width_m=5.375))

    assert result.valid is True
    assert result.lateral_offset > 0.5 * 5.375
    forward, left = zip(*sorted(result.centreline), strict=True)
    assert np.interp(8.0, forward, left) == pytest.approx(0.0, abs=0.15)
    # Accepting that extrapolated intercept must not make the real intersection
    # opening plausible: its centre at the pursuit point is still an adjacent lane.
    assert (
        tracker.extract(_recorded_mask("lane_city_intersection_approach_y32_mask_rle.json")).valid
        is False
    )


def _bend_clipped_divider_mask() -> np.ndarray:
    fixture_path = Path(__file__).parent / "data" / "lane_bend_clipped_divider_mask_rle.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    decoded = zlib.decompress(base64.b64decode(fixture["data"]))
    return np.frombuffer(decoded, dtype=np.uint8).reshape(fixture["shape"])


def test_a_divider_beyond_the_left_border_on_a_live_bend_keeps_the_lane() -> None:
    """A learned mask from inside the baseline bend, with the car still in its lane.

    The divider has left the left border in most near rows, so the fully bounded rows
    alone spanned 2.6 m and the lane was rejected as too short. Those rows' right
    edges, checked against the divider fitted through the bounded rows, restore it.
    """
    mask = _bend_clipped_divider_mask()
    result = LaneTracker(_camera()).extract(mask)

    assert result.valid is True
    forwards = [forward for forward, _ in result.centreline]
    assert max(forwards) - min(forwards) > 5.0
    # A left bend: the centre line ahead curves left.
    ordered = sorted(result.centreline)
    assert ordered[-1][1] > ordered[0][1]


def test_a_divider_cut_by_the_left_border_still_bounds_the_row() -> None:
    """Deep in a left bend the divider reaches column 0 with road only to its right."""
    from avnav.core.perception.lane_tracker import _ego_lane_columns

    row = np.full(640, SegmentationClass.BACKGROUND, dtype=np.uint8)
    row[0:4] = SegmentationClass.LANE_LINE
    row[4:300] = SegmentationClass.ROAD

    assert _ego_lane_columns(row) == (1.5, 299)


def test_a_border_marking_without_road_beside_it_is_not_a_divider() -> None:
    """Cone stripes or a sign at the border are not bounded by road on their right."""
    from avnav.core.perception.lane_tracker import _ego_lane_columns

    row = np.full(640, SegmentationClass.BACKGROUND, dtype=np.uint8)
    row[0:4] = SegmentationClass.LANE_LINE
    row[40:300] = SegmentationClass.ROAD

    assert _ego_lane_columns(row) is None


def _divider_out_of_view(mask: np.ndarray) -> np.ndarray:
    """The same road with its divider beyond the left border in every row."""
    edited = mask.copy()
    edited[edited == SegmentationClass.LANE_LINE] = SegmentationClass.ROAD
    for row in range(edited.shape[0]):
        road = np.flatnonzero(edited[row] == SegmentationClass.ROAD)
        if road.size:
            edited[row, : road[0]] = SegmentationClass.ROAD
    return edited


def test_a_remembered_lane_width_measures_a_frame_with_only_the_right_edge() -> None:
    """Mid-bend the divider can leave the view entirely while the right edge remains.

    The width measured in a recent frame with the divider in view is carried; the
    offset is re-measured from this frame's right edge, not carried.
    """
    tracker = LaneTracker(_camera())
    assert tracker.extract(_straight_lane_mask()).valid is True

    result = tracker.extract(_divider_out_of_view(_straight_lane_mask(ego_offset_m=0.4)))

    assert result.valid is True
    assert result.lateral_offset == pytest.approx(0.4, abs=0.1)


def test_a_right_edge_alone_is_invalid_without_a_remembered_width() -> None:
    edge_only = _divider_out_of_view(_straight_lane_mask())

    assert LaneTracker(_camera()).extract(edge_only).valid is False


def test_a_remembered_lane_width_expires() -> None:
    from avnav.core.perception.lane_tracker import _WIDTH_MEMORY_FRAMES

    tracker = LaneTracker(_camera())
    tracker.extract(_straight_lane_mask())
    edge_only = _divider_out_of_view(_straight_lane_mask())

    for _ in range(_WIDTH_MEMORY_FRAMES):
        assert tracker.extract(edge_only).valid is True
    assert tracker.extract(edge_only).valid is False


def test_reset_forgets_the_remembered_lane_width() -> None:
    tracker = LaneTracker(_camera())
    tracker.extract(_straight_lane_mask())

    tracker.reset()

    assert tracker.extract(_divider_out_of_view(_straight_lane_mask())).valid is False


class _MaskSegmenter:
    def __init__(self, masks: list[np.ndarray]) -> None:
        self.masks = iter(masks)

    def segment(self, rgb: np.ndarray) -> np.ndarray:
        return next(self.masks)


class _NoObjects:
    def detect(self, rgb: np.ndarray) -> list:
        return []

    def recognise(self, rgb: np.ndarray) -> list:
        return []


@pytest.mark.parametrize(("second_timestamp", "lane_valid"), [(4.2, True), (0.0, False)])
def test_a_webots_clock_reset_clears_the_pipelines_remembered_lane_width(
    second_timestamp: float, lane_valid: bool
) -> None:
    """Within a run the width carries to a one-boundary frame; after a world reset it must
    not, or the new run's first frame would borrow the old run's lane."""
    from avnav.core.common import SensorFrame
    from avnav.core.pipeline import Pipeline

    masks = [_straight_lane_mask(), _divider_out_of_view(_straight_lane_mask())]
    pipeline = Pipeline(
        segmenter=_MaskSegmenter(masks), detector=_NoObjects(), sign_recogniser=_NoObjects()
    )
    for timestamp in (4.0, second_timestamp):
        pipeline.process(
            SensorFrame(
                frame_id=0,
                timestamp=timestamp,
                rgb=np.zeros((320, 640, 3), dtype=np.uint8),
                speed=5.0,
                camera=_camera(),
            )
        )

    assert pipeline.last_perception.lane.valid is lane_valid


def test_rows_with_a_merely_missing_marking_are_not_treated_as_clipped() -> None:
    """Rows are only clipped if the fitted divider really lies beyond the border."""
    full_mask = _straight_lane_mask()
    sparse_mask = full_mask.copy()
    divider = full_mask == SegmentationClass.LANE_LINE
    sparse_mask[divider] = SegmentationClass.ROAD
    for row in range(0, sparse_mask.shape[0], 12):
        sparse_mask[row, divider[row]] = SegmentationClass.LANE_LINE

    assert LaneTracker(_camera()).extract(sparse_mask).valid is False

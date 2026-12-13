"""Lane extraction from a segmentation mask. Workstream A.

Post-processes the segmenter output into the road geometry the controller needs.
Implements the same interface as :mod:`avnav.core.perception.classical_lane`, so the
two are interchangeable by configuration.

Measurement happens in two stages, and both are deliberately conservative:

1. **Row evidence.** In each image row the ego lane is bounded by the one lane marking
   that has road on both sides of it, and by the end of the road surface that continues
   to its right. Road-labelled pixels separated from that surface (a sign post, a patch
   of verge) and marking-labelled pixels without road on both sides (cone stripes) are
   not lane evidence, so they never become centre points. Vehicles, pedestrians and
   obstacles standing on the road do not end the surface, but a row whose edge is
   hidden behind one is skipped rather than guessed.

   On a tight bend the camera's field of view loses one boundary while the other stays
   in view: the divider off the left border on a left bend, the right edge off the
   right border on a right bend. Such a row counts only when the frame's fully bounded
   rows show that boundary reaching the border, and its centre is half a lane width
   from the boundary still in view.
2. **Robust fit.** The centre points are fitted with a deterministic trimmed
   least-squares (LTS) search, residuals are gated in metres, and the result is
   reported invalid unless a clear majority of the points agree with one centre line.
   A plain least-squares quadratic bends through a minority of bad points and, once
   extrapolated back to the ego, turns them into a metre-scale offset.
"""

from __future__ import annotations

import math

import numpy as np

from avnav.core.common import CameraIntrinsics, LaneResult, SegmentationClass

_MIN_LOOKAHEAD_M = 5.0
_MAX_LOOKAHEAD_M = 30.0
_MIN_CENTRE_SAMPLES = 6
_MIN_VALID_CONFIDENCE = 0.10

_MARKING_GAP_PX = 2
"""Unlabelled pixels allowed inside one painted marking before it counts as two."""
_BOUNDARY_GAP_PX = 3
"""Unlabelled pixels allowed between a marking and the road beside it."""
_SURFACE_GAP_PX = 2
"""Unlabelled pixels allowed inside the road surface right of the divider."""
_ON_ROAD_CLASSES = (
    SegmentationClass.ROAD,
    SegmentationClass.VEHICLE,
    SegmentationClass.PEDESTRIAN,
    SegmentationClass.OBSTACLE,
)

_MAD_TO_SIGMA = 1.4826
_OUTLIER_SIGMAS = 3.0
_MIN_RESIDUAL_GATE_M = 0.25
"""Floor on the centre-point residual gate, so a near-perfect fit does not reject noise."""
_MIN_WIDTH_GATE_M = 0.5
"""Floor on the lane-width consistency gate."""
_TRIMMED_FRACTION = 0.6
_MAX_TRIM_ITERATIONS = 20
_MIN_INLIER_FRACTION = 0.7
"""Below this share of agreeing points, two centre lines are equally plausible."""
_MIN_INLIER_SPAN_M = 3.0
_MIN_ONE_BOUNDARY_SPAN_M = 2.5
"""Use 2.5 m rather than 3.0 m because the remembered width already constrains the fit."""
_QUADRATIC_SPAN_M = 6.0
"""Shorter evidence cannot constrain curvature, so it is fitted with a straight line."""
_CLIPPED_BOUNDARY_MARGIN = 0.06
"""Bearing tangent within which a boundary counts as at the image border (about 35 px)."""
_WIDTH_MEMORY_FRAMES = 25
"""Extractions a measured lane width may be carried without re-measuring (5 s at 5 Hz)."""
_PLAUSIBILITY_LOOKAHEAD_M = 8.0
"""Forward point used by the controller and by temporal lane plausibility checks."""
_MAX_CENTRE_JUMP_LANE_WIDTHS = 0.5
"""Largest plausible pursuit-point change while the remembered lane is current."""


def _ground_coordinates(
    column: float, row: float, camera: CameraIntrinsics
) -> tuple[float, float] | None:
    """Project an image pixel onto a flat road in vehicle ``(forward, left)`` axes.

    Positive ``pitch_rad`` means that the camera looks down towards the road. Pixels on
    or above the ground-plane horizon do not intersect the road in front of the vehicle
    and return ``None``.
    """
    image_x = (column - camera.cx) / camera.fx
    image_y = (row - camera.cy) / camera.fy
    sin_pitch = math.sin(camera.pitch_rad)
    cos_pitch = math.cos(camera.pitch_rad)
    denominator = sin_pitch + cos_pitch * image_y
    if denominator <= 0.0:
        return None

    scale = camera.height_m / denominator
    forward = scale * (cos_pitch - sin_pitch * image_y)
    left = -scale * image_x
    if not math.isfinite(forward) or not math.isfinite(left) or forward <= 0.0:
        return None
    return forward, left


def _invalid_result(
    drivable_mask: np.ndarray,
    *,
    confidence: float = 0.0,
) -> LaneResult:
    """Return an explicit no-measurement result while preserving the useful mask."""
    return LaneResult(
        lateral_offset=0.0,
        heading_error=0.0,
        drivable_mask=drivable_mask,
        confidence=confidence,
        valid=False,
    )


def _runs(columns: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """Group sorted column indices into ``(first, last)`` runs.

    A run continues across at most ``max_gap`` skipped columns.
    """
    if columns.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(columns) - 1 > max_gap) + 1
    return [(int(run[0]), int(run[-1])) for run in np.split(columns, breaks)]


def _single_divider(labels: np.ndarray) -> tuple[int, int] | None:
    """The one marking run with road on both sides, as ``(first, last)`` columns.

    A marking cut by the left border has an unseen, not a missing, left side: on a
    tight left bend that is where the divider leaves the image. No divider leaves the
    ego lane undefined; two leave it ambiguous.
    """
    road = labels == SegmentationClass.ROAD
    markings = np.flatnonzero(labels == SegmentationClass.LANE_LINE)
    reach = _BOUNDARY_GAP_PX + 1
    dividers = [
        (first, last)
        for first, last in _runs(markings, _MARKING_GAP_PX)
        if (first == 0 or road[max(0, first - reach) : first].any())
        and road[last + 1 : last + 1 + reach].any()
    ]
    return dividers[0] if len(dividers) == 1 else None


def _surface_end(labels: np.ndarray, divider_last: int) -> int | None:
    """Last column of the road surface that continues right of the divider."""
    reach = _BOUNDARY_GAP_PX + 1
    on_road = np.isin(labels[divider_last + 1 :], _ON_ROAD_CLASSES)
    surface_runs = _runs(np.flatnonzero(on_road) + divider_last + 1, _SURFACE_GAP_PX)
    if not surface_runs or surface_runs[0][0] > divider_last + reach:
        return None
    right_edge = surface_runs[0][1]
    # An edge hidden behind an object is unknown.
    return right_edge if labels[right_edge] == SegmentationClass.ROAD else None


def _ego_lane_columns(labels: np.ndarray) -> tuple[float, int] | None:
    """Find the divider and right road edge that bound the ego lane in one mask row.

    Returns ``(divider_column, right_edge_column)``, or ``None`` when the row does not
    identify both boundaries unambiguously.
    """
    divider = _single_divider(labels)
    if divider is None:
        return None
    right_edge = _surface_end(labels, divider[1])
    # The image border is not a measured road edge.
    if right_edge is None or right_edge == labels.shape[0] - 1:
        return None
    return (divider[0] + divider[1]) / 2.0, right_edge


def _edge_with_clipped_divider(labels: np.ndarray) -> int | None:
    """Right road edge of a row that shows no marking and whose road starts at the border.

    A candidate only: whether the divider is really beyond the left border, rather than
    merely unseen, is decided against the frame's fully bounded rows.
    """
    road = labels == SegmentationClass.ROAD
    if not road[0] or np.any(labels == SegmentationClass.LANE_LINE):
        return None
    surface_runs = _runs(np.flatnonzero(np.isin(labels, _ON_ROAD_CLASSES)), _SURFACE_GAP_PX)
    right_edge = surface_runs[0][1]
    if not road[right_edge] or right_edge == labels.shape[0] - 1:
        return None
    return right_edge


def _divider_with_clipped_edge(labels: np.ndarray) -> float | None:
    """Divider column of a row whose road surface runs on past the right border.

    A candidate only, the mirror of :func:`_edge_with_clipped_divider` for a right bend.
    """
    divider = _single_divider(labels)
    if divider is None:
        return None
    if _surface_end(labels, divider[1]) != labels.shape[0] - 1:
        return None
    return (divider[0] + divider[1]) / 2.0


def _one_sided_samples(
    bounded: list[tuple[float, float, float]],
    lost_boundary: list[tuple[float, float]],
    candidates: list[tuple[float, float, float]],
    *,
    lost_on_left: bool,
) -> list[tuple[float, float, float]]:
    """Centre points for rows that have lost one lane boundary past an image border.

    A candidate row is used only when the nearest fully bounded row already shows the
    lost boundary at that border, within ``_CLIPPED_BOUNDARY_MARGIN`` of the border's
    bearing: the boundary is seen leaving the image, not merely missing, so a dash gap
    or an unlabelled marking on an ordinary road is not evidence. Nothing is extrapolated
    to make that decision, which matters because a bend takes a boundary out of view
    only a few metres beyond the last bounded row.

    The centre is half a lane width from the boundary still in view. That width is a
    straight-line fit of the width measured across this frame's bounded rows against
    distance: an image row cuts a bend obliquely, so its measured width grows with
    distance, and no lane width is assumed for any particular road.

    Args:
        bounded: ``(forward, centre_left, width)`` from fully bounded rows.
        lost_boundary: ``(forward, left)`` of the boundary the candidates have lost, as
            measured in the bounded rows: the divider for the left border, the right
            edge for the right border.
        candidates: ``(forward, known_left, border_left)``: the boundary still in view
            and the image border on the lost side.
        lost_on_left: Whether the divider is lost past the left border (a left bend),
            rather than the right edge past the right border.
    """
    if not candidates or len(lost_boundary) < _MIN_CENTRE_SAMPLES:
        return []
    boundary = np.asarray(lost_boundary, dtype=np.float64)
    measured = np.asarray(bounded, dtype=np.float64)
    width_model = np.polyfit(measured[:, 0], measured[:, 2], deg=1)
    towards_centre = 1.0 if lost_on_left else -1.0
    accepted = []
    for forward, known_left, border_left in candidates:
        nearest_forward, nearest_left = boundary[np.argmin(np.abs(boundary[:, 0] - forward))]
        # Bearings, as tangents, so rows at different distances compare directly.
        inside_border = towards_centre * (border_left / forward - nearest_left / nearest_forward)
        if inside_border > _CLIPPED_BOUNDARY_MARGIN:
            continue
        width = float(np.polyval(width_model, forward))
        accepted.append((forward, known_left + towards_centre * width / 2.0, width))
    return accepted


def _fit_centre_line(forward: np.ndarray, left: np.ndarray) -> np.ndarray:
    """Fit ``left = c2 * forward**2 + c1 * forward + c0`` and return ``[c2, c1, c0]``.

    Residuals are weighted by ``1 / forward``: one pixel of boundary error spans
    ``forward / fx`` metres laterally, so the weighting equalises pixel-level noise.
    """
    degree = 2 if np.ptp(forward) >= _QUADRATIC_SPAN_M else 1
    coefficients = np.polyfit(forward, left, deg=degree, w=1.0 / forward)
    return np.concatenate((np.zeros(3 - coefficients.size), coefficients))


def _trimmed_inliers(forward: np.ndarray, left: np.ndarray) -> np.ndarray:
    """Select the centre points consistent with one centre line.

    A deterministic trimmed least-squares search. The candidates are every contiguous
    window of points in forward order, each refined by repeatedly refitting the
    ``_TRIMMED_FRACTION`` of all points closest to the current line, plus the unrefined
    fit through all points. Candidates are compared by a truncated cost over *all*
    points: a residual counts in full up to ``_MIN_RESIDUAL_GATE_M`` and no further, so
    the winner is the line that explains the most points well, and a far outlier costs
    no more than any other miss. Every point within a metre-valued residual gate of the
    winning line is an inlier. No randomness is involved, so a saved mask always replays
    identically.

    Comparing only the kept points instead lets a short straight line through the
    nearest dashes beat the true curve: on a bend it fits those dashes as tightly as the
    curve does, and the curving far dashes it discards are then rejected as outliers. The
    unrefined fit is a candidate of its own because refinement can shorten a curve's
    evidence below ``_QUADRATIC_SPAN_M`` and so turn it back into that straight line.
    """
    count = forward.size
    keep = max(_MIN_CENTRE_SAMPLES, math.ceil(_TRIMMED_FRACTION * count))
    window = max(_MIN_CENTRE_SAMPLES, count // 4)
    stride = max(1, count // 8)
    candidates = []
    for start in range(0, max(1, count - window + 1), stride):
        subset = np.arange(start, min(count, start + window))
        for _ in range(_MAX_TRIM_ITERATIONS):
            coefficients = _fit_centre_line(forward[subset], left[subset])
            residual = np.abs(left - np.polyval(coefficients, forward))
            refined = np.sort(np.argsort(residual, kind="stable")[:keep])
            if np.array_equal(refined, subset):
                break
            subset = refined
        candidates.append(subset)
    candidates.append(np.arange(count))

    best_cost = math.inf
    best_subset = candidates[-1]
    for subset in candidates:
        coefficients = _fit_centre_line(forward[subset], left[subset])
        residual = np.abs(left - np.polyval(coefficients, forward))
        cost = float(np.sum(np.minimum(residual, _MIN_RESIDUAL_GATE_M) ** 2))
        if cost < best_cost:
            best_cost = cost
            best_subset = subset

    coefficients = _fit_centre_line(forward[best_subset], left[best_subset])
    residual = np.abs(left - np.polyval(coefficients, forward))
    scale = _MAD_TO_SIGMA * float(np.median(residual[best_subset]))
    return residual <= max(_OUTLIER_SIGMAS * scale, _MIN_RESIDUAL_GATE_M)


def _consistent_width(width: np.ndarray) -> np.ndarray:
    """Mark rows whose measured lane width agrees with the frame's typical width.

    A lane has one width along its length, so a row far from the median saw a wrong
    boundary. The gate is relative to this frame, not a lane width assumed for a world.
    """
    median = float(np.median(width))
    spread = _MAD_TO_SIGMA * float(np.median(np.abs(width - median)))
    return np.abs(width - median) <= max(_OUTLIER_SIGMAS * spread, _MIN_WIDTH_GATE_M)


class LaneTracker:
    """Turns a segmentation mask into lane geometry.

    The tracker carries the lane width and the last plausible centre at the controller's
    look-ahead point. The width is measured in the most recent valid frame with both
    boundaries in view; the centre rejects a candidate that jumps across more than half
    that lane while the memory is current. Comparing where the controller steers, rather
    than the fit extrapolated back beneath the camera, prevents an intersection opening
    from becoming a confident adjacent lane without rejecting a correctly fitted bend.

    Mid-bend the field of view can lose one boundary from every row while the other stays
    visible; such a frame is measured afresh from the boundary in view, half a remembered
    lane width towards the centre, for at most ``_WIDTH_MEMORY_FRAMES`` extractions. With
    no remembered width, a frame without both boundaries is invalid exactly as before.
    """

    def __init__(self, camera: CameraIntrinsics) -> None:
        """Store the calibration needed to turn pixels into metres.

        Args:
            camera: Intrinsics plus the camera's height and pitch above the road.
                ``LaneResult.lateral_offset`` is reported in metres, and a mask on its
                own cannot produce metres: the mapping from image pixels to the ground
                plane comes from here.
        """
        self.camera = camera
        self._lane_width_m: float | None = None
        self._last_valid_lookahead_left_m: float | None = None
        self._extractions_since_width = 0

    def reset(self) -> None:
        """Forget the remembered lane width, for a simulation reset."""
        self._lane_width_m = None
        self._last_valid_lookahead_left_m = None
        self._extractions_since_width = 0

    def _one_boundary_samples(
        self, candidates: list[tuple[float, float, float]], *, lost_on_left: bool
    ) -> list[tuple[float, float, float]]:
        """Centre points from one boundary alone, using the remembered lane width.

        A row cuts the lane obliquely where the boundary bends, so each row's width is
        the remembered perpendicular width stretched by the boundary's local slope.
        """
        if self._lane_width_m is None or self._extractions_since_width > _WIDTH_MEMORY_FRAMES:
            return []
        if len(candidates) < _MIN_CENTRE_SAMPLES:
            return []
        known = np.asarray(sorted((f, k) for f, k, _ in candidates), dtype=np.float64)
        if np.ptp(known[:, 0]) < 1.0:
            return []
        agreeing = _trimmed_inliers(known[:, 0], known[:, 1])
        curvature, slope, _ = _fit_centre_line(known[agreeing, 0], known[agreeing, 1])
        towards_centre = 1.0 if lost_on_left else -1.0
        samples = []
        for forward, known_left in known[agreeing]:
            row_width = self._lane_width_m * math.hypot(1.0, 2.0 * curvature * forward + slope)
            centre = known_left + towards_centre * row_width / 2.0
            samples.append((float(forward), float(centre), row_width))
        return samples

    def extract(self, mask: np.ndarray) -> LaneResult:
        """Fit a lane centre line and measure the ego offset and heading error.

        Args:
            mask: ``(H, W)`` mask of :class:`~avnav.core.common.SegmentationClass`
                values, produced by :class:`~avnav.core.perception.segmenter.Segmenter`.
                ``ROAD`` gives the drivable area and ``LANE_LINE`` the markings; they
                are separate classes precisely so this method can use both.

        Returns:
            A :class:`~avnav.core.common.LaneResult` in the camera's ground-point
            frame. The lateral offset and heading are evaluated at ``forward=0`` of
            that frame, the road point beneath the camera, which lies
            ``camera.forward_offset_m`` ahead of the vehicle origin (rear-axle
            centre); they are extrapolated from the visible look-ahead samples rather
            than directly observed there. The centreline uses the same frame. When the
            lane cannot be found,
            the result carries ``valid=False`` rather than a guessed offset. An
            invalid result still reports the measured confidence for diagnostics.

        Raises:
            ValueError: If ``mask`` is not a two-dimensional class-index mask.
        """
        if mask.ndim != 2:
            raise ValueError(f"mask must be 2-D, got shape {mask.shape}")

        allowed_classes = [member.value for member in SegmentationClass]
        unknown_classes = np.setdiff1d(np.unique(mask), allowed_classes)
        if unknown_classes.size:
            raise ValueError(f"unknown segmentation class values: {unknown_classes.tolist()}")

        self._extractions_since_width += 1
        drivable_mask = (mask == SegmentationClass.ROAD) | (mask == SegmentationClass.LANE_LINE)
        if not np.any(drivable_mask):
            return _invalid_result(drivable_mask)

        right_border = mask.shape[1] - 1
        samples: list[tuple[float, float, float]] = []
        dividers: list[tuple[float, float]] = []
        edges: list[tuple[float, float]] = []
        divider_lost: list[tuple[float, float, float]] = []
        edge_lost: list[tuple[float, float, float]] = []
        eligible_rows = 0
        for row in range(mask.shape[0]):
            row_ground = _ground_coordinates(self.camera.cx, row, self.camera)
            if row_ground is None:
                continue
            forward = row_ground[0]
            if not _MIN_LOOKAHEAD_M <= forward <= _MAX_LOOKAHEAD_M:
                continue
            eligible_rows += 1

            labels = mask[row]
            columns = _ego_lane_columns(labels)
            if columns is None:
                edge_column = _edge_with_clipped_divider(labels)
                if edge_column is not None:
                    known = _ground_coordinates(edge_column, row, self.camera)
                    border = _ground_coordinates(0.0, row, self.camera)
                    if known is not None and border is not None:
                        divider_lost.append((forward, known[1], border[1]))
                    continue
                divider_column = _divider_with_clipped_edge(labels)
                if divider_column is not None:
                    known = _ground_coordinates(divider_column, row, self.camera)
                    border = _ground_coordinates(right_border, row, self.camera)
                    if known is not None and border is not None:
                        edge_lost.append((forward, known[1], border[1]))
                continue
            divider_ground = _ground_coordinates(columns[0], row, self.camera)
            edge_ground = _ground_coordinates(columns[1], row, self.camera)
            if divider_ground is None or edge_ground is None:
                continue
            lane_centre_left = (divider_ground[1] + edge_ground[1]) / 2.0
            lane_width = divider_ground[1] - edge_ground[1]
            samples.append((forward, lane_centre_left, lane_width))
            dividers.append((forward, divider_ground[1]))
            edges.append((forward, edge_ground[1]))

        lost_on_left = len(divider_lost) >= len(edge_lost)
        dominant_boundary = divider_lost if lost_on_left else edge_lost
        # Prefer the remembered-width path only for the city right-bend failure this
        # fallback addresses.  Left bends already combine bounded rows with clipped
        # divider rows below; replacing those samples regresses the baseline bend.
        prefer_one_boundary = not lost_on_left and len(dominant_boundary) >= 2 * len(samples)
        one_boundary_samples = self._one_boundary_samples(
            dominant_boundary, lost_on_left=lost_on_left
        )
        one_boundary = len(samples) < _MIN_CENTRE_SAMPLES or (
            prefer_one_boundary and len(one_boundary_samples) >= _MIN_CENTRE_SAMPLES
        )
        if one_boundary:
            samples = one_boundary_samples
            if len(samples) < _MIN_CENTRE_SAMPLES:
                return _invalid_result(drivable_mask)
        else:
            bounded = list(samples)
            samples.extend(_one_sided_samples(bounded, dividers, divider_lost, lost_on_left=True))
            samples.extend(_one_sided_samples(bounded, edges, edge_lost, lost_on_left=False))

        points = np.asarray(sorted(samples), dtype=np.float64)
        points = points[_consistent_width(points[:, 2])]
        if len(points) < _MIN_CENTRE_SAMPLES or np.ptp(points[:, 0]) < 1.0:
            return _invalid_result(drivable_mask)

        forward = points[:, 0]
        left = points[:, 1]
        inliers = _trimmed_inliers(forward, left)
        inlier_forward = forward[inliers]
        inlier_left = left[inliers]
        if inlier_forward.size < _MIN_CENTRE_SAMPLES or np.ptp(inlier_forward) < 1.0:
            return _invalid_result(drivable_mask)

        curvature, slope, intercept = _fit_centre_line(inlier_forward, inlier_left)
        fitted_left = curvature * inlier_forward**2 + slope * inlier_forward + intercept
        residual = inlier_left - fitted_left
        fit_quality = math.exp(-float(np.sqrt(np.mean(residual**2))) / 0.5)
        coverage = inlier_forward.size / max(eligible_rows, 1)
        confidence = max(0.0, min(1.0, coverage * fit_quality))

        # A numerically solvable fit is not necessarily safe to control from. Keep the
        # measured confidence for diagnostics, but do not expose guessed geometry as
        # valid when the evidence is weak, when no clear majority of points agrees on
        # one centre line, or when the agreeing points are too short to extrapolate.
        ambiguous = inlier_forward.size < _MIN_INLIER_FRACTION * forward.size
        minimum_span = _MIN_ONE_BOUNDARY_SPAN_M if one_boundary else _MIN_INLIER_SPAN_M
        too_short = np.ptp(inlier_forward) < minimum_span
        if confidence < _MIN_VALID_CONFIDENCE or ambiguous or too_short:
            return _invalid_result(drivable_mask, confidence=confidence)

        # An opening at the right of an intersection resembles a clipped right edge,
        # but puts the reconstructed centre in the adjacent lane. Compare the point
        # the controller pursues, not the x=0 intercept: the latter is an unsupported
        # extrapolation and can jump on a correctly fitted bend. A real car cannot move
        # the pursued centre across half a lane between semantic samples. Keep this
        # temporal check only while the width that defines that lane is still current.
        lateral_offset = -float(intercept)
        heading_error = -math.atan(float(slope))
        lookahead_left = float(np.interp(_PLAUSIBILITY_LOOKAHEAD_M, inlier_forward, fitted_left))
        if (
            self._lane_width_m is not None
            and self._last_valid_lookahead_left_m is not None
            and self._extractions_since_width <= _WIDTH_MEMORY_FRAMES
            and abs(lookahead_left - self._last_valid_lookahead_left_m)
            > _MAX_CENTRE_JUMP_LANE_WIDTHS * self._lane_width_m
        ):
            return _invalid_result(drivable_mask, confidence=confidence)

        if not one_boundary:
            # Row widths are cut obliquely where the centre line bends; the lane's own
            # width is the perpendicular one, which is what a later frame can reuse.
            local_slope = 2.0 * curvature * points[:, 0] + slope
            self._lane_width_m = float(np.median(points[:, 2] / np.hypot(1.0, local_slope)))
            self._extractions_since_width = 0

        # The fitted centre line is expressed in vehicle axes. If it lies to the left
        # of the ego at x=0, the ego is right of it, so both contract signs are negated.
        self._last_valid_lookahead_left_m = lookahead_left
        stride = max(1, inlier_forward.size // 32)
        centreline = [
            (float(x), float(y))
            for x, y in zip(inlier_forward[::stride], inlier_left[::stride], strict=True)
        ]
        return LaneResult(
            lateral_offset=lateral_offset,
            heading_error=heading_error,
            centreline=centreline,
            drivable_mask=drivable_mask,
            confidence=confidence,
            valid=True,
        )

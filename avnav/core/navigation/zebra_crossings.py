"""Zebra crossings ahead, from the semantic mask and ego-motion (#30, #32). Workstream E.

The give-way rule (Workstream C, #32) needs the near and far edges of a crossing, from
the rear axle. No new model is needed: the segmenter labels a crossing's stripes
``LANE_LINE``, and they cover the road ahead far more densely than any lane marking.

**Measuring.** The mask is projected onto a flat road with the camera's calibration
(:func:`~avnav.core.navigation.intersection_navigator.ground_grid`, as the navigator
does). A corridor ``corridor_half_width_m`` either side of the car's heading is cut into
``bin_m`` steps ahead of the rear axle, and each step's share of ``LANE_LINE`` pixels is
taken. The corridor is narrower than any lane, so the lane's own boundary lines stay
outside it while the car is in its lane. A crossing is a run of steps at or above
``min_share``, gaps of up to ``max_gap_bins`` allowed, at least ``min_length_m`` long:

- in the city, steps on a crossing measure 0.45–0.60, from about 33 m away until the car
  is on it, and plain road 0.00–0.10;
- a lane dash crossing the corridor fills one step at most, and a stop line one or two,
  so neither makes a run of 2 m.

An edge is *seen* when a measured step without stripes lies beyond it: between it and the
car for the near edge, past it for the far edge. Otherwise it is a bound, in the direction
:class:`~avnav.core.common.ZebraCrossing` promises:

- **A hidden near edge is an upper bound.** The run starts at the nearest ground in view
  (about 8 m ahead of the rear axle), so the stripes start there or nearer.
- **A far edge is a lower bound** when the run reaches the farthest ground in view, or
  when it lies beyond ``max_seen_m``. One image row there spans 0.4–0.7 m, and the
  thinning stripes fall below ``min_share``: in the city the far edge then read up to
  4.4 m short.

**A crossing whose near edge lies beyond** ``max_seen_m`` **is not reported** until the car is
closer. There the near edge read 0.3–1.3 m off, in no guaranteed direction, so it would be
neither a measurement nor a bound.

**Carrying.** Every tick both edges are moved with ego-motion, as the lane map moves its
points. So the near edge keeps its distance after it has passed into the blind zone in
front of the bumper, and the far part of the same crossing, still in view, updates the
crossing rather than starting a new one. A measurement overlapping the tracked crossing
within ``same_crossing_m`` is the same crossing; a separate one nearer than it replaces
it. The crossing is dropped:

- when ego-motion is missing or invalid, since a stale distance must not reach the rule;
- once its far edge is ``drop_behind_m`` behind the rear axle;
- after ``max_misses`` fresh masks in a row show no crossing where one should be in view.

**Measured** on the city crossing at (45, −26), driven at 5 m/s on the right demo route,
against its painted stripes (which start 1.4 m beyond the node's 20 x 8 m box):

- first reported, with its near edge seen, 28 m ahead of the rear axle in closed loop
  (33 m, as bounds, before crossings beyond ``max_seen_m`` were held back);
- shadow run (pipeline logging only, motion from GPS): both edges within 0.3 m from 25 m
  in, and carried through the blind zone within 0.2 m until the car had passed;
- closed loop at 5–7.8 m/s, with asynchronous perception and the gyro odometry: the seen
  near edge −0.44 m on average (−0.73 to +0.54 m), so reported slightly nearer, the safe
  side for a stop; the far edge +0.05 m (−1.10 to +0.61 m), and every far edge reported
  as a bound (100 ticks) was below the true one;
- no crossing reported anywhere else on that route or on the left demo route.

**Limitations:**

- A crossing just past an intersection, met while the car is still turning, lies beside
  the heading and is not seen: crossing(1) on the left demo route showed only 1 m of
  stripes in the corridor before it was under the bumper.

- Distances run along the car's heading, not along a curved path. The city's crossings
  are on straight road, but one in a bend would be measured where the heading meets it.
- A flat road is assumed, as the lane tracker and the navigator assume.
- A crossing hidden by a vehicle in the corridor is not seen until the vehicle moves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from avnav.core.common import CameraIntrinsics, EgoMotion, SegmentationClass, ZebraCrossing
from avnav.core.navigation.intersection_navigator import ground_grid

_LANE_LINE = int(SegmentationClass.LANE_LINE)


@dataclass(frozen=True)
class CrossingMeasurement:
    """One mask's crossing, from the rear axle along the heading at that mask's capture."""

    near_m: float  # Start of the run of striped steps.
    far_m: float  # End of the run.
    near_seen: bool  # A measured plain step lies between the car and the run.
    far_seen: bool  # A measured plain step lies beyond the run.
    view_near_m: float  # Nearest measured ground in the corridor.
    view_far_m: float  # Farthest measured ground in the corridor.


@dataclass
class _Track:
    near_m: float
    far_m: float
    near_seen: bool
    far_seen: bool
    measured_at_s: float
    far_from_full_view: bool = False  # The far edge came from a view with the near edge.
    misses: int = 0


class ZebraCrossingTracker:
    """Measures the nearest zebra crossing ahead and carries it with ego-motion.

    Args:
        corridor_half_width_m: Half width of the corridor along the heading, in metres;
            narrower than half a lane, so the lane's own lines stay outside it.
        bin_m: Length of one step along the heading, in metres.
        max_range_m: Farthest ground used, ahead of the rear axle; beyond it a step has
            too few pixels to measure.
        max_seen_m: Farthest a near edge may be for the crossing to be reported, and a far
            edge to count as seen; a far edge beyond it is a lower bound.
        min_bin_pixels: Fewer corridor pixels than this leave a step unmeasured.
        min_share: Share of ``LANE_LINE`` pixels at which a step counts as striped.
        min_length_m: Shortest run of striped steps that is a crossing.
        max_gap_bins: Unstriped steps allowed inside a run.
        same_crossing_m: Tolerance within which a measurement overlapping the tracked
            crossing is the same crossing.
        drop_behind_m: The crossing is dropped once its far edge is this far ahead of the
            rear axle, so negative: behind it.
        max_misses: Fresh masks in a row without a crossing where the tracked one should
            be in view, after which it is dropped.
        edge_margin_m: A seen near edge closer than this to the nearest ground in view is
            not used: the first steps are cut by the image's bottom edge.
    """

    def __init__(
        self,
        *,
        corridor_half_width_m: float = 1.0,
        bin_m: float = 0.5,
        max_range_m: float = 40.0,
        max_seen_m: float = 30.0,
        min_bin_pixels: int = 20,
        min_share: float = 0.25,
        min_length_m: float = 2.0,
        max_gap_bins: int = 1,
        same_crossing_m: float = 3.0,
        drop_behind_m: float = -1.0,
        max_misses: int = 3,
        edge_margin_m: float = 1.0,
    ) -> None:
        for name, value in (
            ("corridor_half_width_m", corridor_half_width_m),
            ("bin_m", bin_m),
            ("max_range_m", max_range_m),
            ("max_seen_m", max_seen_m),
            ("min_length_m", min_length_m),
            ("same_crossing_m", same_crossing_m),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}")
        if not 0.0 < min_share <= 1.0:
            raise ValueError(f"min_share must be within (0, 1], got {min_share!r}")
        if not math.isfinite(drop_behind_m) or drop_behind_m > 0.0:
            raise ValueError(
                f"drop_behind_m must be finite and not positive, got {drop_behind_m!r}"
            )
        if not math.isfinite(edge_margin_m) or edge_margin_m < 0.0:
            raise ValueError(
                f"edge_margin_m must be finite and not negative, got {edge_margin_m!r}"
            )
        if min_bin_pixels < 1 or max_gap_bins < 0 or max_misses < 1:
            raise ValueError(
                "min_bin_pixels and max_misses must be positive, and max_gap_bins not negative"
            )
        self.corridor_half_width_m = corridor_half_width_m
        self.bin_m = bin_m
        self.max_range_m = max_range_m
        self.max_seen_m = max_seen_m
        self.min_bin_pixels = min_bin_pixels
        self.min_share = min_share
        self.min_length_m = min_length_m
        self.max_gap_bins = max_gap_bins
        self.same_crossing_m = same_crossing_m
        self.drop_behind_m = drop_behind_m
        self.max_misses = max_misses
        self.edge_margin_m = edge_margin_m
        self._grid: tuple[np.ndarray, np.ndarray] | None = None
        self._grid_for: tuple[tuple[int, int], CameraIntrinsics] | None = None
        self.reset()

    def reset(self) -> None:
        """Forget the tracked crossing, as on a world reset."""
        self._track: _Track | None = None
        self.last_measurement: CrossingMeasurement | None = None

    def _ground(
        self, shape: tuple[int, int], camera: CameraIntrinsics
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._grid is None or self._grid_for != (shape, camera):
            self._grid = ground_grid(shape, camera)
            self._grid_for = (shape, camera)
        return self._grid

    def measure(self, mask: np.ndarray, camera: CameraIntrinsics) -> CrossingMeasurement | None:
        """The nearest crossing in one mask, or ``None``; changes no tracked state.

        Args:
            mask: Semantic class per pixel (:class:`~avnav.core.common.SegmentationClass`).
            camera: The calibration the mask was captured with.
        """
        forward, left = self._ground(mask.shape, camera)
        corridor = (
            np.isfinite(forward)
            & (np.abs(left) <= self.corridor_half_width_m)
            & (forward < self.max_range_m)
        )
        if not corridor.any():
            return None
        steps = (forward[corridor] / self.bin_m).astype(int)
        pixels = np.bincount(steps)
        lines = np.bincount(steps, weights=mask[corridor] == _LANE_LINE, minlength=len(pixels))
        measured = pixels >= self.min_bin_pixels
        if not measured.any():
            return None
        share = np.where(measured, lines / np.maximum(pixels, 1), 0.0)
        striped = measured & (share >= self.min_share)
        first, last = int(np.argmax(measured)), int(len(measured) - 1 - np.argmax(measured[::-1]))
        min_steps = math.ceil(self.min_length_m / self.bin_m - 1e-9)
        k = first
        while k <= last:
            if not striped[k]:
                k += 1
                continue
            start = end = k
            gap = 0
            j = k + 1
            while j <= last:
                if striped[j]:
                    end, gap = j, 0
                elif gap < self.max_gap_bins:
                    gap += 1
                else:
                    break
                j += 1
            if end - start + 1 >= min_steps:
                if start * self.bin_m > self.max_seen_m:
                    return None  # Too far to tell where it starts: held back (see above).
                near_seen = bool(measured[first:start].any())
                far_seen = (
                    bool(measured[end + 1 : last + 1].any())
                    and (end + 1) * self.bin_m <= self.max_seen_m
                )
                # A bound is taken on the conservative side of its step, so it holds
                # exactly, not just to within one step: a hidden near edge at the end of
                # the first striped step, a far edge that is only a bound at the start of
                # the last one.
                self.last_measurement = CrossingMeasurement(
                    near_m=(start + (0 if near_seen else 1)) * self.bin_m,
                    far_m=(end + (1 if far_seen else 0)) * self.bin_m,
                    near_seen=near_seen,
                    far_seen=far_seen,
                    view_near_m=first * self.bin_m,
                    view_far_m=(last + 1) * self.bin_m,
                )
                return self.last_measurement
            k = end + 1
        return None

    def advance(self, motion: EgoMotion | None) -> None:
        """Move the tracked crossing into this tick's vehicle frame, or drop it.

        ``None`` or invalid motion drops it: carried without motion, its distances would
        go stale while the car moves.
        """
        track = self._track
        if track is None:
            return
        if motion is None or not motion.valid:
            self._track = None
            return
        track.near_m = motion.transform_point(track.near_m, 0.0)[0]
        track.far_m = max(track.near_m, motion.transform_point(track.far_m, 0.0)[0])
        if track.far_m < self.drop_behind_m:
            self._track = None

    def observe(
        self,
        mask: np.ndarray,
        camera: CameraIntrinsics,
        timestamp: float,
        since_capture: EgoMotion | None = None,
    ) -> None:
        """Fuse one fresh mask into the tracked crossing.

        Args:
            mask: The fresh semantic mask.
            camera: The calibration it was captured with.
            timestamp: This tick's time, in seconds.
            since_capture: The motion from the mask's capture to this tick, for a mask
                perceived asynchronously; ``None`` when it was captured on this tick. An
                invalid motion leaves the mask unused, as it cannot be placed.
        """
        found = self.measure(mask, camera)
        if since_capture is not None:
            if not since_capture.valid:
                return
            shift = since_capture.transform_point
            if found is not None:
                found = CrossingMeasurement(
                    near_m=shift(found.near_m, 0.0)[0],
                    far_m=shift(found.far_m, 0.0)[0],
                    near_seen=found.near_seen,
                    far_seen=found.far_seen,
                    view_near_m=shift(found.view_near_m, 0.0)[0],
                    view_far_m=shift(found.view_far_m, 0.0)[0],
                )
        track = self._track
        if found is None:
            view_near = self._view_near_m(mask.shape, camera, since_capture)
            if track is not None and track.far_m > view_near + self.min_length_m:
                track.misses += 1
                if track.misses >= self.max_misses:
                    self._track = None
            return
        near_usable = found.near_seen and found.near_m >= found.view_near_m + self.edge_margin_m
        if track is None or found.far_m < track.near_m - self.same_crossing_m:
            # Nothing tracked, or a separate crossing nearer than the tracked one.
            self._track = _Track(
                near_m=found.near_m,
                far_m=found.far_m,
                near_seen=found.near_seen,
                far_seen=found.far_seen,
                measured_at_s=timestamp,
                far_from_full_view=found.far_seen and near_usable,
            )
            return
        overlaps = (
            found.near_m <= track.far_m + self.same_crossing_m
            and found.far_m >= track.near_m - self.same_crossing_m
        )
        if not overlaps:
            return  # A separate crossing beyond the tracked one: the nearer one matters.
        # Near edge: only where it is clear of the image's bottom edge. Far edge: once it
        # has been measured with the whole crossing in view, only such views update it;
        # with the near part already in the blind zone, the stripes' far end read short.
        if near_usable:
            track.near_m, track.near_seen = found.near_m, True
        elif not track.near_seen:
            track.near_m = min(track.near_m, found.near_m)
        if found.far_seen and (near_usable or not track.far_from_full_view):
            track.far_m, track.far_seen = found.far_m, True
            track.far_from_full_view = track.far_from_full_view or near_usable
        elif not track.far_seen:
            track.far_m = max(track.far_m, found.far_m)
        track.far_m = max(track.far_m, track.near_m)
        track.measured_at_s = timestamp
        track.misses = 0

    def _view_near_m(
        self, shape: tuple[int, int], camera: CameraIntrinsics, since: EgoMotion | None
    ) -> float:
        forward, left = self._ground(shape, camera)
        corridor = np.isfinite(forward) & (np.abs(left) <= self.corridor_half_width_m)
        near = float(forward[corridor].min()) if corridor.any() else math.inf
        if since is not None and since.valid and math.isfinite(near):
            near = since.transform_point(near, 0.0)[0]
        return near

    def crossing(self, timestamp: float, *, on_route: bool) -> ZebraCrossing | None:
        """The tracked crossing at ``timestamp``, or ``None``.

        Args:
            timestamp: This tick's time, in seconds.
            on_route: Whether the navigator is driving a route through an intersection
                on this tick; passed through, never latched.
        """
        track = self._track
        if track is None:
            return None
        return ZebraCrossing(
            near_m=track.near_m,
            far_m=track.far_m,
            near_seen=track.near_seen,
            far_seen=track.far_seen,
            measured=track.measured_at_s == timestamp,
            age_s=max(0.0, timestamp - track.measured_at_s),
            on_route=on_route,
        )

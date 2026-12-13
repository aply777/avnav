"""SORT multi-object tracker with per-track closing speed and time to collision. Workstream B.

Each track carries an 8-D constant-velocity Kalman filter over its box ``(c_x, c_y, w, h)``
and their rates, and a 1-D filter over its planar depth ``(d, d_dot)``. Association is by
Hungarian assignment on ``1 - IoU`` between same-class boxes, so a track keeps its identity
through a short occlusion instead of depending on the previous frame's overlap alone.
:class:`OcclusionTracker` adds ByteTrack's two stages and recovers a pedestrian whose box
reappears too far from the prediction for any overlap (issue #62, T3).

Two entry points keep the tracker usable between detector refreshes: :meth:`SortTracker.predict`
advances every track to a time without a detection, and :meth:`SortTracker.update` corrects
them with this frame's detections. ``predict`` reports no distance because nothing was
measured; ``update`` reports a coasting track's predicted distance, flagged by
``time_since_update > 0``.

Noise and gate values below are placeholders pending tuning on the replay recordings.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from avnav.core.common import ObjectClass, TrackedObject
from avnav.core.perception.detector import _iou as box_iou
from avnav.core.perception.distance import (
    MIN_CLOSING_SPEED_MPS,
    estimate_distance,
    time_to_collision,
)

_BOX_PROCESS_NOISE = 1.0
_BOX_MEASUREMENT_NOISE = 4.0
_BOX_INITIAL_VELOCITY_VARIANCE = 1000.0
_DEPTH_PROCESS_NOISE = 0.5
_DEPTH_MEASUREMENT_SD_M = 0.1
_DEPTH_INITIAL_VELOCITY_VARIANCE = 100.0
_INVALID_COST = 2.0
"""Cost of a same-class pair below the IoU gate, above any valid cost in [0, 1]."""

NOMINAL_HEIGHT_M = {ObjectClass.PEDESTRIAN: 1.75}
"""Typical height of a class, which turns a box's pixel height into a metre scale.

Recovery measures how far a lost object may have moved in metres and needs the scale of
the image where it was last seen. A partly hidden pedestrian loses width, not height, so
its box height still gives the scale.
"""

MAX_TARGET_SPEED_MPS = 20.0
"""Generous bound on a target's own speed, for the depth-jump limit.

It is not a tuned value: an oncoming car in the closed-loop tests closes at 20 m/s, and any
depth change that needs more than this plus the ego speed is a bad measurement.
"""

FALLBACK_EGO_SPEED_MPS = 15.0
"""Ego speed assumed by the depth-jump limit when the caller gives none (or a non-finite one).

Conservative, above the speeds this car drives at, so a caller that does not pass the speed
still gets jump protection rather than none.
"""

JUMP_NOISE_SDS = 5.0
"""Measurement standard deviations added to the depth-jump limit, so noise never trips it."""

CLOSING_SPEED_WARMUP_UPDATES = 3
"""Consecutive accepted depth updates before a closing speed is reported.

The velocity is unobserved at the first update, so after two the estimate is a raw
two-point difference of noisy depths. One bad first measurement (28.2 m, then 16.5 m, in a
right-bend run) read as 30 m/s and produced a spurious STOP. Three updates give the filter
one extra correction to settle before safety may act on the speed.
"""


def _to_centre_size(bbox: tuple[float, float, float, float]) -> np.ndarray:
    x_min, y_min, x_max, y_max = bbox
    return np.array([(x_min + x_max) / 2, (y_min + y_max) / 2, x_max - x_min, y_max - y_min])


def _to_bbox(state: np.ndarray) -> tuple[float, float, float, float]:
    cx, cy = state[0], state[1]
    half_w, half_h = max(state[2], 1e-6) / 2, max(state[3], 1e-6) / 2
    return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)


class _BoxFilter:
    """Constant-velocity Kalman filter over ``(c_x, c_y, w, h, c_x', c_y', w', h')``."""

    def __init__(self, bbox: tuple[float, float, float, float]) -> None:
        self.x = np.concatenate([_to_centre_size(bbox), np.zeros(4)])
        self.P = np.diag([_BOX_MEASUREMENT_NOISE] * 4 + [_BOX_INITIAL_VELOCITY_VARIANCE] * 4)

    def predict(self, dt: float) -> None:
        transition = np.eye(8)
        transition[:4, 4:] = dt * np.eye(4)
        self.x = transition @ self.x
        self.P = transition @ self.P @ transition.T + _BOX_PROCESS_NOISE * dt * np.eye(8)

    def correct(self, bbox: tuple[float, float, float, float]) -> None:
        observation = np.hstack([np.eye(4), np.zeros((4, 4))])
        innovation = _to_centre_size(bbox) - observation @ self.x
        covariance = observation @ self.P @ observation.T + _BOX_MEASUREMENT_NOISE * np.eye(4)
        gain = self.P @ observation.T @ np.linalg.inv(covariance)
        self.x = self.x + gain @ innovation
        self.P = (np.eye(8) - gain @ observation) @ self.P

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return _to_bbox(self.x)


class ClosingSpeedFilter:
    """1-D Kalman filter over planar depth ``(d, d_dot)``; closing speed is ``-d_dot``.

    A ``None`` or non-finite measurement is a predict-only step. The closing speed is
    withheld until :data:`CLOSING_SPEED_WARMUP_UPDATES` measurements have been fused since
    the filter was created or last re-initialised, because the velocity is unobserved before
    that.

    A measurement further from the prediction than a vehicle could have moved (see
    :meth:`correct`) re-initialises the filter on that measurement and restarts the warm-up.

    Known limitation: once the filter has converged, one bad measurement inside that jump
    limit (5 m closer at 4 m/s, against a limit of 5.3 m) is fused rather than restarted,
    and the closing speed reads too high for one frame. Gating on the filter's own
    innovation covariance once the velocity has converged would catch it.
    """

    def __init__(
        self,
        process_noise: float = _DEPTH_PROCESS_NOISE,
        measurement_sd_m: float = _DEPTH_MEASUREMENT_SD_M,
    ) -> None:
        self._process_noise = process_noise
        self._measurement_sd = measurement_sd_m
        self._measurement_variance = measurement_sd_m**2
        self._x: np.ndarray | None = None
        self._P = np.zeros((2, 2))
        self._updates = 0
        self._since_correct_s = 0.0

    def predict(self, dt: float) -> None:
        if self._x is None:
            return
        transition = np.array([[1.0, dt], [0.0, 1.0]])
        noise = self._process_noise * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
        self._x = transition @ self._x
        self._P = transition @ self._P @ transition.T + noise
        self._since_correct_s += dt

    def correct(self, depth_m: float | None, *, ego_speed_mps: float | None = None) -> None:
        """Fuse one depth measurement.

        Args:
            depth_m: Measured planar depth, or ``None`` / non-finite for no measurement.
            ego_speed_mps: Ego speed, for the depth-jump limit. ``None`` or non-finite uses
                :data:`FALLBACK_EGO_SPEED_MPS`.

        A measurement that differs from the prediction by more than
        ``(|ego speed| + MAX_TARGET_SPEED_MPS) * dt + JUMP_NOISE_SDS * sd``, with ``dt`` the
        time since the last correction, is not trusted over the history: the filter restarts
        on it with the velocity cleared. It is not rejected, because the earlier measurement
        may be the wrong one.
        """
        if depth_m is None or not math.isfinite(depth_m):
            return
        if self._x is not None and abs(depth_m - self._x[0]) > self._jump_limit_m(ego_speed_mps):
            self._x = None
        self._since_correct_s = 0.0
        if self._x is None:
            self._x = np.array([depth_m, 0.0])
            self._P = np.diag([self._measurement_variance, _DEPTH_INITIAL_VELOCITY_VARIANCE])
            self._updates = 1
            return
        innovation_variance = self._P[0, 0] + self._measurement_variance
        gain = self._P[:, 0] / innovation_variance
        self._x = self._x + gain * (depth_m - self._x[0])
        self._P = self._P - np.outer(gain, self._P[0, :])
        self._updates += 1

    def _jump_limit_m(self, ego_speed_mps: float | None) -> float:
        if ego_speed_mps is None or not math.isfinite(ego_speed_mps):
            ego_speed_mps = FALLBACK_EGO_SPEED_MPS
        reach_m = (abs(ego_speed_mps) + MAX_TARGET_SPEED_MPS) * self._since_correct_s
        return reach_m + JUMP_NOISE_SDS * self._measurement_sd

    @property
    def distance_m(self) -> float | None:
        return None if self._x is None else float(self._x[0])

    @property
    def closing_speed(self) -> float | None:
        if self._updates < CLOSING_SPEED_WARMUP_UPDATES or self._x is None:
            return None
        return -float(self._x[1])


def assign_pairs(cost: np.ndarray) -> list[tuple[int, int]]:
    """Minimum-cost assignment of rows to columns (Hungarian, potentials form).

    Args:
        cost: ``(rows, cols)`` cost matrix. Rectangular shapes are accepted.

    Returns:
        ``(row, col)`` pairs covering every row or every column, whichever is fewer.
    """
    if cost.size == 0:
        return []
    transposed = cost.shape[0] > cost.shape[1]
    matrix = cost.T if transposed else cost
    rows, cols = matrix.shape

    row_potential = np.zeros(rows + 1)
    col_potential = np.zeros(cols + 1)
    col_match = np.zeros(cols + 1, dtype=int)
    way = np.zeros(cols + 1, dtype=int)
    for row in range(1, rows + 1):
        col_match[0] = row
        current = 0
        minimum = np.full(cols + 1, math.inf)
        used = np.zeros(cols + 1, dtype=bool)
        while True:
            used[current] = True
            matched_row = col_match[current]
            delta = math.inf
            next_col = 0
            for col in range(1, cols + 1):
                if used[col]:
                    continue
                reduced = (
                    matrix[matched_row - 1, col - 1]
                    - row_potential[matched_row]
                    - col_potential[col]
                )
                if reduced < minimum[col]:
                    minimum[col] = reduced
                    way[col] = current
                if minimum[col] < delta:
                    delta = minimum[col]
                    next_col = col
            for col in range(cols + 1):
                if used[col]:
                    row_potential[col_match[col]] += delta
                    col_potential[col] -= delta
                else:
                    minimum[col] -= delta
            current = next_col
            if col_match[current] == 0:
                break
        while True:
            previous = way[current]
            col_match[current] = col_match[previous]
            current = previous
            if current == 0:
                break

    pairs = [(col_match[col] - 1, col - 1) for col in range(1, cols + 1) if col_match[col]]
    if transposed:
        return sorted((col, row) for row, col in pairs)
    return sorted(pairs)


def _associate(
    tracks: Sequence[_Track], detections: Sequence[TrackedObject], iou_gate: float
) -> list[tuple[int, int]]:
    cost = np.full((len(tracks), len(detections)), _INVALID_COST)
    for t, track in enumerate(tracks):
        for d, detection in enumerate(detections):
            if track.cls is not detection.cls:
                continue
            overlap = box_iou(track.box.bbox, detection.bbox)
            if overlap >= iou_gate:
                cost[t, d] = 1.0 - overlap
    return [(t, d) for t, d in assign_pairs(cost) if cost[t, d] < _INVALID_COST]


@dataclass
class _Track:
    track_id: int
    cls: ObjectClass
    score: float
    box: _BoxFilter
    depth: ClosingSpeedFilter
    last_t: float
    n_init: int
    seen_bbox: tuple[float, float, float, float]
    seen_t: float
    hits: int = 1
    age: int = 0
    misses: int = 0
    distance_m: float | None = None

    @property
    def confirmed(self) -> bool:
        return self.hits >= self.n_init


class SortTracker:
    """Tracks detected objects across frames with a constant-velocity Kalman filter.

    Args:
        max_age: A confirmed track survives this many consecutive detector frames without
            a match and is deleted on the next one. Predict-only steps do not count.
        n_init: Matched frames before a track is confirmed. Tentative tracks that miss
            once are deleted outright, so they never coast.
        iou_gate: Minimum IoU, between same-class boxes, for a detection to continue a track.
        min_closing_speed_mps: Closing speed below which the time to collision is undefined.
        high_score: ``None`` associates every detection in one round, as SORT does. A score
            switches on ByteTrack's two-stage association (Week 6, p.34-35; Lab 6
            Optional C): detections at or above it are matched to every track first, the
            weaker ones only to the tracks still unmatched and not lost, and only an
            unmatched strong detection starts a track. A partly occluded object scores low,
            so its box keeps the track it belongs to instead of starting a new one.
        recovery_speed_mps: Top speed per class, for a round that matches strong detections
            by centre distance instead of overlap, before any weak detection is matched. A
            track of the class still unmatched takes a same-class strong detection whose
            centre lies within the distance the class can move, at this speed plus
            ``recovery_margin_m``, since the track was last seen. Running before the weak
            round, it keeps a weak box at the prediction from taking a track whose strong
            box is back elsewhere. The
            distance is measured from the last observed box, not the prediction: a partly
            hidden object's box shifts as it disappears, so the predicted velocity can point
            the wrong way. Tentative tracks take part too: a distant pedestrian's box is a
            few pixels wide and moves about its own width a frame, so it never overlaps the
            last one enough to be confirmed by IoU. This is CenterPoint's class-specific
            distance gate (Yin et al., CVPR 2021). Only classes in
            :data:`NOMINAL_HEIGHT_M` can be recovered. ``None`` disables it.
        recovery_margin_m: Distance added to the recovery reach, for the box's own noise.
            With a recovery speed of zero it is a fixed radius, so the two cannot both be
            zero.
        lost_frames: Detector frames a track of a recoverable class is still kept after
            ``max_age``, unreported, so that a strong detection can bring it back with its
            id. This is ByteTrack's lost-track buffer: nothing is drawn or judged for safety
            meanwhile, so a longer occlusion costs no false boxes, and a weak box never
            revives a lost track.

    A timestamp earlier than the last one seen is treated as a simulation reset (Webots
    restarts its clock with the world), so no track survives into the new run.
    """

    def __init__(
        self,
        *,
        max_age: int = 5,
        n_init: int = 3,
        iou_gate: float = 0.3,
        min_closing_speed_mps: float = MIN_CLOSING_SPEED_MPS,
        high_score: float | None = None,
        recovery_speed_mps: dict[ObjectClass, float] | None = None,
        recovery_margin_m: float = 0.5,
        lost_frames: int = 0,
    ) -> None:
        for name, value in (("max_age", max_age), ("n_init", n_init), ("lost_frames", lost_frames)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {value!r}")
        if max_age < 0 or n_init < 1 or lost_frames < 0:
            raise ValueError("max_age and lost_frames must be non-negative and n_init at least 1")
        if not 0.0 < iou_gate <= 1.0:
            raise ValueError("iou_gate must be in (0, 1]")
        if not (math.isfinite(min_closing_speed_mps) and min_closing_speed_mps > 0.0):
            raise ValueError("min_closing_speed_mps must be finite and positive")
        if high_score is not None and not 0.0 < high_score <= 1.0:
            raise ValueError("high_score must be None or in (0, 1]")
        for cls, speed in (recovery_speed_mps or {}).items():
            if cls not in NOMINAL_HEIGHT_M:
                raise ValueError(f"no nominal height to recover {cls.value} tracks with")
            if not (math.isfinite(speed) and speed >= 0.0):
                raise ValueError("recovery speeds must be finite and non-negative")
        if not (math.isfinite(recovery_margin_m) and recovery_margin_m >= 0.0):
            raise ValueError("recovery_margin_m must be finite and non-negative")
        if recovery_margin_m == 0.0 and 0.0 in (recovery_speed_mps or {}).values():
            raise ValueError("recovery needs a positive reach: a speed or recovery_margin_m")
        self.recovery_speed_mps = dict(recovery_speed_mps or {})
        self.recovery_margin_m = recovery_margin_m
        self.lost_frames = lost_frames
        self.max_age = max_age
        self.n_init = n_init
        self.iou_gate = iou_gate
        self.min_closing_speed_mps = min_closing_speed_mps
        self.high_score = high_score
        self._tracks: list[_Track] = []
        self._next_track_id = 0
        self._last_t: float | None = None

    def reset(self) -> None:
        """Forget every track and restart ids, for a new run or a simulation reset."""
        self._tracks = []
        self._next_track_id = 0
        self._last_t = None

    def predict(self, t: float) -> list[TrackedObject]:
        """Advance every track to time ``t`` without a detection and report confirmed tracks.

        Every reported ``distance_m`` and ``ttc_s`` is ``None`` because nothing was measured,
        so this output is for display and association only. It must not replace the last
        measured objects in a safety check.
        """
        self._observe_clock(t)
        for track in self._tracks:
            self._advance(track, t)
        return self._report_predicted()

    def update(
        self,
        detections: Sequence[TrackedObject],
        depth: np.ndarray | None,
        t: float,
        *,
        ego_speed_mps: float | None = None,
    ) -> list[TrackedObject]:
        """Associate one detector frame with the tracks and report them.

        Args:
            detections: Same-class-aware boxes from the detector; ``track_id`` is ignored.
            depth: Depth image aligned with the detections, or ``None`` if unavailable.
            t: Frame timestamp in seconds.
            ego_speed_mps: Ego speed at ``t``, which bounds how far a depth measurement may
                jump between frames before a track's closing-speed filter restarts on it.
                ``None`` uses :data:`FALLBACK_EGO_SPEED_MPS`.

        Returns:
            Every confirmed track, plus tentative tracks (``hits < n_init``) that have a
            measured distance in this frame. A confirmed track that missed this frame
            coasts: its box and ``distance_m`` are Kalman predictions, and
            ``time_since_update`` counts the consecutive misses. ``closing_speed_mps`` and
            ``ttc_s`` are reported as usual.

            Identity and MOTA evaluation must use only tracks with ``hits >= n_init``;
            tentative tracks may still be fragments or false positives. Safety decisions
            may use every returned track, since a late warning costs more than an early one.
        """
        self._observe_clock(t)
        for track in self._tracks:
            self._advance(track, t)

        pairs, starters, recovered = self._match(detections, t)
        matched_tracks = {t_index for t_index, _ in pairs}

        for t_index, d_index in pairs:
            track = self._tracks[t_index]
            detection = detections[d_index]
            if t_index in recovered and track.misses > 0:
                # The velocity learnt while the object slid out of view is not to be
                # trusted; keep the identity and restart the motion from this box.
                track.box = _BoxFilter(detection.bbox)
            else:
                track.box.correct(detection.bbox)
            track.seen_bbox = detection.bbox
            track.seen_t = t
            track.hits += 1
            track.age += 1
            track.misses = 0
            track.score = detection.score
            track.distance_m = (
                estimate_distance(detection.bbox, depth) if depth is not None else None
            )
            track.depth.correct(track.distance_m, ego_speed_mps=ego_speed_mps)

        for index, track in enumerate(self._tracks):
            if index in matched_tracks:
                continue
            track.age = 0
            track.misses += 1

        survivors = []
        for index, track in enumerate(self._tracks):
            if index in matched_tracks:
                survivors.append(track)
            elif track.confirmed and track.misses <= self.max_age + self._lost_frames(track):
                survivors.append(track)
        self._tracks = survivors

        for d_index in starters:
            self._start_track(detections[d_index], depth, t)

        return self._report_updated()

    def _match(
        self, detections: Sequence[TrackedObject], t: float
    ) -> tuple[list[tuple[int, int]], list[int], set[int]]:
        """Return the (track, detection) pairs, the detections that start new tracks, and
        the tracks that the recovery round matched.

        Strong detections go first, by overlap and then by distance, so that a weak box at
        a track's prediction cannot take it while its strong box is back elsewhere. Weak
        detections then extend only tracks still unmatched and not lost: as in ByteTrack,
        a lost track comes back on a strong detection only.
        """
        if self.high_score is None:
            strong, weak = list(range(len(detections))), []
        else:
            strong = [d for d, det in enumerate(detections) if det.score >= self.high_score]
            weak = [d for d, det in enumerate(detections) if det.score < self.high_score]
        first = _associate(self._tracks, [detections[d] for d in strong], self.iou_gate)
        pairs = [(t_index, strong[d]) for t_index, d in first]

        recovered: set[int] = set()
        if self.recovery_speed_mps:
            matched_tracks = {t_index for t_index, _ in pairs}
            matched = {d_index for _, d_index in pairs}
            unmatched = [
                i
                for i, track in enumerate(self._tracks)
                if i not in matched_tracks and track.cls in self.recovery_speed_mps
            ]
            free = [d for d in strong if d not in matched]
            cost = np.full((len(unmatched), len(free)), _INVALID_COST)
            for row, i in enumerate(unmatched):
                for col, d in enumerate(free):
                    cost[row, col] = self._recovery_cost(self._tracks[i], detections[d], t)
            for row, col in assign_pairs(cost):
                if cost[row, col] < _INVALID_COST:
                    pairs.append((unmatched[row], free[col]))
                    recovered.add(unmatched[row])

        if weak:
            matched_tracks = {t_index for t_index, _ in pairs}
            left = [
                i
                for i, track in enumerate(self._tracks)
                if i not in matched_tracks and track.misses <= self.max_age
            ]
            second = _associate(
                [self._tracks[i] for i in left], [detections[d] for d in weak], self.iou_gate
            )
            pairs += [(left[i], weak[d]) for i, d in second]

        matched = {d_index for _, d_index in pairs}
        return sorted(pairs), [d for d in strong if d not in matched], recovered

    def _recovery_cost(self, track: _Track, detection: TrackedObject, t: float) -> float:
        """Centre distance over the reach since the track was last seen; invalid beyond 1."""
        if detection.cls is not track.cls:
            return _INVALID_COST
        x_min, y_min, x_max, y_max = track.seen_bbox
        metres_to_px = (y_max - y_min) / NOMINAL_HEIGHT_M[track.cls]
        reach_m = self.recovery_speed_mps[track.cls] * (t - track.seen_t) + self.recovery_margin_m
        seen = ((x_min + x_max) / 2, (y_min + y_max) / 2)
        d_x_min, d_y_min, d_x_max, d_y_max = detection.bbox
        now = ((d_x_min + d_x_max) / 2, (d_y_min + d_y_max) / 2)
        reach_px = reach_m * metres_to_px
        if reach_px <= 0.0:
            return _INVALID_COST  # a box of no height gives no metre scale to recover by
        ratio = math.hypot(now[0] - seen[0], now[1] - seen[1]) / reach_px
        return ratio if ratio <= 1.0 else _INVALID_COST

    def _start_track(self, detection: TrackedObject, depth: np.ndarray | None, t: float) -> None:
        track = _Track(
            track_id=self._next_track_id,
            cls=detection.cls,
            score=detection.score,
            box=_BoxFilter(detection.bbox),
            depth=ClosingSpeedFilter(),
            last_t=t,
            n_init=self.n_init,
            seen_bbox=detection.bbox,
            seen_t=t,
        )
        self._next_track_id += 1
        track.distance_m = estimate_distance(detection.bbox, depth) if depth is not None else None
        track.depth.correct(track.distance_m)
        self._tracks.append(track)

    def _observe_clock(self, t: float) -> None:
        if self._last_t is not None and t < self._last_t:
            self.reset()
        self._last_t = t

    def _advance(self, track: _Track, t: float) -> None:
        track.distance_m = None
        dt = t - track.last_t
        if dt <= 0.0:
            return
        track.box.predict(dt)
        track.depth.predict(dt)
        track.last_t = t

    def _lost_frames(self, track: _Track) -> int:
        return self.lost_frames if track.cls in self.recovery_speed_mps else 0

    def _report_predicted(self) -> list[TrackedObject]:
        return [
            self._to_object(track, distance_m=None)
            for track in self._tracks
            if track.confirmed and track.misses <= self.max_age
        ]

    def _report_updated(self) -> list[TrackedObject]:
        reported = []
        for track in self._tracks:
            if track.misses > self.max_age:
                continue  # lost: kept only for the distance round, never reported
            if track.misses > 0:
                # A coasting prediction can run past the camera; the filter state is left
                # alone, but a car that has reached the camera is reported at zero, not behind it.
                predicted = track.depth.distance_m
                distance_m = None if predicted is None else max(0.0, predicted)
            else:
                distance_m = track.distance_m
            if not track.confirmed and distance_m is None:
                continue
            reported.append(self._to_object(track, distance_m=distance_m))
        return reported

    def _to_object(self, track: _Track, distance_m: float | None) -> TrackedObject:
        closing = track.depth.closing_speed
        return TrackedObject(
            track_id=track.track_id,
            cls=track.cls,
            bbox=track.box.bbox,
            score=track.score,
            distance_m=distance_m,
            ttc_s=time_to_collision(distance_m, closing, self.min_closing_speed_mps),
            age=track.age,
            closing_speed_mps=closing,
            hits=track.hits,
            time_since_update=track.misses,
        )


OCCLUSION_HIGH_SCORE = 0.5
"""ByteTrack's split between strong and weak detections, as in Week 6 (p.34-35)."""

OCCLUSION_LOST_FRAMES = 10
"""Detector frames a lost pedestrian is kept, unreported, after ``max_age``: with its 5,
3 s at the live 5 Hz, about what a person takes to pass behind a parked car."""

PEDESTRIAN_TOP_SPEED_MPS = 2.0
"""A brisk walk, the furthest a hidden pedestrian is taken to move per second."""


class OcclusionTracker(SortTracker):
    """:class:`SortTracker` set up to keep a pedestrian's id through a short occlusion.

    It runs ByteTrack's two stages at :data:`OCCLUSION_HIGH_SCORE`, then matches a
    pedestrian within :data:`PEDESTRIAN_TOP_SPEED_MPS` of where it was last seen, keeping a
    lost one for :data:`OCCLUSION_LOST_FRAMES` more detector frames (issue #62, T3). Select it
    with ``--tracker avnav.core.perception.tracker:OcclusionTracker``.

    Args:
        **kwargs: Any other :class:`SortTracker` setting.
    """

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("lost_frames", OCCLUSION_LOST_FRAMES)
        kwargs.setdefault("high_score", OCCLUSION_HIGH_SCORE)
        kwargs.setdefault("recovery_speed_mps", {ObjectClass.PEDESTRIAN: PEDESTRIAN_TOP_SPEED_MPS})
        super().__init__(**kwargs)

"""Multi-object tracking metrics. Scored off the control path.

Detection alone says whether an object was found in a frame; tracking is only useful if
the same object keeps the same ``track_id`` from frame to frame. These metrics compare a
sequence of :class:`~avnav.core.common.TrackedObject` lists against ground-truth boxes
that carry a persistent identity, such as the ``webots_id`` of a recorded Webots object.
Nothing here knows where the identities came from, so the module stays
simulator-independent.

Matching is per frame, one-to-one, same class only, and greedy by descending IoU with
ties broken by input order, so a result always replays identically. A pair counts only
at or above the IoU threshold. From those matches:

* **MOTA** (CLEAR MOT accuracy) is ``1 - (misses + false positives + ID switches)``
  divided by the number of ground-truth boxes. It can be negative.
* **MOTP** is the mean IoU of the matched pairs, so higher is better.
* An **ID switch** is a ground-truth object matched to a different ``track_id`` than
  the one it was last matched to.
* A **fragmentation** is a ground-truth object matched again after at least one frame in
  which it was present but unmatched.
* **Mostly tracked / partially tracked / mostly lost** classify each ground-truth
  object by the share of its present frames that were matched: at least 80 %, between,
  and at most 20 %.
* **IDF1** is ``2 IDTP / (2 IDTP + IDFP + IDFN)`` after assigning each ground-truth
  identity to at most one track and each track to at most one identity. The assignment
  is greedy by the number of frames a pair was matched together, which can only undercount
  identity-consistent matches relative to an optimal assignment: the reported IDF1 is a
  lower bound, never flattering.

Ground truth that the evaluation deliberately excludes, for example boxes too small to
be a fair target, can be passed as ``ignored``. An ignored box is never a miss, and a
prediction matched to one is not a false positive.

As in :mod:`avnav.core.evaluation.metrics`, a ratio with nothing to compare is ``NaN``
rather than a plausible-looking perfect score.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from avnav.core.common import BBox, ObjectClass, TrackedObject

MOSTLY_TRACKED_RATIO = 0.8
"""Share of present frames matched at or above which an object is mostly tracked."""
MOSTLY_LOST_RATIO = 0.2
"""Share of present frames matched at or below which an object is mostly lost."""


@dataclass(frozen=True)
class TruthBox:
    """One ground-truth object in one frame."""

    identity: int  #: Persistent id of the object across the sequence.
    cls: ObjectClass  #: Object class, compared with ``TrackedObject.cls``.
    bbox: BBox  #: ``(x_min, y_min, x_max, y_max)`` in pixels.


@dataclass
class TrackingFrame:
    """The tracker output and ground truth for one frame of a sequence."""

    tracks: list[TrackedObject]
    truth: list[TruthBox]
    ignored: list[TruthBox] = field(default_factory=list)


@dataclass
class TrackingScores:
    """CLEAR MOT, IDF1 and trajectory-coverage results for one sequence.

    Counts are exact; ratios are ``NaN`` when their denominator is zero.
    """

    frames: int = 0
    truth_boxes: int = 0
    predicted_boxes: int = 0
    matches: int = 0
    misses: int = 0
    false_positives: int = 0
    id_switches: int = 0
    fragmentations: int = 0
    iou_sum: float = 0.0
    truth_objects: int = 0
    predicted_tracks: int = 0
    mostly_tracked: int = 0
    partially_tracked: int = 0
    mostly_lost: int = 0
    identity_true_positives: int = 0

    @property
    def mota(self) -> float:
        """Multi-object tracking accuracy."""
        if self.truth_boxes == 0:
            return math.nan
        return 1.0 - (self.misses + self.false_positives + self.id_switches) / self.truth_boxes

    @property
    def motp(self) -> float:
        """Mean IoU of matched pairs."""
        return self.iou_sum / self.matches if self.matches else math.nan

    @property
    def recall(self) -> float:
        """Share of ground-truth boxes matched."""
        return self.matches / self.truth_boxes if self.truth_boxes else math.nan

    @property
    def precision(self) -> float:
        """Share of scored predicted boxes matched."""
        scored = self.matches + self.false_positives
        return self.matches / scored if scored else math.nan

    @property
    def idf1(self) -> float:
        """Identity F1 under a greedy identity assignment (a lower bound)."""
        denominator = self.truth_boxes + self.matches + self.false_positives
        if denominator == 0:
            return math.nan
        return 2.0 * self.identity_true_positives / denominator

    def as_dict(self) -> dict[str, float | int]:
        """Counts and ratios as a flat, JSON-serialisable mapping."""
        counts = {name: getattr(self, name) for name in self.__dataclass_fields__}
        counts.pop("iou_sum")
        ratios = {
            "mota": self.mota,
            "motp": self.motp,
            "idf1": self.idf1,
            "recall": self.recall,
            "precision": self.precision,
        }
        return {**counts, **ratios}


def box_iou(a: BBox, b: BBox) -> float:
    """Intersection over union of two ``(x_min, y_min, x_max, y_max)`` boxes."""
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (
        max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        - intersection
    )
    return intersection / union if union > 0.0 else 0.0


def match_frame(
    tracks: Sequence[TrackedObject],
    truth: Sequence[TruthBox],
    iou_threshold: float,
) -> list[tuple[int, int, float]]:
    """One-to-one, same-class matching of tracks to ground truth in one frame.

    Returns:
        ``(track_index, truth_index, iou)`` for every accepted pair, greedy by
        descending IoU with ties broken by track then truth index.
    """
    pairs = [
        (box_iou(track.bbox, box.bbox), t, g)
        for t, track in enumerate(tracks)
        for g, box in enumerate(truth)
        if track.cls == box.cls
    ]
    pairs.sort(key=lambda pair: (-pair[0], pair[1], pair[2]))
    used_tracks: set[int] = set()
    used_truth: set[int] = set()
    matches = []
    for iou, t, g in pairs:
        if iou < iou_threshold:
            break
        if t in used_tracks or g in used_truth:
            continue
        used_tracks.add(t)
        used_truth.add(g)
        matches.append((t, g, iou))
    return matches


def evaluate_tracking(
    frames: Sequence[TrackingFrame],
    iou_threshold: float = 0.5,
) -> TrackingScores:
    """Score a tracker over a sequence of consecutive frames.

    Args:
        frames: Frames in time order. Track identities are compared across them, so a
            gap in the sequence is treated as consecutive.
        iou_threshold: Minimum IoU for a track and a ground-truth box to match.

    Returns:
        The accumulated :class:`TrackingScores`.
    """
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")

    scores = TrackingScores()
    last_track: dict[int, int] = {}
    present: Counter[int] = Counter()
    matched: Counter[int] = Counter()
    lost_since_match: set[int] = set()
    together: Counter[tuple[int, int]] = Counter()
    track_ids: set[int] = set()

    for frame in frames:
        scores.frames += 1
        matches = match_frame(frame.tracks, frame.truth, iou_threshold)
        matched_tracks = {t for t, _, _ in matches}
        matched_truth = {g for _, g, _ in matches}

        # Predictions left over but explained by excluded ground truth are not errors.
        leftover = [track for t, track in enumerate(frame.tracks) if t not in matched_tracks]
        excused = len(match_frame(leftover, frame.ignored, iou_threshold))
        scored_predictions = len(frame.tracks) - excused
        track_ids.update(frame.tracks[t].track_id for t in range(len(frame.tracks)))

        scores.truth_boxes += len(frame.truth)
        scores.predicted_boxes += scored_predictions
        scores.matches += len(matches)
        scores.misses += len(frame.truth) - len(matches)
        scores.false_positives += scored_predictions - len(matches)
        scores.iou_sum += sum(iou for _, _, iou in matches)

        for g, box in enumerate(frame.truth):
            present[box.identity] += 1
            if g not in matched_truth:
                if box.identity in last_track:
                    lost_since_match.add(box.identity)

        for t, g, _ in matches:
            identity = frame.truth[g].identity
            track_id = frame.tracks[t].track_id
            matched[identity] += 1
            together[(identity, track_id)] += 1
            previous = last_track.get(identity)
            if previous is not None and previous != track_id:
                scores.id_switches += 1
            if identity in lost_since_match:
                scores.fragmentations += 1
                lost_since_match.discard(identity)
            last_track[identity] = track_id

    scores.truth_objects = len(present)
    scores.predicted_tracks = len(track_ids)
    for identity, frames_present in present.items():
        ratio = matched[identity] / frames_present
        if ratio >= MOSTLY_TRACKED_RATIO:
            scores.mostly_tracked += 1
        elif ratio <= MOSTLY_LOST_RATIO:
            scores.mostly_lost += 1
        else:
            scores.partially_tracked += 1

    assigned_identities: set[int] = set()
    assigned_tracks: set[int] = set()
    for (identity, track_id), count in sorted(
        together.items(), key=lambda item: (-item[1], item[0])
    ):
        if identity in assigned_identities or track_id in assigned_tracks:
            continue
        assigned_identities.add(identity)
        assigned_tracks.add(track_id)
        scores.identity_true_positives += count
    return scores


def combine(scores: Sequence[TrackingScores]) -> TrackingScores:
    """Pool independent sequences by summing their counts.

    Ratios are then recomputed from the pooled counts, so a long sequence weighs more
    than a short one, rather than averaging per-sequence ratios.
    """
    total = TrackingScores()
    for item in scores:
        for name in total.__dataclass_fields__:
            setattr(total, name, getattr(total, name) + getattr(item, name))
    return total

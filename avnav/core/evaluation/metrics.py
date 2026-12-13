"""Evaluation metrics. Workstream D.

Consumes logs and ground truth outside the control path, and never influences runtime
behaviour.

Both metrics join ``results`` and ``truth`` by ``frame_id`` and consider only frames
present on both sides. When there is nothing comparable they return ``NaN`` rather
than a plausible-looking zero: a metric that cannot be computed must not read as a
perfect score.

Two comparability conventions are proposals awaiting team confirmation. Frames whose
perception lane has ``valid=False`` do not count towards :func:`lateral_error`, because
an extractor that did not measure must not be scored as a wrong measurement. And
:func:`distance_mae` has no id linking a ``TrackedObject`` to a ground-truth entry, so
each measured distance is matched to the nearest unused true distance within its frame;
whatever is left over on either side is ignored. Scoring only what was actually
measured keeps detection recall (misses and false positives) out of a distance metric.

Lane offsets are compared at one origin. ``lane_offset_true`` is measured at the vehicle
origin (rear-axle centre), while a :class:`~avnav.core.common.LaneResult` reports its offset
at the camera's ground point 1.72 m further forward; on a bend the two differ by up to
about 0.3 m, so :func:`lateral_error` moves each estimate to the vehicle origin first.

One convention is enforced, not proposed. The committed ground truth is unreliable
closer than about 4 m (``tests/data/recordings`` README), so :func:`distance_mae`
never scores a pair whose **ground truth** is nearer than ``MIN_RELIABLE_DISTANCE_M``.
Estimates are kept however near they are: the 4 m limit is a property of the labels,
not of the model, and a wrong near estimate for a far object must be scored, not
hidden. Non-finite distances (the adapter turns unusable depth samples into ``NaN``)
are dropped on both sides: one bad reading must not poison the whole mean.
"""

from __future__ import annotations

import math

from avnav.core.common import CameraIntrinsics, GroundTruthSample, PerceptionResult

MIN_RELIABLE_DISTANCE_M = 4.0
"""Floor below which *ground-truth* recognition distances are not trusted.

Measured against a car whose true lateral offset was 3.47 m: reported as 3.45-3.47
from 24 m in to 11 m, drifting past 7 m, and reading 1.49 m between 2.9 and 2.2 m
while its bounding box changed size (see ``tests/data/recordings`` README). The same
figure guards the recorder's blocking logic (``BLOCKING_MIN_DISTANCE_M`` in
``tools/record_dataset.py``).
"""


def _mean(values: list[float]) -> float:
    """Return the arithmetic mean of a non-empty list."""
    return sum(values) / len(values)


def _usable_estimate(value: float | None) -> bool:
    """True when an estimate can be scored.

    ``None`` means never measured; non-finite means unusable (the adapter converts
    out-of-range depth samples to ``NaN``); a negative value is not a distance. No
    range floor applies: the reliability limit belongs to the ground truth, not to the
    model.
    """
    return value is not None and math.isfinite(value) and value >= 0.0


def _usable_truth(value: float | None) -> bool:
    """True when a ground-truth distance is worth comparing against.

    Same ``None`` and non-finite rules as estimates, plus the reliability floor:
    recognition positions closer than ``MIN_RELIABLE_DISTANCE_M`` are not trusted.
    """
    return value is not None and math.isfinite(value) and value >= MIN_RELIABLE_DISTANCE_M


def _matched_errors(estimates: list[float], actuals: list[float]) -> list[float]:
    """Pair each estimate with the nearest unused actual distance.

    Greedy: repeatedly take the closest estimate-actual pair and remove both. This is
    the identity-free stand-in for a real track-to-ground-truth match, which the shared
    types do not carry yet. Leftovers on either side never produce an error.
    """
    remaining_estimates = sorted(estimates)
    remaining_actuals = sorted(actuals)
    errors: list[float] = []
    while remaining_estimates and remaining_actuals:
        estimate, actual = min(
            ((e, a) for e in remaining_estimates for a in remaining_actuals),
            key=lambda pair: abs(pair[0] - pair[1]),
        )
        errors.append(abs(estimate - actual))
        remaining_estimates.remove(estimate)
        remaining_actuals.remove(actual)
    return errors


def lateral_error(
    results: list[PerceptionResult],
    truth: list[GroundTruthSample],
    *,
    camera: CameraIntrinsics,
) -> float:
    """Mean absolute lane offset error against simulator ground truth.

    Both sides are taken at the vehicle origin, where ``lane_offset_true`` is measured:
    each estimate is moved there with
    :meth:`~avnav.core.common.LaneResult.lateral_offset_at_vehicle_origin`.

    Args:
        results: Perception results in frame order.
        truth: Ground-truth samples joined by ``frame_id``.
        camera: The calibration the lanes were measured with. Required, so that a
            camera-point offset is never scored against rear-axle truth by default.

    Returns:
        Mean absolute error in metres over every frame that has both a valid
        perception lane and a ground-truth lane offset, or ``NaN`` when no such frame
        exists.
    """
    truth_by_frame = {sample.frame_id: sample for sample in truth}
    errors: list[float] = []
    for result in results:
        sample = truth_by_frame.get(result.frame_id)
        if sample is None:
            continue
        if not result.lane.valid or sample.lane_offset_true is None:
            continue
        estimate = result.lane.lateral_offset_at_vehicle_origin(camera)
        errors.append(abs(estimate - sample.lane_offset_true))
    return _mean(errors) if errors else math.nan


def distance_mae(results: list[PerceptionResult], truth: list[GroundTruthSample]) -> float:
    """Mean absolute error of estimated object distance.

    Args:
        results: Perception results in frame order.
        truth: Ground-truth samples joined by ``frame_id``.

    Returns:
        Mean absolute error in metres across every matched estimate-truth pair, or
        ``NaN`` when there are none. Pairing within a frame is identity-free: see
        :func:`_matched_errors`. Missed objects and extra detections are not scored.
        Non-finite distances are excluded before matching, and pairs whose ground truth
        is nearer than ``MIN_RELIABLE_DISTANCE_M`` are never formed; finite estimates
        are always eligible, so a near misread of a far object is still scored.
    """
    truth_by_frame = {sample.frame_id: sample for sample in truth}
    errors: list[float] = []
    for result in results:
        sample = truth_by_frame.get(result.frame_id)
        if sample is None:
            continue
        estimates = [obj.distance_m for obj in result.objects if _usable_estimate(obj.distance_m)]
        actuals = [value for value in sample.object_ranges.values() if _usable_truth(value)]
        errors.extend(_matched_errors(estimates, actuals))
    return _mean(errors) if errors else math.nan

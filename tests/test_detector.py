"""Detection post-processing: NMS and IoU tracking, both pure and both without a model.

None of these tests load network weights, so they run in the default (non-``inference``)
CI job. :class:`~avnav.core.perception.detector.Detector` itself is exercised end to end,
against committed Webots recordings with real ground truth, by the tests at the bottom
of this file -- the ones marked ``inference``.

An earlier version of this test file checked the detector against an all-zero synthetic
frame and only asserted that it ran without raising. That passed even when the detector
found nothing at all: it shipped with a backbone (SSDLite320-MobileNetV3) that
classified a correctly-boxed, six-metre lead vehicle as a "parking meter", so its actual
vehicle-class score never cleared the confidence threshold and every real object was
silently dropped. Caught in review (credit: Qihao Wang), not by this suite -- which is
exactly the gap :func:`test_detector_finds_the_lead_vehicle_and_pedestrian` and
:func:`test_detector_finds_the_approaching_vehicle_and_pedestrian` close.

The same review also caught that ``OBSTACLE`` -- part of the shared
:class:`~avnav.core.common.ObjectClass` contract the ``Detector`` docstring claims to
handle -- could never be produced at all, since COCO has no cone or barrier category
under any choice of pretrained weights. The colour-threshold fallback added to close
that gap (:func:`~avnav.core.perception.detector._cone_boxes`) is covered by the
``test_cone_boxes_*`` tests below and by
:func:`test_detector_finds_the_vehicle_and_both_cones_in_a_cluttered_frame`.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from avnav.core.common import ObjectClass, TrackedObject
from avnav.core.perception.detector import (
    Detector,
    _cone_boxes,
    _passes_score_threshold,
    non_max_suppression,
    suppress_pedestrians_inside_vehicles,
    suppress_tiny_obstacles_inside_vehicles,
    update_tracks,
)

_RECORDING = (
    Path(__file__).resolve().parent.parent
    / "tests"
    / "data"
    / "recordings"
    / "04_lead_vehicle_approach_stop"
)


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    intersection = iw * ih
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def _load_frame(frame_id: int) -> tuple[np.ndarray, list[dict]]:
    """The RGB image and the object ground truth for one recorded frame."""
    with (_RECORDING / "labels.json").open(encoding="utf-8") as f:
        labels = json.load(f)
    bgr = cv2.imread(str(_RECORDING / "rgb" / f"{frame_id:06d}.png"))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    objects = labels["frames"][frame_id]["objects"]
    return rgb, objects


_TARGET_CLASSES = {
    "vehicle": ObjectClass.VEHICLE,
    "pedestrian": ObjectClass.PEDESTRIAN,
    "obstacle": ObjectClass.OBSTACLE,
}


def _assert_detects_every_target(objects: list[TrackedObject], ground_truth: list[dict]) -> None:
    """Every detector-target object in the ground truth must have a matching detection.

    "Matching" means same class and IoU at least 0.3 against the true box -- loose
    enough that a slightly different box edge does not fail the test, strict enough
    that a detection elsewhere in the frame does not count. A single fallback box that
    covers two touching ground-truth cones (see :func:`_cone_boxes`) still passes this
    for both, since IoU is checked one ground-truth box at a time.
    """
    for truth in ground_truth:
        want_cls = _TARGET_CLASSES.get(truth["class"])
        if want_cls is None:
            continue
        best_iou = max(
            (_iou(tuple(truth["bbox"]), obj.bbox) for obj in objects if obj.cls is want_cls),
            default=0.0,
        )
        assert best_iou >= 0.3, (
            f"no {want_cls.value} detection overlapped {truth['model']} at {truth['bbox']} "
            f"(best IoU {best_iou:.2f}); detections were {[(o.cls.value, o.bbox) for o in objects]}"
        )


def test_non_max_suppression_returns_empty_for_no_boxes() -> None:
    """An empty frame must not raise; it has nothing to suppress."""
    assert non_max_suppression([], [], iou_threshold=0.5) == []


def test_non_max_suppression_keeps_a_single_box() -> None:
    """The trivial case: one box is never suppressed by anything."""
    assert non_max_suppression([(0.0, 0.0, 10.0, 10.0)], [0.9], iou_threshold=0.5) == [0]


def test_non_max_suppression_drops_the_lower_scoring_duplicate() -> None:
    """Two near-identical boxes for the same object collapse to the higher score."""
    boxes = [(0.0, 0.0, 10.0, 10.0), (0.5, 0.5, 10.5, 10.5)]
    scores = [0.6, 0.9]
    assert non_max_suppression(boxes, scores, iou_threshold=0.5) == [1]


def test_non_max_suppression_keeps_both_below_the_threshold() -> None:
    """Boxes that barely touch are different objects, not duplicates."""
    boxes = [(0.0, 0.0, 10.0, 10.0), (9.5, 0.0, 19.5, 10.0)]
    scores = [0.9, 0.8]
    kept = non_max_suppression(boxes, scores, iou_threshold=0.5)
    assert set(kept) == {0, 1}


def test_non_max_suppression_orders_kept_indices_by_score() -> None:
    """The return order is highest score first, per the docstring's contract."""
    boxes = [(0.0, 0.0, 5.0, 5.0), (20.0, 20.0, 25.0, 25.0), (40.0, 40.0, 45.0, 45.0)]
    scores = [0.4, 0.95, 0.6]
    assert non_max_suppression(boxes, scores, iou_threshold=0.5) == [1, 2, 0]


def test_non_max_suppression_is_class_agnostic_by_design() -> None:
    """NMS itself only sees boxes and scores; per-class use is the caller's job.

    :meth:`Detector.detect` calls this once per :class:`~avnav.core.common.ObjectClass`
    precisely so an overlapping vehicle and pedestrian never suppress each other.
    """
    boxes = [(0.0, 0.0, 10.0, 10.0), (1.0, 1.0, 11.0, 11.0)]
    scores = [0.9, 0.95]
    assert non_max_suppression(boxes, scores, iou_threshold=0.3) == [1]


def test_pedestrian_score_floor_does_not_raise_the_vehicle_floor() -> None:
    """The false-pedestrian fix must not silently reduce vehicle recall."""
    assert _passes_score_threshold(0.30, ObjectClass.VEHICLE, 0.25, 0.35)
    assert not _passes_score_threshold(0.30, ObjectClass.PEDESTRIAN, 0.25, 0.35)
    assert _passes_score_threshold(0.35, ObjectClass.PEDESTRIAN, 0.25, 0.35)


def test_suppression_drops_tiny_fallback_obstacle_inside_confident_vehicle() -> None:
    """A cone-coloured tail light must not become a second road object."""
    detections = [
        ((78.0, 181.0, 200.0, 261.0), 0.97, ObjectClass.VEHICLE),
        ((152.0, 197.0, 161.0, 205.0), 0.50, ObjectClass.OBSTACLE),
    ]

    assert suppress_tiny_obstacles_inside_vehicles(detections) == [detections[0]]


def test_suppression_keeps_substantial_true_obstacle_even_if_it_overlaps_vehicle() -> None:
    """Image overlap alone is not a reason to discard a real cone.

    This is shaped after the genuine vehicle/cone overlap in recording 06: the cone is
    inside the vehicle projection but covers about 7.5% of the vehicle box, far beyond
    the tiny tail-light case the guard is allowed to remove.
    """
    detections = [
        ((617.0, 153.0, 639.0, 217.0), 0.95, ObjectClass.VEHICLE),
        ((623.5, 179.5, 638.5, 186.5), 0.50, ObjectClass.OBSTACLE),
    ]

    assert suppress_tiny_obstacles_inside_vehicles(detections) == detections


def test_suppression_never_drops_an_overlapping_pedestrian() -> None:
    """A person can genuinely stand in front of a car, unlike an orange tail light."""
    detections = [
        ((10.0, 10.0, 110.0, 110.0), 0.95, ObjectClass.VEHICLE),
        ((40.0, 20.0, 60.0, 90.0), 0.30, ObjectClass.PEDESTRIAN),
    ]

    assert suppress_tiny_obstacles_inside_vehicles(detections) == detections


def test_pedestrian_suppression_drops_a_vehicle_contained_hallucination() -> None:
    """The high-score vehicle owns a person-like texture inside its own box."""
    detections = [
        ((78.0, 181.0, 200.0, 261.0), 0.97, ObjectClass.VEHICLE),
        ((149.0, 186.0, 195.0, 255.0), 0.48, ObjectClass.PEDESTRIAN),
    ]

    assert suppress_pedestrians_inside_vehicles(detections) == [detections[0]]


def test_pedestrian_suppression_keeps_a_person_not_contained_by_vehicle() -> None:
    """An adjacent road user must not disappear merely for touching a vehicle box."""
    detections = [
        ((10.0, 10.0, 110.0, 110.0), 0.95, ObjectClass.VEHICLE),
        ((90.0, 20.0, 130.0, 100.0), 0.80, ObjectClass.PEDESTRIAN),
    ]

    assert suppress_pedestrians_inside_vehicles(detections) == detections


def test_update_tracks_assigns_fresh_ids_with_no_prior_tracks() -> None:
    """The first frame has nothing to continue, so every detection is a new identity."""
    detections = [
        ((0.0, 0.0, 10.0, 10.0), 0.9, ObjectClass.VEHICLE),
        ((50.0, 50.0, 60.0, 60.0), 0.8, ObjectClass.PEDESTRIAN),
    ]
    tracks, next_id = update_tracks(detections, tracks=[], iou_threshold=0.3, next_id=0)
    assert [t.track_id for t in tracks] == [0, 1]
    assert [t.age for t in tracks] == [0, 0]
    assert [t.hits for t in tracks] == [1, 1]
    assert next_id == 2


def test_update_tracks_continues_an_id_for_a_box_that_moved_slightly() -> None:
    """The same object one frame later should keep its identity, not get a new one."""
    prior = [
        TrackedObject(
            track_id=7, cls=ObjectClass.VEHICLE, bbox=(0.0, 0.0, 10.0, 10.0), score=0.9, hits=1
        )
    ]
    detections = [((1.0, 0.0, 11.0, 10.0), 0.85, ObjectClass.VEHICLE)]

    updated, next_id = update_tracks(detections, tracks=prior, iou_threshold=0.3, next_id=8)

    assert len(updated) == 1
    assert updated[0].track_id == 7
    assert updated[0].age == 1
    assert updated[0].hits == 2
    assert next_id == 8  # a continued track consumes no new identity


def test_update_tracks_starts_a_new_id_when_overlap_is_too_low() -> None:
    """A box that barely overlaps the old one is a different object, not a jump cut."""
    prior = [
        TrackedObject(track_id=3, cls=ObjectClass.VEHICLE, bbox=(0.0, 0.0, 10.0, 10.0), score=0.9)
    ]
    detections = [((9.9, 9.9, 19.9, 19.9), 0.9, ObjectClass.VEHICLE)]

    updated, next_id = update_tracks(detections, tracks=prior, iou_threshold=0.3, next_id=4)

    assert updated[0].track_id == 4
    assert updated[0].age == 0
    assert next_id == 5


def test_update_tracks_never_matches_across_classes() -> None:
    """A pedestrian standing where a vehicle just was must not inherit its track_id."""
    prior = [
        TrackedObject(track_id=5, cls=ObjectClass.VEHICLE, bbox=(0.0, 0.0, 10.0, 10.0), score=0.9)
    ]
    detections = [((0.0, 0.0, 10.0, 10.0), 0.9, ObjectClass.PEDESTRIAN)]

    updated, _ = update_tracks(detections, tracks=prior, iou_threshold=0.3, next_id=6)

    assert updated[0].track_id != 5
    assert updated[0].cls is ObjectClass.PEDESTRIAN


def test_update_tracks_drops_a_track_with_no_matching_detection() -> None:
    """An object that leaves the frame does not linger as a stale track next call."""
    prior = [
        TrackedObject(track_id=1, cls=ObjectClass.VEHICLE, bbox=(0.0, 0.0, 10.0, 10.0), score=0.9),
        TrackedObject(
            track_id=2, cls=ObjectClass.PEDESTRIAN, bbox=(50.0, 50.0, 60.0, 60.0), score=0.8
        ),
    ]
    detections = [((0.0, 0.0, 10.0, 10.0), 0.9, ObjectClass.VEHICLE)]

    updated, _ = update_tracks(detections, tracks=prior, iou_threshold=0.3, next_id=3)

    assert [t.track_id for t in updated] == [1]


def test_update_tracks_reuses_the_highest_overlap_when_two_tracks_compete() -> None:
    """A detection between two old boxes should latch onto whichever it overlaps most."""
    prior = [
        TrackedObject(track_id=1, cls=ObjectClass.VEHICLE, bbox=(0.0, 0.0, 10.0, 10.0), score=0.9),
        TrackedObject(track_id=2, cls=ObjectClass.VEHICLE, bbox=(6.0, 0.0, 16.0, 10.0), score=0.9),
    ]
    detections = [((0.5, 0.0, 10.5, 10.0), 0.9, ObjectClass.VEHICLE)]

    updated, _ = update_tracks(detections, tracks=prior, iou_threshold=0.3, next_id=3)

    assert updated[0].track_id == 1


def test_update_tracks_assigns_sequential_ids_to_multiple_new_detections() -> None:
    """Two unmatched detections in the same frame must not both claim ``next_id``."""
    detections = [
        ((0.0, 0.0, 10.0, 10.0), 0.9, ObjectClass.VEHICLE),
        ((80.0, 80.0, 90.0, 90.0), 0.7, ObjectClass.VEHICLE),
    ]

    updated, next_id = update_tracks(detections, tracks=[], iou_threshold=0.3, next_id=9)

    assert {t.track_id for t in updated} == {9, 10}
    assert next_id == 11


def test_update_tracks_with_no_detections_drops_every_track() -> None:
    """Nothing detected this frame means nothing is tracked this frame."""
    prior = [
        TrackedObject(track_id=1, cls=ObjectClass.VEHICLE, bbox=(0.0, 0.0, 10.0, 10.0), score=0.9)
    ]
    assert update_tracks([], tracks=prior, iou_threshold=0.3, next_id=2) == ([], 2)


def test_update_tracks_does_not_reuse_an_id_across_an_empty_frame() -> None:
    """Regression test: an id must stay retired once assigned, even through a gap.

    ``next_id`` used to be re-derived from ``tracks`` on every call, so an object
    leaving the frame emptied ``tracks`` and reset the counter to zero. Reproduced
    exactly as reported -- ``[0] -> [] -> [0]`` -- where an unrelated pedestrian
    arriving after the empty frame inherited the departed vehicle's id (credit: Qihao
    Wang). The counter must instead be threaded through by the caller (see
    :class:`~avnav.core.perception.detector.Detector`, which owns it across frames),
    so this frame's new pedestrian gets id 1, not a reused 0.
    """
    vehicle_frame = [((0.0, 0.0, 10.0, 10.0), 0.9, ObjectClass.VEHICLE)]
    tracks, next_id = update_tracks(vehicle_frame, tracks=[], iou_threshold=0.3, next_id=0)
    assert [t.track_id for t in tracks] == [0]

    tracks, next_id = update_tracks([], tracks=tracks, iou_threshold=0.3, next_id=next_id)
    assert tracks == []

    pedestrian_frame = [((50.0, 50.0, 60.0, 60.0), 0.9, ObjectClass.PEDESTRIAN)]
    tracks, next_id = update_tracks(
        pedestrian_frame, tracks=tracks, iou_threshold=0.3, next_id=next_id
    )

    assert [t.track_id for t in tracks] == [1]


def test_cone_boxes_finds_nothing_in_a_cone_free_synthetic_frame() -> None:
    """A uniformly grey frame has no orange in it at all."""
    rgb = np.full((320, 640, 3), 128, dtype=np.uint8)
    assert _cone_boxes(rgb) == []


def test_cone_boxes_finds_a_synthetic_orange_patch_near_the_road() -> None:
    """A cone-coloured, cone-shaped, road-level patch is exactly what this looks for."""
    rgb = np.full((320, 640, 3), 128, dtype=np.uint8)
    rgb[220:280, 300:330] = (230, 140, 30)  # hue ~18 at full saturation and value

    boxes = _cone_boxes(rgb)

    assert len(boxes) == 1
    assert _iou(boxes[0], (300.0, 220.0, 330.0, 280.0)) > 0.8


def test_cone_boxes_rejects_a_wide_orange_band_in_the_sky() -> None:
    """A tan building facade or terrain band must not be mistaken for a cone.

    This is the exact failure mode the shape filters exist for: measured directly
    against the committed recordings, a bare colour threshold with no other filter
    produced a false-positive box in 63% of frames with no ground-truth obstacle,
    almost all of them wide, flat, upper-frame bands like this one.
    """
    rgb = np.full((320, 640, 3), 128, dtype=np.uint8)
    rgb[100:140, 0:640] = (230, 140, 30)  # upper frame, and far wider than tall
    assert _cone_boxes(rgb) == []


def test_cone_boxes_ignores_a_patch_too_small_to_be_a_cone() -> None:
    """A handful of orange pixels is noise, not an object worth reporting."""
    rgb = np.full((320, 640, 3), 128, dtype=np.uint8)
    rgb[300:303, 300:303] = (230, 140, 30)
    assert _cone_boxes(rgb) == []


def test_cone_boxes_matches_both_real_cones_in_a_committed_recording() -> None:
    """Sanity check against the real thing: no synthetic frame proves the HSV range fits
    Webots' actual rendered cone paint, only a committed recording can.
    """
    rgb, ground_truth = _load_frame(0)
    boxes = _cone_boxes(rgb)
    cones = [tuple(o["bbox"]) for o in ground_truth if o["class"] == "obstacle"]

    for cone in cones:
        best_iou = max((_iou(cone, box) for box in boxes), default=0.0)
        assert best_iou >= 0.3, f"no fallback box matched cone at {cone}; boxes were {boxes}"


@pytest.mark.inference
def test_detector_finds_the_approaching_vehicle_and_pedestrian() -> None:
    """Frame 75: a clearly separated vehicle and pedestrian, both at moderate range.

    Downloads the COCO-pretrained weights on first run and is genuinely slow on CPU
    (roughly 0.3s for this one frame), which is why it is excluded from the default
    test run (see ``ci.yml``).
    """
    rgb, ground_truth = _load_frame(75)
    objects = Detector().detect(rgb)
    _assert_detects_every_target(objects, ground_truth)


@pytest.mark.inference
def test_detector_finds_the_lead_vehicle_and_pedestrian() -> None:
    """Frame 149: the close, six-metre lead vehicle that motivated this fix.

    This is the exact frame reported in review as producing zero detections under the
    SSDLite320 backbone, despite a large, well-lit vehicle filling a third of the image.
    """
    rgb, ground_truth = _load_frame(149)
    objects = Detector().detect(rgb)
    _assert_detects_every_target(objects, ground_truth)


@pytest.mark.inference
def test_detector_finds_the_vehicle_and_both_cones_in_a_cluttered_frame() -> None:
    """Frame 0: a vehicle and two touching cones, found despite a real pedestrian miss.

    Only the vehicle and the two ``OBSTACLE`` ground-truth boxes are asserted. Frame 0's
    real pedestrian is six pixels wide at this range, well below what this backbone
    resolves, and one of the two cones is additionally responsible for a false-positive
    PEDESTRIAN detection at its own location (COCO's nearest class to an unfamiliar
    vertical object) -- both are documented, known limitations in the module docstring,
    not regressions this test should chase. The point of this case is that neither one
    also costs us the vehicle or the two cones, which the colour-fallback finds as a
    single merged box (they are close enough to touch) that still overlaps each of the
    two ground-truth boxes past the match threshold.
    """
    rgb, ground_truth = _load_frame(0)
    objects = Detector().detect(rgb)
    targets = [o for o in ground_truth if o["class"] in ("vehicle", "obstacle")]
    _assert_detects_every_target(objects, targets)

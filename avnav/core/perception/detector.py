"""Object detection and tracking. Workstream B.

Runs a COCO-pretrained Faster R-CNN with a MobileNetV3-Large-FPN backbone (torchvision)
to get raw candidate boxes, then applies this module's own confidence filtering and
:func:`non_max_suppression` rather than the model's built-in post-processing -- that
reimplementation, not the call to a pretrained network, is workstream B's actual scope.
An IoU tracker then keeps identities stable across frames.

**Model choice is not incidental.** The first version of this module used the lighter
SSDLite320-MobileNetV3 head, which localises Webots-rendered vehicles correctly but
scores them almost at random across COCO's 91 classes: on a committed recording's
prominent lead-vehicle frame, its top-scoring class for the correctly-boxed car was
"parking meter" at 0.37, while the closest real vehicle category ("bus", COCO has no
"car"-shaped small-vehicle class that matches a Webots city car well) scored 0.02 --
three orders of magnitude below any usable threshold. No score-threshold choice fixes
a classifier that ranks the right answer near the bottom. Faster R-CNN's heavier
box head resolves this on every frame checked (see ``tests/test_detector.py``), at
roughly 0.3s/frame on CPU instead of SSDLite's ~0.05s.

This does not close the domain gap, only the part of it that was silently producing
empty output for ``VEHICLE`` and ``PEDESTRIAN``. COCO has no traffic-cone or
work-barrier category at all, so the learned model still never produces ``OBSTACLE`` --
:func:`_cone_boxes` covers that class instead, with a classical colour-threshold
fallback rather than a second network. Every ``OBSTACLE`` instance in every committed
recording is a traffic cone (checked against all six ``labels.json`` files; no work
barrier ever actually appears), which is what makes this viable: the cone PROTO's paint
is a specific, saturated orange, rendered consistently by Webots, unlike the broad
appearance variation a general-purpose detector has to handle for vehicles or people.

Measured against every 15th frame of all six committed recordings: 62% of cones within
20m are recovered (31/50), none beyond it -- a cone shrinks below what a colour blob can
resolve well before a vehicle does, and this is a real range limit, not a threshold to
tune away. The colour threshold alone produced a false-positive box in 63% of
obstacle-free sampled frames (buildings and terrain share the same tan-orange hue at low
saturation); restricting boxes to the lower half of the frame and to a plausible
cone-like aspect ratio -- both derived from the false positives actually observed, not
assumed -- brings that down to 16%, mostly small specks near a vehicle's indicator
lights, which are visually the same colour as a cone and not something a colour
threshold can tell apart. None of this should be mistaken for a solved problem: a cone
can still be missed past 20m or a vehicle light mistaken for one, so
:func:`~avnav.core.perception.distance.assess_safety` must stay conservative rather than
trust any single detection at face value, and this detector's output is not a stand-in
for ground truth before the full evaluation set is run against it.
"""

from __future__ import annotations

import cv2
import numpy as np

from avnav.core.common import BBox, ObjectClass, TrackedObject

Detection = tuple[BBox, float, ObjectClass]
"""One filtered candidate: box, confidence score, and mapped object class."""

_COCO_CLASS_MAP: dict[int, ObjectClass] = {
    1: ObjectClass.PEDESTRIAN,
    2: ObjectClass.VEHICLE,  # bicycle
    3: ObjectClass.VEHICLE,  # car
    4: ObjectClass.VEHICLE,  # motorcycle
    6: ObjectClass.VEHICLE,  # bus
    7: ObjectClass.VEHICLE,  # train
    8: ObjectClass.VEHICLE,  # truck
}
"""COCO category id, in torchvision's numbering, to our three-class schema.

Every other COCO category (animals, furniture, sports equipment, ...) is discarded:
mapping them onto ``OBSTACLE`` would mean labelling arbitrary background objects as a
driving hazard, which is worse than not detecting them.
"""

_CONE_HUE_RANGE = (8, 25)
_CONE_MIN_SATURATION = 80
_CONE_MIN_VALUE = 100
"""OpenCV HSV range (H: 0-179) for a traffic cone's orange paint.

Derived from real pixels, not guessed: sampling the saturated (non-white-stripe,
non-background) pixels inside several committed cones' ground-truth boxes gives a hue
of 16-19 with saturation 130-197 and value 187-234. The range above pads that measured
core; background grass and road in the same frames sit at saturation 9-27, which is
what makes saturation the load-bearing filter here rather than hue alone.
"""

_CONE_MIN_AREA_PX = 40
_CONE_MAX_ASPECT = 1.6
_CONE_MIN_BOTTOM_FRACTION = 0.5
_CONE_CLOSE_KERNEL = (7, 21)
_CONE_FALLBACK_SCORE = 0.5
"""Shape and framing filters, and the fixed score reported for a fallback detection.

None of these come from a labelled dataset the way the COCO weights' scores do, so
``_CONE_FALLBACK_SCORE`` is not a calibrated confidence -- it is a flat placeholder,
picked only to clear the default ``score_threshold``. The shape filters exist because
raw colour thresholding alone flagged a false positive in 63% of obstacle-free sampled
frames (tan building facades and terrain share the cone's hue at low saturation):
requiring the box to sit in the lower half of the frame -- obstacles are on or near the
road, unlike the sky-level backgrounds that triggered most of the false positives -- and
to be no more than 1.6x wider than tall -- rejecting the wide, flat facade bands that
were the other common false positive -- cut that to 16% on the same sample, without
reducing recall. Tuning values measured against the committed recordings, not the real
car -- pending team confirmation, same caveat as the adapter's pedal-model constants.
"""

_CONTAINED_OBSTACLE_FRACTION = 0.90
_CONTAINED_OBSTACLE_MAX_AREA_RATIO = 0.01
_CONTAINED_PEDESTRIAN_FRACTION = 0.90
_CONTAINING_VEHICLE_MIN_SCORE = 0.75
"""Narrow guard against a vehicle light becoming an ``OBSTACLE`` candidate.

The cone fallback operates on orange pixels, so a small orange indicator light can look
exactly like a cone. It is safe to reject only the particularly specific case observed
in recording 01: a tiny fallback box almost wholly inside a confidently detected vehicle.
This is deliberately *not* general cross-class NMS. A real cone or pedestrian can overlap
a vehicle in the image; recording 06 contains a real cone inside a vehicle's projected
box that is about 7.5% of that vehicle's area. The 1% area limit keeps that known case,
while the tail-light candidate measured in recording 01 is about 0.7%.

The same recordings contain 625 labelled pedestrians; none is 90% contained by a
vehicle box. A predicted pedestrian satisfying that containment rule is therefore
treated as a Webots/COCO class hallucination on a vehicle, not a second road user.
This is recording-domain evidence, not a claim that the rule is suitable for real-road
deployment, where a pedestrian can genuinely be occluded by or stand in front of a car.
"""


def _cone_boxes(rgb: np.ndarray) -> list[BBox]:
    """Bounding boxes of traffic-cone-coloured blobs, as a fallback for ``OBSTACLE``.

    A classical colour-threshold detector, not a second network: COCO has no cone or
    barrier category, so no choice of pretrained weights would ever produce
    ``OBSTACLE`` (see the module docstring). This exists only because every committed
    recording's obstacles are, in fact, traffic cones with a consistent, saturated
    paint colour -- a shortcut that a general vehicle or pedestrian detector could
    never take.

    Args:
        rgb: ``(H, W, 3)`` ``uint8`` image in RGB channel order.

    Returns:
        Candidate obstacle boxes, unfiltered by score (see ``_CONE_FALLBACK_SCORE``)
        and not yet suppressed by :func:`non_max_suppression`.
    """
    height = rgb.shape[0]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lower = (_CONE_HUE_RANGE[0], _CONE_MIN_SATURATION, _CONE_MIN_VALUE)
    upper = (_CONE_HUE_RANGE[1], 255, 255)
    mask = cv2.inRange(hsv, lower, upper)
    # A cone's stripes are cut by white bands; closing merges them into one blob.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones(_CONE_CLOSE_KERNEL, np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[BBox] = []
    for contour in contours:
        if cv2.contourArea(contour) < _CONE_MIN_AREA_PX:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if y + h < _CONE_MIN_BOTTOM_FRACTION * height:
            continue
        if w > _CONE_MAX_ASPECT * h:
            continue
        boxes.append((float(x), float(y), float(x + w), float(y + h)))
    return boxes


def _iou(a: BBox, b: BBox) -> float:
    """Intersection over union of two boxes, 0.0 when they do not overlap at all."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    intersection = iw * ih
    if intersection <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def _contained_fraction(inner: BBox, outer: BBox) -> float:
    """Return how much of ``inner`` is covered by ``outer`` (not IoU)."""
    ix0, iy0, ix1, iy1 = inner
    ox0, oy0, ox1, oy1 = outer
    intersection = max(0.0, min(ix1, ox1) - max(ix0, ox0)) * max(0.0, min(iy1, oy1) - max(iy0, oy0))
    inner_area = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    return intersection / inner_area if inner_area > 0.0 else 0.0


def _area(box: BBox) -> float:
    """Area of a box, clamped to zero for malformed coordinates."""
    x0, y0, x1, y1 = box
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def suppress_tiny_obstacles_inside_vehicles(detections: list[Detection]) -> list[Detection]:
    """Remove the narrow, known tail-light failure of the cone fallback.

    A conventional cross-class NMS would be unsafe: it could delete a pedestrian or a
    genuine cone merely because it overlaps a vehicle in image space. This rule only
    affects the fixed-score colour fallback and requires its box to be tiny and almost
    entirely contained by a high-confidence vehicle box.
    """
    vehicles = [
        detection
        for detection in detections
        if detection[2] is ObjectClass.VEHICLE and detection[1] >= _CONTAINING_VEHICLE_MIN_SCORE
    ]
    kept: list[Detection] = []
    for detection in detections:
        box, score, cls = detection
        if cls is not ObjectClass.OBSTACLE or score != _CONE_FALLBACK_SCORE:
            kept.append(detection)
            continue

        is_tail_light_artifact = any(
            _contained_fraction(box, vehicle_box) >= _CONTAINED_OBSTACLE_FRACTION
            and _area(box) / _area(vehicle_box) <= _CONTAINED_OBSTACLE_MAX_AREA_RATIO
            for vehicle_box, _, _ in vehicles
            if _area(vehicle_box) > 0.0
        )
        if not is_tail_light_artifact:
            kept.append(detection)
    return kept


def suppress_pedestrians_inside_vehicles(detections: list[Detection]) -> list[Detection]:
    """Remove vehicle-contained pedestrian hallucinations in the recorded Webots domain.

    This intentionally has a stronger evidence boundary than a generic detector rule:
    all committed labels were checked before enabling it, and no ground-truth pedestrian
    met the containment criterion. Keep the rule out of a real-world deployment unless
    that domain is separately evaluated.
    """
    vehicle_boxes = [
        box
        for box, score, cls in detections
        if cls is ObjectClass.VEHICLE and score >= _CONTAINING_VEHICLE_MIN_SCORE
    ]
    return [
        detection
        for detection in detections
        if detection[2] is not ObjectClass.PEDESTRIAN
        or not any(
            _contained_fraction(detection[0], vehicle_box) >= _CONTAINED_PEDESTRIAN_FRACTION
            for vehicle_box in vehicle_boxes
        )
    ]


def non_max_suppression(boxes: list[BBox], scores: list[float], iou_threshold: float) -> list[int]:
    """Suppress overlapping duplicate detections.

    Args:
        boxes: Candidate boxes as ``(x_min, y_min, x_max, y_max)``.
        scores: Confidence score per box, same length as ``boxes``.
        iou_threshold: Boxes overlapping a kept box by more than this are dropped.

    Returns:
        Indices of the boxes to keep, highest score first. An empty input returns an
        empty list.
    """
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep: list[int] = []
    while order:
        current = order.pop(0)
        keep.append(current)
        order = [i for i in order if _iou(boxes[current], boxes[i]) <= iou_threshold]
    return keep


def update_tracks(
    detections: list[Detection],
    tracks: list[TrackedObject],
    iou_threshold: float,
    next_id: int,
) -> tuple[list[TrackedObject], int]:
    """Match this frame's detections onto last frame's tracks by class and IoU.

    Greedy best-IoU-first matching, one track per detection. A detection that matches no
    existing track (or none of its class) starts a new identity; a track with no
    matching detection this frame is simply dropped, so a ``track_id`` stays stable only
    while the object keeps being detected -- there is no occlusion memory in this
    baseline.

    Args:
        detections: This frame's ``(bbox, score, cls)`` detections, already filtered and
            suppressed by :func:`non_max_suppression`.
        tracks: Tracked objects carried over from the previous frame.
        iou_threshold: Minimum IoU, between same-class boxes, to count as the same
            track rather than a new one.
        next_id: The next unused track identity. This must be the caller's own
            monotonic counter, not re-derived from ``tracks`` on every call: an object
            that leaves the frame empties ``tracks``, and deriving ``next_id`` from its
            (now absent) maximum would reset the counter to zero, letting a later,
            unrelated object reuse an id a departed object already held. Reported and
            reproduced as exactly that -- ``[0] -> [] -> [0]``, an unrelated pedestrian
            inheriting a vehicle's old identity (credit: Qihao Wang).

    Returns:
        A pair: one :class:`~avnav.core.common.TrackedObject` per detection, in the
        order given, with ``track_id`` continued from ``tracks`` where matched and
        freshly assigned otherwise; and the next unused id, for the caller to pass back
        in on the following frame.
    """
    available = list(tracks)
    updated: list[TrackedObject] = []

    order = sorted(range(len(detections)), key=lambda i: detections[i][1], reverse=True)
    for i in order:
        bbox, score, cls = detections[i]
        candidates = [t for t in available if t.cls is cls]
        best = max(candidates, key=lambda t: _iou(t.bbox, bbox), default=None)
        if best is not None and _iou(best.bbox, bbox) >= iou_threshold:
            available.remove(best)
            updated.append(
                TrackedObject(
                    track_id=best.track_id,
                    cls=cls,
                    bbox=bbox,
                    score=score,
                    age=best.age + 1,
                    hits=best.hits + 1,
                )
            )
        else:
            updated.append(
                TrackedObject(track_id=next_id, cls=cls, bbox=bbox, score=score, age=0, hits=1)
            )
            next_id += 1

    order_index = {det_i: pos for pos, det_i in enumerate(order)}
    result = [updated[order_index[i]] for i in range(len(detections))]
    return result, next_id


def _pick_device(torch) -> str:
    """Prefer an accelerator when one is present, but never require one."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _passes_score_threshold(
    score: float,
    cls: ObjectClass,
    score_threshold: float,
    pedestrian_score_threshold: float,
) -> bool:
    """Apply the shared minimum score and the stricter pedestrian-only floor."""
    if score < score_threshold:
        return False
    return cls is not ObjectClass.PEDESTRIAN or score >= pedestrian_score_threshold


class Detector:
    """Detects and tracks vehicles, pedestrians and obstacles."""

    def __init__(
        self,
        weights: str | None = None,
        score_threshold: float = 0.25,
        pedestrian_score_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        track_iou_threshold: float = 0.3,
    ) -> None:
        """Store configuration. The network itself loads lazily on first use.

        Loading is deferred rather than done here so that constructing a ``Detector``
        never triggers a weights download or a slow first CUDA/MPS initialisation --
        that cost is paid once, on the first call to :meth:`detect`.

        Args:
            weights: Path to a local ``state_dict`` to load instead of the default
                COCO-pretrained weights, or ``None`` for the baseline weights.
            score_threshold: Detections scoring below this are discarded before NMS.
            pedestrian_score_threshold: Extra score floor for COCO pedestrian boxes.
                This leaves vehicle recall and the fixed-score cone fallback unchanged.
                It was chosen by a six-recording threshold sweep: 0.35 removed 31% of
                sampled false pedestrian boxes without lowering sampled pedestrian
                recall relative to the former shared 0.25 floor.
            iou_threshold: IoU above which an overlapping same-class detection is
                suppressed by :func:`non_max_suppression`.
            track_iou_threshold: Minimum IoU for a detection to continue an existing
                track rather than start a new one. See :func:`update_tracks`.
        """
        self.weights = weights
        self.score_threshold = score_threshold
        self.pedestrian_score_threshold = pedestrian_score_threshold
        self.iou_threshold = iou_threshold
        self.track_iou_threshold = track_iou_threshold
        self._model = None
        self._device = "cpu"
        self._tracks: list[TrackedObject] = []
        self._next_track_id = 0

    def _load_model(self) -> None:
        """Load the COCO-pretrained Faster R-CNN network, on the best available device.

        The model's own confidence and NMS thresholds are disabled (``box_score_thresh=0``,
        ``box_nms_thresh=1``) so that its raw candidate boxes reach our own filtering in
        :meth:`detect` instead of being silently pre-suppressed inside the model.
        """
        import torch
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_fpn,
        )

        self._device = _pick_device(torch)
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1,
            box_score_thresh=0.0,
            box_nms_thresh=1.0,
        )
        if self.weights is not None:
            model.load_state_dict(torch.load(self.weights, map_location="cpu"))
        model.eval()
        model.to(self._device)
        self._model = model

    def _run_inference(self, rgb: np.ndarray) -> list[Detection]:
        """Raw detections for one frame, filtered by score only.

        Vehicles and pedestrians come from the network; obstacles come from
        :func:`_cone_boxes` instead, since the network has no notion of one at all.
        Both are returned together, unsuppressed, for :meth:`detect` to run
        :func:`non_max_suppression` over per class.
        """
        import torch

        if self._model is None:
            self._load_model()

        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        with torch.no_grad():
            [prediction] = self._model(tensor.to(self._device))

        detections: list[Detection] = []
        boxes = prediction["boxes"].cpu().numpy()
        scores = prediction["scores"].cpu().numpy()
        labels = prediction["labels"].cpu().numpy()
        for box, score, label in zip(boxes, scores, labels, strict=True):
            cls = _COCO_CLASS_MAP.get(int(label))
            if cls is None:
                continue
            if not _passes_score_threshold(
                float(score), cls, self.score_threshold, self.pedestrian_score_threshold
            ):
                continue
            detections.append((tuple(float(v) for v in box), float(score), cls))

        if _CONE_FALLBACK_SCORE >= self.score_threshold:
            detections.extend(
                (box, _CONE_FALLBACK_SCORE, ObjectClass.OBSTACLE) for box in _cone_boxes(rgb)
            )
        return detections

    def detect(self, rgb: np.ndarray) -> list[TrackedObject]:
        """Detect objects in one frame and associate them with existing tracks.

        ``OBSTACLE`` comes from a classical colour-threshold fallback
        (:func:`_cone_boxes`), not the learned network, since COCO has no traffic-cone
        or work-barrier category for the network to have learned in the first place.
        See the module docstring for what that fallback does and does not catch.

        Args:
            rgb: ``(H, W, 3)`` ``uint8`` image in RGB channel order.

        Returns:
            Tracked objects with stable ``track_id`` values across consecutive frames.
            ``distance_m`` and ``ttc_s`` are left ``None``; populating them is
            :mod:`avnav.core.perception.distance`'s job, once a depth frame is
            available.
        """
        raw = self._run_inference(rgb)

        filtered: list[Detection] = []
        for cls in ObjectClass:
            per_class = [d for d in raw if d[2] is cls]
            if not per_class:
                continue
            boxes = [d[0] for d in per_class]
            scores = [d[1] for d in per_class]
            keep = non_max_suppression(boxes, scores, self.iou_threshold)
            filtered.extend(per_class[i] for i in keep)

        filtered = suppress_tiny_obstacles_inside_vehicles(filtered)
        filtered = suppress_pedestrians_inside_vehicles(filtered)

        self._tracks, self._next_track_id = update_tracks(
            filtered, self._tracks, self.track_iou_threshold, self._next_track_id
        )
        return list(self._tracks)

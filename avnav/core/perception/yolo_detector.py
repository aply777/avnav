"""YOLO detector for objects, traffic lights and signs. Workstream B's code, E's checkpoint.

Runs a locally trained 8-class Ultralytics checkpoint (the ``avnav_det_v1`` class table)
behind the same ``detect(rgb)`` method as :class:`~avnav.core.perception.detector.Detector`,
so it plugs into the pipeline as an :class:`~avnav.core.pipeline.ObjectDetector`. How it
fits with the sign workstream is in ``docs/a2/unified_detection.md``.

**Weights.** ``models/avnav_det_v3b_y26s_640.pt`` is committed (force-added, since ``*.pt``
is ignored); its model card is ``docs/a2/avnav_det_v3b_model_card.md``. Any checkpoint with
the same class table works::

    python tools/run_webots_pipeline.py \\
        --detector avnav.core.perception.yolo_detector:YoloDetector \\
        --detector-weights models/avnav_det_v3b_y26s_640.pt

and install the optional dependency first with ``python -m pip install -e .[yolo]``.
``ultralytics`` is imported, and the model loaded, on the first :meth:`YoloDetector.detect`,
so constructing the detector, importing this module and the default CI run need neither it
nor any weights.

**Licence.** Ultralytics is AGPL-3.0. It is an optional extra and nothing in the default
install imports it; check that licence before redistributing a build that bundles it.

Classes 0 to 2 become ``VEHICLE``, ``PEDESTRIAN`` and ``OBSTACLE``. Classes 3 to 7 (traffic
light and signs) are not objects for the safety path; they are kept in
:attr:`YoloDetector.last_traffic_lights` and :attr:`YoloDetector.last_signs` for the sign
and traffic-light workstream. The class table is checked against the model when it loads,
because a model whose classes are in a different order would label cars as pedestrians
without any other symptom.

Unlike ``Detector`` this has no HSV cone fallback (a yellow zebra crossing matched it), and
it does not carry over that detector's two rules written for COCO's hallucinations in
Webots: the higher pedestrian score floor and dropping a pedestrian inside a vehicle box.
The fine-tuned dataset labels a cyclist inside the vehicle box, so the second problem does
not arise, and the 0.25 score floor is the one the validation numbers were measured at.

**Scope.** :meth:`detect` returns objects only. ``Pipeline`` does not read
:attr:`last_traffic_lights` or :attr:`last_signs` itself. Signs reach the sign workstream
through :class:`YoloSignBackend` (runner option ``--signs-from-detector``), which takes
them in the same perception step as the frame they were found in. Traffic-light boxes are
not consumed yet. Whatever reads them must also take them with their own frame: under
``--async-perception``, reading these mutable lists on a later control tick could pair them
with a different image.

Ultralytics' own NMS runs inside ``predict``, with ``iou_threshold``. A YOLO26 model also
has a one-to-one head that needs no NMS, but Ultralytics (8.4.184, checked on 29 Oct)
predicts with its one-to-many head and NMS unless asked otherwise, so the value matters for
v3b. On the 472 ``avnav_det_v1`` test frames with a traffic light, 0.45 drops 7 duplicate
light boxes in 6 frames, each overlapping a kept box at IoU 0.55 to 0.70, that Ultralytics'
default of 0.7 keeps (#68). The highest-scoring box is the same either way.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from avnav.core.common import BBox, ObjectClass, SignClass, TrackedObject, TrafficSign
from avnav.core.perception.detector import Detection, _pick_device, update_tracks

CLASS_NAMES = (
    "vehicle",
    "pedestrian",
    "obstacle",
    "traffic_light",
    "stop_sign",
    "give_way_sign",
    "speed_limit_sign",
    "other_sign",
)
"""The ``avnav_det_v1`` class table; the index is the class id."""

MIN_ULTRALYTICS = (8, 4)
"""The first Ultralytics release with YOLO26; its weights are published under v8.4.0."""

IMAGE_SIZE = 640
"""Inference size, the size the model was trained at."""

_OBJECT_CLASSES: dict[int, ObjectClass] = {
    0: ObjectClass.VEHICLE,
    1: ObjectClass.PEDESTRIAN,
    2: ObjectClass.OBSTACLE,
}
_TRAFFIC_LIGHT_IDS = frozenset({3})
_SIGN_IDS = frozenset({4, 5, 6, 7})
_SIGN_CLASSES: dict[str, SignClass] = {
    "stop_sign": SignClass.STOP,
    "give_way_sign": SignClass.YIELD,
    "speed_limit_sign": SignClass.SPEED_LIMIT,
    "other_sign": SignClass.UNKNOWN,
}
"""How the four sign classes reach the sign workstream's :class:`~avnav.core.common.SignClass`."""


@dataclass(frozen=True)
class SideDetection:
    """A traffic light or sign the detector saw, kept for the sign workstream."""

    name: str
    bbox: BBox
    score: float


def _to_numpy(value: Any) -> np.ndarray:
    """Convert an Ultralytics tensor-like value without importing torch here."""
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _names_as_list(names: Any) -> list[str]:
    """The model's class names in id order, whether it reports a dict or a sequence."""
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names)]
    if isinstance(names, Sequence) and not isinstance(names, str):
        return [str(name) for name in names]
    raise ValueError(f"model.names must be a dict or a sequence, got {names!r}")


class YoloDetector:
    """Detects and tracks vehicles, pedestrians and obstacles with a YOLO checkpoint.

    Attributes:
        last_traffic_lights: Traffic lights found by the latest :meth:`detect`.
        last_signs: Signs (stop, give way, speed limit, other) found by the latest
            :meth:`detect`.
    """

    def __init__(
        self,
        weights: str | Path | None = None,
        score_threshold: float = 0.25,
        device: str = "auto",
        iou_threshold: float = 0.45,
        track_iou_threshold: float = 0.3,
    ) -> None:
        """Store configuration. Neither Ultralytics nor the weights are touched here.

        Args:
            weights: Path to the ``.pt`` checkpoint. Required; there is no default model.
            score_threshold: Detections scoring below this are discarded.
            device: ``"auto"`` for cuda, then mps, then cpu, or an explicit Ultralytics
                device string.
            iou_threshold: Passed to Ultralytics as its NMS IoU; see the module docstring.
            track_iou_threshold: Minimum IoU for a detection to continue an existing
                track. See :func:`~avnav.core.perception.detector.update_tracks`.

        Raises:
            ValueError: If ``weights`` is missing, or a threshold or ``device`` is invalid.
        """
        if weights is None:
            raise ValueError(
                "YoloDetector needs a weights file; pass --detector-weights <path/to/best.pt> "
                "(or weights= when constructing it)"
            )
        for name, value in (
            ("score_threshold", score_threshold),
            ("iou_threshold", iou_threshold),
            ("track_iou_threshold", track_iou_threshold),
        ):
            if not math.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be finite and within (0, 1], got {value!r}")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")
        self.weights = Path(weights)
        self.score_threshold = score_threshold
        self.device = device
        self.iou_threshold = iou_threshold
        self.track_iou_threshold = track_iou_threshold
        self.last_traffic_lights: list[SideDetection] = []
        self.last_signs: list[SideDetection] = []
        self._last_rgb: np.ndarray | None = None
        self._model: Any | None = None
        self._device = "cpu"
        self._tracks: list[TrackedObject] = []
        self._next_track_id = 0

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch
        except ModuleNotFoundError:
            return "cpu"
        return _pick_device(torch)

    @staticmethod
    def _check_version(ultralytics: Any) -> None:
        """Refuse an Ultralytics older than 8.4, which cannot load a YOLO26 checkpoint."""
        found = str(getattr(ultralytics, "__version__", ""))
        match = re.match(r"(\d+)\.(\d+)", found)
        if match and (int(match[1]), int(match[2])) < MIN_ULTRALYTICS:
            raise RuntimeError(
                f"ultralytics {found} is too old: YOLO26 needs ultralytics 8.4 or newer; "
                "upgrade with `python -m pip install -U -e .[yolo]`"
            )

    def _load_model(self) -> Any:
        """Import Ultralytics, load the checkpoint and check its class table."""
        try:
            import ultralytics
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "YoloDetector needs the optional ultralytics package; "
                "install it with `python -m pip install -e .[yolo]`"
            ) from error
        self._check_version(ultralytics)
        if not self.weights.is_file():
            # Ultralytics would try to download an unknown weights name.
            raise FileNotFoundError(f"YOLO weights not found: {self.weights}")
        model = YOLO(str(self.weights.resolve()))
        actual = _names_as_list(model.names)
        if actual != list(CLASS_NAMES):
            raise ValueError(
                f"{self.weights} has classes {actual}, expected {list(CLASS_NAMES)} "
                "(avnav_det_v1, in this order)"
            )
        self._device = self._resolve_device()
        self._model = model
        return model

    def detect(self, rgb: np.ndarray) -> list[TrackedObject]:
        """Detect objects in one frame and associate them with existing tracks.

        Args:
            rgb: ``(H, W, 3)`` ``uint8`` image in RGB channel order.

        Returns:
            Vehicles, pedestrians and obstacles with stable ``track_id`` values across
            consecutive frames. ``distance_m`` and ``ttc_s`` are left ``None``; the
            pipeline fills them from depth. Traffic lights and signs are not returned;
            see :attr:`last_traffic_lights` and :attr:`last_signs`.
        """
        detections, lights, signs = self._predict(rgb)
        self.last_traffic_lights = lights
        self.last_signs = signs
        self._last_rgb = rgb

        self._tracks, self._next_track_id = update_tracks(
            detections, self._tracks, self.track_iou_threshold, self._next_track_id
        )
        return list(self._tracks)

    def _predict(
        self, rgb: np.ndarray
    ) -> tuple[list[Detection], list[SideDetection], list[SideDetection]]:
        """One forward pass: objects for tracking, and the lights and signs beside them."""
        model = self._model if self._model is not None else self._load_model()
        # Ultralytics reads a numpy array as OpenCV BGR; the pipeline's frames are RGB.
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        results = model.predict(
            source=bgr,
            imgsz=IMAGE_SIZE,
            conf=self.score_threshold,
            iou=self.iou_threshold,
            device=self._device,
            verbose=False,
        )

        detections: list[Detection] = []
        lights: list[SideDetection] = []
        signs: list[SideDetection] = []
        boxes = getattr(results[0], "boxes", None) if results else None
        if boxes is not None:
            xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
            scores = _to_numpy(boxes.conf).reshape(-1)
            class_ids = _to_numpy(boxes.cls).reshape(-1)
            for raw_box, raw_score, raw_id in zip(xyxy, scores, class_ids, strict=True):
                score, class_id = float(raw_score), int(raw_id)
                box = tuple(float(v) for v in raw_box)
                if not math.isfinite(score) or score < self.score_threshold:
                    continue
                if not all(math.isfinite(v) for v in box) or box[2] <= box[0] or box[3] <= box[1]:
                    continue
                if class_id in _OBJECT_CLASSES:
                    detections.append((box, score, _OBJECT_CLASSES[class_id]))
                elif class_id in _TRAFFIC_LIGHT_IDS:
                    lights.append(SideDetection(CLASS_NAMES[class_id], box, score))
                elif class_id in _SIGN_IDS:
                    signs.append(SideDetection(CLASS_NAMES[class_id], box, score))
        return detections, lights, signs


class YoloSignBackend:
    """The detector's own sign boxes as a ``SignRecogniser`` backend: no second sign model.

    ``Pipeline`` calls ``detector.detect(rgb)`` and then ``sign_recogniser.recognise(rgb)``
    on the same frame and thread, so the boxes of that forward pass are reused. If
    ``detect`` was not called on this very array (another caller, a test), one forward
    pass runs here without touching the detector's tracks.

    Args:
        detector: The :class:`YoloDetector` whose ``detect`` runs on every frame.
    """

    def __init__(self, detector: YoloDetector) -> None:
        self.detector = detector

    def detect(self, rgb: np.ndarray) -> list[TrafficSign]:
        """Signs in ``rgb`` as ``TrafficSign`` boxes; ``distance_m`` is filled later from depth."""
        if self.detector._last_rgb is rgb:
            side = self.detector.last_signs
        else:
            _, _, side = self.detector._predict(rgb)
        return [
            TrafficSign(cls=_SIGN_CLASSES[sign.name], bbox=sign.bbox, score=sign.score)
            for sign in side
            if sign.name in _SIGN_CLASSES
        ]

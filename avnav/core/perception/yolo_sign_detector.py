"""Optional YOLO traffic-sign detector. Workstream C.

The default recogniser remains the dependency-light OpenCV implementation.  This
module loads a locally fine-tuned Ultralytics checkpoint only when a learned backend
is explicitly configured, so ordinary CI and the classical fallback never download
weights or import the optional inference stack.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from avnav.core.common import SignClass, TrafficSign

_CLASS_BY_NAME = {
    "stop": SignClass.STOP,
    "speed_limit": SignClass.SPEED_LIMIT,
}


class SignDetectionBackend(Protocol):
    """Boundary between sign recognition and an optional learned localiser."""

    def detect(self, rgb: np.ndarray) -> list[TrafficSign]:
        """Return generic sign detections for one RGB frame."""


def _to_numpy(value: Any) -> np.ndarray:
    """Convert an Ultralytics tensor-like value without importing torch here."""
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


class YoloSignDetector:
    """Lazily load and run a locally trained two-class YOLO checkpoint."""

    def __init__(
        self,
        weights: str | Path,
        *,
        confidence: float = 0.25,
        iou_threshold: float = 0.5,
        device: str = "auto",
        model_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        if not math.isfinite(confidence) or not 0.0 < confidence <= 1.0:
            raise ValueError("confidence must be finite and within (0, 1]")
        if not math.isfinite(iou_threshold) or not 0.0 < iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be finite and within (0, 1]")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")

        self.weights = Path(weights)
        self.confidence = float(confidence)
        self.iou_threshold = float(iou_threshold)
        self.device = device
        self._model_factory = model_factory
        self._model: Any | None = None

    @staticmethod
    def _default_model_factory(weights: Path) -> Any:
        try:
            from ultralytics import YOLO
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "learned sign detection requires the optional inference dependencies; "
                "install them with `python -m pip install -e .[inference]`"
            ) from error
        return YOLO(str(weights.resolve()))

    def _load_backend(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.weights.is_file():
            raise FileNotFoundError(f"sign detector weights not found: {self.weights}")
        factory = self._model_factory or self._default_model_factory
        self._model = factory(self.weights)
        return self._model

    @staticmethod
    def _class_name(names: Any, class_id: int) -> str | None:
        if isinstance(names, dict):
            value = names.get(class_id)
        else:
            try:
                value = names[class_id]
            except (IndexError, KeyError, TypeError):
                return None
        return value if isinstance(value, str) else None

    def detect(self, rgb: np.ndarray) -> list[TrafficSign]:
        """Run learned localisation and translate Ultralytics boxes to shared types."""
        if not isinstance(rgb, np.ndarray):
            raise ValueError("rgb must be a numpy array")
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("rgb must have shape (H, W, 3)")
        if rgb.dtype != np.uint8:
            raise ValueError("rgb must have dtype uint8")
        if rgb.size == 0:
            return []

        model = self._load_backend()
        # Ultralytics interprets numpy-array sources as OpenCV BGR.  The shared
        # pipeline contract is RGB, so reverse the channels exactly once here.
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        arguments: dict[str, Any] = {
            "source": bgr,
            "conf": self.confidence,
            "iou": self.iou_threshold,
            "verbose": False,
        }
        if self.device != "auto":
            arguments["device"] = self.device
        results = model.predict(**arguments)
        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        xyxy = _to_numpy(boxes.xyxy)
        confidences = _to_numpy(boxes.conf).reshape(-1)
        class_ids = _to_numpy(boxes.cls).reshape(-1)
        if xyxy.ndim != 2 or xyxy.shape[1] != 4:
            raise RuntimeError("learned sign detector returned malformed bounding boxes")
        if not (len(xyxy) == len(confidences) == len(class_ids)):
            raise RuntimeError("learned sign detector returned inconsistent result lengths")

        image_height, image_width = rgb.shape[:2]
        detections: list[TrafficSign] = []
        for raw_box, raw_score, raw_class_id in zip(xyxy, confidences, class_ids, strict=True):
            score = float(raw_score)
            class_id = int(raw_class_id)
            class_name = self._class_name(result.names, class_id)
            sign_class = _CLASS_BY_NAME.get(class_name or "")
            if sign_class is None or not math.isfinite(score) or score < self.confidence:
                continue

            x1, y1, x2, y2 = (float(value) for value in raw_box)
            if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
                continue
            x1 = min(max(x1, 0.0), float(image_width))
            y1 = min(max(y1, 0.0), float(image_height))
            x2 = min(max(x2, 0.0), float(image_width))
            y2 = min(max(y2, 0.0), float(image_height))
            if x2 <= x1 or y2 <= y1:
                continue
            # A panel cut by the frame boundary has incomplete shape and text evidence.
            # It will become usable after entering the image; acting on it earlier only
            # amplified building-edge false positives in the cluttered recording.
            if x1 <= 1.0 or y1 <= 1.0 or x2 >= image_width - 1.0 or y2 >= image_height - 1.0:
                continue

            detections.append(
                TrafficSign(
                    cls=sign_class,
                    bbox=(x1, y1, x2, y2),
                    score=min(1.0, score),
                    value=None,
                    distance_m=None,
                )
            )
        return detections

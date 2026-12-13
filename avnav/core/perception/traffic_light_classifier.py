"""Raw red/amber/green readings from a detected traffic-light crop.

Member E's shared YOLO detector finds the light housing. This second stage reads
its RGB crop using Member C's trained checkpoint. A prediction is diagnostic
evidence, not a stop/go instruction: the current checkpoint has not established
safe behaviour on small, distant or ambiguous lights in independent Webots runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from avnav.core.common import BBox
from avnav.core.perception.detector import _pick_device
from avnav.core.perception.yolo_detector import SideDetection

TRAFFIC_LIGHT_CLASSES = ("amber", "green", "red")
"""Class order saved by ``tools.train_traffic_light_classifier``."""


@dataclass(frozen=True)
class TrafficLightColourPrediction:
    """One raw crop reading, including the full class distribution."""

    state: Literal["amber", "green", "red"]
    confidence: float
    probabilities: tuple[float, float, float]


class TrafficLightColourClassifier(Protocol):
    """Read a housing crop supplied by the shared detector."""

    def predict(self, crop_rgb: np.ndarray) -> TrafficLightColourPrediction:
        """Return raw colour probabilities for one RGB crop."""


@dataclass(frozen=True)
class TrafficLightReading:
    """Detector box paired with a raw colour reading from the same image."""

    bbox: BBox
    detector_score: float
    colour: TrafficLightColourPrediction
    distance_m: float | None = None
    """Planar depth to the detected housing, or ``None`` when it is unmeasured."""
    touches_image_border: bool = False
    """Whether the detector box reaches the configured image-edge margin."""
    image_size_px: tuple[int, int] | None = None
    """Source image ``(width, height)``, used to predict when the head leaves view."""


def traffic_light_short_side_px(reading: TrafficLightReading) -> float:
    """Return the shorter side of a detector box without rounding it to pixels."""

    x1, y1, x2, y2 = reading.bbox
    return min(x2 - x1, y2 - y1)


def traffic_light_reading_is_usable(
    reading: TrafficLightReading,
    *,
    state: Literal["green", "red"],
    min_short_side_px: float,
    min_confidence: float,
) -> bool:
    """Validate one raw colour reading before a driving rule may consume it.

    This is deliberately an abstention policy, not another detector.  It uses the
    shared YOLO box and the classifier's raw output.  The red-light rule applies a
    stricter size requirement to green release evidence than to red stop evidence:
    an unreadable or missing lamp must never be treated as permission to proceed.

    A box touching an image edge is also rejected because the lit lamp may already be
    outside the crop.  The thresholds remain explicit inputs because the committed
    validation evidence supports only the current single-light Webots operating domain.
    The function does not decide route relevance at a multi-head city intersection.
    """

    if state not in {"green", "red"}:
        raise ValueError("state must be green or red")
    if (
        isinstance(min_short_side_px, bool)
        or not isinstance(min_short_side_px, Real)
        or not math.isfinite(float(min_short_side_px))
        or min_short_side_px <= 0.0
    ):
        raise ValueError("min_short_side_px must be finite and positive")
    if (
        isinstance(min_confidence, bool)
        or not isinstance(min_confidence, Real)
        or not math.isfinite(float(min_confidence))
        or not 0.0 <= min_confidence <= 1.0
    ):
        raise ValueError("min_confidence must be finite and in [0, 1]")
    numeric = (*reading.bbox, reading.detector_score, reading.colour.confidence)
    if not all(math.isfinite(float(value)) for value in numeric):
        return False
    if not 0.0 <= reading.detector_score <= 1.0:
        return False
    if not 0.0 <= reading.colour.confidence <= 1.0:
        return False
    if not isinstance(reading.touches_image_border, bool) or reading.touches_image_border:
        return False
    return (
        reading.colour.state == state
        and reading.colour.confidence >= min_confidence
        and traffic_light_short_side_px(reading) >= min_short_side_px
    )


def classify_traffic_light_boxes(
    rgb: np.ndarray,
    boxes: list[SideDetection],
    classifier: TrafficLightColourClassifier,
    *,
    border_margin_px: float = 2.0,
) -> list[TrafficLightReading]:
    """Read only the shared YOLO light boxes from this exact RGB frame.

    The caller must supply ``boxes`` captured during ``detect(rgb)``; a later read
    of the detector's mutable ``last_traffic_lights`` can pair boxes with the wrong
    frame when perception is asynchronous.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a uint8 RGB image")
    if (
        isinstance(border_margin_px, bool)
        or not isinstance(border_margin_px, Real)
        or not math.isfinite(float(border_margin_px))
        or border_margin_px < 0.0
    ):
        raise ValueError("border_margin_px must be finite and non-negative")
    margin = float(border_margin_px)
    image_height, image_width = rgb.shape[:2]
    readings: list[TrafficLightReading] = []
    for box in boxes:
        if box.name != "traffic_light":
            raise ValueError("classify_traffic_light_boxes accepts traffic_light boxes only")
        x1, y1, x2, y2 = box.bbox
        if not all(math.isfinite(value) for value in box.bbox):
            continue
        left = max(0, math.floor(x1))
        top = max(0, math.floor(y1))
        right = min(image_width, math.ceil(x2))
        bottom = min(image_height, math.ceil(y2))
        if right <= left or bottom <= top:
            continue
        colour = classifier.predict(rgb[top:bottom, left:right])
        readings.append(
            TrafficLightReading(
                bbox=box.bbox,
                detector_score=box.score,
                colour=colour,
                touches_image_border=(
                    x1 <= margin
                    or y1 <= margin
                    or x2 >= image_width - margin
                    or y2 >= image_height - margin
                ),
                image_size_px=(image_width, image_height),
            )
        )
    return readings


class MobileNetTrafficLightClassifier:
    """Lazy loader for Member C's locally trained MobileNetV3-Small checkpoint.

    ``predict`` deliberately has no acceptance threshold. Its raw output must
    be evaluated with detector boxes and a separate uncertainty policy before
    it can affect driving.
    """

    def __init__(self, weights: str | Path, *, device: str = "auto") -> None:
        if device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device must be auto, cpu, cuda, or mps")
        self.weights = Path(weights)
        self.requested_device = device
        self._torch: object | None = None
        self._model: object | None = None
        self._device: object | None = None
        self._transform: object | None = None

    def _load_backend(self) -> None:
        if self._model is not None:
            return
        if not self.weights.is_file():
            raise FileNotFoundError(f"traffic-light classifier weights not found: {self.weights}")

        try:
            import torch
            from torchvision import transforms
            from torchvision.models import mobilenet_v3_small
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "traffic-light classification needs the optional inference dependencies"
            ) from error

        selected = self.requested_device
        if selected == "auto":
            selected = _pick_device(torch)
        if selected == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if selected == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available")
        device = torch.device(selected)

        checkpoint = torch.load(self.weights, map_location="cpu", weights_only=True)
        if tuple(checkpoint.get("classes", ())) != TRAFFIC_LIGHT_CLASSES:
            raise ValueError("traffic-light checkpoint class order must be amber, green, red")
        image_size = checkpoint.get("image_size")
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size <= 0:
            raise ValueError("traffic-light checkpoint has an invalid image_size")
        source_hash = checkpoint.get("source_manifest_sha256")
        if (
            not isinstance(source_hash, str)
            or len(source_hash) != 64
            or any(char not in "0123456789abcdef" for char in source_hash)
        ):
            raise ValueError("traffic-light checkpoint has no valid source manifest hash")

        model = mobilenet_v3_small(weights=None)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, len(TRAFFIC_LIGHT_CLASSES)
        )
        model.load_state_dict(checkpoint["model_state"])
        model.to(device).eval()
        transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )
        self._torch, self._model, self._device, self._transform = (
            torch,
            model,
            device,
            transform,
        )

    @staticmethod
    def _prediction_from_probabilities(probabilities: np.ndarray) -> TrafficLightColourPrediction:
        """Map checkpoint indices to colours without changing their trained order."""
        if probabilities.shape != (len(TRAFFIC_LIGHT_CLASSES),):
            raise ValueError("traffic-light probabilities must have shape (3,)")
        if (
            not np.all(np.isfinite(probabilities))
            or np.any(probabilities < 0.0)
            or not math.isclose(float(np.sum(probabilities)), 1.0, abs_tol=1e-4)
        ):
            raise ValueError("traffic-light probabilities must be a finite distribution")
        index = int(np.argmax(probabilities))
        return TrafficLightColourPrediction(
            state=TRAFFIC_LIGHT_CLASSES[index],
            confidence=float(probabilities[index]),
            probabilities=tuple(float(value) for value in probabilities),
        )

    def predict(self, crop_rgb: np.ndarray) -> TrafficLightColourPrediction:
        """Read one RGB housing crop, returning raw probabilities only."""
        if not isinstance(crop_rgb, np.ndarray):
            raise ValueError("crop_rgb must be a numpy array")
        if crop_rgb.ndim != 3 or crop_rgb.shape[2] != 3:
            raise ValueError("crop_rgb must have shape (H, W, 3)")
        if crop_rgb.dtype != np.uint8:
            raise ValueError("crop_rgb must have dtype uint8")
        if crop_rgb.shape[0] == 0 or crop_rgb.shape[1] == 0:
            raise ValueError("crop_rgb dimensions must be non-zero")

        self._load_backend()
        if any(
            value is None for value in (self._torch, self._model, self._device, self._transform)
        ):
            raise RuntimeError("traffic-light classifier backend did not initialise")
        tensor = self._transform(np.ascontiguousarray(crop_rgb)).unsqueeze(0).to(self._device)
        with self._torch.inference_mode():
            probabilities = self._torch.softmax(self._model(tensor), dim=1)[0]
        return self._prediction_from_probabilities(probabilities.detach().cpu().numpy())

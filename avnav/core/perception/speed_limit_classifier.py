"""Optional numeric classifier for detected speed-limit panels. Workstream C.

The traffic-sign detector first localises a generic ``speed_limit`` panel.  This
module is the second stage: it reads 45, 55 or 65 from a sufficiently large RGB
crop.  PyTorch and torchvision are imported lazily, so the OpenCV fallback and the
ordinary test suite do not require the optional inference dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import numpy as np

from avnav.core.common import SignClass, TrafficSign

SPEED_LIMIT_CLASSES = (45, 55, 65)
"""Numeric classes supported by the current labelled Webots dataset."""

MIN_READABLE_SHORT_SIDE_PX = 16
"""Smallest crop sent to the numeric classifier.

On the unchanged held-out crop set, the v4+ checkpoint was 77/77 correct at 16
pixels and above. Below that gate, all 140 small 55 panels and all 140 small 65
panels were predicted as 45. Smaller panels therefore remain detected as a generic
speed-limit sign with ``value=None`` instead of receiving a misleading numeric value.
"""


@dataclass(frozen=True)
class SpeedLimitPrediction:
    """One numeric reading and its classifier confidence."""

    value_kmh: int
    confidence: float

    def __post_init__(self) -> None:
        if self.value_kmh not in SPEED_LIMIT_CLASSES:
            raise ValueError(f"unsupported speed-limit value: {self.value_kmh}")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and within [0, 1]")


class SpeedLimitValueClassifier(Protocol):
    """Boundary between sign localisation and numeric classification."""

    def predict(self, crop_rgb: np.ndarray) -> SpeedLimitPrediction | None:
        """Read one tightly cropped speed-limit panel, or abstain."""


def classify_speed_limit_values(
    rgb: np.ndarray,
    signs: list[TrafficSign],
    classifier: SpeedLimitValueClassifier,
    *,
    min_short_side_px: int = MIN_READABLE_SHORT_SIDE_PX,
) -> list[TrafficSign]:
    """Attach numeric values only to speed panels large enough to be readable.

    STOP and other sign classes pass through unchanged.  A speed-limit detection
    below the measured readability boundary is preserved, but its numeric value is
    cleared so :class:`~avnav.core.navigation.speed_planner.SpeedPlanner` cannot act
    on a guess.  Returned detections are copies; the caller's objects are not mutated.
    """
    if (
        isinstance(min_short_side_px, bool)
        or not isinstance(min_short_side_px, int)
        or min_short_side_px <= 0
    ):
        raise ValueError("min_short_side_px must be a positive integer")

    image_height, image_width = rgb.shape[:2]
    classified: list[TrafficSign] = []
    for sign in signs:
        if sign.cls is not SignClass.SPEED_LIMIT:
            classified.append(sign)
            continue

        x1, y1, x2, y2 = sign.bbox
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        if min(width, height) < min_short_side_px:
            classified.append(replace(sign, value=None))
            continue

        crop_x1 = max(0, math.floor(x1))
        crop_y1 = max(0, math.floor(y1))
        crop_x2 = min(image_width, math.ceil(x2))
        crop_y2 = min(image_height, math.ceil(y2))
        if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
            classified.append(replace(sign, value=None))
            continue

        prediction = classifier.predict(rgb[crop_y1:crop_y2, crop_x1:crop_x2])
        if prediction is None:
            classified.append(replace(sign, value=None))
            continue
        classified.append(
            replace(
                sign,
                value=float(prediction.value_kmh),
                score=min(sign.score, prediction.confidence),
            )
        )

    return classified


class MobileNetSpeedLimitClassifier:
    """Load a calibrated, locally trained MobileNetV3-Small checkpoint on first use."""

    def __init__(
        self,
        weights: str | Path,
        *,
        device: str = "auto",
        confidence_threshold: float | None = None,
    ) -> None:
        """Store the lazy-loading configuration.

        ``confidence_threshold=None`` requires a validation-calibrated threshold in
        the checkpoint. An explicit value is intended for evaluation and migration of
        older checkpoints; production callers should use the saved calibration.
        """
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda")
        if confidence_threshold is not None and (
            isinstance(confidence_threshold, bool)
            or not isinstance(confidence_threshold, (int, float))
            or not math.isfinite(float(confidence_threshold))
            or not 0.0 <= confidence_threshold <= 1.0
        ):
            raise ValueError("confidence_threshold must be None or finite and within [0, 1]")
        self.weights = Path(weights)
        self.requested_device = device
        self.requested_confidence_threshold = (
            None if confidence_threshold is None else float(confidence_threshold)
        )
        self._torch: object | None = None
        self._model: object | None = None
        self._device: object | None = None
        self._transform: object | None = None
        self._image_size = 128
        self._confidence_threshold = self.requested_confidence_threshold

    def _load_backend(self) -> None:
        """Load optional libraries and the trusted local checkpoint once."""
        if self._model is not None:
            return
        if not self.weights.is_file():
            raise FileNotFoundError(f"speed-limit classifier weights not found: {self.weights}")

        try:
            import torch
            from torchvision import transforms
            from torchvision.models import mobilenet_v3_small
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "speed-limit classification requires the optional inference dependencies; "
                "install them with `python -m pip install -e .[inference]`"
            ) from error

        selected = self.requested_device
        if selected == "auto":
            selected = "cuda" if torch.cuda.is_available() else "cpu"
        if selected == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        device = torch.device(selected)

        checkpoint = torch.load(self.weights, map_location=device, weights_only=True)
        classes = tuple(int(value) for value in checkpoint.get("classes", ()))
        if classes != SPEED_LIMIT_CLASSES:
            raise ValueError(
                f"classifier checkpoint classes must be {SPEED_LIMIT_CLASSES}, got {classes}"
            )
        config = checkpoint.get("config", {})
        image_size = config.get("image_size", 128)
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size <= 0:
            raise ValueError("classifier checkpoint has an invalid image_size")
        threshold = self.requested_confidence_threshold
        if threshold is None:
            threshold = checkpoint.get("confidence_threshold")
            if threshold is None:
                raise ValueError(
                    "classifier checkpoint has no validation-calibrated confidence_threshold; "
                    "calibrate it with tools.evaluate_speed_limit_classifier"
                )
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold))
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError("classifier checkpoint has an invalid confidence_threshold")

        model = mobilenet_v3_small(weights=None)
        input_features = model.classifier[-1].in_features
        model.classifier[-1] = torch.nn.Linear(input_features, len(SPEED_LIMIT_CLASSES))
        model.load_state_dict(checkpoint["model_state"])
        model.to(device).eval()

        evaluation_transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

        self._torch = torch
        self._model = model
        self._device = device
        self._transform = evaluation_transform
        self._image_size = image_size
        self._confidence_threshold = float(threshold)

    def predict(self, crop_rgb: np.ndarray) -> SpeedLimitPrediction | None:
        """Return a supported value only when confidence reaches validation threshold."""
        if not isinstance(crop_rgb, np.ndarray):
            raise ValueError("crop_rgb must be a numpy array")
        if crop_rgb.ndim != 3 or crop_rgb.shape[2] != 3:
            raise ValueError("crop_rgb must have shape (H, W, 3)")
        if crop_rgb.dtype != np.uint8:
            raise ValueError("crop_rgb must have dtype uint8")
        if crop_rgb.shape[0] == 0 or crop_rgb.shape[1] == 0:
            raise ValueError("crop_rgb dimensions must be non-zero")

        self._load_backend()
        if (
            self._torch is None
            or self._model is None
            or self._device is None
            or self._transform is None
            or self._confidence_threshold is None
        ):
            raise RuntimeError("speed-limit classifier backend did not initialise")

        torch = self._torch
        tensor = self._transform(np.ascontiguousarray(crop_rgb)).unsqueeze(0).to(self._device)

        with torch.no_grad():
            probabilities = torch.softmax(self._model(tensor), dim=1)[0]
        return self._prediction_from_probabilities(
            probabilities.detach().cpu().numpy(),
        )

    def _prediction_from_probabilities(
        self,
        probabilities: np.ndarray,
    ) -> SpeedLimitPrediction | None:
        """Convert one three-class distribution into an answer or abstention."""
        if probabilities.shape != (len(SPEED_LIMIT_CLASSES),):
            raise ValueError(
                f"classifier probabilities must have shape ({len(SPEED_LIMIT_CLASSES)},)"
            )
        if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0.0):
            raise ValueError("classifier probabilities must be finite and non-negative")
        if self._confidence_threshold is None:
            raise RuntimeError("speed-limit classifier confidence threshold is unavailable")

        class_index = int(np.argmax(probabilities))
        confidence_value = float(probabilities[class_index])
        if confidence_value < self._confidence_threshold:
            return None
        return SpeedLimitPrediction(
            value_kmh=SPEED_LIMIT_CLASSES[class_index],
            confidence=confidence_value,
        )

"""Semantic segmentation inference. Workstream A.

The default backend is a public SegFormer-B0 model pre-trained on Cityscapes.  Model
loading is deliberately lazy: importing :mod:`avnav` and running the ordinary test
suite must not download weights or require PyTorch.

Cityscapes has a ``road`` class but no separate lane-marking class.  The network road
prediction is therefore combined with a conservative white/yellow colour test to
preserve lane markings as :class:`~avnav.core.common.SegmentationClass.LANE_LINE`.
Nothing is trained from scratch in this assignment.
"""

from __future__ import annotations

import numpy as np

from avnav.core.common import SegmentationClass

DEFAULT_WEIGHTS = "nvidia/segformer-b0-finetuned-cityscapes-640-1280"
"""Small public Cityscapes checkpoint used when no local weights are supplied."""

DEFAULT_REVISION = "618918f3e955c8c4364d73cdbd403a40282b98b9"
"""Pinned Hugging Face revision of :data:`DEFAULT_WEIGHTS`."""

_CITYSCAPES_ROAD = 0
_CITYSCAPES_PEOPLE = (11, 12)
_CITYSCAPES_VEHICLES = (13, 14, 15, 16, 17, 18)


def _road_surface_candidates(rgb: np.ndarray, predicted_road: np.ndarray) -> np.ndarray:
    """Reject road predictions whose appearance differs strongly from nearby asphalt.

    Cityscapes models tend to extend road over Webots' textureless verges.  The bottom
    band of a forward-facing driving image holds the nearest road surface, so the
    darkest quarter of its predicted-road pixels supplies a per-frame colour reference
    without using simulator ground truth. If too few seed pixels exist, the learned
    prediction is retained unchanged rather than inventing a road colour from inadequate
    evidence.

    The band spans the full width. On a tight left bend the asphalt is only in the
    bottom-left corner while the bottom centre is verge the network also calls road; a
    centre-only seed then takes the verge as the reference, keeps the verge and discards
    the asphalt, and the lane is lost while the vehicle is still in it.
    """
    height, _ = predicted_road.shape
    seed_rows = slice(height * 4 // 5, height)
    seed_road = predicted_road[seed_rows, :]
    seed_pixels = rgb[seed_rows, :][seed_road]
    if seed_pixels.shape[0] < 16:
        return predicted_road

    luminance = seed_pixels.astype(np.float32).mean(axis=1)
    darker_pixels = seed_pixels[luminance <= np.percentile(luminance, 25)]
    reference = np.median(darker_pixels, axis=0)
    colour_distance = np.max(np.abs(rgb.astype(np.float32) - reference), axis=2)
    return predicted_road & (colour_distance <= 65.0)


def _lane_line_candidates(rgb: np.ndarray, road: np.ndarray) -> np.ndarray:
    """Find bright white or yellow markings inside the predicted road region.

    Restricting the colour test to pixels the network calls road prevents bright sky,
    buildings and vehicles from becoming lane markings.  This is intentionally a
    conservative adapter between the Cityscapes and project label schemas, not a second
    learned model.
    """
    channels = rgb.astype(np.int16)
    red, green, blue = (channels[..., index] for index in range(3))
    channel_min = channels.min(axis=2)
    channel_max = channels.max(axis=2)

    white = (channel_min >= 170) & ((channel_max - channel_min) <= 45)
    yellow = (
        (red >= 160)
        & (green >= 130)
        & (blue <= 140)
        & ((red - blue) >= 50)
        & ((green - blue) >= 35)
    )
    return road & (white | yellow)


def _project_cityscapes_prediction(prediction: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Map Cityscapes train IDs onto the project's segmentation contract.

    ``prediction`` supplies the learned semantic class IDs, while ``rgb``
    provides the colour evidence used to recover white/yellow lane markings
    and reject road pixels whose appearance differs from nearby asphalt.
    Both inputs must describe the same frame.
    """
    if prediction.ndim != 2 or prediction.shape != rgb.shape[:2]:
        raise ValueError(
            "Cityscapes prediction must be 2-D and match the image size, "
            f"got prediction {prediction.shape} for image {rgb.shape}"
        )

    mask = np.full(prediction.shape, SegmentationClass.BACKGROUND, dtype=np.uint8)
    predicted_road = prediction == _CITYSCAPES_ROAD
    lane_lines = _lane_line_candidates(rgb, predicted_road)
    road = _road_surface_candidates(rgb, predicted_road) & ~lane_lines
    mask[road] = SegmentationClass.ROAD
    mask[np.isin(prediction, _CITYSCAPES_PEOPLE)] = SegmentationClass.PEDESTRIAN
    mask[np.isin(prediction, _CITYSCAPES_VEHICLES)] = SegmentationClass.VEHICLE
    mask[lane_lines] = SegmentationClass.LANE_LINE
    return mask


class Segmenter:
    """Produces a per-pixel road and lane-line mask from an RGB frame."""

    def __init__(self, weights: str | None = None) -> None:
        """Store configuration and defer loading the model until first inference.

        Args:
            weights: Local path or Hugging Face model identifier. ``None`` selects the
                pinned :data:`DEFAULT_WEIGHTS` checkpoint.
        """
        self.weights = weights or DEFAULT_WEIGHTS
        self._revision = DEFAULT_REVISION if weights is None else None
        self._processor: object | None = None
        self._model: object | None = None
        self._torch: object | None = None
        self._device: str | None = None

    def _load_backend(self) -> None:
        """Load the optional inference stack and weights exactly once."""
        if self._model is not None:
            return

        try:
            import torch
            from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "semantic segmentation requires the optional inference dependencies; "
                "install them with `python -m pip install -e .[inference]`"
            ) from error

        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

        revision = {"revision": self._revision} if self._revision is not None else {}
        self._processor = AutoImageProcessor.from_pretrained(self.weights, **revision)
        self._model = SegformerForSemanticSegmentation.from_pretrained(self.weights, **revision).to(
            device
        )
        self._model.eval()
        self._torch = torch
        self._device = device

    def _predict_cityscapes(self, rgb: np.ndarray) -> np.ndarray:
        """Run the backend and return a full-resolution Cityscapes train-ID mask."""
        self._load_backend()
        if self._processor is None or self._model is None or self._torch is None:
            raise RuntimeError("semantic-segmentation backend did not initialise")

        inputs = self._processor(images=rgb, return_tensors="pt")
        inputs = {name: value.to(self._device) for name, value in inputs.items()}
        with self._torch.no_grad():
            outputs = self._model(**inputs)
        prediction = self._processor.post_process_semantic_segmentation(
            outputs, target_sizes=[rgb.shape[:2]]
        )[0]
        return prediction.detach().cpu().numpy()

    def segment(self, rgb: np.ndarray) -> np.ndarray:
        """Return a segmentation mask for one RGB frame.

        The output schema is :class:`~avnav.core.common.SegmentationClass`. ``ROAD`` and
        ``LANE_LINE`` are separate classes, matching how Webots labels them, so lane
        markings are available as their own region rather than as texture inside the
        road.

        Args:
            rgb: ``(H, W, 3)`` ``uint8`` image in RGB channel order.

        Returns:
            A ``(H, W)`` ``uint8`` mask of
            :class:`~avnav.core.common.SegmentationClass` values. Recorded ground truth
            arrives from Webots as RGB and is converted to the same indices by
            :func:`avnav.adapters.webots_adapter.decode_segmentation_mask`, so a
            prediction and its label can be compared without further translation.

        Raises:
            ValueError: If ``rgb`` is not an ``(H, W, 3)`` ``uint8`` image.
            RuntimeError: If optional inference dependencies are unavailable.
        """
        if not isinstance(rgb, np.ndarray):
            raise ValueError("rgb must be a numpy array")
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"rgb must have shape (H, W, 3), got {rgb.shape}")
        if rgb.dtype != np.uint8:
            raise ValueError(f"rgb must have dtype uint8, got {rgb.dtype}")
        if rgb.shape[0] == 0 or rgb.shape[1] == 0:
            raise ValueError("rgb image dimensions must be non-zero")

        prediction = self._predict_cityscapes(rgb)
        return _project_cityscapes_prediction(prediction, rgb)

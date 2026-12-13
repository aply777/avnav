"""The runner's warning when SegFormer is unavailable and lanes fall back (#32)."""

from __future__ import annotations

import numpy as np

from avnav.core.perception.segmenter import Segmenter
from tools.run_webots_pipeline import _segmenter_warning


class _Pipeline:
    def __init__(self, segmenter) -> None:
        self.segmenter = segmenter


class _MissingDependencies(Segmenter):
    def _load_backend(self) -> None:
        try:
            raise ModuleNotFoundError("No module named 'transformers'")
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "semantic segmentation requires the optional inference dependencies"
            ) from error


class _LoadsOnRetry(Segmenter):
    def segment(self, rgb: np.ndarray) -> np.ndarray:
        self._device = "cpu"
        return np.zeros(rgb.shape[:2], dtype=np.uint8)


def test_a_segmenter_without_its_dependencies_warns_with_the_reason_and_the_fix() -> None:
    warning = _segmenter_warning(_Pipeline(_MissingDependencies()))

    assert warning is not None
    assert warning.startswith("WARNING: SegFormer is unavailable")
    assert "classical extractor" in warning
    assert "No module named 'transformers'" in warning
    assert 'pip install -e ".[dev,inference]"' in warning


def test_a_loaded_segmenter_gives_no_warning() -> None:
    segmenter = Segmenter()
    segmenter._device = "mps"

    assert _segmenter_warning(_Pipeline(segmenter)) is None


def test_a_segmenter_that_loads_when_retried_gives_no_warning() -> None:
    assert _segmenter_warning(_Pipeline(_LoadsOnRetry())) is None


def test_a_plug_in_segmenter_of_another_kind_is_not_second_guessed() -> None:
    class _Other:
        def segment(self, rgb):
            raise AssertionError("must not be called")

    assert _segmenter_warning(_Pipeline(_Other())) is None

"""Portability checks for the committed numeric speed-limit checkpoint."""

from pathlib import Path

import pytest

from avnav.core.perception.speed_limit_classifier import SPEED_LIMIT_CLASSES


def test_committed_checkpoint_is_safe_and_has_the_runtime_class_order() -> None:
    """The shipped checkpoint must load safely on Windows, macOS and Linux."""
    torch = pytest.importorskip("torch")
    checkpoint_path = Path(__file__).parents[1] / "models" / "avnav_speed_limit_value_calibrated.pt"

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    assert tuple(int(value) for value in checkpoint["classes"]) == SPEED_LIMIT_CLASSES
    assert isinstance(checkpoint["config"]["dataset"], str)
    assert isinstance(checkpoint["config"]["project"], str)

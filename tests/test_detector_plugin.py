"""The live runner's detector plug-in: --detector and --detector-weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from avnav.core.pipeline import Pipeline
from tools.run_webots_pipeline import (
    DEFAULT_TRACKER,
    PLUGIN_OPTIONS,
    _backend_line,
    build_plugins,
    load_module_class,
)


def _plugin_args(**options) -> argparse.Namespace:
    values = dict.fromkeys(PLUGIN_OPTIONS)
    values["detector_weights"] = None
    values.update(options)
    return argparse.Namespace(**values)


def test_a_module_can_be_built_with_keyword_arguments() -> None:
    from avnav.core.perception.detector import Detector

    detector = load_module_class("avnav.core.perception.detector:Detector", weights="b.pt")

    assert isinstance(detector, Detector)
    assert detector.weights == "b.pt"


def test_a_module_that_does_not_take_an_argument_says_so() -> None:
    with pytest.raises(ValueError, match="PIDController does not take weights="):
        load_module_class("avnav.core.control.pid_controller:PIDController", weights="b.pt")


def test_detector_weights_reach_the_named_detector(tmp_path: Path) -> None:
    weights = tmp_path / "avnav_det_v1_y26s_640.pt"
    weights.write_bytes(b"")

    loaded = build_plugins(
        _plugin_args(detector="avnav.core.perception.detector:Detector", detector_weights=weights)
    )

    assert list(loaded) == ["detector"]
    assert loaded["detector"].weights == str(weights)


def test_detector_weights_alone_go_to_the_assignment_1_detector(tmp_path: Path) -> None:
    from avnav.core.perception.detector import Detector

    weights = tmp_path / "frcnn.pth"
    weights.write_bytes(b"")

    detector = build_plugins(_plugin_args(detector_weights=weights))["detector"]

    assert type(detector) is Detector
    assert detector.weights == str(weights)


def test_missing_weights_and_a_detector_without_weights_fail_before_webots(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="--detector-weights: no file"):
        build_plugins(_plugin_args(detector_weights=tmp_path / "missing.pt"))

    weights = tmp_path / "b.pt"
    weights.write_bytes(b"")
    with pytest.raises(ValueError, match="--detector: PIDController does not take"):
        build_plugins(
            _plugin_args(
                detector="avnav.core.control.pid_controller:PIDController", detector_weights=weights
            )
        )


def test_the_tracker_option_builds_a_tracker_the_pipeline_accepts() -> None:
    from avnav.core.perception.tracker import SortTracker

    loaded = build_plugins(_plugin_args(tracker="avnav.core.perception.tracker:SortTracker"))

    assert list(loaded) == ["tracker"]
    assert isinstance(loaded["tracker"], SortTracker)
    assert Pipeline(**loaded).tracker is loaded["tracker"]


def test_the_default_tracker_is_sort_and_none_turns_it_off() -> None:
    from avnav.core.perception.tracker import SortTracker

    loaded = build_plugins(_plugin_args(tracker=DEFAULT_TRACKER))

    assert DEFAULT_TRACKER == "avnav.core.perception.tracker:SortTracker"
    assert isinstance(loaded["tracker"], SortTracker)
    assert build_plugins(_plugin_args(tracker="none")) == {}
    assert build_plugins(_plugin_args(tracker="None")) == {}
    assert Pipeline().tracker is None  # the library default is unchanged


def test_no_options_build_no_modules() -> None:
    assert build_plugins(_plugin_args()) == {}


def test_the_backend_line_names_a_replacement_detector() -> None:
    class FineTunedDetector:
        _device = "cuda"

        def detect(self, rgb):
            return []

    pipeline = Pipeline(detector=FineTunedDetector())

    assert _backend_line(pipeline).endswith("FineTunedDetector=cuda")

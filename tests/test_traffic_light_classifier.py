"""Contract checks for raw traffic-light colour readings."""

from pathlib import Path

import numpy as np
import pytest

from avnav.core.perception.traffic_light_classifier import (
    MobileNetTrafficLightClassifier,
    TrafficLightColourPrediction,
    TrafficLightReading,
    classify_traffic_light_boxes,
    traffic_light_reading_is_usable,
)
from avnav.core.perception.yolo_detector import SideDetection


@pytest.mark.parametrize(
    ("distribution", "expected_state"),
    [
        ([0.8, 0.1, 0.1], "amber"),
        ([0.1, 0.8, 0.1], "green"),
        ([0.1, 0.1, 0.8], "red"),
    ],
)
def test_saved_class_order_maps_to_correct_colour(distribution, expected_state):
    prediction = MobileNetTrafficLightClassifier._prediction_from_probabilities(
        np.array(distribution, dtype=np.float32)
    )
    assert prediction.state == expected_state
    assert prediction.confidence == pytest.approx(0.8)
    assert prediction.probabilities == pytest.approx(distribution)


@pytest.mark.parametrize(
    "distribution",
    [
        [0.5, 0.5],
        [0.5, 0.5, float("nan")],
        [-0.1, 0.6, 0.5],
        [0.3, 0.3, 0.3],
    ],
)
def test_invalid_probability_distribution_is_rejected(distribution):
    with pytest.raises(ValueError, match="probabilities"):
        MobileNetTrafficLightClassifier._prediction_from_probabilities(
            np.array(distribution, dtype=np.float32)
        )


@pytest.mark.parametrize(
    "crop",
    [
        np.zeros((5, 5), dtype=np.uint8),
        np.zeros((5, 5, 4), dtype=np.uint8),
        np.zeros((0, 5, 3), dtype=np.uint8),
        np.zeros((5, 5, 3), dtype=np.float32),
    ],
)
def test_bad_rgb_crop_is_rejected_before_loading_weights(crop):
    classifier = MobileNetTrafficLightClassifier(Path("__missing_light_weights__.pt"))
    with pytest.raises(ValueError, match="crop_rgb"):
        classifier.predict(crop)


def test_missing_weights_are_reported_before_optional_imports():
    classifier = MobileNetTrafficLightClassifier(Path("__missing_light_weights__.pt"), device="cpu")
    with pytest.raises(FileNotFoundError, match="weights not found"):
        classifier.predict(np.zeros((5, 5, 3), dtype=np.uint8))


def test_mps_is_an_accepted_explicit_device():
    classifier = MobileNetTrafficLightClassifier(Path("unused.pt"), device="mps")
    assert classifier.requested_device == "mps"


def test_unknown_device_is_rejected():
    with pytest.raises(ValueError, match="cpu, cuda, or mps"):
        MobileNetTrafficLightClassifier(Path("unused.pt"), device="tpu")


def test_shared_detector_box_is_cropped_from_its_rgb_frame():
    class Reader:
        def predict(self, crop_rgb):
            assert crop_rgb.shape == (3, 2, 3)
            assert np.all(crop_rgb == (12, 34, 56))
            return TrafficLightColourPrediction("red", 0.9, (0.05, 0.05, 0.9))

    rgb = np.zeros((12, 12, 3), dtype=np.uint8)
    rgb[3:6, 4:6] = (12, 34, 56)
    boxes = [SideDetection(name="traffic_light", bbox=(4, 3, 6, 6), score=0.8)]
    readings = classify_traffic_light_boxes(rgb, boxes, Reader())

    assert len(readings) == 1
    assert readings[0].bbox == (4, 3, 6, 6)
    assert readings[0].detector_score == 0.8
    assert readings[0].colour.state == "red"
    assert readings[0].touches_image_border is False
    assert readings[0].image_size_px == (12, 12)


def test_box_inside_two_pixel_edge_margin_is_unknown() -> None:
    class Reader:
        def predict(self, crop_rgb):
            return TrafficLightColourPrediction("green", 0.99, (0.005, 0.99, 0.005))

    rgb = np.zeros((320, 640, 3), dtype=np.uint8)
    boxes = [SideDetection(name="traffic_light", bbox=(625.2, 32.8, 639.9, 128.2), score=0.95)]

    [reading] = classify_traffic_light_boxes(rgb, boxes, Reader())

    assert reading.touches_image_border is True
    assert not traffic_light_reading_is_usable(
        reading,
        state="green",
        min_short_side_px=10.0,
        min_confidence=0.9,
    )


@pytest.mark.parametrize("margin", [-0.1, float("nan"), True])
def test_invalid_border_margin_is_rejected(margin) -> None:
    with pytest.raises(ValueError, match="border_margin_px"):
        classify_traffic_light_boxes(
            np.zeros((10, 10, 3), dtype=np.uint8),
            [],
            object(),  # type: ignore[arg-type]
            border_margin_px=margin,
        )


def test_box_reader_skips_out_of_frame_boxes():
    class Reader:
        def predict(self, crop_rgb):
            raise AssertionError("out-of-frame box must not reach classifier")

    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    boxes = [SideDetection(name="traffic_light", bbox=(10, 1, 12, 4), score=0.8)]
    assert classify_traffic_light_boxes(rgb, boxes, Reader()) == []


def test_box_reader_clips_boxes_at_left_and_top_edges():
    class Reader:
        def predict(self, crop_rgb):
            assert crop_rgb.shape == (4, 4, 3)
            return TrafficLightColourPrediction("green", 0.9, (0.05, 0.9, 0.05))

    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    boxes = [SideDetection(name="traffic_light", bbox=(-2.2, -1.2, 4.0, 4.0), score=0.8)]

    [reading] = classify_traffic_light_boxes(rgb, boxes, Reader())

    assert reading.bbox == (-2.2, -1.2, 4.0, 4.0)
    assert reading.touches_image_border is True


def test_box_reader_skips_non_finite_boxes():
    class Reader:
        def predict(self, crop_rgb):
            raise AssertionError("non-finite box must not reach classifier")

    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    boxes = [SideDetection(name="traffic_light", bbox=(float("nan"), 1, 4, 4), score=0.8)]

    assert classify_traffic_light_boxes(rgb, boxes, Reader()) == []


def _reading(
    state: str,
    *,
    short_side_px: float = 10.0,
    confidence: float = 0.9,
    touches_image_border: bool = False,
) -> TrafficLightReading:
    prediction = TrafficLightColourPrediction(
        state,  # type: ignore[arg-type]
        confidence,
        (0.05, 0.05, 0.9),
    )
    return TrafficLightReading(
        bbox=(20.0, 30.0, 20.0 + short_side_px, 45.0),
        detector_score=0.8,
        colour=prediction,
        touches_image_border=touches_image_border,
    )


def test_release_gate_is_stricter_than_stop_gate():
    eight_pixel_red = _reading("red", short_side_px=8.0)
    eight_pixel_green = _reading("green", short_side_px=8.0)
    ten_pixel_green = _reading("green", short_side_px=10.0)

    assert traffic_light_reading_is_usable(
        eight_pixel_red,
        state="red",
        min_short_side_px=8.0,
        min_confidence=0.9,
    )
    assert not traffic_light_reading_is_usable(
        eight_pixel_green,
        state="green",
        min_short_side_px=10.0,
        min_confidence=0.9,
    )
    assert traffic_light_reading_is_usable(
        ten_pixel_green,
        state="green",
        min_short_side_px=10.0,
        min_confidence=0.9,
    )


def test_gate_rejects_wrong_colour_low_confidence_and_non_finite_box():
    assert not traffic_light_reading_is_usable(
        _reading("green"),
        state="red",
        min_short_side_px=8.0,
        min_confidence=0.9,
    )
    assert not traffic_light_reading_is_usable(
        _reading("red", confidence=0.89),
        state="red",
        min_short_side_px=8.0,
        min_confidence=0.9,
    )
    invalid = TrafficLightReading(
        bbox=(20.0, 30.0, float("nan"), 45.0),
        detector_score=0.8,
        colour=TrafficLightColourPrediction("red", 0.95, (0.02, 0.03, 0.95)),
    )
    assert not traffic_light_reading_is_usable(
        invalid,
        state="red",
        min_short_side_px=8.0,
        min_confidence=0.9,
    )


@pytest.mark.parametrize("state", ["red", "green"])
def test_gate_rejects_a_box_touching_the_image_border(state):
    assert not traffic_light_reading_is_usable(
        _reading(state, touches_image_border=True),
        state=state,
        min_short_side_px=8.0,
        min_confidence=0.9,
    )


@pytest.mark.parametrize(
    ("detector_score", "colour_confidence"),
    [(-0.1, 0.95), (1.1, 0.95), (0.8, -0.1), (0.8, 1.1)],
)
def test_gate_rejects_scores_outside_probability_range(detector_score, colour_confidence):
    invalid = TrafficLightReading(
        bbox=(20.0, 30.0, 30.0, 45.0),
        detector_score=detector_score,
        colour=TrafficLightColourPrediction(
            "red",
            colour_confidence,
            (0.02, 0.03, 0.95),
        ),
    )

    assert not traffic_light_reading_is_usable(
        invalid,
        state="red",
        min_short_side_px=8.0,
        min_confidence=0.9,
    )


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("min_short_side_px", 0.0),
        ("min_short_side_px", True),
        ("min_short_side_px", float("nan")),
        ("min_confidence", -0.1),
        ("min_confidence", 1.1),
        ("min_confidence", False),
        ("min_confidence", float("nan")),
    ],
)
def test_gate_rejects_invalid_thresholds(parameter, value):
    arguments = {"min_short_side_px": 8.0, "min_confidence": 0.9}
    arguments[parameter] = value
    with pytest.raises(ValueError):
        traffic_light_reading_is_usable(
            _reading("red"),
            state="red",
            **arguments,
        )

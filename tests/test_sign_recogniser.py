"""Unit tests for the Workstream C traffic-sign recogniser."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import SignClass, TrafficSign
from avnav.core.perception.distance import estimate_distance
from avnav.core.perception.sign_recogniser import (
    SignRecogniser,
    filter_stop_signs_by_physical_size,
)
from avnav.core.perception.speed_limit_classifier import (
    MobileNetSpeedLimitClassifier,
    SpeedLimitPrediction,
    classify_speed_limit_values,
)

RECORDINGS = Path(__file__).parent / "data" / "recordings"


class _RecordingSpeedClassifier:
    """Small test double that records which panel crops reached stage two."""

    def __init__(self, prediction: SpeedLimitPrediction | None) -> None:
        self.prediction = prediction
        self.crop_shapes: list[tuple[int, ...]] = []

    def predict(self, crop_rgb: np.ndarray) -> SpeedLimitPrediction | None:
        self.crop_shapes.append(crop_rgb.shape)
        return self.prediction


class _RecordingSignDetector:
    """Test double for the learned sign-localisation boundary."""

    def __init__(
        self,
        detections: list[TrafficSign],
        error: Exception | None = None,
    ) -> None:
        self.detections = detections
        self.error = error
        self.calls = 0

    def detect(self, rgb: np.ndarray) -> list[TrafficSign]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return list(self.detections)


class _FailingSpeedClassifier:
    """Classifier double that verifies live recognition fails safe and only once."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, crop_rgb: np.ndarray) -> SpeedLimitPrediction:
        self.calls += 1
        raise RuntimeError("numeric inference unavailable")


class _OutOfSetMobileNet(MobileNetSpeedLimitClassifier):
    """Exercise production thresholding without loading optional model libraries."""

    def predict(self, crop_rgb: np.ndarray) -> SpeedLimitPrediction | None:
        del crop_rgb
        return self._prediction_from_probabilities(np.array([0.34, 0.33, 0.33], dtype=np.float32))


def _iou(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    """Return intersection over union for two xyxy boxes."""
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


@pytest.mark.parametrize(
    "value",
    [0.0, -20.0, float("nan"), float("inf"), float("-inf"), "20", True],
)
def test_invalid_configured_speed_limit_is_rejected(value: object) -> None:
    """Configured limits must be numeric, finite and strictly positive."""
    with pytest.raises(
        ValueError,
        match=r"speed_limit_value_kmh must be None or a finite positive number",
    ):
        SignRecogniser(speed_limit_value_kmh=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "value",
    [-1.0, float("nan"), float("inf"), float("-inf"), "80", True],
)
def test_invalid_min_area_is_rejected(value: object) -> None:
    """Candidate-area floors must be numeric, finite and non-negative."""
    with pytest.raises(
        ValueError,
        match=r"min_area must be a finite non-negative number",
    ):
        SignRecogniser(min_area=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("speed_limit_value_kmh", "min_area"),
    [
        (None, 0.0),
        (20.0, 80.0),
        (np.float32(30.0), np.int64(20)),
    ],
)
def test_valid_constructor_values_are_normalised(
    speed_limit_value_kmh: float | None,
    min_area: float,
) -> None:
    """Supported Python and NumPy numbers are stored consistently as floats."""
    recogniser = SignRecogniser(
        speed_limit_value_kmh=speed_limit_value_kmh,
        min_area=min_area,
    )

    expected_speed = None if speed_limit_value_kmh is None else float(speed_limit_value_kmh)
    assert recogniser.speed_limit_value_kmh == expected_speed
    assert recogniser.min_area == float(min_area)


def test_configured_value_and_numeric_classifier_are_mutually_exclusive() -> None:
    """A sign value must come from one explicit source, never two competing ones."""
    classifier = _RecordingSpeedClassifier(SpeedLimitPrediction(55, 0.9))

    with pytest.raises(ValueError, match="mutually exclusive"):
        SignRecogniser(speed_limit_value_kmh=45.0, speed_limit_classifier=classifier)


def test_small_speed_panel_remains_detected_without_a_guessed_value() -> None:
    """Panels below the measured readable size must not reach the classifier."""
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    classifier = _RecordingSpeedClassifier(SpeedLimitPrediction(55, 0.9))
    speed_sign = TrafficSign(
        cls=SignClass.SPEED_LIMIT,
        bbox=(5.0, 5.0, 17.0, 19.0),
        score=0.8,
        value=45.0,
    )
    stop_sign = TrafficSign(
        cls=SignClass.STOP,
        bbox=(20.0, 5.0, 35.0, 20.0),
        score=0.7,
    )

    result = classify_speed_limit_values(image, [speed_sign, stop_sign], classifier)

    assert result[0].cls is SignClass.SPEED_LIMIT
    assert result[0].value is None
    assert result[1] is stop_sign
    assert classifier.crop_shapes == []


def test_readable_speed_panel_is_cropped_and_classified() -> None:
    """A readable panel should receive the learned value and combined confidence."""
    image = np.zeros((50, 60, 3), dtype=np.uint8)
    image[7:31, 8:28] = (45, 55, 65)
    classifier = _RecordingSpeedClassifier(SpeedLimitPrediction(55, 0.75))
    sign = TrafficSign(
        cls=SignClass.SPEED_LIMIT,
        bbox=(8.0, 7.0, 28.0, 31.0),
        score=0.9,
    )

    result = classify_speed_limit_values(image, [sign], classifier)

    assert classifier.crop_shapes == [(24, 20, 3)]
    assert result[0].value == pytest.approx(55.0)
    assert result[0].score == pytest.approx(0.75)
    assert sign.value is None


def test_low_confidence_out_of_set_crop_keeps_value_unknown() -> None:
    """A crop unlike the three validation classes must not be forced to an argmax."""
    image = np.full((40, 40, 3), (10, 180, 240), dtype=np.uint8)
    classifier = _OutOfSetMobileNet("unused.pt", confidence_threshold=0.70)
    sign = TrafficSign(
        cls=SignClass.SPEED_LIMIT,
        bbox=(5.0, 5.0, 30.0, 30.0),
        score=0.9,
    )

    result = classify_speed_limit_values(image, [sign], classifier)

    assert result[0].value is None


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), True])
def test_invalid_classifier_confidence_threshold_is_rejected(threshold: object) -> None:
    with pytest.raises(ValueError, match="confidence_threshold"):
        MobileNetSpeedLimitClassifier(
            "unused.pt",
            confidence_threshold=threshold,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("value", [0, -1, 16.5, True])
def test_invalid_speed_panel_readability_boundary_is_rejected(value: object) -> None:
    """The pixel-size boundary must remain an explicit positive integer."""
    classifier = _RecordingSpeedClassifier(SpeedLimitPrediction(55, 0.9))

    with pytest.raises(ValueError, match="positive integer"):
        classify_speed_limit_values(
            np.zeros((20, 20, 3), dtype=np.uint8),
            [],
            classifier,
            min_short_side_px=value,  # type: ignore[arg-type]
        )


def test_no_sign_returns_empty_list() -> None:
    """A blank image should not produce any traffic-sign detections."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    recogniser = SignRecogniser()

    detections = recogniser.recognise(image)

    assert detections == []


def test_learned_detector_can_supply_primary_sign_detection() -> None:
    """An injected learned backend should feed the existing shared sign type."""
    learned_sign = TrafficSign(
        cls=SignClass.STOP,
        bbox=(20.0, 30.0, 50.0, 60.0),
        score=0.93,
    )
    detector = _RecordingSignDetector([learned_sign])
    recogniser = SignRecogniser(learned_detector=detector)

    detections = recogniser.recognise(np.zeros((100, 120, 3), dtype=np.uint8))

    assert detections == [learned_sign]
    assert detector.calls == 1


def test_empty_learned_result_keeps_classical_detection() -> None:
    """YOLO misses must not remove detections already covered by OpenCV."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    cv2.rectangle(image, (130, 60), (170, 130), (255, 255, 255), thickness=-1)
    detector = _RecordingSignDetector([])
    recogniser = SignRecogniser(learned_detector=detector, min_area=50.0)

    detections = recogniser.recognise(image)

    assert [item.cls for item in detections] == [SignClass.SPEED_LIMIT]


def test_learned_detection_wins_over_overlapping_classical_box() -> None:
    """The fallback should add recall without duplicating the learned result."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    cv2.rectangle(image, (130, 60), (170, 130), (255, 255, 255), thickness=-1)
    learned_sign = TrafficSign(
        cls=SignClass.SPEED_LIMIT,
        bbox=(130.0, 60.0, 171.0, 131.0),
        score=0.99,
    )
    recogniser = SignRecogniser(
        learned_detector=_RecordingSignDetector([learned_sign]),
        min_area=50.0,
    )

    detections = recogniser.recognise(image)

    assert detections == [learned_sign]


def test_numeric_classifier_only_reads_learned_detector_boxes() -> None:
    """Loose OpenCV fallback crops remain generic even beside a learned detection."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    cv2.rectangle(image, (130, 60), (170, 130), (255, 255, 255), thickness=-1)
    learned_sign = TrafficSign(
        cls=SignClass.SPEED_LIMIT,
        bbox=(20.0, 20.0, 50.0, 60.0),
        score=0.9,
    )
    classifier = _RecordingSpeedClassifier(SpeedLimitPrediction(55, 0.85))
    recogniser = SignRecogniser(
        learned_detector=_RecordingSignDetector([learned_sign]),
        speed_limit_classifier=classifier,
        min_area=50.0,
    )

    detections = recogniser.recognise(image)
    learned_result = next(sign for sign in detections if sign.bbox == learned_sign.bbox)
    classical_result = next(sign for sign in detections if sign.bbox != learned_sign.bbox)

    assert learned_result.value == pytest.approx(55.0)
    assert classical_result.cls is SignClass.SPEED_LIMIT
    assert classical_result.value is None
    assert classifier.crop_shapes == [(40, 30, 3)]


def test_numeric_classifier_failure_leaves_generic_sign_and_is_not_retried() -> None:
    """Optional numeric inference cannot crash or repeatedly stall the driving loop."""
    learned_sign = TrafficSign(
        cls=SignClass.SPEED_LIMIT,
        bbox=(20.0, 20.0, 50.0, 60.0),
        score=0.9,
    )
    classifier = _FailingSpeedClassifier()
    recogniser = SignRecogniser(
        learned_detector=_RecordingSignDetector([learned_sign]),
        speed_limit_classifier=classifier,
        use_classical_fallback=False,
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    first = recogniser.recognise(image)
    second = recogniser.recognise(image)

    assert first[0].value is None
    assert second[0].value is None
    assert classifier.calls == 1
    assert recogniser.speed_limit_classifier_error == (
        "RuntimeError: numeric inference unavailable"
    )


def test_residual_learned_duplicates_are_suppressed_per_class() -> None:
    """Overlapping learned boxes should not create repeated temporal evidence."""
    stronger = TrafficSign(
        cls=SignClass.STOP,
        bbox=(20.0, 20.0, 50.0, 50.0),
        score=0.9,
    )
    weaker = TrafficSign(
        cls=SignClass.STOP,
        bbox=(21.0, 21.0, 51.0, 51.0),
        score=0.7,
    )
    recogniser = SignRecogniser(
        learned_detector=_RecordingSignDetector([weaker, stronger]),
        use_classical_fallback=False,
    )

    detections = recogniser.recognise(np.zeros((80, 80, 3), dtype=np.uint8))

    assert detections == [stronger]


def test_learned_backend_failure_falls_back_once_and_records_reason() -> None:
    """A missing or broken model must not repeatedly disrupt the live recogniser."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    cv2.rectangle(image, (130, 60), (170, 130), (255, 255, 255), thickness=-1)
    detector = _RecordingSignDetector([], RuntimeError("inference unavailable"))
    recogniser = SignRecogniser(learned_detector=detector, min_area=50.0)

    first = recogniser.recognise(image)
    second = recogniser.recognise(image)

    assert [item.cls for item in first] == [SignClass.SPEED_LIMIT]
    assert [item.cls for item in second] == [SignClass.SPEED_LIMIT]
    assert detector.calls == 1
    assert recogniser.learned_detector_error == "RuntimeError: inference unavailable"


def test_learned_only_ablation_does_not_run_classical_detector() -> None:
    """The fallback can be disabled explicitly when measuring YOLO in isolation."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    cv2.rectangle(image, (130, 60), (170, 130), (255, 255, 255), thickness=-1)
    recogniser = SignRecogniser(
        learned_detector=_RecordingSignDetector([]),
        min_area=50.0,
        use_classical_fallback=False,
    )

    assert recogniser.recognise(image) == []


def test_configured_value_is_applied_to_learned_speed_sign() -> None:
    """The controlled-demo value source must work with either localiser."""
    learned_sign = TrafficSign(
        cls=SignClass.SPEED_LIMIT,
        bbox=(20.0, 20.0, 50.0, 60.0),
        score=0.9,
    )
    recogniser = SignRecogniser(
        learned_detector=_RecordingSignDetector([learned_sign]),
        speed_limit_value_kmh=55.0,
        use_classical_fallback=False,
    )

    detections = recogniser.recognise(np.zeros((100, 100, 3), dtype=np.uint8))

    assert detections[0].value == pytest.approx(55.0)
    assert learned_sign.value is None


def test_weights_and_injected_detector_are_mutually_exclusive() -> None:
    detector = _RecordingSignDetector([])

    with pytest.raises(ValueError, match="mutually exclusive"):
        SignRecogniser(weights="best.pt", learned_detector=detector)


def test_physical_size_filter_rejects_vehicle_fragment_and_keeps_real_sign() -> None:
    """Depth and calibration distinguish a small car patch from a real panel."""
    camera = webots_camera_intrinsics()
    vehicle_fragment = TrafficSign(
        cls=SignClass.STOP,
        bbox=(0.0, 0.0, 11.0, 16.0),
        score=0.9,
        distance_m=5.6,
    )
    real_sign = TrafficSign(
        cls=SignClass.STOP,
        bbox=(0.0, 0.0, 35.0, 35.0),
        score=0.9,
        distance_m=10.0,
    )

    filtered = filter_stop_signs_by_physical_size(
        [vehicle_fragment, real_sign],
        camera,
    )

    assert filtered == [real_sign]


@pytest.mark.parametrize("frame_id", [107, 108])
def test_recorded_lead_vehicle_fragment_fails_physical_size_gate(frame_id: int) -> None:
    """The consecutive red Citroen fragments in recording 04 must not reach rules."""
    root = RECORDINGS / "04_lead_vehicle_approach_stop"
    bgr = cv2.imread(str(root / "rgb" / f"{frame_id:06d}.png"))
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    with np.load(root / "depth" / f"{frame_id:06d}.npz") as payload:
        depth = payload["depth"].astype(np.float32)

    signs = SignRecogniser().recognise(rgb)
    for sign in signs:
        sign.distance_m = estimate_distance(sign.bbox, depth)
    small_stop_fragments = [
        sign
        for sign in signs
        if sign.cls == SignClass.STOP
        and sign.distance_m is not None
        and min(sign.bbox[2] - sign.bbox[0], sign.bbox[3] - sign.bbox[1]) < 16.0
    ]

    assert small_stop_fragments
    filtered = filter_stop_signs_by_physical_size(signs, webots_camera_intrinsics())
    assert all(fragment not in filtered for fragment in small_stop_fragments)


def test_stop_sign_like_region_is_detected() -> None:
    """A red octagonal region with white panel detail is a STOP sign."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    points = np.array(
        [
            [130, 60],
            [170, 60],
            [190, 80],
            [190, 120],
            [170, 140],
            [130, 140],
            [110, 120],
            [110, 80],
        ],
        dtype=np.int32,
    )

    cv2.fillPoly(
        image,
        [points],
        color=(255, 0, 0),
    )
    inner_border = np.array(
        [
            [135, 66],
            [165, 66],
            [184, 85],
            [184, 115],
            [165, 134],
            [135, 134],
            [116, 115],
            [116, 85],
        ],
        dtype=np.int32,
    )
    cv2.polylines(
        image,
        [inner_border],
        isClosed=True,
        color=(255, 255, 255),
        thickness=3,
    )
    cv2.putText(
        image,
        "STOP",
        (116, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color=(255, 255, 255),
        thickness=3,
        lineType=cv2.LINE_AA,
    )

    recogniser = SignRecogniser(
        min_area=50.0,
    )

    detections = recogniser.recognise(image)

    assert len(detections) == 1
    assert detections[0].cls == SignClass.STOP
    assert detections[0].value is None
    assert detections[0].score > 0.0


def test_large_plain_red_octagon_without_white_detail_is_rejected() -> None:
    """A vehicle-like red region must not become an actionable STOP detection."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    points = np.array(
        [
            [130, 60],
            [170, 60],
            [190, 80],
            [190, 120],
            [170, 140],
            [130, 140],
            [110, 120],
            [110, 80],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(image, [points], color=(255, 0, 0))

    detections = SignRecogniser(min_area=50.0).recognise(image)

    assert all(detection.cls != SignClass.STOP for detection in detections)


def test_bright_background_outside_plain_red_octagon_is_not_panel_detail() -> None:
    """Road or sky outside the contour must not satisfy the white-detail gate."""
    image = np.full((200, 300, 3), 220, dtype=np.uint8)
    points = np.array(
        [
            [130, 60],
            [170, 60],
            [190, 80],
            [190, 120],
            [170, 140],
            [130, 140],
            [110, 120],
            [110, 80],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(image, [points], color=(255, 0, 0))

    detections = SignRecogniser(min_area=50.0).recognise(image)

    assert all(detection.cls != SignClass.STOP for detection in detections)


@pytest.mark.parametrize("frame_id", [78, 79])
def test_recorded_red_vehicle_fragment_is_not_a_stop_sign(frame_id: int) -> None:
    """Large red bodywork in consecutive recorded frames must be filtered out."""
    path = RECORDINGS / "01_left_bend_clear" / "rgb" / f"{frame_id:06d}.png"
    bgr = cv2.imread(str(path))
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    stop_boxes = [
        detection.bbox
        for detection in SignRecogniser().recognise(rgb)
        if detection.cls == SignClass.STOP
    ]

    assert stop_boxes
    assert all(box[1] < 200.0 for box in stop_boxes)


@pytest.mark.parametrize(
    "recording",
    [
        "01_left_bend_clear",
        "02_left_bend_drift_left",
        "04_lead_vehicle_approach_stop",
        "05_cluttered_left_bend",
    ],
)
def test_recorded_stop_precision_and_recall_remain_above_target(recording: str) -> None:
    """Size-aware panel validation must preserve the documented 90% operating point."""
    root = RECORDINGS / recording
    frames = json.loads((root / "labels.json").read_text(encoding="utf-8"))["frames"]
    indices = np.linspace(0, len(frames) - 1, min(50, len(frames)), dtype=int)
    recogniser = SignRecogniser(min_area=20.0)
    true_positives = false_positives = false_negatives = 0

    for index in indices:
        frame = frames[int(index)]
        image_path = root / "rgb" / f"{frame['frame_id']:06d}.png"
        bgr = cv2.imread(str(image_path))
        assert bgr is not None, f"Could not read recorded RGB frame: {image_path}"
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with np.load(root / "depth" / f"{frame['frame_id']:06d}.npz") as payload:
            depth = payload["depth"].astype(np.float32)
        recognised = recogniser.recognise(rgb)
        for sign in recognised:
            sign.distance_m = estimate_distance(sign.bbox, depth)
        predictions = sorted(
            (
                sign
                for sign in filter_stop_signs_by_physical_size(
                    recognised,
                    webots_camera_intrinsics(),
                )
                if sign.cls == SignClass.STOP
            ),
            key=lambda sign: sign.score,
            reverse=True,
        )
        unmatched = [
            sign["bbox"] for sign in frame["signs"] if sign["class"] == SignClass.STOP.value
        ]
        for prediction in predictions:
            overlaps = [_iou(prediction.bbox, target) for target in unmatched]
            if overlaps and max(overlaps) >= 0.5:
                unmatched.pop(int(np.argmax(overlaps)))
                true_positives += 1
            else:
                false_positives += 1
        false_negatives += len(unmatched)

    precision = true_positives / (true_positives + false_positives)
    recall = true_positives / (true_positives + false_negatives)
    assert precision >= 0.90
    assert recall >= 0.90


def test_speed_limit_like_region_is_detected() -> None:
    """A bright rectangular panel should be detected as SPEED_LIMIT."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    cv2.rectangle(
        image,
        (130, 60),
        (170, 130),
        color=(255, 255, 255),
        thickness=-1,
    )

    recogniser = SignRecogniser(
        speed_limit_value_kmh=20.0,
        min_area=50.0,
    )

    detections = recogniser.recognise(image)

    assert len(detections) == 1
    assert detections[0].cls == SignClass.SPEED_LIMIT
    assert detections[0].value == pytest.approx(20.0)
    assert detections[0].score > 0.0


def test_configured_speed_limit_value_is_preserved() -> None:
    """Detected speed-limit signs should carry the configured value."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    cv2.rectangle(
        image,
        (120, 50),
        (170, 130),
        color=(240, 240, 240),
        thickness=-1,
    )

    recogniser = SignRecogniser(
        speed_limit_value_kmh=15.0,
        min_area=50.0,
    )

    detections = recogniser.recognise(image)

    speed_signs = [detection for detection in detections if detection.cls == SignClass.SPEED_LIMIT]

    assert len(speed_signs) == 1
    assert speed_signs[0].value == pytest.approx(15.0)


def test_invalid_image_shape_raises_value_error() -> None:
    """Images without three RGB channels should be rejected."""
    image = np.zeros((200, 300), dtype=np.uint8)

    recogniser = SignRecogniser()

    with pytest.raises(
        ValueError,
        match=r"rgb must have shape",
    ):
        recogniser.recognise(image)


def test_non_uint8_image_raises_value_error() -> None:
    """Normalised floats must be rejected at the public boundary."""
    image = np.zeros((200, 300, 3), dtype=np.float32)

    with pytest.raises(ValueError, match=r"rgb must have dtype uint8"):
        SignRecogniser().recognise(image)


def test_small_candidate_is_ignored() -> None:
    """Very small bright regions should not be treated as signs."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    cv2.rectangle(
        image,
        (150, 100),
        (154, 104),
        color=(255, 255, 255),
        thickness=-1,
    )

    recogniser = SignRecogniser(
        min_area=80.0,
    )

    detections = recogniser.recognise(image)

    assert detections == []


def test_large_background_region_is_not_speed_limit() -> None:
    """A large bright background region should be rejected."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    cv2.rectangle(
        image,
        (20, 20),
        (280, 180),
        color=(255, 255, 255),
        thickness=-1,
    )

    recogniser = SignRecogniser(
        min_area=50.0,
    )

    detections = recogniser.recognise(image)

    assert detections == []


def test_speed_limit_detection_contains_valid_bbox() -> None:
    """Detected speed-limit signs should return a valid bounding box."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    cv2.rectangle(
        image,
        (125, 55),
        (170, 130),
        color=(255, 255, 255),
        thickness=-1,
    )

    recogniser = SignRecogniser(
        speed_limit_value_kmh=20.0,
        min_area=50.0,
    )

    detections = recogniser.recognise(image)

    assert len(detections) == 1

    x1, y1, x2, y2 = detections[0].bbox

    assert x2 > x1
    assert y2 > y1
    assert x1 >= 0.0
    assert y1 >= 0.0


@pytest.mark.parametrize(
    ("recording", "frame_id", "expected_box"),
    [
        ("01_left_bend_clear", 0, (445.0, 143.5, 463.0, 166.5)),
        ("05_cluttered_left_bend", 10, (467.0, 143.5, 489.0, 170.5)),
    ],
)
def test_recorded_speed_limit_panel_is_localised(
    recording: str,
    frame_id: int,
    expected_box: tuple[float, ...],
) -> None:
    """Real Webots panels must be localised, not replaced by nearby bright blobs."""
    path = RECORDINGS / recording / "rgb" / f"{frame_id:06d}.png"
    bgr = cv2.imread(str(path))
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    detections = SignRecogniser(min_area=20.0).recognise(rgb)
    speed_boxes = [
        detection.bbox for detection in detections if detection.cls == SignClass.SPEED_LIMIT
    ]

    assert any(_iou(box, expected_box) >= 0.5 for box in speed_boxes)


def test_min_area_suppresses_recorded_post_supported_panel() -> None:
    """The primary post-supported path must honour the configured area floor."""
    path = RECORDINGS / "01_left_bend_clear" / "rgb" / "000000.png"
    bgr = cv2.imread(str(path))
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    detections = SignRecogniser(min_area=1e9).recognise(rgb)

    assert all(detection.cls != SignClass.SPEED_LIMIT for detection in detections)


def test_back_of_panel_is_not_guessed_as_speed_limit() -> None:
    """An unmarked panel back is visually ambiguous and must not be assigned a class."""
    path = RECORDINGS / "06_right_bend" / "rgb" / "000220.png"
    bgr = cv2.imread(str(path))
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    detections = SignRecogniser(min_area=20.0).recognise(rgb)

    assert all(detection.cls != SignClass.SPEED_LIMIT for detection in detections)


def test_cluttered_building_is_not_mistaken_for_speed_limit() -> None:
    """Repeated bright windows must not become speed-limit detections."""
    path = RECORDINGS / "05_cluttered_left_bend" / "rgb" / "000037.png"
    bgr = cv2.imread(str(path))
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    detections = SignRecogniser(min_area=20.0).recognise(rgb)

    assert all(detection.cls != SignClass.SPEED_LIMIT for detection in detections)

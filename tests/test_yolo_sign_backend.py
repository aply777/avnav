"""Signs from YoloDetector's own boxes: YoloSignBackend and the runner's --signs-from-detector."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from avnav.core.common import SignClass
from avnav.core.perception.sign_recogniser import SignRecogniser
from avnav.core.perception.yolo_detector import CLASS_NAMES, YoloDetector, YoloSignBackend
from tools.run_webots_pipeline import build_detector_sign_recogniser

CAR = ((10.0, 20.0, 60.0, 80.0), 0.9, 0)
STOP = ((100.0, 50.0, 130.0, 80.0), 0.8, 4)
GIVE_WAY = ((140.0, 50.0, 170.0, 80.0), 0.7, 5)
LIMIT = ((180.0, 50.0, 210.0, 80.0), 0.6, 6)
OTHER = ((220.0, 50.0, 250.0, 80.0), 0.5, 7)
LIGHT = ((300.0, 10.0, 310.0, 40.0), 0.9, 3)


class _FakeModel:
    """Stands in for ``ultralytics.YOLO``; replays one scripted result per ``predict`` call."""

    def __init__(self, script) -> None:
        self.names = dict(enumerate(CLASS_NAMES))
        self.script = script
        self.calls = 0

    def predict(self, **kwargs):
        self.calls += 1
        rows = self.script[min(self.calls, len(self.script)) - 1]
        boxes = types.SimpleNamespace(
            xyxy=np.array([row[0] for row in rows], dtype=np.float32).reshape(-1, 4),
            conf=np.array([row[1] for row in rows], dtype=np.float32),
            cls=np.array([row[2] for row in rows], dtype=np.float32),
        )
        return [types.SimpleNamespace(boxes=boxes)]


def _detector(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, script) -> tuple[YoloDetector, list]:
    made: list[_FakeModel] = []

    def yolo(path: str) -> _FakeModel:
        made.append(_FakeModel(script))
        return made[-1]

    monkeypatch.setitem(
        sys.modules, "ultralytics", types.SimpleNamespace(YOLO=yolo, __version__="8.4.184")
    )
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"not a real checkpoint")
    return YoloDetector(weights, device="cpu"), made


def test_signs_of_the_frame_just_detected_are_reused_without_a_second_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    detector, made = _detector(monkeypatch, tmp_path, [[CAR, STOP, GIVE_WAY, LIMIT, OTHER, LIGHT]])
    rgb = np.zeros((320, 640, 3), dtype=np.uint8)

    objects = detector.detect(rgb)
    signs = YoloSignBackend(detector).detect(rgb)

    assert made[0].calls == 1
    assert len(objects) == 1
    assert [s.cls for s in signs] == [
        SignClass.STOP,
        SignClass.YIELD,
        SignClass.SPEED_LIMIT,
        SignClass.UNKNOWN,
    ]
    assert signs[0].bbox == STOP[0] and signs[0].score == pytest.approx(0.8)
    assert all(s.distance_m is None for s in signs)


def test_another_frame_gets_its_own_pass_and_leaves_the_tracks_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    detector, made = _detector(monkeypatch, tmp_path, [[CAR], [STOP]])
    first, second = np.zeros((320, 640, 3), np.uint8), np.ones((320, 640, 3), np.uint8)
    tracks = detector.detect(first)

    signs = YoloSignBackend(detector).detect(second)

    assert made[0].calls == 2
    assert [s.cls for s in signs] == [SignClass.STOP]
    assert [t.track_id for t in detector._tracks] == [t.track_id for t in tracks]
    assert detector.last_signs == []  # still the signs of the frame detect() saw


def _red_octagon_with_text() -> np.ndarray:
    """A red octagon with white lettering: what the OpenCV rules take for a STOP sign."""
    rgb = np.full((320, 640, 3), 90, np.uint8)
    corners = [
        [300, 110],
        [340, 110],
        [370, 140],
        [370, 180],
        [340, 210],
        [300, 210],
        [270, 180],
        [270, 140],
    ]
    cv2.fillPoly(rgb, [np.array(corners)], (200, 20, 20))
    cv2.putText(rgb, "STOP", (282, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return rgb


def test_with_the_opencv_rules_off_only_the_detector_names_signs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    detector, _ = _detector(monkeypatch, tmp_path, [[]])  # YOLO sees no sign here
    rgb = _red_octagon_with_text()
    assert [s.cls for s in SignRecogniser().recognise(rgb)] == [SignClass.STOP]  # the rules would
    recogniser = SignRecogniser(
        learned_detector=YoloSignBackend(detector), use_classical_fallback=False
    )

    detector.detect(rgb)

    assert recogniser.recognise(rgb) == []


def test_the_runner_builds_signs_from_a_yolo_detector_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    detector, _ = _detector(monkeypatch, tmp_path, [[]])

    recogniser = build_detector_sign_recogniser(detector, None)

    assert isinstance(recogniser.learned_detector, YoloSignBackend)
    assert recogniser.use_classical_fallback is False
    assert recogniser.speed_limit_classifier is None
    with pytest.raises(ValueError, match="YoloDetector"):
        build_detector_sign_recogniser(object(), None)
    with pytest.raises(ValueError, match="not found"):
        build_detector_sign_recogniser(detector, tmp_path / "missing.pt")

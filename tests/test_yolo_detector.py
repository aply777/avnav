"""YoloDetector against a fake Ultralytics, so no weights and no ultralytics install are needed."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from avnav.core.common import ObjectClass
from avnav.core.perception.yolo_detector import CLASS_NAMES, YoloDetector

BOX = (100.0, 120.0, 180.0, 200.0)
FRAME_DIR = Path(__file__).parent / "data" / "recordings" / "01_left_bend_clear" / "rgb"


class _FakeModel:
    """Stands in for ``ultralytics.YOLO``; replays one scripted result per ``predict`` call."""

    def __init__(self, path: str, names=None, script=None) -> None:
        self.path = path
        self.names = dict(enumerate(CLASS_NAMES)) if names is None else names
        self.script = script if script is not None else [[]]
        self.calls: list[dict] = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        rows = self.script[min(len(self.calls), len(self.script)) - 1]
        if rows is None:
            return []
        boxes = types.SimpleNamespace(
            xyxy=np.array([row[0] for row in rows], dtype=np.float32).reshape(-1, 4),
            conf=np.array([row[1] for row in rows], dtype=np.float32),
            cls=np.array([row[2] for row in rows], dtype=np.float32),
        )
        return [types.SimpleNamespace(boxes=boxes)]


def _install(
    monkeypatch: pytest.MonkeyPatch, version: str = "8.4.182", **model_kwargs
) -> list[_FakeModel]:
    """Install a fake ``ultralytics`` and return the list its ``YOLO`` calls append to."""
    made: list[_FakeModel] = []

    def yolo(path: str) -> _FakeModel:
        made.append(_FakeModel(path, **model_kwargs))
        return made[-1]

    monkeypatch.setitem(
        sys.modules, "ultralytics", types.SimpleNamespace(YOLO=yolo, __version__=version)
    )
    return made


@pytest.fixture
def weights(tmp_path: Path) -> Path:
    path = tmp_path / "best.pt"
    path.write_bytes(b"not a real checkpoint")
    return path


@pytest.fixture
def frame() -> np.ndarray:
    return np.zeros((320, 640, 3), dtype=np.uint8)


def test_the_model_receives_a_contiguous_bgr_image(
    monkeypatch: pytest.MonkeyPatch, weights: Path
) -> None:
    made = _install(monkeypatch)
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 10, 20, 30

    YoloDetector(weights, device="cpu").detect(rgb)

    call = made[0].calls[0]
    assert call["source"].flags["C_CONTIGUOUS"]
    assert (call["source"][..., 0] == 30).all()  # blue first, so the RGB image was reversed
    assert (call["source"][..., 2] == 10).all()
    assert (rgb[..., 0] == 10).all()  # the caller's image is not modified
    assert call["imgsz"] == 640
    assert call["conf"] == 0.25
    assert call["device"] == "cpu"
    assert call["verbose"] is False


@pytest.mark.parametrize(
    ("class_id", "cls"),
    [(0, ObjectClass.VEHICLE), (1, ObjectClass.PEDESTRIAN), (2, ObjectClass.OBSTACLE)],
)
def test_classes_0_to_2_map_to_the_object_classes(
    monkeypatch: pytest.MonkeyPatch, weights: Path, frame: np.ndarray, class_id: int, cls
) -> None:
    _install(monkeypatch, script=[[(BOX, 0.8, class_id)]])

    [obj] = YoloDetector(weights, device="cpu").detect(frame)

    assert obj.cls is cls
    assert obj.bbox == BOX
    assert obj.score == pytest.approx(0.8)
    assert obj.distance_m is None
    assert obj.ttc_s is None


def test_traffic_lights_and_signs_are_kept_aside_not_returned(
    monkeypatch: pytest.MonkeyPatch, weights: Path, frame: np.ndarray
) -> None:
    rows = [(BOX, 0.9, 0)] + [
        ((10.0 * k, 20.0, 10.0 * k + 8, 40.0), 0.5 + k / 100, k) for k in range(3, 8)
    ]
    _install(monkeypatch, script=[rows])
    detector = YoloDetector(weights, device="cpu")

    objects = detector.detect(frame)

    assert [obj.cls for obj in objects] == [ObjectClass.VEHICLE]
    assert [(d.name, d.bbox, d.score) for d in detector.last_traffic_lights] == [
        ("traffic_light", (30.0, 20.0, 38.0, 40.0), pytest.approx(0.53))
    ]
    assert [d.name for d in detector.last_signs] == [
        "stop_sign",
        "give_way_sign",
        "speed_limit_sign",
        "other_sign",
    ]


def test_detections_below_the_threshold_are_dropped(
    monkeypatch: pytest.MonkeyPatch, weights: Path, frame: np.ndarray
) -> None:
    """The fake ignores ``conf``, so the detector's own filter is what is under test."""
    rows = [(BOX, 0.24, 0), ((1.0, 1.0, 9.0, 9.0), 0.30, 1), ((2.0, 2.0, 9.0, 9.0), 0.10, 3)]
    _install(monkeypatch, script=[rows])
    detector = YoloDetector(weights, score_threshold=0.25, device="cpu")

    objects = detector.detect(frame)

    assert [obj.cls for obj in objects] == [ObjectClass.PEDESTRIAN]
    assert detector.last_traffic_lights == []


@pytest.mark.parametrize("script", [[[]], [None]], ids=["no_boxes", "no_results"])
def test_no_detections_gives_an_empty_list(
    monkeypatch: pytest.MonkeyPatch, weights: Path, frame: np.ndarray, script
) -> None:
    _install(monkeypatch, script=script)

    assert YoloDetector(weights, device="cpu").detect(frame) == []


def test_the_side_lists_describe_only_the_latest_frame(
    monkeypatch: pytest.MonkeyPatch, weights: Path, frame: np.ndarray
) -> None:
    _install(monkeypatch, script=[[(BOX, 0.9, 4)], []])
    detector = YoloDetector(weights, device="cpu")

    detector.detect(frame)
    assert len(detector.last_signs) == 1
    detector.detect(frame)

    assert detector.last_signs == []


def test_track_ids_continue_while_an_object_stays_in_view(
    monkeypatch: pytest.MonkeyPatch, weights: Path, frame: np.ndarray
) -> None:
    moved = (104.0, 120.0, 184.0, 200.0)
    _install(monkeypatch, script=[[(BOX, 0.9, 0)], [(moved, 0.9, 0)]])
    detector = YoloDetector(weights, device="cpu")

    first = detector.detect(frame)[0]
    second = detector.detect(frame)[0]

    assert second.track_id == first.track_id
    assert second.hits == 2


def test_weights_are_required_and_the_error_names_the_option() -> None:
    with pytest.raises(ValueError, match="--detector-weights"):
        YoloDetector()


def test_construction_and_import_need_neither_ultralytics_nor_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", None)  # importing it would fail

    YoloDetector(tmp_path / "missing.pt")


def test_the_model_is_loaded_once_on_the_first_detect(
    monkeypatch: pytest.MonkeyPatch, weights: Path, frame: np.ndarray
) -> None:
    made = _install(monkeypatch)
    detector = YoloDetector(weights, device="cpu")
    assert made == []

    detector.detect(frame)
    detector.detect(frame)

    assert len(made) == 1
    assert len(made[0].calls) == 2


def test_a_missing_ultralytics_says_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch, weights: Path, frame: np.ndarray
) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", None)

    with pytest.raises(RuntimeError, match=r"pip install -e \.\[yolo\]"):
        YoloDetector(weights).detect(frame)


@pytest.mark.parametrize("version", ["8.3.99", "8.0.1", "7.9"])
def test_an_ultralytics_older_than_8_4_is_rejected_before_loading(
    monkeypatch: pytest.MonkeyPatch, weights: Path, frame: np.ndarray, version: str
) -> None:
    made = _install(monkeypatch, version=version)

    with pytest.raises(RuntimeError, match=rf"ultralytics {version} .*YOLO26 needs .*8\.4"):
        YoloDetector(weights, device="cpu").detect(frame)
    assert made == []


@pytest.mark.parametrize("version", ["8.4.0", "8.4.182", "8.10.0", "9.0.1", "8.4.0.dev1"])
def test_an_ultralytics_of_8_4_or_newer_is_accepted(
    monkeypatch: pytest.MonkeyPatch, weights: Path, frame: np.ndarray, version: str
) -> None:
    _install(monkeypatch, version=version)

    assert YoloDetector(weights, device="cpu").detect(frame) == []


def test_a_missing_weights_file_is_an_error_not_a_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, frame: np.ndarray
) -> None:
    made = _install(monkeypatch)

    with pytest.raises(FileNotFoundError, match="missing.pt"):
        YoloDetector(tmp_path / "missing.pt").detect(frame)
    assert made == []


@pytest.mark.parametrize(
    "names",
    [
        {0: "pedestrian", 1: "vehicle", **dict(enumerate(CLASS_NAMES[2:], start=2))},
        dict(enumerate(CLASS_NAMES[:5])),
        ["car", "person"],
    ],
    ids=["swapped", "truncated", "coco_like"],
)
def test_a_wrong_class_table_is_rejected_at_load_and_lists_what_it_found(
    monkeypatch: pytest.MonkeyPatch, weights: Path, frame: np.ndarray, names
) -> None:
    _install(monkeypatch, names=names)

    with pytest.raises(ValueError, match="expected .*vehicle.*other_sign") as error:
        YoloDetector(weights, device="cpu").detect(frame)

    assert str(list(names.values() if isinstance(names, dict) else names)) in str(error.value)


def test_the_class_table_may_be_a_list(
    monkeypatch: pytest.MonkeyPatch, weights: Path, frame: np.ndarray
) -> None:
    _install(monkeypatch, names=list(CLASS_NAMES))

    assert YoloDetector(weights, device="cpu").detect(frame) == []


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"), [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]
)
def test_the_device_is_cuda_then_mps_then_cpu(
    monkeypatch: pytest.MonkeyPatch,
    weights: Path,
    frame: np.ndarray,
    cuda: bool,
    mps: bool,
    expected: str,
) -> None:
    made = _install(monkeypatch)
    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    detector = YoloDetector(weights)

    detector.detect(frame)

    assert detector._device == expected
    assert made[0].calls[0]["device"] == expected


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5, float("nan")])
def test_the_score_threshold_must_be_a_probability(weights: Path, bad: float) -> None:
    with pytest.raises(ValueError, match="score_threshold"):
        YoloDetector(weights, score_threshold=bad)


@pytest.mark.inference
def test_a_real_checkpoint_runs_on_a_recorded_frame() -> None:
    """Needs ``AVNAV_YOLO_WEIGHTS`` and ultralytics; asserts the shape of the output only."""
    weights = os.environ.get("AVNAV_YOLO_WEIGHTS")
    if not weights:
        pytest.skip("set AVNAV_YOLO_WEIGHTS to a YOLO checkpoint to run this test")
    pytest.importorskip("ultralytics")
    cv2 = pytest.importorskip("cv2")
    bgr = cv2.imread(str(FRAME_DIR / "000075.png"))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]

    objects = YoloDetector(weights).detect(rgb)

    assert isinstance(objects, list)
    for obj in objects:
        assert obj.cls in {ObjectClass.VEHICLE, ObjectClass.PEDESTRIAN, ObjectClass.OBSTACLE}
        x0, y0, x1, y1 = obj.bbox
        assert 0.0 <= x0 < x1 <= width
        assert 0.0 <= y0 < y1 <= height
        assert 0.0 <= obj.score <= 1.0

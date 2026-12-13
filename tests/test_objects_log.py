"""``--objects-log``: every object the tick's safety check judged, and how it judged it."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import (
    EgoMotion,
    LaneResult,
    ObjectClass,
    PerceptionResult,
    SafetyLevel,
    SafetyState,
    SensorFrame,
    TrackedObject,
)
from avnav.core.perception.distance import in_ego_path, lateral_span_m
from avnav.core.pipeline import SafetyInputs
from tools.run_webots_pipeline import OBJECT_LOG_FIELDS, object_rows

CAMERA = webots_camera_intrinsics()  # 640x320
LOST = LaneResult(lateral_offset=0.0, heading_error=0.0, valid=False)
LANE = LaneResult(
    lateral_offset=0.0,
    heading_error=0.0,
    centreline=[(float(f), 0.0) for f in range(5, 31, 5)],
    confidence=0.9,
    valid=True,
)
BONNET_M = 1.96


def _object(track_id, bbox, distance=None, *, coasting=0, closing=None) -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        cls=ObjectClass.OBSTACLE,
        bbox=bbox,
        score=0.8,
        distance_m=distance,
        closing_speed_mps=closing,
        hits=4,
        time_since_update=coasting,
    )


def _frame(timestamp: float = 48.21) -> SensorFrame:
    return SensorFrame(
        frame_id=4821,
        timestamp=timestamp,
        rgb=np.zeros((320, 640, 3), dtype=np.uint8),
        speed=5.9,
        camera=CAMERA,
    )


CLEAR = SafetyState()


def _pipeline(objects, lane=LOST, route=None, safety=CLEAR, fresh=True):
    """What object_rows reads from a Pipeline after a tick."""
    return SimpleNamespace(
        last_safety_inputs=SafetyInputs(objects, lane, route, BONNET_M),
        last_perception=PerceptionResult(
            frame_id=4821, timestamp=48.21, lane=lane, objects=objects, safety=safety
        ),
        perception_refreshed=fresh,
    )


def test_a_coasting_box_at_the_image_edge_is_logged_as_the_trigger() -> None:
    """The kind of object that stopped Yang's run by the oil barrel (#32)."""
    barrel = _object(7, (0.0, 150.0, 40.0, 190.0), 3.64, coasting=1, closing=5.9)
    stop = SafetyState(level=SafetyLevel.STOP, trigger_id=7, trigger_distance=3.64)

    (row,) = object_rows(_frame(), _pipeline([barrel], safety=stop))

    assert tuple(row) == OBJECT_LOG_FIELDS
    assert row["safety"] == "stop"
    assert row["trigger"] == 1
    assert row["at_image_edge"] == "left"
    assert row["time_since_update"] == 1
    assert row["distance_m"] == "3.64"
    assert row["gap_m"] == f"{3.64 - BONNET_M:.2f}"
    right, left = lateral_span_m(barrel, CAMERA)
    assert (row["right_m"], row["left_m"]) == (f"{right:.2f}", f"{left:.2f}")
    assert row["in_path"] == 1
    assert row["perception"] == "fresh"


def test_only_the_object_behind_the_stop_is_its_trigger() -> None:
    barrel = _object(7, (0.0, 150.0, 40.0, 190.0), 3.64, coasting=1)
    cone = _object(9, (500.0, 150.0, 520.0, 175.0), 20.0)
    stop = SafetyState(level=SafetyLevel.STOP, trigger_id=7, trigger_distance=3.64)

    rows = object_rows(_frame(), _pipeline([barrel, cone], safety=stop))

    assert [(row["track_id"], row["trigger"]) for row in rows] == [(7, 1), (9, 0)]


def test_in_path_is_the_path_filters_verdict_on_the_same_inputs() -> None:
    """Beside the lane with a valid lane: out. The lane lost: every object counts."""
    beside = _object(3, (60.0, 150.0, 100.0, 175.0), 10.0)  # about 4 m left at 10 m

    (with_lane,) = object_rows(_frame(), _pipeline([beside], lane=LANE))
    (lane_lost,) = object_rows(_frame(), _pipeline([beside], lane=LOST))

    assert with_lane["in_path"] == int(in_ego_path(beside, CAMERA, LANE)) == 0
    assert lane_lost["in_path"] == 1
    assert with_lane["at_image_edge"] == ""
    assert with_lane["trigger"] == 0


def test_a_crossings_route_is_used_as_the_check_used_it() -> None:
    ahead = _object(5, (300.0, 150.0, 340.0, 175.0), 12.0)
    route = [(0.5 * i, -0.02 * i * i) for i in range(40)]  # curving away to the right

    (row,) = object_rows(_frame(), _pipeline([ahead], route=route))

    assert row["in_path"] == int(in_ego_path(ahead, CAMERA, LOST, route))


def test_an_object_without_a_distance_logs_no_distance_and_no_verdict() -> None:
    (row,) = object_rows(_frame(), _pipeline([_object(2, (630.0, 100.0, 640.0, 120.0))]))

    for column in ("distance_m", "gap_m", "right_m", "left_m", "in_path", "ttc_s"):
        assert row[column] == ""
    assert row["at_image_edge"] == "right"


def test_a_tick_without_a_safety_check_logs_nothing() -> None:
    pipeline = _pipeline([])
    pipeline.last_safety_inputs = None

    assert object_rows(_frame(), pipeline) == []


class _NoObjects:
    def detect(self, rgb):
        return []

    def recognise(self, rgb):
        return []


class _Motion:
    def __init__(self) -> None:
        self.last = None

    def reset(self) -> None:
        self.last = None

    def update(self, frame):
        previous, self.last = self.last, frame.timestamp
        if previous is None:
            return None
        return EgoMotion(previous, frame.timestamp, 0.03, 0.0, 0.0, valid=True)


def test_the_pipeline_keeps_what_the_ticks_safety_check_was_given(monkeypatch) -> None:
    import avnav.core.pipeline as pipeline_module
    from avnav.core.pipeline import Pipeline

    calls = []

    def recording(objects, speed, *, camera=None, lane=None, route=None, bumper_m=0.0):
        calls.append((objects, lane, route, bumper_m))
        return SafetyState()

    monkeypatch.setattr(pipeline_module, "assess_safety", recording)
    pipeline = Pipeline(
        detector=_NoObjects(),
        sign_recogniser=_NoObjects(),
        ego_motion=_Motion(),
        perception_period_s=0.0,
        front_bumper_m=3.68,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", lambda frame: LOST)
    camera = webots_camera_intrinsics(width=20, height=20)
    frame = SensorFrame(
        frame_id=0, timestamp=0.0, rgb=np.zeros((20, 20, 3), np.uint8), speed=3.0, camera=camera
    )
    pipeline.process(frame)

    tick = calls[-1]  # perception's own check comes first
    inputs = pipeline.last_safety_inputs
    assert inputs.objects is tick[0]
    assert inputs.lane is tick[1]
    assert inputs.route is None and tick[2] is None
    assert inputs.bumper_m == tick[3] == pytest.approx(3.68 - camera.forward_offset_m)

    pipeline.process(SensorFrame(frame_id=1, timestamp=0.01, rgb=frame.rgb, speed=3.0, camera=None))
    assert pipeline.last_safety_inputs is None  # no calibration, no check

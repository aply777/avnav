"""Obstacle safety measures from the front bumper, the room the car has left, not the camera."""

from __future__ import annotations

import math

import numpy as np
import pytest

from avnav.adapters.webots_adapter import (
    WEBOTS_CAMERA_FORWARD_M,
    WEBOTS_FRONT_BUMPER_M,
    webots_camera_intrinsics,
)
from avnav.core.common import (
    EgoMotion,
    LaneResult,
    ObjectClass,
    SafetyLevel,
    SafetyState,
    SensorFrame,
    TrackedObject,
)
from avnav.core.perception.distance import assess_safety

BONNET_M = WEBOTS_FRONT_BUMPER_M - WEBOTS_CAMERA_FORWARD_M  # 1.96 m in the Webots BMW


def _object(distance_m: float, closing=None) -> TrackedObject:
    return TrackedObject(
        track_id=1,
        cls=ObjectClass.VEHICLE,
        bbox=(300.0, 150.0, 340.0, 175.0),
        score=0.9,
        distance_m=distance_m,
        closing_speed_mps=closing,
        hits=3,
    )


def test_the_bonnet_is_the_bumpers_distance_ahead_of_the_camera() -> None:
    assert BONNET_M == pytest.approx(1.96)


def test_a_car_6_5_m_from_the_camera_is_4_5_m_from_the_bumper_and_stops_the_ego() -> None:
    """The city demo stopped at 5 m from the camera, about 2 m behind the parked car."""
    assert assess_safety([_object(6.5)], 0.5).level is SafetyLevel.SLOW_DOWN
    assert assess_safety([_object(6.5)], 0.5, bumper_m=BONNET_M).level is SafetyLevel.STOP


def test_the_time_to_collision_runs_to_the_bumper() -> None:
    closing, stationary = _object(10.0, closing=2.0), _object(10.0)

    assess_safety([closing, stationary], 4.0, bumper_m=BONNET_M)

    assert closing.ttc_s == pytest.approx((10.0 - BONNET_M) / 2.0)
    assert stationary.ttc_s == pytest.approx((10.0 - BONNET_M) / 4.0)


def test_an_object_nearer_than_the_bumper_has_no_time_left() -> None:
    obj = _object(1.0, closing=1.0)

    state = assess_safety([obj], 1.0, bumper_m=BONNET_M)

    assert obj.ttc_s == 0.0
    assert state.level is SafetyLevel.STOP


def test_the_trigger_distance_stays_the_cameras_planar_depth() -> None:
    assert assess_safety([_object(6.5)], 0.5, bumper_m=BONNET_M).trigger_distance == 6.5


@pytest.mark.parametrize("bumper", [-0.1, math.nan, math.inf])
def test_a_bumper_behind_the_camera_or_unmeasured_is_rejected(bumper) -> None:
    with pytest.raises(ValueError, match="bumper_m"):
        assess_safety([_object(6.5)], 0.5, bumper_m=bumper)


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


LOST = LaneResult(lateral_offset=0.0, heading_error=0.0, valid=False)


def _bumpers_passed(monkeypatch: pytest.MonkeyPatch, **pipeline_kwargs) -> list[float]:
    import avnav.core.pipeline as pipeline_module
    from avnav.core.pipeline import Pipeline

    bumpers = []

    def recording(objects, speed, *, camera=None, lane=None, route=None, bumper_m=0.0):
        bumpers.append(bumper_m)
        return SafetyState()

    monkeypatch.setattr(pipeline_module, "assess_safety", recording)
    pipeline = Pipeline(
        detector=_NoObjects(),
        sign_recogniser=_NoObjects(),
        ego_motion=_Motion(),
        perception_period_s=0.0,
        **pipeline_kwargs,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", lambda frame: LOST)
    for i in range(2):
        pipeline.process(
            SensorFrame(
                frame_id=i,
                timestamp=round(0.01 * i, 2),
                rgb=np.zeros((20, 20, 3), dtype=np.uint8),
                speed=3.0,
                camera=webots_camera_intrinsics(width=20, height=20),
            )
        )
    return bumpers


def test_the_pipeline_gives_both_safety_checks_the_bonnet(monkeypatch) -> None:
    """Perception's own check at each refresh, and the tick's."""
    bumpers = _bumpers_passed(monkeypatch, front_bumper_m=WEBOTS_FRONT_BUMPER_M)

    assert bumpers == pytest.approx([BONNET_M] * 4)


def test_without_a_front_bumper_the_pipeline_measures_from_the_camera(monkeypatch) -> None:
    assert _bumpers_passed(monkeypatch) == [0.0] * 4


@pytest.mark.parametrize("bumper", [0.0, -1.0, math.nan])
def test_a_front_bumper_at_or_behind_the_rear_axle_is_rejected(bumper) -> None:
    from avnav.core.pipeline import Pipeline

    with pytest.raises(ValueError, match="front_bumper_m"):
        Pipeline(front_bumper_m=bumper)

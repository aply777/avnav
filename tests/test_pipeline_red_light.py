"""Member C's classified traffic-light boxes through Pipeline and SpeedPlanner."""

from __future__ import annotations

import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import EgoMotion, LaneResult, SensorFrame
from avnav.core.navigation.red_light_rule_state import RedLightRuleState
from avnav.core.perception.traffic_light_classifier import TrafficLightColourPrediction
from avnav.core.perception.yolo_detector import SideDetection
from avnav.core.pipeline import Pipeline


class _TrafficLightDetector:
    def __init__(self) -> None:
        self.last_traffic_lights: list[SideDetection] = []

    def detect(self, rgb: np.ndarray) -> list:
        self.last_traffic_lights = [SideDetection("traffic_light", (4.0, 3.0, 14.0, 13.0), 0.95)]
        return []


class _Colours:
    def __init__(self, states: list[str]) -> None:
        self.states = iter(states)

    def predict(self, crop_rgb: np.ndarray) -> TrafficLightColourPrediction:
        state = next(self.states)
        probabilities = {
            "amber": (0.95, 0.03, 0.02),
            "green": (0.02, 0.95, 0.03),
            "red": (0.02, 0.03, 0.95),
        }[state]
        return TrafficLightColourPrediction(state, 0.95, probabilities)


class _StraightEgoMotion:
    """Report the motion between consecutive control ticks."""

    def __init__(self) -> None:
        self.previous: float | None = None

    def reset(self) -> None:
        self.previous = None

    def update(self, frame: SensorFrame) -> EgoMotion | None:
        previous, self.previous = self.previous, frame.timestamp
        if previous is None:
            return None
        elapsed_s = frame.timestamp - previous
        return EgoMotion(
            previous,
            frame.timestamp,
            frame.speed * elapsed_s,
            0.0,
            0.0,
            valid=True,
        )


def _frame(frame_id: int, timestamp: float, *, speed: float, distance_m: float) -> SensorFrame:
    depth = np.full((20, 20), np.nan, dtype=np.float32)
    depth[3:13, 4:14] = distance_m
    return SensorFrame(
        frame_id=frame_id,
        timestamp=timestamp,
        rgb=np.zeros((20, 20, 3), dtype=np.uint8),
        speed=speed,
        depth=depth,
        camera=webots_camera_intrinsics(width=20, height=20),
    )


def _lane(_: SensorFrame) -> LaneResult:
    return LaneResult(lateral_offset=0.0, heading_error=0.0, confidence=1.0, valid=True)


def test_red_light_rule_requires_a_classifier_and_shared_detector_boxes() -> None:
    with pytest.raises(ValueError, match="needs a traffic-light classifier"):
        Pipeline(red_light_rule=RedLightRuleState())

    with pytest.raises(ValueError, match="last_traffic_lights"):
        Pipeline(traffic_light_classifier=_Colours(["red"]))


def test_pipeline_confirms_red_only_on_fresh_frames_and_releases_on_green(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = Pipeline(
        detector=_TrafficLightDetector(),
        traffic_light_classifier=_Colours(["red", "red", "red", "green", "green"]),
        red_light_rule=RedLightRuleState(),
        perception_period_s=0.1,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", _lane)

    pipeline.process(_frame(0, 0.0, speed=5.0, distance_m=7.0))
    assert pipeline.last_decision.reason == "default_cruise"
    assert pipeline.last_traffic_lights[0].distance_m == pytest.approx(7.0)

    # A cached 100 Hz control tick is not a second confirmation frame.
    pipeline.process(_frame(1, 0.05, speed=5.0, distance_m=6.75))
    assert pipeline.last_decision.reason == "default_cruise"

    pipeline.process(_frame(2, 0.1, speed=5.0, distance_m=6.5))
    assert pipeline.last_decision.reason == "red_light_approach"
    assert pipeline.last_decision.target_speed < 5.0

    # Stopping near the line enters HOLD; one green cannot release it.
    pipeline.process(_frame(3, 0.2, speed=0.0, distance_m=5.0))
    assert pipeline.last_decision.reason == "red_light_hold"
    pipeline.process(_frame(4, 0.3, speed=0.0, distance_m=5.0))
    assert pipeline.last_decision.reason == "red_light_hold"

    pipeline.process(_frame(5, 0.4, speed=0.0, distance_m=5.0))
    assert pipeline.last_decision.reason == "default_cruise"
    assert pipeline.last_red_light_directive.reason == "red_light_proceed"


def test_async_pipeline_moves_a_cached_light_without_reconfirming_red(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = Pipeline(
        detector=_TrafficLightDetector(),
        traffic_light_classifier=_Colours(["red", "red"]),
        red_light_rule=RedLightRuleState(),
        perception_period_s=0.1,
        ego_motion=_StraightEgoMotion(),
        async_perception=True,
    )
    monkeypatch.setattr(pipeline, "_lane_and_mask", lambda frame: (_lane(frame), None))

    try:
        pipeline.process(_frame(0, 0.0, speed=5.0, distance_m=7.0))
        assert pipeline.last_decision.reason == "default_cruise"

        # No new perception sample at 0.05 s: move the old 7.0 m observation by the
        # ego's 0.25 m travel, but do not count it as a second red confirmation.
        pipeline.process(_frame(1, 0.05, speed=5.0, distance_m=6.75))
        assert pipeline.last_traffic_lights[0].distance_m == pytest.approx(6.75)
        assert pipeline.last_decision.reason == "default_cruise"
        assert not pipeline.perception_refreshed
    finally:
        pipeline.close()

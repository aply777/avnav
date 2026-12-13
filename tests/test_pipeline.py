"""End-to-end core data-flow tests without Webots or learned-model downloads."""

from __future__ import annotations

import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import (
    LaneResult,
    ObjectClass,
    PerceptionResult,
    SafetyLevel,
    SafetyState,
    SensorFrame,
    SignClass,
    TrackedObject,
    TrafficSign,
)
from avnav.core.control.pid_controller import PIDController
from avnav.core.pipeline import Pipeline


class _Detector:
    def __init__(self, objects: list[TrackedObject]) -> None:
        self.objects = objects
        self.frames: list[np.ndarray] = []

    def detect(self, rgb: np.ndarray) -> list[TrackedObject]:
        self.frames.append(rgb)
        return self.objects


class _Signs:
    def __init__(self, signs: list[TrafficSign]) -> None:
        self.signs = signs
        self.frames: list[np.ndarray] = []

    def recognise(self, rgb: np.ndarray) -> list[TrafficSign]:
        self.frames.append(rgb)
        return self.signs


class _UnavailableSegmenter:
    def segment(self, rgb: np.ndarray) -> np.ndarray:
        raise RuntimeError("optional inference dependencies are unavailable")


class _ClassicalLane:
    def __init__(self, result: LaneResult) -> None:
        self.result = result
        self.frames: list[np.ndarray] = []

    def extract(self, rgb: np.ndarray) -> LaneResult:
        self.frames.append(rgb)
        return self.result


def _frame(
    *,
    depth: np.ndarray | None = None,
    camera: bool = True,
    timestamp: float = 12.5,
    frame_id: int = 7,
) -> SensorFrame:
    return SensorFrame(
        frame_id=frame_id,
        timestamp=timestamp,
        rgb=np.zeros((20, 20, 3), dtype=np.uint8),
        speed=5.0,
        depth=depth,
        camera=webots_camera_intrinsics(width=20, height=20) if camera else None,
    )


def _valid_lane(_: SensorFrame) -> LaneResult:
    return LaneResult(lateral_offset=-0.2, heading_error=0.1, confidence=1.0, valid=True)


def test_missing_camera_calibration_stops_without_running_perception() -> None:
    """The core must not substitute pixels or simulator truth for metre geometry."""
    detector = _Detector([])
    pipeline = Pipeline(detector=detector)

    command = pipeline.process(_frame(camera=False))

    assert command.steering == 0.0
    assert command.throttle == 0.0
    assert command.brake == 1.0
    assert command.timestamp == pytest.approx(12.5)
    assert detector.frames == []
    assert pipeline.last_perception is not None
    assert pipeline.last_perception.lane.valid is False
    assert pipeline.last_decision is not None
    assert pipeline.last_decision.reason == "missing_camera_calibration"


def test_pipeline_connects_depth_safety_signs_and_controller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A close depth measurement must override cruise while signs remain observable."""
    vehicle = TrackedObject(
        track_id=3,
        cls=ObjectClass.VEHICLE,
        bbox=(2.0, 2.0, 12.0, 12.0),
        score=0.9,
    )
    signs = [
        TrafficSign(
            cls=SignClass.STOP,
            bbox=(13.0, 2.0, 18.0, 8.0),
            score=0.8,
        )
    ]
    pipeline = Pipeline(detector=_Detector([vehicle]), sign_recogniser=_Signs(signs))
    monkeypatch.setattr(pipeline, "_lane_from_rgb", _valid_lane)
    depth = np.full((20, 20), np.nan, dtype=np.float32)
    depth[2:12, 2:12] = 4.0

    command = pipeline.process(_frame(depth=depth))

    assert command.timestamp == pytest.approx(12.5)
    assert command.throttle == 0.0
    assert command.brake == 1.0
    assert pipeline.last_perception is not None
    assert pipeline.last_perception.objects[0].distance_m == pytest.approx(4.0)
    assert pipeline.last_perception.safety.trigger_id == 3
    assert pipeline.last_perception.signs == signs
    assert pipeline.last_decision is not None
    assert pipeline.last_decision.reason == "safety_stop"


def test_pipeline_follows_a_valid_lane_when_depth_has_no_measured_hazard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid lane and no measurable hazard produce a timestamped driving command."""
    pipeline = Pipeline(detector=_Detector([]), sign_recogniser=_Signs([]))
    monkeypatch.setattr(pipeline, "_lane_from_rgb", _valid_lane)

    command = pipeline.process(_frame(depth=None))

    assert command.timestamp == pytest.approx(12.5)
    assert command.steering < 0.0  # The leftward heading error is the stronger correction.
    assert command.throttle > 0.0
    assert command.brake == 0.0
    assert pipeline.last_perception is not None
    assert pipeline.last_perception.lead is None
    assert pipeline.last_decision is not None
    assert pipeline.last_decision.reason == "default_cruise"


def test_pipeline_uses_classical_lane_when_optional_segmenter_is_unavailable() -> None:
    """A missing learned backend falls back without using simulator labels."""
    frame = _frame()
    fallback = _ClassicalLane(_valid_lane(frame))
    pipeline = Pipeline(segmenter=_UnavailableSegmenter())
    pipeline._camera = frame.camera
    pipeline._classical_lane = fallback

    lane = pipeline._lane_from_rgb(frame)

    assert lane.valid is True
    assert fallback.frames == [frame.rgb]


def test_pipeline_caches_heavy_perception_but_reassesses_control_each_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ten-Hz perception avoids running both neural models at Webots' 100-Hz step rate."""
    detector = _Detector([])
    signs = _Signs([])
    pipeline = Pipeline(
        detector=detector,
        sign_recogniser=signs,
        perception_period_s=0.10,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", _valid_lane)

    pipeline.process(_frame(timestamp=0.00))
    assert pipeline.perception_refreshed is True
    pipeline.process(_frame(timestamp=0.05))
    assert pipeline.perception_refreshed is False
    pipeline.process(_frame(timestamp=0.10))
    assert pipeline.perception_refreshed is True

    assert len(detector.frames) == 2
    assert len(signs.frames) == 2


def test_only_fresh_pipeline_perception_confirms_a_speed_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cached 100 Hz control ticks must not satisfy a two-frame sign confirmation."""
    from avnav.core.navigation.speed_planner import SpeedPlanner

    sign = TrafficSign(
        cls=SignClass.SPEED_LIMIT,
        bbox=(2.0, 2.0, 10.0, 10.0),
        score=0.9,
        value=45.0,
    )
    planner = SpeedPlanner(default_cruise=15.0)
    pipeline = Pipeline(
        detector=_Detector([]),
        sign_recogniser=_Signs([sign]),
        speed_planner=planner,
        perception_period_s=0.10,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", _valid_lane)

    pipeline.process(_frame(timestamp=0.00, frame_id=0))
    assert planner.active_speed_limit_kmh is None
    assert pipeline.last_decision.target_speed == pytest.approx(15.0)

    pipeline.process(_frame(timestamp=0.05, frame_id=1))
    assert planner.active_speed_limit_kmh is None
    assert pipeline.last_decision.target_speed == pytest.approx(15.0)

    pipeline.process(_frame(timestamp=0.10, frame_id=2))
    assert planner.active_speed_limit_kmh == pytest.approx(45.0)
    assert pipeline.last_decision.target_speed == pytest.approx(12.5)


def test_pipeline_can_refresh_semantics_less_often_than_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slow semantic model does not have to slow object/sign refreshes to its cadence."""
    detector = _Detector([])
    signs = _Signs([])
    pipeline = Pipeline(
        detector=detector,
        sign_recogniser=signs,
        perception_period_s=0.10,
        semantic_period_s=1.00,
    )
    semantic_calls: list[float] = []
    monkeypatch.setattr(
        pipeline,
        "_lane_from_rgb",
        lambda frame: semantic_calls.append(frame.timestamp) or _valid_lane(frame),
    )

    pipeline.process(_frame(timestamp=0.00))
    assert pipeline.semantic_refreshed is True
    pipeline.process(_frame(timestamp=0.10))
    assert pipeline.semantic_refreshed is False
    pipeline.process(_frame(timestamp=0.20))
    assert pipeline.semantic_refreshed is False

    assert semantic_calls == [0.00]
    assert len(detector.frames) == 3
    assert len(signs.frames) == 3


class _Segmenter:
    def segment(self, rgb: np.ndarray) -> np.ndarray:
        return np.zeros(rgb.shape[:2], dtype=np.uint8)


class _SequencedLane:
    """Returns prepared lane results in order, standing in for either extractor."""

    def __init__(self, results: list[LaneResult]) -> None:
        self.results = list(results)

    def extract(self, image: np.ndarray) -> LaneResult:
        return self.results.pop(0)


def _pipeline_with_lanes(
    frame: SensorFrame, learned: list[LaneResult], classical: list[LaneResult]
) -> Pipeline:
    pipeline = Pipeline(
        segmenter=_Segmenter(),
        detector=_Detector([]),
        sign_recogniser=_Signs([]),
        perception_period_s=0.0,
    )
    pipeline._camera = frame.camera
    pipeline._lane_tracker = _SequencedLane(learned)
    pipeline._classical_lane = _SequencedLane(classical)
    return pipeline


def test_a_gated_learned_lane_hands_control_to_a_valid_classical_lane() -> None:
    """Frame 227 of the PR #20 evidence: low learned confidence, valid classical result."""
    frame = _frame()
    learned = LaneResult(lateral_offset=0.0, heading_error=0.0, confidence=0.041, valid=False)
    classical = LaneResult(lateral_offset=0.477, heading_error=0.113, confidence=0.644, valid=True)
    pipeline = _pipeline_with_lanes(frame, [learned], [classical])

    command = pipeline.process(frame)

    assert pipeline.last_perception is not None
    assert pipeline.last_perception.lane is classical
    assert pipeline.last_decision is not None
    expected = PIDController().step(classical, pipeline.last_decision, frame.speed)
    assert command.steering == pytest.approx(expected.steering)
    assert command.steering < 0.0  # Left of centre and pointing left: steer right.


def test_invalid_learned_and_classical_lanes_enter_the_lane_loss_grace_period() -> None:
    """With both extractors invalid, the core fabricates nothing and D's policy applies."""
    first_frame = _frame(timestamp=0.00)
    second_frame = _frame(timestamp=0.01)
    valid = LaneResult(lateral_offset=-0.2, heading_error=0.1, confidence=0.5, valid=True)
    learned_invalid = LaneResult(
        lateral_offset=0.0, heading_error=0.0, confidence=0.04, valid=False
    )
    classical_invalid = LaneResult(lateral_offset=0.0, heading_error=0.0, valid=False)
    pipeline = _pipeline_with_lanes(first_frame, [valid, learned_invalid], [classical_invalid])

    first = pipeline.process(first_frame)
    second = pipeline.process(second_frame)

    assert pipeline.last_perception is not None
    assert pipeline.last_perception.lane is classical_invalid
    assert second.steering == pytest.approx(first.steering)
    assert second.throttle == 0.0
    # First invalid frame of the default 30-frame grace period (0.30 s at 10 ms).
    assert second.brake == pytest.approx(1.0 / 30.0)


@pytest.mark.parametrize("period", [float("nan"), float("inf"), -0.01])
def test_pipeline_rejects_invalid_perception_period(period: float) -> None:
    """A malformed cadence must fail before it can leave stale perception forever."""
    with pytest.raises(ValueError, match="perception_period_s"):
        Pipeline(perception_period_s=period)


# --- Assignment 2 plug-in modules -------------------------------------------------------


class _Planner:
    """Records what the pipeline hands to arbitration."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def plan(self, safety, signs, **kwargs):
        from avnav.core.common import DrivingMode, NavigationDecision

        self.calls.append({"signs": signs, **kwargs})
        directive = kwargs.get("stop_directive")
        if directive is not None and directive.must_stop:
            return NavigationDecision(mode=DrivingMode.STOP, target_speed=0.0, reason="rule")
        return NavigationDecision(mode=DrivingMode.LANE_FOLLOW, target_speed=8.0, reason="cruise")


class _Directive:
    def __init__(self, must_stop: bool) -> None:
        self.must_stop = must_stop
        self.reason = "stop_sign_approach" if must_stop else "no_active_stop_sign"
        self.target_speed_mps = None


class _StopRule:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def update(self, signs, **kwargs):
        self.calls.append({"signs": signs, **kwargs})
        return _Directive(must_stop=len(self.calls) >= 2)


class _EgoMotion:
    def __init__(self) -> None:
        self.frames: list[float] = []
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1
        self.frames.clear()

    def update(self, frame):
        from avnav.core.common import EgoMotion

        previous = self.frames[-1] if self.frames else None
        self.frames.append(frame.timestamp)
        if previous is None:
            return None
        return EgoMotion(previous, frame.timestamp, 0.05, 0.0, 0.0, valid=True)


class _LaneMap:
    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def advance(self, motion) -> None:
        self.events.append(("advance", motion))

    def observe(self, lane, camera) -> None:
        self.events.append(("observe", lane, camera))

    def path(self):
        class _Path:
            valid = True
            points = ((3.0, -0.1), (8.0, -0.2))

        return _Path()


class _Navigator:
    def __init__(self) -> None:
        self.active = False
        self.last_crossing_completed = False
        self.resets = 0

    def reset(self) -> None:
        self.active = False
        self.last_crossing_completed = False
        self.resets += 1

    def update(self, **kwargs) -> None:
        self.last_crossing_completed = False


class _MapState:
    chain = "chain-1"
    distance_m = 12.0
    expected_intersection = "junction"
    valid = False
    mismatch = True
    reason = "map_mismatch"


class _MapPosition:
    def __init__(self) -> None:
        self.position = _MapState()
        self.calls: list[dict] = []
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def update(self, motion, **kwargs):
        self.calls.append({"motion": motion, **kwargs})
        return self.position


def test_signs_receive_the_median_depth_inside_their_box(monkeypatch: pytest.MonkeyPatch) -> None:
    """A STOP rule's activation distance is measured, so the pipeline must supply it."""
    sign = TrafficSign(cls=SignClass.STOP, bbox=(13.0, 2.0, 18.0, 8.0), score=0.8)
    pipeline = Pipeline(detector=_Detector([]), sign_recogniser=_Signs([sign]))
    monkeypatch.setattr(pipeline, "_lane_from_rgb", _valid_lane)
    depth = np.full((20, 20), np.nan, dtype=np.float32)
    depth[2:8, 13:18] = 9.5

    pipeline.process(_frame(depth=depth))

    assert pipeline.last_perception.signs[0].distance_m == pytest.approx(9.5)


def test_without_depth_a_sign_distance_stays_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """No range finder means no distance, never a plausible-looking one."""
    sign = TrafficSign(cls=SignClass.STOP, bbox=(13.0, 2.0, 18.0, 8.0), score=0.8)
    pipeline = Pipeline(detector=_Detector([]), sign_recogniser=_Signs([sign]))
    monkeypatch.setattr(pipeline, "_lane_from_rgb", _valid_lane)

    pipeline.process(_frame(depth=None))

    assert pipeline.last_perception.signs[0].distance_m is None


def test_without_modules_the_planner_is_called_as_in_assignment_1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No stop rule preserves A1 decisions while still labelling fresh sign evidence."""
    planner = _Planner()
    pipeline = Pipeline(detector=_Detector([]), sign_recogniser=_Signs([]), speed_planner=planner)
    monkeypatch.setattr(pipeline, "_lane_from_rgb", _valid_lane)

    pipeline.process(_frame())

    assert "stop_directive" not in planner.calls[0]
    assert planner.calls[0]["perception_fresh"] is True
    assert planner.calls[0]["perception_frame_id"] == 7
    assert pipeline.last_stop_directive is None
    assert pipeline.last_lane_path is None
    assert pipeline.last_ego_motion is None


def test_the_stop_rule_runs_every_tick_and_its_directive_reaches_the_planner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh perception carries evidence; cached ticks still advance the rule's timers."""
    planner, rule = _Planner(), _StopRule()
    pipeline = Pipeline(
        detector=_Detector([]),
        sign_recogniser=_Signs([]),
        speed_planner=planner,
        stop_rule=rule,
        perception_period_s=0.10,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", _valid_lane)

    pipeline.process(_frame(timestamp=0.00))
    pipeline.process(_frame(timestamp=0.05))

    assert [call["perception_fresh"] for call in rule.calls] == [True, False]
    assert [call["timestamp_s"] for call in rule.calls] == [0.00, 0.05]
    assert rule.calls[0]["ego_speed_mps"] == 5.0
    assert rule.calls[0]["safety_level"] is SafetyLevel.CLEAR
    assert rule.calls[0]["camera"].forward_offset_m == pytest.approx(1.72)
    assert planner.calls[-1]["stop_directive"].must_stop is True
    assert pipeline.last_decision.reason == "rule"
    assert pipeline.last_stop_directive.reason == "stop_sign_approach"


def test_a_lane_map_without_ego_motion_is_rejected() -> None:
    """A map that resets every tick would look like it works while remembering nothing."""
    with pytest.raises(ValueError, match="ego_motion"):
        Pipeline(lane_map=_LaneMap())


def test_map_position_needs_odometry_and_a_navigator() -> None:
    tracker = _MapPosition()

    with pytest.raises(ValueError, match="map position"):
        Pipeline(map_position=tracker)
    with pytest.raises(ValueError, match="map position"):
        Pipeline(map_position=tracker, ego_motion=_EgoMotion())


def test_map_mismatch_stops_the_car_and_is_exposed_on_the_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker, navigator, ego = _MapPosition(), _Navigator(), _EgoMotion()
    pipeline = Pipeline(
        detector=_Detector([]),
        sign_recogniser=_Signs([]),
        ego_motion=ego,
        navigator=navigator,
        map_position=tracker,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", _valid_lane)

    command = pipeline.process(_frame(timestamp=0.0))

    assert pipeline.last_map_position is tracker.position
    assert tracker.calls == [
        {"motion": None, "crossing_active": False, "crossing_completed": False}
    ]
    assert pipeline.last_decision.reason == "map_mismatch"
    assert (command.throttle, command.brake) == (0.0, 1.0)


def test_obstacle_safety_reason_outranks_map_mismatch() -> None:
    pipeline = Pipeline()
    pipeline.last_map_position = _MapState()

    decision = pipeline._plan(_frame(timestamp=0.0), SafetyState(level=SafetyLevel.STOP), [])

    assert decision.reason == "safety_stop"


def test_a_skipped_navigator_cannot_repeat_an_old_crossing_event() -> None:
    class _BusyOvertaker:
        active = True

    navigator = _Navigator()
    navigator.last_crossing_completed = True
    pipeline = Pipeline(ego_motion=_EgoMotion(), navigator=navigator, overtaker=_BusyOvertaker())
    pipeline.last_perception = PerceptionResult(
        frame_id=0,
        timestamp=0.0,
        lane=LaneResult(lateral_offset=0.0, heading_error=0.0, valid=True),
    )

    assert not pipeline._update_navigator(_frame(timestamp=0.0), None)


def test_the_lane_map_advances_every_tick_and_observes_only_fresh_lanes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Points move with the car at the control rate; lane evidence arrives at its own."""
    lane_map, ego = _LaneMap(), _EgoMotion()
    pipeline = Pipeline(
        detector=_Detector([]),
        sign_recogniser=_Signs([]),
        lane_map=lane_map,
        ego_motion=ego,
        perception_period_s=0.10,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", _valid_lane)

    for timestamp in (0.00, 0.01, 0.02, 0.10):
        pipeline.process(_frame(timestamp=timestamp))

    kinds = [event[0] for event in lane_map.events]
    assert kinds == ["advance", "observe", "advance", "advance", "advance", "observe"]
    assert lane_map.events[0][1] is None  # first tick: no motion yet, so the map resets
    assert lane_map.events[2][1].dx_m == pytest.approx(0.05)
    assert lane_map.events[1][2].forward_offset_m == pytest.approx(1.72)
    assert pipeline.last_ego_motion.t_from_s == pytest.approx(0.02)
    assert pipeline.last_lane_path.valid is True


def test_backwards_simulation_time_resets_every_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Webots world reset restarts the clock; timers must not span the two runs."""
    planner, rule, lane_map, ego = _Planner(), _StopRule(), _LaneMap(), _EgoMotion()
    pipeline = Pipeline(
        detector=_Detector([]),
        sign_recogniser=_Signs([]),
        speed_planner=planner,
        stop_rule=rule,
        lane_map=lane_map,
        ego_motion=ego,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", _valid_lane)

    pipeline.process(_frame(timestamp=4.0))
    pipeline.process(_frame(timestamp=4.0))
    assert (planner.resets, rule.resets, lane_map.resets, ego.resets) == (0, 0, 0, 0)
    pipeline.process(_frame(timestamp=0.0))
    assert (planner.resets, rule.resets, lane_map.resets, ego.resets) == (1, 1, 1, 1)


def test_a_clock_reset_clears_steering_held_from_the_previous_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a Webots world reset, an invalid first lane must stop, not steer as before."""
    pipeline = Pipeline(detector=_Detector([]), sign_recogniser=_Signs([]))
    lanes = iter(
        [
            LaneResult(lateral_offset=-0.5, heading_error=0.2, confidence=1.0, valid=True),
            LaneResult(lateral_offset=0.0, heading_error=0.0, valid=False),
        ]
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", lambda frame: next(lanes))

    before = pipeline.process(_frame(timestamp=4.0))
    after = pipeline.process(_frame(timestamp=0.0))

    assert before.steering != 0.0
    assert (after.steering, after.throttle, after.brake) == (0.0, 0.0, 1.0)


def _recorded_frames(recording: str, frame_ids: range):
    """Yield (frame_id, SensorFrame) from a committed recording, one tick per frame."""
    from pathlib import Path

    import cv2

    from avnav.core.common import SensorFrame

    root = Path(__file__).resolve().parent / "data" / "recordings" / recording
    camera = webots_camera_intrinsics()
    for frame_id in frame_ids:
        bgr = cv2.imread(str(root / "rgb" / f"{frame_id:06d}.png"))
        with np.load(root / "depth" / f"{frame_id:06d}.npz") as payload:
            depth = payload["depth"].astype(np.float32)
        yield (
            frame_id,
            SensorFrame(
                frame_id=frame_id,
                timestamp=frame_id * 0.1,
                rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                speed=5.5,
                depth=depth,
                camera=camera,
            ),
        )


def _first_approach(recording: str, frame_ids: range, monkeypatch: pytest.MonkeyPatch):
    """Drive the real STOP rule and planner through Pipeline; return the first APPROACH."""
    rule_module = pytest.importorskip("avnav.core.navigation.sign_rule_state")
    from avnav.core.navigation.speed_planner import SpeedPlanner
    from avnav.core.perception.sign_recogniser import SignRecogniser

    pipeline = Pipeline(
        detector=_Detector([]),
        sign_recogniser=SignRecogniser(),
        speed_planner=SpeedPlanner(),
        stop_rule=rule_module.StopSignRuleState(),
        perception_period_s=0.1,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", _valid_lane)
    for frame_id, frame in _recorded_frames(recording, frame_ids):
        pipeline.process(frame)
        if pipeline.last_stop_directive.phase.value == "approach":
            return frame_id
    return None


def test_the_real_stop_rule_does_not_confirm_on_the_lead_car(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recording 04: a red patch on the lead car once confirmed STOP at f108.

    Skipped until the STOP rule (PR #6) is on the branch. The real sign first comes
    within range at f131, so nothing before that may start the approach.
    """
    first = _first_approach("04_lead_vehicle_approach_stop", range(95, 150), monkeypatch)
    assert first is None or first >= 130


def test_the_real_stop_rule_approaches_the_sign_on_the_left_bend_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recording 01: the STOP sign is passed at about f90, so the approach must start."""
    first = _first_approach("01_left_bend_clear", range(60, 95), monkeypatch)
    assert first is not None

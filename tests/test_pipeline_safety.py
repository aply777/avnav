"""The pipeline judges obstacle safety by the ego's lane and, with a tracker, by measured motion.

Each test drives a whole ``Pipeline.process`` with a scripted detector and a stubbed lane, so
the wiring is exercised, not just ``assess_safety``: the lane and calibration reaching it, and
the tracker's closing speed and coasting reaching it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

from avnav.adapters.webots_adapter import (
    WEBOTS_CAMERA_HEIGHT_PX,
    WEBOTS_CAMERA_WIDTH_PX,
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
from avnav.core.perception.tracker import SortTracker
from avnav.core.pipeline import Pipeline

CAMERA = webots_camera_intrinsics()
PERIOD_S = 0.1
EGO_SPEED_MPS = 5.0
STRAIGHT = LaneResult(
    lateral_offset=0.0,
    heading_error=0.0,
    centreline=[(float(forward), 0.0) for forward in range(5, 51, 5)],
    confidence=0.9,
    valid=True,
)
BEND = LaneResult(  # The 20 m left bend: the lane centre is f**2 / 40 m to the left.
    lateral_offset=0.0,
    heading_error=0.0,
    centreline=[(float(forward), forward * forward / 40.0) for forward in range(5, 21)],
    confidence=0.9,
    valid=True,
)


@dataclass(frozen=True)
class Car:
    """A car ``forward_m`` ahead and ``left_m`` to the left of the camera axis."""

    forward_m: float
    left_m: float = 0.0
    width_m: float = 1.6

    def bbox(self) -> tuple[float, float, float, float]:
        scale = CAMERA.fx / self.forward_m
        left_edge, right_edge = self.left_m + self.width_m / 2, self.left_m - self.width_m / 2
        return (CAMERA.cx - left_edge * scale, 140.0, CAMERA.cx - right_edge * scale, 180.0)


@dataclass(frozen=True)
class Step:
    """One perception refresh: the car the depth sensor sees, and whether the detector finds it."""

    car: Car
    detected: bool = True


class _Scripted:
    """A detector that follows the script, one step per call, then repeats the last step."""

    def __init__(self, steps: list[Step]) -> None:
        self.steps = steps
        self.calls = 0

    def detect(self, rgb: np.ndarray) -> list[TrackedObject]:
        step = self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        if not step.detected:
            return []
        return [TrackedObject(track_id=0, cls=ObjectClass.VEHICLE, bbox=step.car.bbox(), score=0.9)]


class _NoSigns:
    def recognise(self, rgb: np.ndarray) -> list:
        return []


class _StraightEgoMotion:
    """Drives straight at the ego speed."""

    def __init__(self) -> None:
        self.previous: float | None = None

    def reset(self) -> None:
        self.previous = None

    def update(self, frame: SensorFrame) -> EgoMotion | None:
        previous, self.previous = self.previous, frame.timestamp
        if previous is None:
            return None
        return EgoMotion(
            previous, frame.timestamp, EGO_SPEED_MPS * (frame.timestamp - previous), 0.0, 0.0, True
        )


def _frame(tick: int, car: Car, *, timestamp: float, speed: float = EGO_SPEED_MPS) -> SensorFrame:
    depth = np.full((WEBOTS_CAMERA_HEIGHT_PX, WEBOTS_CAMERA_WIDTH_PX), np.nan, dtype=np.float32)
    left, _, right, _ = car.bbox()
    depth[140:180, math.ceil(left) : math.floor(right)] = car.forward_m
    return SensorFrame(
        frame_id=tick,
        timestamp=timestamp,
        rgb=np.zeros((WEBOTS_CAMERA_HEIGHT_PX, WEBOTS_CAMERA_WIDTH_PX, 3), dtype=np.uint8),
        speed=speed,
        depth=depth,
        camera=CAMERA,
    )


def _pipeline(
    monkeypatch: pytest.MonkeyPatch, steps: list[Step], *, tracker: SortTracker | None = None
) -> Pipeline:
    pipeline = Pipeline(
        detector=_Scripted(steps),
        sign_recogniser=_NoSigns(),
        perception_period_s=PERIOD_S,
        tracker=tracker,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", lambda frame: STRAIGHT)
    return pipeline


def _drive(pipeline: Pipeline, steps: list[Step]) -> list[SafetyState]:
    """Process one control tick per step, each a perception refresh, and return the safety."""
    states = []
    for tick, step in enumerate(steps):
        pipeline.process(_frame(tick, step.car, timestamp=round(tick * PERIOD_S, 2)))
        assert pipeline.last_perception is not None
        states.append(pipeline.last_perception.safety)
    return states


def _levels(states: list[SafetyState]) -> list[SafetyLevel]:
    return [state.level for state in states]


@pytest.mark.parametrize("tracker", [None, SortTracker])
@pytest.mark.parametrize(
    ("left_m", "level"),
    [(0.0, SafetyLevel.SLOW_DOWN), (3.5, SafetyLevel.CLEAR), (-3.5, SafetyLevel.CLEAR)],
)
def test_a_car_in_an_adjacent_lane_does_not_slow_the_ego(
    monkeypatch: pytest.MonkeyPatch, tracker: type[SortTracker] | None, left_m: float, level
) -> None:
    """12 m ahead is inside the 15 m slow-down range; only the car in our lane counts."""
    steps = [Step(Car(12.0, left_m))]
    pipeline = _pipeline(monkeypatch, steps, tracker=tracker() if tracker else None)

    _drive(pipeline, steps)

    assert pipeline.last_perception is not None
    assert pipeline.last_perception.safety.level is level
    assert pipeline.last_decision is not None
    expected = "safety_slow_down" if level is SafetyLevel.SLOW_DOWN else "default_cruise"
    assert pipeline.last_decision.reason == expected


def test_a_fresh_perception_sample_already_carries_the_ego_path_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``process`` reassesses every tick, but the sample's own safety must agree with it."""
    car = Car(12.0, 3.5)
    pipeline = _pipeline(monkeypatch, [Step(car)])

    perception = pipeline._perceive(_frame(0, car, timestamp=0.0), refresh_semantic=True).perception

    assert perception.safety.level is SafetyLevel.CLEAR


@pytest.mark.parametrize(
    ("left_m", "level"), [(0.0, SafetyLevel.SLOW_DOWN), (3.5, SafetyLevel.CLEAR)]
)
def test_the_asynchronous_pipeline_applies_the_lane_to_moved_objects(
    monkeypatch: pytest.MonkeyPatch, left_m: float, level: SafetyLevel
) -> None:
    """Objects and lane are both moved to the current time, and still agree on the lane."""
    steps = [Step(Car(12.0, left_m))]
    pipeline = Pipeline(
        detector=_Scripted(steps),
        sign_recogniser=_NoSigns(),
        perception_period_s=PERIOD_S,
        ego_motion=_StraightEgoMotion(),
        async_perception=True,
    )
    monkeypatch.setattr(pipeline, "_lane_and_mask", lambda frame: (STRAIGHT, None))
    try:
        states = []
        for tick in range(25):
            pipeline.process(_frame(tick, steps[0].car, timestamp=round(tick * 0.01, 2)))
            assert pipeline.last_perception is not None
            states.append(pipeline.last_perception.safety)
    finally:
        pipeline.close()

    assert set(_levels(states)) == {level}


def test_an_approaching_car_is_judged_on_its_measured_closing_speed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """20 m ahead and closing at 20 m/s is 1 s from impact; ego speed alone would say 4 s."""
    steps = [Step(Car(36.0 - 2.0 * tick)) for tick in range(9)]  # 36 m down to 20 m
    tracked = _pipeline(monkeypatch, steps, tracker=SortTracker())
    untracked = _pipeline(monkeypatch, steps)

    tracked_states = _drive(tracked, steps)
    untracked_states = _drive(untracked, steps)

    assert tracked_states[-1].level is SafetyLevel.STOP
    assert tracked.last_decision is not None
    assert tracked.last_decision.reason == "safety_stop"
    closing = tracked.last_perception.objects[0].closing_speed_mps
    assert closing == pytest.approx(20.0, abs=2.0)
    assert set(_levels(untracked_states)) == {SafetyLevel.CLEAR}  # the gap this wiring closes


def test_a_one_frame_detection_miss_does_not_clear_a_tracked_car(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The track coasts through the miss; without a tracker the car vanishes for that frame."""
    car = Car(12.0)
    steps = [Step(car)] * 4 + [Step(car, detected=False)] + [Step(car)]
    tracked = _drive(_pipeline(monkeypatch, steps, tracker=SortTracker()), steps)
    untracked = _drive(_pipeline(monkeypatch, steps), steps)

    assert _levels(tracked) == [SafetyLevel.SLOW_DOWN] * 6
    assert len({state.trigger_id for state in tracked}) == 1  # the same car throughout
    miss = SafetyLevel.CLEAR
    assert _levels(untracked) == [SafetyLevel.SLOW_DOWN] * 4 + [miss] + [SafetyLevel.SLOW_DOWN]


def test_a_car_missed_for_longer_than_the_coasting_limit_stops_holding_the_ego_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two missed frames are bridged; a third means the prediction is no longer trusted."""
    car = Car(12.0)
    steps = [Step(car)] * 4 + [Step(car, detected=False)] * 3

    states = _drive(_pipeline(monkeypatch, steps, tracker=SortTracker()), steps)

    assert _levels(states) == [SafetyLevel.SLOW_DOWN] * 6 + [SafetyLevel.CLEAR]


def test_a_simulation_reset_resets_the_tracker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Webots restarts its clock with the world; tracks from the old run must not survive."""

    class _RecordingTracker(SortTracker):
        calls: list[str] = []

        def reset(self) -> None:
            self.calls.append("reset")
            super().reset()

        def update(self, detections, depth, t, *, ego_speed_mps=None):
            self.calls.append("update")
            return super().update(detections, depth, t, ego_speed_mps=ego_speed_mps)

    car = Car(12.0)
    steps = [Step(car)] * 4
    pipeline = _pipeline(monkeypatch, steps, tracker=_RecordingTracker())
    _drive(pipeline, steps)
    _RecordingTracker.calls.clear()

    pipeline.process(_frame(0, car, timestamp=0.0))  # the clock went back

    # The pipeline resets it before use; the tracker's own backwards-clock reset would come
    # inside update() instead.
    assert _RecordingTracker.calls == ["reset", "update"]
    assert pipeline.last_perception is not None
    assert pipeline.last_perception.objects[0].hits == 1


class _StubTracker:
    """A tracker that reports one in-lane car with a given distance and closing speed."""

    def __init__(self, distance_at: Callable[[float], float], closing_speed_mps: float | None):
        self.distance_at = distance_at
        self.closing_speed_mps = closing_speed_mps

    def reset(self) -> None:
        pass

    def update(self, detections, depth, t: float, *, ego_speed_mps=None) -> list[TrackedObject]:
        distance = self.distance_at(t)
        return [
            TrackedObject(
                track_id=7,
                cls=ObjectClass.VEHICLE,
                bbox=Car(distance).bbox(),
                score=0.9,
                distance_m=distance,
                closing_speed_mps=self.closing_speed_mps,
            )
        ]


def test_an_oncoming_car_is_moved_by_its_closing_speed_not_the_ego_speed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing at 20 m/s with the ego at 5: the car is 20 t nearer after t, and TTC says STOP."""
    closing_mps = 20.0
    distance_at = lambda t: 36.0 - closing_mps * t  # noqa: E731
    pipeline = Pipeline(
        detector=_Scripted([Step(Car(36.0), detected=False)]),
        sign_recogniser=_NoSigns(),
        perception_period_s=PERIOD_S,
        ego_motion=_StraightEgoMotion(),
        async_perception=True,
        tracker=_StubTracker(distance_at, closing_mps),
    )
    monkeypatch.setattr(pipeline, "_lane_and_mask", lambda frame: (STRAIGHT, None))
    ticks = []
    try:
        for tick in range(41):
            t = round(tick * 0.01, 2)
            pipeline.process(_frame(tick, Car(36.0), timestamp=t))
            assert pipeline.last_perception is not None
            ticks.append((t, pipeline.last_perception, pipeline.last_perception_age_s))
    finally:
        pipeline.close()

    assert max(age for _, _, age in ticks) > 0.1  # most ticks run on a sample that is old
    for t, perception, _ in ticks:
        # Ego-only transport would leave the car at 36 - 20 t_capture - 5 (t - t_capture).
        assert perception.objects[0].distance_m == pytest.approx(distance_at(t), abs=1e-6)
        if t <= 0.28:
            assert perception.safety.level is SafetyLevel.SLOW_DOWN  # TTC 1.6 s or more
        elif t >= 0.32:
            assert perception.safety.level is SafetyLevel.STOP  # TTC under 1.5 s
    assert pipeline.last_decision is not None
    assert pipeline.last_decision.reason == "safety_stop"


class _SpeedRecordingTracker:
    """Records the timestamp and ego speed of every update; reports no objects."""

    def __init__(self) -> None:
        self.calls: list[tuple[float, float | None]] = []

    def reset(self) -> None:
        pass

    def update(self, detections, depth, t: float, *, ego_speed_mps=None) -> list[TrackedObject]:
        self.calls.append((t, ego_speed_mps))
        return []


def _speed_at(t: float) -> float:
    """A speed that differs on every tick, so a frame's speed identifies its own tick."""
    return 1.0 + round(t / 0.01) * 0.1


@pytest.mark.parametrize("async_perception", [False, True], ids=["sync", "async"])
def test_the_tracker_gets_the_ego_speed_of_the_frame_it_processes(
    monkeypatch: pytest.MonkeyPatch, async_perception: bool
) -> None:
    """The asynchronous worker runs a captured frame ticks later; it must use that frame's speed."""
    tracker = _SpeedRecordingTracker()
    pipeline = Pipeline(
        detector=_Scripted([Step(Car(36.0), detected=False)]),
        sign_recogniser=_NoSigns(),
        perception_period_s=PERIOD_S,
        ego_motion=_StraightEgoMotion(),
        async_perception=async_perception,
        tracker=tracker,
    )
    monkeypatch.setattr(pipeline, "_lane_and_mask", lambda frame: (STRAIGHT, None))
    monkeypatch.setattr(pipeline, "_lane_from_rgb", lambda frame: STRAIGHT)
    try:
        for tick in range(41):
            t = round(tick * 0.01, 2)
            pipeline.process(_frame(tick, Car(36.0), timestamp=t, speed=_speed_at(t)))
    finally:
        pipeline.close()

    assert len(tracker.calls) >= 4  # refreshes at 0.0, 0.1, 0.2, 0.3 s
    for t, ego_speed_mps in tracker.calls:
        assert ego_speed_mps == pytest.approx(_speed_at(t))


@pytest.mark.parametrize(
    ("closing_mps", "rate_mps"), [(20.0, 20.0), (None, EGO_SPEED_MPS)], ids=["closing", "ego"]
)
def test_the_synchronous_pipeline_advances_cached_objects_by_the_sample_age(
    monkeypatch: pytest.MonkeyPatch, closing_mps: float | None, rate_mps: float
) -> None:
    """Between refreshes a car's distance falls at its closing speed, else at the ego speed."""
    pipeline = Pipeline(
        detector=_Scripted([Step(Car(30.0), detected=False)]),
        sign_recogniser=_NoSigns(),
        perception_period_s=PERIOD_S,
        tracker=_StubTracker(lambda t: 30.0, closing_mps),
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", lambda frame: STRAIGHT)
    seen = []
    for tick in range(11):
        pipeline.process(_frame(tick, Car(30.0), timestamp=round(tick * 0.02, 2)))
        assert pipeline.last_perception is not None
        seen.append((pipeline.last_perception_age_s, pipeline.last_perception.safety))

    ages = {round(age, 2) for age, _ in seen}
    assert ages == {0.0, 0.02, 0.04, 0.06, 0.08}  # refreshed at 0.0, 0.1 and 0.2 s
    for age, safety in seen:
        assert safety.trigger_distance == pytest.approx(30.0 - rate_mps * age)


def test_an_advanced_distance_stops_at_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """A car 1 m ahead closing at 20 m/s is not placed behind the camera 0.06 s later."""
    pipeline = Pipeline(
        detector=_Scripted([Step(Car(1.0), detected=False)]),
        sign_recogniser=_NoSigns(),
        perception_period_s=PERIOD_S,
        tracker=_StubTracker(lambda t: 1.0, 20.0),
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", lambda frame: STRAIGHT)
    for tick in range(4):
        pipeline.process(_frame(tick, Car(1.0), timestamp=round(tick * 0.02, 2)))

    assert pipeline.last_perception is not None
    assert pipeline.last_perception.safety.level is SafetyLevel.STOP
    assert pipeline.last_perception.safety.trigger_distance == 0.0


@pytest.mark.parametrize(
    ("left_m", "level"),
    [(4.9, SafetyLevel.STOP), (8.4, SafetyLevel.CLEAR)],
    ids=["in_lane", "other"],
)
def test_the_synchronous_pipeline_judges_cached_objects_against_the_lane_moved_with_them(
    monkeypatch: pytest.MonkeyPatch, left_m: float, level: SafetyLevel
) -> None:
    """On the bend the lane centre is f**2 / 40 m left; the car's distance falls, so must the lane.

    Captured 14 m ahead at 4.9 m left (in the lane), the car is 9 m ahead 0.5 s later at 10 m/s.
    The cached lane puts the centre 9 m ahead at 2.0 m, so the car reads as outside it; the lane
    moved the same 5 m puts the centre there at 4.9 m, where the car is. The car 3.5 m further
    left is in the other lane either way.
    """
    car = Car(14.0, left_m)
    pipeline = Pipeline(
        detector=_Scripted([Step(car)]),
        sign_recogniser=_NoSigns(),
        perception_period_s=1.0,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", lambda frame: BEND)

    pipeline.process(_frame(0, car, timestamp=0.0, speed=10.0))
    pipeline.process(_frame(1, car, timestamp=0.5, speed=10.0))

    assert pipeline.last_perception_age_s == pytest.approx(0.5)
    assert pipeline.last_perception is not None
    safety = pipeline.last_perception.safety
    assert safety.level is level
    if level is SafetyLevel.STOP:
        assert safety.trigger_distance == pytest.approx(9.0)  # 0.9 s from the car
        assert pipeline.last_decision is not None
        assert pipeline.last_decision.reason == "safety_stop"


def test_the_synchronous_lane_is_moved_by_its_own_age_not_the_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With semantic refreshes slower than perception the lane is older than the objects.

    The lane is from t = 0 and the car from t = 0.4, 10 m ahead at 4.9 m left: in the lane
    as it lies at 0.4 s (centre (10 + 4)**2 / 40), but outside it as it lay at 0 s (2.5 m).
    """
    first, second = Car(14.0, 4.9), Car(10.0, 4.9, width_m=0.6)
    pipeline = Pipeline(
        detector=_Scripted([Step(first), Step(second)]),
        sign_recogniser=_NoSigns(),
        perception_period_s=0.4,
        semantic_period_s=2.0,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", lambda frame: BEND)

    pipeline.process(_frame(0, first, timestamp=0.0, speed=10.0))
    pipeline.process(_frame(1, second, timestamp=0.4, speed=10.0))

    assert pipeline.last_perception_age_s == pytest.approx(0.0)  # the objects are fresh
    assert pipeline.last_perception is not None
    assert pipeline.last_perception.safety.level is SafetyLevel.STOP

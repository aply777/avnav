"""Asynchronous perception: a worker perceives while control runs, and results are moved
to the current time with the ego-motion."""

from __future__ import annotations

import math
import threading
import time

import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import (
    EgoMotion,
    LaneResult,
    ObjectClass,
    SensorFrame,
    SignClass,
    TrackedObject,
    TrafficSign,
)
from avnav.core.pipeline import Pipeline

TICK_S = 0.01
SPEED_MPS = 5.0


class _StraightEgoMotion:
    """Drives straight at 5 m/s; ``broken_at`` lists tick times whose motion is unknown."""

    def __init__(self, broken_at: tuple[float, ...] = ()) -> None:
        self.broken_at = broken_at
        self.previous: float | None = None

    def reset(self) -> None:
        self.previous = None

    def update(self, frame: SensorFrame) -> EgoMotion | None:
        previous, self.previous = self.previous, frame.timestamp
        if previous is None:
            return None
        if any(math.isclose(frame.timestamp, t) for t in self.broken_at):
            return EgoMotion.unavailable(previous, frame.timestamp, "gap_too_long")
        return EgoMotion(
            previous,
            frame.timestamp,
            SPEED_MPS * (frame.timestamp - previous),
            0.0,
            0.0,
            valid=True,
        )


class _Detector:
    """One obstacle per frame; records the frame and thread of each call."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.calls: list[tuple[int, str]] = []
        self.release: dict[int, threading.Event] = {}

    def detect(self, rgb: np.ndarray) -> list[TrackedObject]:
        frame_id = int(rgb[0, 0, 0])
        self.calls.append((frame_id, threading.current_thread().name))
        if frame_id in self.release:
            self.release[frame_id].wait(timeout=5.0)
        time.sleep(self.delay_s)
        return [
            TrackedObject(
                track_id=1, cls=ObjectClass.OBSTACLE, bbox=(2.0, 2.0, 12.0, 12.0), score=0.9
            )
        ]


class _Signs:
    def recognise(self, rgb: np.ndarray) -> list[TrafficSign]:
        return [TrafficSign(cls=SignClass.STOP, bbox=(13.0, 2.0, 18.0, 8.0), score=0.8)]


class _StopRule:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def reset(self) -> None:
        pass

    def update(self, signs, **kwargs):
        self.calls.append({"signs": signs, **kwargs})

        class _Directive:
            must_stop = False
            reason = "no_active_stop_sign"
            target_speed_mps = None

        return _Directive()


def _lane_from_frame(frame: SensorFrame) -> tuple[LaneResult, None]:
    """A lane whose offset names the frame it came from, pointing 0.1 rad left of it."""
    return LaneResult(
        lateral_offset=frame.frame_id / 100.0, heading_error=0.1, confidence=1.0, valid=True
    ), None


def _frame(tick: int, *, timestamp: float | None = None) -> SensorFrame:
    rgb = np.zeros((20, 20, 3), dtype=np.uint8)
    rgb[0, 0, 0] = tick  # Lets the stubs tell which frame they were given.
    return SensorFrame(
        frame_id=tick,
        timestamp=round(tick * TICK_S, 2) if timestamp is None else timestamp,
        rgb=rgb,
        speed=SPEED_MPS,
        depth=np.full((20, 20), 20.0, dtype=np.float32),
        camera=webots_camera_intrinsics(width=20, height=20),
    )


def _pipeline(monkeypatch: pytest.MonkeyPatch, **kwargs) -> Pipeline:
    kwargs.setdefault("detector", _Detector())
    kwargs.setdefault("ego_motion", _StraightEgoMotion())
    pipeline = Pipeline(
        sign_recogniser=_Signs(), perception_period_s=0.10, async_perception=True, **kwargs
    )
    monkeypatch.setattr(pipeline, "_lane_and_mask", _lane_from_frame)
    return pipeline


def _drive(pipeline: Pipeline, ticks: range) -> list[dict]:
    log = []
    for tick in ticks:
        command = pipeline.process(_frame(tick))
        perception = pipeline.last_perception
        log.append(
            {
                "fresh": pipeline.perception_refreshed,
                "lane_offset": perception.lane.lateral_offset,
                "lane_valid": perception.lane.valid,
                "distance": perception.objects[0].distance_m,
                "age": pipeline.last_perception_age_s,
                "steering": command.steering,
            }
        )
    return log


def test_asynchronous_perception_needs_ego_motion() -> None:
    with pytest.raises(ValueError, match="ego_motion"):
        Pipeline(async_perception=True)


def test_each_result_is_used_one_period_after_capture_and_moved_to_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frame 10 is perceived while ticks 10-19 run, installed at 20, used until 29.

    The first frame is waited for, since there is nothing to drive on before it.
    """
    pipeline = _pipeline(monkeypatch)
    try:
        log = _drive(pipeline, range(31))
    finally:
        pipeline.close()

    assert [tick for tick, entry in enumerate(log) if entry["fresh"]] == [0, 20, 30]
    assert log[25]["age"] == pytest.approx(0.15)
    # The obstacle was 20 m away when frame 10 was captured; the car has since done 0.75 m.
    assert log[25]["distance"] == pytest.approx(20.0 - 0.75)
    # Frame 10's lane, pointing 0.1 rad off: 0.75 m of travel adds 0.75 * tan(0.1) of offset.
    assert log[25]["lane_offset"] == pytest.approx(0.10 + 0.75 * math.tan(0.1))
    assert log[0]["lane_offset"] == pytest.approx(0.0)
    assert log[0]["distance"] == pytest.approx(20.0)


def test_the_stop_rule_sees_each_result_once_under_its_capture_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rule = _StopRule()
    pipeline = _pipeline(monkeypatch, stop_rule=rule)
    try:
        _drive(pipeline, range(31))
    finally:
        pipeline.close()

    fresh = [call for call in rule.calls if call["perception_fresh"]]
    assert [call["perception_frame_id"] for call in fresh] == [0, 10, 20]
    assert [call["timestamp_s"] for call in fresh] == pytest.approx([0.0, 0.20, 0.30])
    # The sign has been moved too: frame 10 saw it at 20 m, 0.5 m of travel ago.
    assert fresh[1]["signs"][0].distance_m == pytest.approx(19.5)


def test_the_planner_sees_each_result_once_under_its_capture_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The speed-limit confirmation counts fresh frames by ID, as the STOP rule does."""

    class _Planner:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def plan(self, safety, signs, **kwargs):
            from avnav.core.common import DrivingMode, NavigationDecision

            self.calls.append(kwargs)
            return NavigationDecision(mode=DrivingMode.LANE_FOLLOW, target_speed=8.0, reason="x")

    planner = _Planner()
    pipeline = _pipeline(monkeypatch, speed_planner=planner)
    try:
        _drive(pipeline, range(31))
    finally:
        pipeline.close()

    fresh = [call["perception_frame_id"] for call in planner.calls if call["perception_fresh"]]
    assert fresh == [0, 10, 20]


def test_perception_runs_on_the_worker_while_control_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frame 10's detection is held until tick 15 has been controlled, so control must not
    wait for it."""
    detector = _Detector()
    detector.release[10] = threading.Event()
    pipeline = _pipeline(monkeypatch, detector=detector)
    try:
        for tick in range(16):
            pipeline.process(_frame(tick))
        detector.release[10].set()
        _drive(pipeline, range(16, 31))
    finally:
        pipeline.close()

    assert [frame for frame, _ in detector.calls][:3] == [0, 10, 20]
    assert all(thread.startswith("avnav-perception") for _, thread in detector.calls)


def test_a_slow_machine_waits_for_the_worker_so_a_run_repeats_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs = []
    for delay_s in (0.0, 0.05):
        pipeline = _pipeline(monkeypatch, detector=_Detector(delay_s=delay_s))
        try:
            runs.append(_drive(pipeline, range(41)))
        finally:
            pipeline.close()

    assert runs[0] == runs[1]


def test_without_motion_since_the_capture_the_lane_is_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A break at tick 15 strands frames 0 and 10; frame 20, after it, is usable again."""
    pipeline = _pipeline(monkeypatch, ego_motion=_StraightEgoMotion(broken_at=(0.15,)))
    try:
        log = _drive(pipeline, range(31))
    finally:
        pipeline.close()

    assert [entry["lane_valid"] for entry in log[14:31:4]] == [True, False, False, False, True]
    # Objects keep their captured distance rather than a guess.
    assert log[20]["distance"] == pytest.approx(20.0)


def test_a_lane_held_between_semantic_refreshes_is_moved_from_its_own_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _pipeline(monkeypatch, semantic_period_s=0.20)
    try:
        log = _drive(pipeline, range(31))
    finally:
        pipeline.close()

    # At tick 25 the installed frame is 10, whose lane came from frame 0, 1.25 m ago.
    assert log[25]["lane_offset"] == pytest.approx(0.0 + 1.25 * math.tan(0.1))
    assert log[25]["distance"] == pytest.approx(20.0 - 0.75)


def test_a_clock_reset_starts_over_from_a_new_first_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _pipeline(monkeypatch)
    try:
        _drive(pipeline, range(16))
        pipeline.process(_frame(40, timestamp=0.0))
        after_reset = pipeline.last_perception
    finally:
        pipeline.close()

    assert pipeline.perception_refreshed is True
    assert after_reset.lane.lateral_offset == pytest.approx(0.40)
    assert pipeline.last_perception_age_s == 0.0


def test_a_clock_reset_waits_for_the_worker_before_resetting_the_lane_tracker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker runs the lane tracker, so its remembered width must not be cleared under
    it: frame 10's perception is still running when the clock goes back."""
    detector = _Detector()
    detector.release[10] = threading.Event()
    pipeline = _pipeline(monkeypatch, detector=detector)
    worker_done_at_reset: list[bool] = []

    class _Tracker:
        def reset(self) -> None:
            worker_done_at_reset.append(job.done())

    pipeline._lane_tracker = _Tracker()
    try:
        _drive(pipeline, range(16))
        job = pipeline._pending
        threading.Timer(0.05, detector.release[10].set).start()
        pipeline.process(_frame(40, timestamp=0.0))
    finally:
        pipeline.close()

    assert worker_done_at_reset == [True]


def test_a_closed_pipeline_refuses_more_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _pipeline(monkeypatch)
    pipeline.process(_frame(0))
    pipeline.close()
    pipeline.close()

    with pytest.raises(RuntimeError, match="closed"):
        pipeline.process(_frame(10))


class _RecordingNavigator:
    """Never crosses; records the motion since capture it is given on each fresh mask."""

    active = False

    def __init__(self) -> None:
        self.since: dict[float, EgoMotion | None] = {}

    def reset(self) -> None:
        pass

    def update(
        self, *, lane, mask, motion, timestamp, speed, lane_fresh, camera=None, since_capture=None
    ) -> None:
        if lane_fresh:
            self.since[timestamp] = since_capture

    def path(self):
        from avnav.core.navigation.intersection_navigator import RoutePath

        return RoutePath(valid=False)


@pytest.mark.parametrize(
    ("semantic_period_s", "fresh_at"), [(0.10, [0.0, 0.2, 0.3]), (0.20, [0.0, 0.3])]
)
def test_the_navigator_gets_the_motion_since_a_fresh_mask_was_captured(
    monkeypatch: pytest.MonkeyPatch, semantic_period_s: float, fresh_at: list[float]
) -> None:
    """It places the opening it measures on the mask where the car is now, not 0.5 m back."""
    navigator = _RecordingNavigator()
    pipeline = _pipeline(monkeypatch, navigator=navigator, semantic_period_s=semantic_period_s)
    try:
        _drive(pipeline, range(31))
    finally:
        pipeline.close()

    assert sorted(navigator.since) == pytest.approx(fresh_at)
    # The first frame is waited for: its mask is from this very tick.
    assert navigator.since[0.0] is None
    for t in fresh_at[1:]:
        since = navigator.since[t]
        assert since.valid
        assert (since.t_from_s, since.t_to_s) == pytest.approx((t - 0.1, t))
        assert since.dx_m == pytest.approx(SPEED_MPS * 0.1)

"""Zebra crossings ahead: measured on the semantic mask, carried with ego-motion (#30, #32)."""

from __future__ import annotations

import base64
import json
import math
import zlib
from pathlib import Path

import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import EgoMotion, LaneResult, SegmentationClass, SensorFrame
from avnav.core.navigation.intersection_navigator import ground_grid
from avnav.core.navigation.zebra_crossings import ZebraCrossingTracker

CAMERA = webots_camera_intrinsics()
SHAPE = (int(2 * CAMERA.cy), int(2 * CAMERA.cx))  # 320 x 640, the Webots camera.
STEP_M = 0.5  # The tracker's default bin: edges are reported on its grid.


def _painted(
    near_m: float,
    far_m: float,
    *,
    stripe_m: float = 0.5,
    extra: tuple[tuple[float, float, float, float], ...] = (),
) -> np.ndarray:
    """A road mask with a zebra crossing from ``near_m`` to ``far_m`` ahead of the rear axle.

    Stripes run along the road, ``stripe_m`` wide with equal gaps, across the whole road.
    ``extra`` paints more lane-line rectangles: ``(near, far, left_min, left_max)``.
    """
    mask = np.full(SHAPE, SegmentationClass.ROAD, dtype=np.uint8)
    forward, left = ground_grid(mask.shape, CAMERA)
    ground = np.isfinite(forward)
    stripes = ground & (forward >= near_m) & (forward <= far_m)
    stripes &= np.floor(np.nan_to_num(left) / stripe_m) % 2 == 0
    mask[stripes] = SegmentationClass.LANE_LINE
    for near, far, low, high in extra:
        box = ground & (forward >= near) & (forward <= far) & (left >= low) & (left <= high)
        mask[box] = SegmentationClass.LANE_LINE
    return mask


def _recorded(name: str) -> np.ndarray:
    fixture = json.loads((Path(__file__).parent / "data" / name).read_text(encoding="utf-8"))
    decoded = zlib.decompress(base64.b64decode(fixture["data"]))
    return np.frombuffer(decoded, dtype=np.uint8).reshape(fixture["shape"])


def _forward(t0: float, t1: float, metres: float) -> EgoMotion:
    return EgoMotion(t0, t1, metres, 0.0, 0.0, valid=True)


def test_the_edges_of_a_painted_crossing_are_measured_on_the_step_grid() -> None:
    """Both edges in view, with plain road before and after: both are seen."""
    found = ZebraCrossingTracker().measure(_painted(13.0, 21.0), CAMERA)

    assert found is not None
    assert found.near_m == pytest.approx(13.0, abs=STEP_M)
    assert found.far_m == pytest.approx(21.0, abs=STEP_M)
    assert found.near_seen and found.far_seen


@pytest.mark.parametrize(
    "extra",
    [
        ((15.0, 15.4, -10.0, 10.0),),  # A stop line across the road.
        ((10.0, 30.0, 2.6, 2.8), (10.0, 30.0, -2.8, -2.6)),  # The lane's own lines.
        tuple((d, d + 3.0, -0.1, 0.1) for d in (10.0, 19.0, 28.0)),  # Dashes ahead.
    ],
    ids=["stop_line", "lane_lines", "centre_dashes"],
)
def test_other_road_markings_are_not_a_crossing(extra) -> None:
    """A line across the road fills one step; lines along it fill a small share of each."""
    mask = _painted(0.0, -1.0, extra=extra)  # No crossing: near beyond far paints nothing.

    assert ZebraCrossingTracker().measure(mask, CAMERA) is None


def test_a_crossing_beyond_the_range_is_not_reported() -> None:
    assert ZebraCrossingTracker(max_range_m=30.0).measure(_painted(32.0, 40.0), CAMERA) is None


def test_a_crossing_whose_near_edge_is_beyond_the_reliable_range_is_held_back() -> None:
    """Beyond 30 m the near edge reads off in no guaranteed direction: not reported at all."""
    tracker = ZebraCrossingTracker(max_seen_m=30.0)

    assert tracker.measure(_painted(31.0, 38.0), CAMERA) is None
    tracker.observe(_painted(31.0, 38.0), CAMERA, timestamp=0.0)
    assert tracker.crossing(0.0, on_route=False) is None


def test_a_far_edge_beyond_the_reliable_range_is_a_lower_bound() -> None:
    """The rule may rely on far_m <= the true far edge whenever far_seen is false."""
    tracker = ZebraCrossingTracker(max_seen_m=30.0)
    tracker.observe(_painted(26.0, 34.0), CAMERA, timestamp=0.0)

    crossing = tracker.crossing(0.0, on_route=False)
    assert crossing is not None and crossing.near_seen and not crossing.far_seen
    assert crossing.near_m == pytest.approx(26.0, abs=STEP_M)
    assert crossing.far_m <= 34.0


def test_a_near_edge_hidden_in_the_blind_zone_is_an_upper_bound() -> None:
    """The rule may rely on near_m >= the true near edge whenever near_seen is false."""
    tracker = ZebraCrossingTracker()
    tracker.observe(_painted(4.0, 12.0), CAMERA, timestamp=0.0)  # First seen this close.

    crossing = tracker.crossing(0.0, on_route=False)
    assert crossing is not None and not crossing.near_seen
    assert crossing.near_m >= 4.0
    assert crossing.far_seen and crossing.far_m == pytest.approx(12.0, abs=STEP_M)


@pytest.mark.parametrize("near_m", [7.6, 7.9, 8.1, 8.3])
def test_a_hidden_near_edge_bounds_the_true_one_exactly(near_m: float) -> None:
    """Not just to within a step: the bound holds wherever the edge falls in its step."""
    found = ZebraCrossingTracker().measure(_painted(near_m, near_m + 8.0), CAMERA)

    assert found is not None
    if not found.near_seen:
        assert found.near_m >= near_m


def test_a_crossing_reaching_into_the_blind_zone_has_an_unseen_near_edge() -> None:
    """Stripes from below the image's bottom edge: the near edge is only a bound."""
    found = ZebraCrossingTracker().measure(_painted(4.0, 12.0), CAMERA)

    assert found is not None
    assert not found.near_seen
    assert found.near_m == pytest.approx(found.view_near_m + STEP_M)  # The end of its step.
    assert found.far_seen and found.far_m == pytest.approx(12.0, abs=STEP_M)


def test_the_crossing_is_carried_into_the_blind_zone_and_keeps_its_identity() -> None:
    """The far part still in view updates the crossing rather than starting a new one."""
    tracker = ZebraCrossingTracker()
    tracker.observe(_painted(14.0, 22.0), CAMERA, timestamp=0.0)
    first = tracker.crossing(0.0, on_route=False)
    assert first is not None and first.measured and first.near_seen

    tracker.advance(_forward(0.0, 2.0, 10.0))  # Now 4.0-12.0 ahead: the near edge is hidden.
    tracker.observe(_painted(4.0, 12.0), CAMERA, timestamp=2.0)
    carried = tracker.crossing(2.0, on_route=False)

    assert carried is not None and carried.measured
    assert carried.near_seen
    assert carried.near_m == pytest.approx(first.near_m - 10.0)
    assert carried.far_m == pytest.approx(first.far_m - 10.0)


def test_a_near_edge_at_the_bottom_of_the_image_does_not_move_the_carried_one() -> None:
    """The first steps in view are cut by the image's bottom edge and read the edge late.

    In the city the last near edge read there was 0.7 m off, against 0.2 m from 11 m.
    """
    tracker = ZebraCrossingTracker(edge_margin_m=1.0)
    tracker.observe(_painted(14.0, 22.0), CAMERA, timestamp=0.0)
    near = tracker.crossing(0.0, on_route=False).near_m

    tracker.advance(_forward(0.0, 1.0, 6.5))  # The near edge is now 7.5 m ahead, unseen...
    tracker.observe(_painted(8.6, 15.5), CAMERA, timestamp=1.0)  # ...but reads as 8.5.

    assert tracker.crossing(1.0, on_route=False).near_m == pytest.approx(near - 6.5)


def test_between_masks_the_crossing_is_moved_and_ages() -> None:
    tracker = ZebraCrossingTracker()
    tracker.observe(_painted(14.0, 22.0), CAMERA, timestamp=1.0)
    near = tracker.crossing(1.0, on_route=False).near_m

    tracker.advance(_forward(1.0, 1.1, 0.8))
    moved = tracker.crossing(1.1, on_route=True)

    assert moved is not None and not moved.measured
    assert moved.age_s == pytest.approx(0.1)
    assert moved.near_m == pytest.approx(near - 0.8)
    assert moved.on_route  # Passed through from this tick, never latched.


@pytest.mark.parametrize(
    "motion",
    [None, EgoMotion.unavailable(0.0, 0.1, "no wheel speed")],
    ids=["none", "invalid"],
)
def test_without_valid_motion_the_crossing_is_dropped(motion) -> None:
    """A distance that can no longer be moved must not reach the rule."""
    tracker = ZebraCrossingTracker()
    tracker.observe(_painted(14.0, 22.0), CAMERA, timestamp=0.0)

    tracker.advance(motion)

    assert tracker.crossing(0.1, on_route=False) is None


def test_the_crossing_is_dropped_once_the_car_is_past_it() -> None:
    tracker = ZebraCrossingTracker(drop_behind_m=-1.0)
    tracker.observe(_painted(14.0, 22.0), CAMERA, timestamp=0.0)
    far = tracker.crossing(0.0, on_route=False).far_m

    tracker.advance(_forward(0.0, 1.0, far + 0.5))
    assert tracker.crossing(1.0, on_route=False) is not None  # The rear axle is on it.
    tracker.advance(_forward(1.0, 2.0, 1.0))
    assert tracker.crossing(2.0, on_route=False) is None


def test_a_crossing_missing_from_masks_where_it_should_be_seen_is_dropped() -> None:
    """A single false detection does not hold the rule's attention for long."""
    tracker = ZebraCrossingTracker(max_misses=3)
    tracker.observe(_painted(14.0, 22.0), CAMERA, timestamp=0.0)
    plain = _painted(0.0, -1.0)
    for k in (1, 2):
        tracker.observe(plain, CAMERA, timestamp=0.1 * k)
        assert tracker.crossing(0.1 * k, on_route=False) is not None
    tracker.observe(plain, CAMERA, timestamp=0.3)

    assert tracker.crossing(0.3, on_route=False) is None


def test_a_separate_nearer_crossing_replaces_the_tracked_one() -> None:
    tracker = ZebraCrossingTracker()
    tracker.observe(_painted(24.0, 30.0), CAMERA, timestamp=0.0)

    tracker.observe(_painted(10.0, 16.0), CAMERA, timestamp=0.1)

    assert tracker.crossing(0.1, on_route=False).far_m == pytest.approx(16.0, abs=STEP_M)


def test_an_asynchronous_mask_is_moved_from_its_capture_to_now() -> None:
    tracker = ZebraCrossingTracker()

    tracker.observe(
        _painted(14.0, 22.0), CAMERA, timestamp=0.2, since_capture=_forward(0.0, 0.2, 1.6)
    )

    found = tracker.crossing(0.2, on_route=False)
    assert found.near_m == pytest.approx(14.0 - 1.6, abs=STEP_M)


def test_an_asynchronous_mask_without_known_motion_is_not_used() -> None:
    tracker = ZebraCrossingTracker()
    since = EgoMotion.unavailable(0.0, 0.2, "pose history gap")

    tracker.observe(_painted(14.0, 22.0), CAMERA, timestamp=0.2, since_capture=since)

    assert tracker.crossing(0.2, on_route=False) is None


# Recorded city masks (tests/data/zebra_city_*): the painted stripes in the corridor, from
# each fixture's `source`, against what one mask measures.
def test_recorded_city_crossing_13_m_ahead() -> None:
    """Painted 13.25-20.49 m ahead of the rear axle (fixture `source`)."""
    found = ZebraCrossingTracker().measure(_recorded("zebra_city_approach_mask_rle.json"), CAMERA)

    assert found is not None and found.near_seen and found.far_seen
    assert found.near_m == pytest.approx(13.25, abs=0.5)
    assert found.far_m == pytest.approx(20.49, abs=0.5)


def test_recorded_city_crossing_29_m_ahead() -> None:
    """Painted 29.23-36.47 m ahead: the near edge is seen, the far one only bounded."""
    found = ZebraCrossingTracker().measure(_recorded("zebra_city_far_mask_rle.json"), CAMERA)

    assert found is not None and found.near_seen and not found.far_seen
    assert found.near_m == pytest.approx(29.23, abs=1.0)
    assert found.far_m <= 36.47  # A lower bound.


def test_recorded_city_crossing_partly_in_the_blind_zone() -> None:
    """The stripes start 4.3 m ahead, under the bumper: only the far edge is seen."""
    found = ZebraCrossingTracker().measure(_recorded("zebra_city_partial_mask_rle.json"), CAMERA)

    assert found is not None and not found.near_seen
    assert found.far_m == pytest.approx(11.50, abs=1.0)


def test_recorded_city_intersection_edge_is_not_a_crossing() -> None:
    assert (
        ZebraCrossingTracker().measure(_recorded("zebra_city_intersection_mask_rle.json"), CAMERA)
        is None
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bin_m": 0.0},
        {"min_share": 0.0},
        {"min_share": 1.5},
        {"drop_behind_m": 1.0},
        {"max_misses": 0},
        {"corridor_half_width_m": math.nan},
    ],
)
def test_invalid_settings_are_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        ZebraCrossingTracker(**kwargs)


# --- In the pipeline -------------------------------------------------------------------


class _NoObjects:
    def detect(self, rgb):
        return []

    def recognise(self, rgb):
        return []


class _Forward:
    """Ego-motion of ``step_m`` forward per call."""

    def __init__(self, step_m: float) -> None:
        self.step_m, self.last = step_m, None

    def reset(self) -> None:
        self.last = None

    def update(self, frame):
        previous, self.last = self.last, frame.timestamp
        if previous is None:
            return None
        return EgoMotion(previous, frame.timestamp, self.step_m, 0.0, 0.0, valid=True)


VALID = LaneResult(
    lateral_offset=0.0,
    heading_error=0.0,
    centreline=[(5.0, 0.0), (10.0, 0.0), (15.0, 0.0)],
    confidence=1.0,
    valid=True,
)


def _frames(count: int):
    for i in range(count):
        yield SensorFrame(
            frame_id=i,
            timestamp=round(0.1 * i, 2),
            rgb=np.zeros((*SHAPE, 3), dtype=np.uint8),
            speed=3.0,
            camera=CAMERA,
        )


def test_zebra_crossings_need_ego_motion_in_the_pipeline() -> None:
    from avnav.core.pipeline import Pipeline

    with pytest.raises(ValueError, match="ego_motion"):
        Pipeline(zebra_crossings=ZebraCrossingTracker())


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_the_pipeline_reports_the_crossing_from_the_rear_axle_now(
    monkeypatch: pytest.MonkeyPatch, asynchronous: bool
) -> None:
    """Every mask shows the crossing 14 m ahead, as if the car stood still at capture.

    Asynchronous results arrive one perception period (0.1 s, 0.3 m) after capture, so
    the crossing is reported 0.3 m nearer than the mask shows; synchronous ones are not.
    """
    from avnav.core.pipeline import Pipeline

    pipeline = Pipeline(
        detector=_NoObjects(),
        sign_recogniser=_NoObjects(),
        ego_motion=_Forward(0.3),
        zebra_crossings=ZebraCrossingTracker(),
        perception_period_s=0.10,
        async_perception=asynchronous,
    )
    mask = _painted(14.0, 22.0)
    monkeypatch.setattr(pipeline, "_lane_and_mask", lambda frame: (VALID, mask))
    reported = []
    try:
        for frame in _frames(4):
            pipeline.process(frame)
            reported.append(pipeline.last_zebra)
    finally:
        pipeline.close()

    measured_alone = ZebraCrossingTracker().measure(mask, CAMERA).near_m
    last = reported[-1]
    assert last is not None and last.measured and not last.on_route
    shift = 0.3 if asynchronous else 0.0
    assert last.near_m == pytest.approx(measured_alone - shift, abs=1e-6)


def test_a_world_reset_clears_the_reported_crossing(monkeypatch: pytest.MonkeyPatch) -> None:
    from avnav.core.pipeline import Pipeline

    pipeline = Pipeline(
        detector=_NoObjects(),
        sign_recogniser=_NoObjects(),
        ego_motion=_Forward(0.3),
        zebra_crossings=ZebraCrossingTracker(),
    )
    monkeypatch.setattr(pipeline, "_lane_and_mask", lambda frame: (VALID, _painted(14.0, 22.0)))
    frames = list(_frames(3))
    for frame in frames:
        pipeline.process(frame)
    assert pipeline.last_zebra is not None

    monkeypatch.setattr(pipeline, "_lane_and_mask", lambda frame: (VALID, _painted(0.0, -1.0)))
    pipeline.process(frames[0])  # The clock went back: a world reset.

    assert pipeline.last_zebra is None


# --- the give-way rule in the pipeline (#57) -----------------------------------------------


def _directive(*, must_stop: bool, cap: float | None = None, reason: str = "rule"):
    from avnav.core.navigation.stop_manoeuvre import StopDirective, StopPhase

    phase = StopPhase.HOLD if must_stop else StopPhase.APPROACH
    return StopDirective(phase, must_stop, reason, target_speed_mps=cap)


def test_the_stricter_directive_stops_the_car_first_then_caps_it_lower() -> None:
    from avnav.core.pipeline import _stricter_directive

    sign_stop = _directive(must_stop=True, cap=0.0, reason="stop_sign_hold")
    zebra_stop = _directive(must_stop=True, cap=0.0, reason="zebra_crossing_hold")
    sign_cap = _directive(must_stop=False, cap=4.0, reason="stop_sign_approach")
    zebra_cap = _directive(must_stop=False, cap=3.0, reason="zebra_crossing_crawl")
    idle = _directive(must_stop=False, reason="no_active_stop_sign")

    assert _stricter_directive(sign_cap, zebra_stop) is zebra_stop
    assert _stricter_directive(sign_stop, zebra_stop) is sign_stop
    assert _stricter_directive(sign_cap, zebra_cap) is zebra_cap
    assert _stricter_directive(idle, zebra_cap) is zebra_cap
    assert _stricter_directive(idle, _directive(must_stop=False)) is idle
    assert _stricter_directive(None, idle) is idle
    assert _stricter_directive(None, None) is None


@pytest.mark.parametrize("missing", ["zebra_crossings", "front_bumper_m"])
def test_a_zebra_rule_needs_the_crossings_and_the_bumper(missing: str) -> None:
    from avnav.core.navigation.zebra_rule_state import ZebraCrossingRuleState
    from avnav.core.pipeline import Pipeline

    kwargs = {"zebra_crossings": ZebraCrossingTracker(), "front_bumper_m": 3.68}
    del kwargs[missing]
    with pytest.raises(ValueError, match="zebra rule"):
        Pipeline(ego_motion=_Forward(0.3), zebra_rule=ZebraCrossingRuleState(), **kwargs)


class _RecordingRule:
    """A zebra rule that returns ``directive`` and keeps what it was given."""

    def __init__(self, directive) -> None:
        self.directive, self.calls, self.resets = directive, [], 0

    def reset(self) -> None:
        self.resets += 1

    def update(self, crossing, **kwargs):
        self.calls.append((crossing, kwargs))
        return self.directive


def _zebra_pipeline(monkeypatch: pytest.MonkeyPatch, rule):
    from avnav.core.pipeline import Pipeline

    pipeline = Pipeline(
        detector=_NoObjects(),
        sign_recogniser=_NoObjects(),
        ego_motion=_Forward(0.3),
        zebra_crossings=ZebraCrossingTracker(),
        zebra_rule=rule,
        front_bumper_m=3.68,
    )
    monkeypatch.setattr(pipeline, "_lane_and_mask", lambda frame: (VALID, _painted(14.0, 22.0)))
    return pipeline


def test_the_zebra_rule_sees_the_crossing_and_its_hold_stops_the_car(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rule = _RecordingRule(_directive(must_stop=True, cap=0.0, reason="zebra_crossing_hold"))
    pipeline = _zebra_pipeline(monkeypatch, rule)

    for frame in _frames(3):
        pipeline.process(frame)

    crossing, kwargs = rule.calls[-1]
    assert crossing is pipeline.last_zebra and crossing is not None
    assert kwargs["front_bumper_m"] == 3.68
    assert kwargs["perception_fresh"] is pipeline.semantic_refreshed
    assert (pipeline.last_decision.target_speed, pipeline.last_decision.reason) == (
        0.0,
        "zebra_crossing_hold",
    )
    assert pipeline.last_zebra_directive is rule.directive
    assert pipeline.last_stop_directive is None  # the STOP rule's own record stays its own


def test_a_world_reset_resets_the_zebra_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    rule = _RecordingRule(_directive(must_stop=False, reason="no_zebra_crossing"))
    pipeline = _zebra_pipeline(monkeypatch, rule)
    frames = list(_frames(3))
    for frame in frames:
        pipeline.process(frame)

    pipeline.process(frames[0])  # The clock went back: a world reset.

    assert rule.resets == 1


def test_the_real_rule_slows_the_car_for_a_confirmed_crossing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two fresh masks confirm the crossing 14 m ahead; the approach then caps the speed."""
    from avnav.core.navigation.zebra_rule_state import ZebraCrossingRuleState

    pipeline = _zebra_pipeline(monkeypatch, ZebraCrossingRuleState())
    decisions = []
    for frame in _frames(4):
        pipeline.process(frame)
        decisions.append(pipeline.last_decision)

    assert decisions[0].reason == "default_cruise"  # one mask is not yet a crossing
    assert decisions[-1].reason == "zebra_crossing_approach"
    assert decisions[-1].target_speed < pipeline.speed_planner.default_cruise

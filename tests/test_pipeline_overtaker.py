"""How the pipeline runs an overtaker: its route, what blocks it, and what it is given."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import (
    EgoMotion,
    LaneResult,
    ObjectClass,
    SafetyLevel,
    SensorFrame,
    TrackedObject,
)
from avnav.core.control.pid_controller import PIDController
from avnav.core.navigation.intersection_navigator import RoutePath, turn_path
from avnav.core.navigation.overtaker import OvertakePlan
from avnav.core.navigation.sign_rule_state import StopDirective, StopPhase

CAMERA = webots_camera_intrinsics()
LANE = LaneResult(
    lateral_offset=0.0,
    heading_error=0.0,
    centreline=[(float(f), 0.0) for f in range(5, 26, 5)],
    confidence=0.9,
    valid=True,
)
OVERTAKE = OvertakePlan(
    shift_start_m=5.0, shift_m=18.0, hold_end_m=35.0, lane_width_m=5.375, tail_m=10.0
).points()
RIGHT_TURN = turn_path(
    "right", straight_m=35.0, left_radius_m=18.8, right_radius_m=8.0, exit_m=15.0
)


class _Quiet:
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


class _Scripted:
    """Active on the ticks in ``active_ticks``, counted from 1, with a fixed route; it
    records what each update was given."""

    def __init__(self, active_ticks, points, turn) -> None:
        self.active_ticks = set(active_ticks)
        self.points, self.turn = tuple(points), turn
        self.ticks = 0
        self.calls = []

    @property
    def active(self) -> bool:
        return self.ticks in self.active_ticks

    def reset(self) -> None:
        self.ticks = 0

    def update(self, **kwargs) -> None:
        self.ticks += 1
        self.calls.append(kwargs)

    def path(self) -> RoutePath:
        if not self.active:
            return RoutePath(valid=False)
        return RoutePath(valid=True, points=self.points, turn=self.turn)


class _Starter:
    """Starts a manoeuvre on its first update that is not blocked; records ``blocked``
    and how often it was reset."""

    def __init__(self) -> None:
        self.active = False
        self.blocked = []
        self.resets = 0

    def reset(self) -> None:
        self.active = False
        self.resets += 1

    def update(self, **kwargs) -> None:
        self.blocked.append(kwargs["blocked"])
        if not kwargs["blocked"]:
            self.active = True

    def path(self) -> RoutePath:
        if not self.active:
            return RoutePath(valid=False)
        return RoutePath(valid=True, points=tuple(OVERTAKE), turn="overtake")


class _StopRule:
    """Returns ``directive`` on every tick; also stands in for a zebra rule."""

    def __init__(self, directive: StopDirective) -> None:
        self.directive = directive

    def reset(self) -> None:
        pass

    def update(self, signs, **kwargs) -> StopDirective:
        return self.directive


class _NoCrossing:
    """Zebra crossings that report none, as when the rule has lost the one it stops for."""

    def reset(self) -> None:
        pass

    def advance(self, motion) -> None:
        pass

    def observe(self, mask, camera, timestamp, since_capture=None) -> None:
        pass

    def crossing(self, timestamp, *, on_route):
        return None


class _LaneMap:
    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def advance(self, motion) -> None:
        pass

    def observe(self, lane, camera) -> None:
        pass

    def path(self):
        return None


class _RouteRecorder(PIDController):
    def __init__(self) -> None:
        super().__init__(wheelbase_m=2.995, max_steering_rad=0.5, camera_forward_m=1.72)
        self.routes = []

    def step(self, lane, decision, speed, path=None, route=None):
        self.routes.append(None if route is None else route.turn)
        return super().step(lane, decision, speed, path=path, route=route)


def _parked(forward_m: float = 20.0) -> TrackedObject:
    """A car in the lane ``forward_m`` ahead of the camera, closing at the ego speed."""
    half = 0.75 * CAMERA.fx / forward_m
    return TrackedObject(
        track_id=7,
        cls=ObjectClass.VEHICLE,
        bbox=(CAMERA.cx - half, 140.0, CAMERA.cx + half, 180.0),
        score=0.9,
        distance_m=forward_m,
        closing_speed_mps=3.0,
        hits=5,
    )


def _run(
    monkeypatch,
    ticks,
    *,
    overtaker,
    navigator=None,
    lane_map=None,
    stop_rule=None,
    zebra_rule=None,
    objects=(),
    before=None,
):
    from avnav.core.pipeline import Pipeline

    controller = _RouteRecorder()
    pipeline = Pipeline(
        detector=_Quiet(),
        sign_recogniser=_Quiet(),
        controller=controller,
        ego_motion=_Motion(),
        navigator=navigator,
        lane_map=lane_map,
        overtaker=overtaker,
        stop_rule=stop_rule,
        zebra_crossings=None if zebra_rule is None else _NoCrossing(),
        zebra_rule=zebra_rule,
        front_bumper_m=None if zebra_rule is None else 3.68,
        perception_period_s=0.0,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", lambda frame: LANE)
    monkeypatch.setattr(pipeline, "_safety_inputs", lambda frame: (list(objects), LANE))
    for i in range(ticks):
        if before is not None:
            before(pipeline, i + 1)
        pipeline.process(
            SensorFrame(
                frame_id=i,
                timestamp=round(0.01 * i, 2),
                rgb=np.zeros((20, 20, 3), dtype=np.uint8),
                speed=3.0,
                camera=CAMERA,
            )
        )
    return pipeline, controller


def test_while_overtaking_the_controller_follows_the_overtakers_path(monkeypatch) -> None:
    """From the tick after it starts: the STOP rule has its say on the tick it starts."""
    overtaker = _Scripted({2, 3, 4}, OVERTAKE, "overtake")

    _, controller = _run(monkeypatch, 5, overtaker=overtaker)

    assert controller.routes == [None, None, "overtake", "overtake", None]


def test_the_safety_check_judges_the_parked_car_by_the_overtakers_path(monkeypatch) -> None:
    """In the lane, a car 8 m ahead slows the ego; beside a path already in the left
    lane there, it does not."""
    early = OvertakePlan(
        shift_start_m=0.0, shift_m=8.0, hold_end_m=20.0, lane_width_m=5.375, tail_m=10.0
    ).points()
    car = (_parked(8.0),)

    stays, _ = _run(monkeypatch, 2, overtaker=_Scripted(set(), early, "overtake"), objects=car)
    overtakes, _ = _run(monkeypatch, 2, overtaker=_Scripted({1, 2}, early, "overtake"), objects=car)

    assert stays.last_perception.safety.level is not SafetyLevel.CLEAR
    assert overtakes.last_perception.safety.level is SafetyLevel.CLEAR


def test_a_crossing_under_way_takes_precedence_and_blocks_the_overtaker(monkeypatch) -> None:
    navigator = _Scripted({1, 2}, RIGHT_TURN, "right")
    overtaker = _Scripted({3, 4}, OVERTAKE, "overtake")  # it starts once the crossing is over

    _, controller = _run(monkeypatch, 4, overtaker=overtaker, navigator=navigator)

    assert controller.routes == ["right", "right", None, "overtake"]
    assert [call["blocked"] for call in overtaker.calls] == [True, True, False, False]


@pytest.mark.parametrize(
    ("before", "why"),
    [
        (
            lambda p, tick: setattr(
                p,
                "last_stop_directive",
                SimpleNamespace(must_stop=False, target_speed_mps=4.0, reason="stop_sign_approach"),
            ),
            "a STOP rule caps the speed",
        ),
        (
            lambda p, tick: setattr(
                p,
                "last_stop_directive",
                SimpleNamespace(must_stop=True, target_speed_mps=None, reason="stop_sign_hold"),
            ),
            "a STOP rule holds the car",
        ),
    ],
)
def test_a_stop_rule_acting_blocks_the_overtaker(monkeypatch, before, why) -> None:
    overtaker = _Scripted(set(), OVERTAKE, "overtake")

    _run(monkeypatch, 1, overtaker=overtaker, before=before)

    assert overtaker.calls[0]["blocked"], why


@pytest.mark.parametrize(
    "directive",
    [
        StopDirective(
            StopPhase.APPROACH, must_stop=False, reason="stop_sign_approach", target_speed_mps=4.0
        ),
        StopDirective(
            StopPhase.HOLD,
            must_stop=True,
            reason="stop_sign_hold",
            hold_remaining_s=2.0,
            target_speed_mps=0.0,
        ),
    ],
    ids=["caps the speed", "holds the car"],
)
def test_a_stop_rule_acting_on_the_tick_the_overtaker_starts_calls_the_start_off(
    monkeypatch, directive
) -> None:
    """The overtaker is asked before the STOP rule runs, so on the rule's first tick it
    still sees no directive and starts; the pipeline then calls the start off."""
    overtaker, lane_map = _Starter(), _LaneMap()

    _, controller = _run(
        monkeypatch, 3, overtaker=overtaker, lane_map=lane_map, stop_rule=_StopRule(directive)
    )

    assert overtaker.blocked == [False, True, True]
    assert overtaker.resets == 1 and not overtaker.active
    assert controller.routes == [None, None, None]  # it never steered on the overtake
    assert lane_map.resets == 0


def test_a_start_goes_ahead_when_the_stop_rule_does_not_act(monkeypatch) -> None:
    overtaker, lane_map = _Starter(), _LaneMap()
    quiet = StopDirective(StopPhase.CRUISE, must_stop=False, reason="no_active_stop_sign")

    _, controller = _run(
        monkeypatch, 3, overtaker=overtaker, lane_map=lane_map, stop_rule=_StopRule(quiet)
    )

    assert overtaker.blocked == [False, False, False]
    assert overtaker.resets == 0 and overtaker.active
    assert controller.routes == [None, "overtake", "overtake"]
    assert lane_map.resets == 1  # once, when the start went ahead


def test_a_zebra_crossing_ahead_blocks_the_overtaker(monkeypatch) -> None:
    overtaker = _Scripted(set(), OVERTAKE, "overtake")

    def zebra_ahead(pipeline, tick):
        monkeypatch.setattr(
            pipeline,
            "_update_zebra_crossings",
            lambda frame, motion: setattr(pipeline, "last_zebra", object()),
        )

    _run(monkeypatch, 1, overtaker=overtaker, before=zebra_ahead)

    assert overtaker.calls[0]["blocked"]


def test_a_map_mismatch_blocks_the_overtaker(monkeypatch) -> None:
    overtaker = _Scripted(set(), OVERTAKE, "overtake")

    _run(
        monkeypatch,
        1,
        overtaker=overtaker,
        before=lambda pipeline, tick: setattr(
            pipeline, "last_map_position", SimpleNamespace(mismatch=True)
        ),
    )

    assert overtaker.calls[0]["blocked"]


@pytest.mark.parametrize(
    "directive",
    [
        StopDirective(
            StopPhase.APPROACH,
            must_stop=True,
            reason="zebra_crossing_tracking_lost",
            target_speed_mps=0.0,
        ),
        StopDirective(
            StopPhase.APPROACH, must_stop=False, reason="zebra_crossing_crawl", target_speed_mps=3.0
        ),
    ],
    ids=["stops the car", "caps the speed"],
)
def test_a_zebra_rule_acting_with_no_crossing_ahead_blocks_the_overtaker(
    monkeypatch, directive
) -> None:
    """A zebra rule that has lost the crossing it committed to still stops the car. With
    no crossing ahead, its directive alone keeps an overtake from starting: the start on
    its first tick is called off, and later ticks are blocked."""
    overtaker, lane_map = _Starter(), _LaneMap()

    pipeline, controller = _run(
        monkeypatch, 3, overtaker=overtaker, lane_map=lane_map, zebra_rule=_StopRule(directive)
    )

    assert pipeline.last_zebra is None
    assert overtaker.blocked == [False, True, True]
    assert overtaker.resets == 1 and not overtaker.active
    assert controller.routes == [None, None, None]  # it never steered on the overtake
    assert lane_map.resets == 0


def test_a_start_goes_ahead_when_the_zebra_rule_does_not_act(monkeypatch) -> None:
    overtaker = _Starter()
    quiet = StopDirective(StopPhase.CRUISE, must_stop=False, reason="no_zebra_crossing")

    _, controller = _run(monkeypatch, 3, overtaker=overtaker, zebra_rule=_StopRule(quiet))

    assert overtaker.blocked == [False, False, False]
    assert overtaker.resets == 0 and overtaker.active
    assert controller.routes == [None, "overtake", "overtake"]


def test_the_overtaker_gets_this_ticks_objects_and_lane_and_the_bumper(monkeypatch) -> None:
    overtaker = _Scripted(set(), OVERTAKE, "overtake")
    car = _parked()

    pipeline, _ = _run(monkeypatch, 2, overtaker=overtaker, objects=(car,))

    first = overtaker.calls[0]
    assert first["objects"] == [car] and first["lane"] is LANE
    assert first["camera"] is CAMERA and first["speed"] == 3.0
    assert first["front_bumper_m"] == pipeline.front_bumper_m
    assert [call["fresh"] for call in overtaker.calls] == [True, True]  # perception_period_s 0


def test_while_overtaking_the_navigator_waits(monkeypatch) -> None:
    navigator = _Scripted(set(), RIGHT_TURN, "right")

    _run(monkeypatch, 4, overtaker=_Scripted({2, 3}, OVERTAKE, "overtake"), navigator=navigator)

    assert navigator.ticks == 2  # ticks 1 and 4 only


def test_the_lane_map_is_cleared_when_a_manoeuvre_starts_and_ends(monkeypatch) -> None:
    lane_map = _LaneMap()

    _run(monkeypatch, 4, overtaker=_Scripted({2, 3}, OVERTAKE, "overtake"), lane_map=lane_map)

    assert lane_map.resets == 2


def test_an_overtaker_needs_ego_motion() -> None:
    from avnav.core.pipeline import Pipeline

    with pytest.raises(ValueError, match="overtaker"):
        Pipeline(
            detector=_Quiet(),
            sign_recogniser=_Quiet(),
            overtaker=_Scripted(set(), OVERTAKE, "overtake"),
        )

"""Depth-based distance estimation and the safety state derived from it."""

from __future__ import annotations

import numpy as np
import pytest

from avnav.core.common import ObjectClass, SafetyLevel, SafetyState, TrackedObject
from avnav.core.perception.distance import (
    MIN_CLOSING_SPEED_MPS,
    assess_safety,
    estimate_distance,
    time_to_collision,
)


def _depth_frame(height: int = 40, width: int = 40, fill: float = 10.0) -> np.ndarray:
    return np.full((height, width), fill, dtype=np.float32)


def test_estimate_distance_returns_the_median_of_valid_samples() -> None:
    """An outlier pixel at the box edge must not drag the estimate off the true range."""
    depth = _depth_frame(fill=8.0)
    depth[0:2, 0:20] = 200.0  # a sliver of background behind the object's silhouette

    distance = estimate_distance((0.0, 0.0, 20.0, 20.0), depth)

    assert distance == 8.0


def test_estimate_distance_returns_none_with_too_few_valid_samples() -> None:
    """A box that is almost entirely invalid depth is not a measurement, just noise."""
    depth = np.full((40, 40), np.nan, dtype=np.float32)
    depth[0, 0:5] = 5.0  # five stray valid pixels, below the minimum

    assert estimate_distance((0.0, 0.0, 20.0, 20.0), depth) is None


def test_estimate_distance_returns_none_when_everything_is_invalid() -> None:
    """Every sample marked unusable (Webots reports ``inf``, converted to NaN) means no reading."""
    depth = np.full((40, 40), np.nan, dtype=np.float32)
    assert estimate_distance((0.0, 0.0, 20.0, 20.0), depth) is None


def test_estimate_distance_clips_a_box_that_spills_outside_the_frame() -> None:
    """A box near the image edge must not index past the array bounds."""
    depth = _depth_frame(height=40, width=40, fill=6.0)

    distance = estimate_distance((30.0, 30.0, 60.0, 60.0), depth)

    assert distance == 6.0


def test_estimate_distance_returns_none_for_a_box_entirely_outside_the_frame() -> None:
    """A box that clips to an empty region has no pixels to sample at all."""
    depth = _depth_frame()
    assert estimate_distance((100.0, 100.0, 120.0, 120.0), depth) is None


def _vehicle(
    track_id: int,
    distance_m: float | None,
    *,
    time_since_update: int = 0,
    closing_speed_mps: float | None = None,
    ttc_s: float | None = None,
    hits: int = 0,
) -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        cls=ObjectClass.VEHICLE,
        bbox=(0.0, 0.0, 10.0, 10.0),
        score=0.9,
        distance_m=distance_m,
        ttc_s=ttc_s,
        closing_speed_mps=closing_speed_mps,
        hits=hits,
        time_since_update=time_since_update,
    )


def test_assess_safety_defaults_to_clear_with_no_objects() -> None:
    """Nothing detected means nothing to react to."""
    state = assess_safety([], speed=5.0)
    assert state.level is SafetyLevel.CLEAR
    assert state.trigger_id is None


def test_assess_safety_defaults_to_clear_when_nothing_has_a_measured_distance() -> None:
    """Unmeasured is not the same as clear, but it is the only signal this function has.

    Documented as a real limitation in the docstring rather than silently guessed.
    """
    objects = [_vehicle(1, distance_m=None)]
    state = assess_safety(objects, speed=5.0)
    assert state.level is SafetyLevel.CLEAR
    assert state.trigger_id is None


def test_assess_safety_stops_for_a_very_close_object() -> None:
    """A vehicle within the stop distance must trigger STOP regardless of speed."""
    objects = [_vehicle(1, distance_m=3.0)]
    state = assess_safety(objects, speed=5.0)
    assert state.level is SafetyLevel.STOP
    assert state.trigger_id == 1
    assert state.trigger_distance == 3.0


def test_assess_safety_stops_for_a_short_time_to_collision_even_if_far() -> None:
    """Closing fast on a distant object is as dangerous as sitting close to a slow one."""
    objects = [_vehicle(1, distance_m=14.0)]
    state = assess_safety(objects, speed=10.0)  # ttc = 1.4s, below the stop threshold
    assert state.level is SafetyLevel.STOP


def test_assess_safety_slows_down_for_a_mid_range_object() -> None:
    """Between the stop and slow-down bands, the response is a slow-down, not a stop."""
    objects = [_vehicle(1, distance_m=10.0)]
    state = assess_safety(objects, speed=1.0)  # far enough, and ttc = 10s
    assert state.level is SafetyLevel.SLOW_DOWN


def test_assess_safety_is_clear_for_a_distant_object() -> None:
    """Nothing in the near or mid-range bands leaves the state permissive."""
    objects = [_vehicle(1, distance_m=30.0)]
    state = assess_safety(objects, speed=1.0)
    assert state.level is SafetyLevel.CLEAR


def test_assess_safety_picks_the_nearest_of_several_objects() -> None:
    """The trigger must be the closest hazard, not merely the first in the list."""
    objects = [
        _vehicle(1, distance_m=20.0),
        _vehicle(2, distance_m=4.0),
        _vehicle(3, distance_m=12.0),
    ]
    state = assess_safety(objects, speed=1.0)
    assert state.trigger_id == 2
    assert state.trigger_distance == 4.0


def test_assess_safety_ignores_objects_with_no_measured_distance() -> None:
    """An object detected but not ranged must not be picked as the nearest hazard."""
    objects = [_vehicle(1, distance_m=None), _vehicle(2, distance_m=8.0)]
    state = assess_safety(objects, speed=1.0)
    assert state.trigger_id == 2


def test_assess_safety_does_not_let_a_nan_distance_hide_a_real_hazard() -> None:
    """A NaN reading must not win ``min()`` and mask a genuine close hazard as CLEAR.

    Regression test for a reported bug: ``min(key=lambda o: o.distance_m)`` treats NaN
    as incomparable rather than large, so with a NaN object first in the list every
    ``x < nan`` comparison is False and the NaN object never loses the "nearest" slot,
    even to a real object well inside the stop distance. Reported and reproduced with
    exactly this ``[NaN, 3.0]`` case (credit: Qihao Wang), which used to return CLEAR
    with the NaN object selected as the trigger.
    """
    objects = [_vehicle(1, distance_m=float("nan")), _vehicle(2, distance_m=3.0)]
    state = assess_safety(objects, speed=1.0)
    assert state.level is SafetyLevel.STOP
    assert state.trigger_id == 2
    assert state.trigger_distance == 3.0


def test_assess_safety_ignores_an_infinite_distance_reading() -> None:
    """Infinity is not a distance a real sensor reports; treat it like a missing one."""
    objects = [_vehicle(1, distance_m=float("inf")), _vehicle(2, distance_m=8.0)]
    state = assess_safety(objects, speed=1.0)
    assert state.trigger_id == 2


def test_assess_safety_ignores_a_negative_distance_reading() -> None:
    """Nothing is behind a forward-facing camera; a negative reading is corrupt, not near."""
    objects = [_vehicle(1, distance_m=-1.0), _vehicle(2, distance_m=8.0)]
    state = assess_safety(objects, speed=1.0)
    assert state.trigger_id == 2


def test_assess_safety_sets_time_to_collision_from_ego_speed() -> None:
    """ttc_s is derived here, since the object list carries no per-object velocity."""
    obj = _vehicle(1, distance_m=20.0)
    assess_safety([obj], speed=4.0)
    assert obj.ttc_s == 5.0


def test_assess_safety_leaves_time_to_collision_unset_at_zero_speed() -> None:
    """A stationary ego has no closing speed, so ttc_s stays undefined rather than zero."""
    obj = _vehicle(1, distance_m=20.0)
    assess_safety([obj], speed=0.0)
    assert obj.ttc_s is None


def test_assess_safety_still_stops_on_distance_alone_at_zero_speed() -> None:
    """A stopped ego facing a close obstacle is still a stop, ttc or not."""
    obj = _vehicle(1, distance_m=2.0)
    state = assess_safety([obj], speed=0.0)
    assert state.level is SafetyLevel.STOP


def test_assess_safety_keeps_slow_down_when_the_lead_vehicle_is_missed_for_one_frame() -> None:
    """A coasting track with a predicted distance must not turn a slow-down into CLEAR."""
    measured = _vehicle(1, 12.0, closing_speed_mps=0.5, ttc_s=24.0, hits=8)
    coasting = _vehicle(1, 11.8, time_since_update=1, closing_speed_mps=0.5, ttc_s=23.6, hits=8)

    assert assess_safety([measured], speed=5.0).level is SafetyLevel.SLOW_DOWN
    state = assess_safety([coasting], speed=5.0)

    assert state.level is SafetyLevel.SLOW_DOWN
    assert state.trigger_id == 1


def test_assess_safety_uses_a_coasting_prediction_up_to_the_limit() -> None:
    obj = _vehicle(1, 3.0, time_since_update=2, closing_speed_mps=1.0, ttc_s=3.0)
    assert assess_safety([obj], speed=5.0).level is SafetyLevel.STOP


def test_assess_safety_ignores_a_track_coasting_for_too_long() -> None:
    obj = _vehicle(1, 3.0, time_since_update=3, closing_speed_mps=1.0, ttc_s=3.0)
    state = assess_safety([obj], speed=5.0)
    assert state == SafetyState()


def test_assess_safety_ignores_a_stale_track_but_keeps_a_fresh_one() -> None:
    stale = _vehicle(1, 3.0, time_since_update=3, closing_speed_mps=1.0)
    fresh = _vehicle(2, 12.0, closing_speed_mps=0.5, ttc_s=24.0)

    state = assess_safety([stale, fresh], speed=5.0)

    assert state.level is SafetyLevel.SLOW_DOWN
    assert state.trigger_id == 2


def test_assess_safety_recomputes_a_stale_time_to_collision_from_current_distance() -> None:
    """The ttc_s passed in is ignored; TTC always matches the distance passed in."""
    obj = _vehicle(1, 20.0, closing_speed_mps=10.0, ttc_s=99.0)

    state = assess_safety([obj], speed=4.0)  # distance / ego speed would be 5.0 s

    assert obj.ttc_s == 2.0
    assert state.level is SafetyLevel.SLOW_DOWN  # 2.0 s is below the 3.0 s slow-down limit


def test_assess_safety_stops_when_a_stale_time_to_collision_hides_a_short_one() -> None:
    """A TTC computed earlier at a longer range must not mask a now-short TTC."""
    obj = _vehicle(1, 5.4, closing_speed_mps=4.0, ttc_s=1.75)  # 5.4 / 4.0 = 1.35 s

    state = assess_safety([obj], speed=4.0)

    assert obj.ttc_s == pytest.approx(1.35)
    assert state.level is SafetyLevel.STOP


def test_assess_safety_does_not_treat_a_receding_target_as_stationary() -> None:
    """ttc_s None with a known closing speed means the gap is opening: no collision time."""
    obj = _vehicle(1, 20.0, closing_speed_mps=-1.0, ttc_s=None)

    state = assess_safety([obj], speed=10.0)  # a stationary target would give ttc 2.0 s

    assert obj.ttc_s is None
    assert state.level is SafetyLevel.CLEAR


def test_assess_safety_falls_back_to_ego_speed_when_closing_speed_is_unknown() -> None:
    obj = _vehicle(1, 20.0, closing_speed_mps=None, ttc_s=99.0)

    state = assess_safety([obj], speed=10.0)

    assert obj.ttc_s == 2.0
    assert state.level is SafetyLevel.SLOW_DOWN


def test_assess_safety_uses_tentative_tracks() -> None:
    obj = _vehicle(1, 4.0, hits=1)
    assert assess_safety([obj], speed=1.0).level is SafetyLevel.STOP


@pytest.mark.parametrize(
    ("distance", "closing", "expected"),
    [
        (20.0, 2.0, 10.0),
        (20.0, -1.0, None),
        (20.0, 0.01, None),
        (None, 2.0, None),
        (None, None, None),
    ],
)
def test_time_to_collision_only_when_closing(distance, closing, expected) -> None:
    assert time_to_collision(distance, closing, MIN_CLOSING_SPEED_MPS) == expected

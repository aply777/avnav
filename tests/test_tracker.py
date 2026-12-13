"""SORT tracking and closing-speed TTC, tested on synthetic data without Webots."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from avnav.core.common import ObjectClass, SafetyLevel, TrackedObject
from avnav.core.perception.detector import update_tracks
from avnav.core.perception.distance import assess_safety
from avnav.core.perception.tracker import (
    _DEPTH_MEASUREMENT_SD_M,
    CLOSING_SPEED_WARMUP_UPDATES,
    FALLBACK_EGO_SPEED_MPS,
    JUMP_NOISE_SDS,
    MAX_TARGET_SPEED_MPS,
    ClosingSpeedFilter,
    OcclusionTracker,
    SortTracker,
    assign_pairs,
)


def det(bbox, cls=ObjectClass.VEHICLE, score=0.9) -> TrackedObject:
    return TrackedObject(track_id=-1, cls=cls, bbox=bbox, score=score)


def box_at(cx: float, cy: float, w: float = 20.0, h: float = 20.0):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def flat_depth(value: float, shape=(120, 160)) -> np.ndarray:
    return np.full(shape, value, dtype=np.float32)


def test_constant_velocity_target_keeps_one_id() -> None:
    tracker = SortTracker(max_age=5, n_init=1)
    ids = set()
    for k in range(20):
        out = tracker.update([det(box_at(20 + 3 * k, 60))], flat_depth(10.0), t=k * 0.1)
        ids.update(obj.track_id for obj in out)

    assert len(ids) == 1


def test_gap_within_max_age_keeps_the_id() -> None:
    tracker = SortTracker(max_age=3, n_init=1)
    first = tracker.update([det(box_at(20, 60))], None, t=0.0)
    track_id = first[0].track_id
    for k in range(1, 4):
        tracker.update([det(box_at(20 + 3 * k, 60))], None, t=k * 0.1)
    for k in range(4, 7):
        tracker.update([], None, t=k * 0.1)

    out = tracker.update([det(box_at(20 + 3 * 7, 60))], None, t=0.7)

    assert [obj.track_id for obj in out] == [track_id]


def test_gap_longer_than_max_age_takes_a_new_id() -> None:
    tracker = SortTracker(max_age=3, n_init=1)
    first = tracker.update([det(box_at(60, 60))], None, t=0.0)
    for k in range(1, 5):
        tracker.update([], None, t=k * 0.1)

    out = tracker.update([det(box_at(60, 60))], None, t=0.5)

    assert out[0].track_id != first[0].track_id


def test_id_is_never_reused_after_its_track_is_deleted() -> None:
    tracker = SortTracker(max_age=1, n_init=1)
    first = tracker.update([det(box_at(60, 60))], None, t=0.0)[0].track_id
    tracker.update([], None, t=0.1)
    tracker.update([], None, t=0.2)

    later = tracker.update([det(box_at(60, 60))], None, t=0.3)[0].track_id

    assert later > first


def test_crossing_targets_keep_their_identities() -> None:
    """Two targets pass through each other; the taller box must keep its identity."""
    tracker = SortTracker(max_age=5, n_init=1)
    tall_id = short_id = None
    for k in range(21):
        left_to_right = box_at(20 + 4 * k, 60, h=20.0)
        right_to_left = box_at(100 - 4 * k, 60, h=30.0)
        out = tracker.update([det(left_to_right), det(right_to_left)], None, t=k * 0.1)
        if k == 0:
            short_id = next(o.track_id for o in out if o.bbox[3] - o.bbox[1] < 25)
            tall_id = next(o.track_id for o in out if o.bbox[3] - o.bbox[1] > 25)
    final = {round(o.bbox[3] - o.bbox[1]): o.track_id for o in out}

    assert final[20] == short_id
    assert final[30] == tall_id


def test_different_classes_never_match() -> None:
    tracker = SortTracker(max_age=5, n_init=1)
    vehicle = tracker.update([det(box_at(60, 60), cls=ObjectClass.VEHICLE)], None, t=0.0)
    pedestrian = tracker.update([det(box_at(60, 60), cls=ObjectClass.PEDESTRIAN)], None, t=0.1)

    assert pedestrian[-1].track_id != vehicle[0].track_id


def test_hungarian_keeps_both_tracks_where_greedy_loses_one() -> None:
    """Greedy best-IoU-first gives track A the shared detection and drops track B."""
    a_box = (1.0, 0.0, 11.0, 10.0)
    b_box = (-2.0, 0.0, 8.0, 10.0)
    d1_box = (0.0, 0.0, 10.0, 10.0)
    d2_box = (6.0, 0.0, 16.0, 10.0)
    previous = [
        TrackedObject(track_id=0, cls=ObjectClass.VEHICLE, bbox=a_box, score=0.9),
        TrackedObject(track_id=1, cls=ObjectClass.VEHICLE, bbox=b_box, score=0.9),
    ]
    greedy, _ = update_tracks(
        [(d1_box, 0.9, ObjectClass.VEHICLE), (d2_box, 0.8, ObjectClass.VEHICLE)],
        previous,
        iou_threshold=0.3,
        next_id=2,
    )
    assert 1 not in {obj.track_id for obj in greedy}

    tracker = SortTracker(max_age=5, n_init=1, iou_gate=0.3)
    tracker.update([det(a_box), det(b_box)], None, t=0.0)
    out = tracker.update([det(d1_box), det(d2_box)], None, t=0.1)

    assert {obj.track_id for obj in out} == {0, 1}


def test_hungarian_matches_brute_force_optimum() -> None:
    rng = np.random.default_rng(7)
    for _ in range(50):
        cost = rng.uniform(0.0, 1.0, size=(3, 5))
        pairs = assign_pairs(cost)
        best = min(
            sum(cost[row, col] for row, col in enumerate(perm))
            for perm in itertools.permutations(range(5), 3)
        )

        assert sum(cost[row, col] for row, col in pairs) == pytest.approx(best)


def test_closing_speed_converges_to_the_true_rate_with_correct_sign() -> None:
    tracker = SortTracker(max_age=5, n_init=1)
    out = []
    for k in range(40):
        distance = 30.0 - 2.0 * (k * 0.1)
        out = tracker.update([det(box_at(60, 60))], flat_depth(distance), t=k * 0.1)

    assert out[0].closing_speed_mps == pytest.approx(2.0, abs=0.05)


def test_receding_target_has_negative_closing_speed_and_no_ttc() -> None:
    tracker = SortTracker(max_age=5, n_init=1)
    out = []
    for k in range(30):
        distance = 10.0 + 1.5 * (k * 0.1)
        out = tracker.update([det(box_at(60, 60))], flat_depth(distance), t=k * 0.1)

    assert out[0].closing_speed_mps < 0.0
    assert out[0].ttc_s is None


def test_missing_and_nan_depth_is_a_predict_only_step() -> None:
    tracker = SortTracker(max_age=5, n_init=1)
    for k in range(20):
        distance = 30.0 - 2.0 * (k * 0.1)
        tracker.update([det(box_at(60, 60))], flat_depth(distance), t=k * 0.1)

    gap = []
    for k in range(20, 25):
        depth = flat_depth(math.nan) if k < 23 else None
        gap.append(tracker.update([det(box_at(60, 60))], depth, t=k * 0.1)[0])
    resumed = tracker.update([det(box_at(60, 60))], flat_depth(30.0 - 2.0 * 2.5), t=2.5)[0]

    for obj in gap:
        assert obj.distance_m is None
        assert obj.ttc_s is None
        assert obj.closing_speed_mps is not None
        assert obj.closing_speed_mps == pytest.approx(2.0, abs=0.15)
    assert resumed.closing_speed_mps == pytest.approx(2.0, abs=0.1)


def _approaching_track(tracker: SortTracker, frames: int = 10) -> None:
    for k in range(frames):
        tracker.update([det(box_at(60, 60))], flat_depth(20.0 - 0.2 * k), t=k * 0.1)


def test_coasting_track_reports_predicted_distance_and_misses() -> None:
    tracker = SortTracker(max_age=3, n_init=1)
    _approaching_track(tracker)  # 20.0 -> 18.2 m, closing 2 m/s, last t = 0.9

    first = tracker.update([], flat_depth(5.0), t=1.0)
    second = tracker.update([], flat_depth(5.0), t=1.1)

    assert len(first) == 1
    assert first[0].time_since_update == 1
    assert first[0].distance_m == pytest.approx(18.0, abs=0.3)
    assert first[0].closing_speed_mps == pytest.approx(2.0, abs=0.15)
    assert first[0].ttc_s == pytest.approx(first[0].distance_m / first[0].closing_speed_mps)
    assert second[0].time_since_update == 2
    assert second[0].distance_m < first[0].distance_m
    assert second[0].age == 0


@pytest.mark.parametrize("misses", [1, 2])
def test_a_coasting_prediction_past_the_camera_is_reported_at_zero(misses: int) -> None:
    """A car closing at 40 m/s from 2 m away is predicted 2 m behind the camera 0.1 s later.

    ``assess_safety`` drops a negative distance as invalid, so reporting it would read CLEAR
    for the car that has reached us.
    """
    tracker = SortTracker(max_age=3, n_init=1)
    for k in range(10):  # 38 m down to 2 m, 4 m per 0.1 s
        tracker.update([det(box_at(60, 60))], flat_depth(38.0 - 4.0 * k), t=k * 0.1)

    for miss in range(1, misses + 1):
        out = tracker.update([], None, t=0.9 + 0.1 * miss)

    assert tracker._tracks[0].depth.distance_m < 0.0  # the filter itself is left alone
    assert out[0].time_since_update == misses
    assert out[0].distance_m == 0.0
    assert out[0].ttc_s == 0.0
    assert assess_safety(out, 8.0).level is SafetyLevel.STOP


def test_rematched_track_resets_time_since_update() -> None:
    tracker = SortTracker(max_age=3, n_init=1)
    _approaching_track(tracker)
    tracker.update([], None, t=1.0)

    out = tracker.update([det(box_at(60, 60))], flat_depth(17.8), t=1.1)

    assert out[0].time_since_update == 0
    assert out[0].distance_m == pytest.approx(17.8, abs=0.1)


def test_coasting_track_is_deleted_after_max_age() -> None:
    tracker = SortTracker(max_age=2, n_init=1)
    _approaching_track(tracker)

    counts = [len(tracker.update([], None, t=1.0 + 0.1 * k)) for k in range(4)]

    assert counts == [1, 1, 0, 0]


def test_measured_track_has_zero_time_since_update() -> None:
    tracker = SortTracker(max_age=3, n_init=1)
    out = tracker.update([det(box_at(60, 60))], flat_depth(20.0), t=0.0)

    assert out[0].time_since_update == 0


def test_predict_reports_no_distance_for_coasting_track() -> None:
    tracker = SortTracker(max_age=3, n_init=1)
    _approaching_track(tracker)
    tracker.update([], None, t=1.0)

    out = tracker.predict(t=1.05)

    assert out[0].distance_m is None
    assert out[0].ttc_s is None


def test_predict_advances_boxes_without_a_detection() -> None:
    tracker = SortTracker(max_age=5, n_init=1)
    for k in range(10):
        tracker.update([det(box_at(20 + 3 * k, 60))], None, t=k * 0.1)

    predicted = []
    for k in range(10, 13):
        predicted = tracker.predict(t=k * 0.1)
    centre_x = (predicted[0].bbox[0] + predicted[0].bbox[2]) / 2

    assert centre_x == pytest.approx(20 + 3 * 12, abs=3.0)


def test_predict_only_steps_do_not_count_as_misses() -> None:
    tracker = SortTracker(max_age=1, n_init=1)
    tracker.update([det(box_at(60, 60))], None, t=0.0)
    for k in range(1, 6):
        tracker.predict(t=k * 0.1)

    out = tracker.update([det(box_at(60, 60))], None, t=0.6)

    assert len(out) == 1


def test_update_returns_tentative_track_with_measured_distance() -> None:
    tracker = SortTracker(max_age=5, n_init=3)

    out = [tracker.update([det(box_at(60, 60))], flat_depth(20.0), t=k * 0.1) for k in range(3)]

    assert [o[0].hits for o in out] == [1, 2, 3]
    assert all(o[0].distance_m == pytest.approx(20.0, abs=0.1) for o in out)
    assert all(o[0].track_id == out[0][0].track_id for o in out)


def test_tentative_track_without_measured_distance_is_not_returned() -> None:
    tracker = SortTracker(max_age=5, n_init=3)

    assert tracker.update([det(box_at(60, 60))], None, t=0.0) == []


def test_tentative_track_that_misses_is_deleted_not_coasted() -> None:
    tracker = SortTracker(max_age=5, n_init=3)
    tracker.update([det(box_at(60, 60))], flat_depth(20.0), t=0.0)

    assert tracker.update([], flat_depth(20.0), t=0.1) == []
    out = tracker.update([det(box_at(60, 60))], flat_depth(20.0), t=0.2)

    assert out[0].hits == 1


def test_predict_still_reports_confirmed_tracks_only() -> None:
    tracker = SortTracker(max_age=5, n_init=3)
    tracker.update([det(box_at(60, 60))], flat_depth(20.0), t=0.0)

    assert tracker.predict(t=0.05) == []


def test_closing_speed_filter_beats_two_point_differences() -> None:
    rng = np.random.default_rng(11)
    dt = 0.1
    truth = 2.0
    filt = ClosingSpeedFilter()
    filter_errors, diff_errors = [], []
    previous = None
    for k in range(200):
        true_depth = 30.0 - truth * k * dt
        measured = true_depth + rng.normal(0.0, 0.1)
        filt.predict(dt)
        filt.correct(measured)
        if previous is not None and k >= 20:
            diff_errors.append((measured - previous) / dt - (-truth))
            filter_errors.append(filt.closing_speed - truth)
        previous = measured

    rms = lambda values: math.sqrt(sum(v * v for v in values) / len(values))  # noqa: E731

    assert rms(filter_errors) < 0.5 * rms(diff_errors)


def _steady_filter(dt: float, depth: float = 30.0, updates: int = 5) -> ClosingSpeedFilter:
    filt = ClosingSpeedFilter()
    for _ in range(updates):
        filt.predict(dt)
        filt.correct(depth)
    return filt


def test_closing_speed_is_withheld_until_three_consecutive_updates() -> None:
    filt = ClosingSpeedFilter()
    reported = []
    for k in range(CLOSING_SPEED_WARMUP_UPDATES + 2):
        filt.predict(0.1)
        filt.correct(30.0 - 0.2 * k)
        reported.append(filt.closing_speed is not None)

    expected = [False] * (CLOSING_SPEED_WARMUP_UPDATES - 1) + [True] * 3
    assert reported == expected


def test_predict_only_steps_do_not_count_towards_the_warm_up() -> None:
    filt = ClosingSpeedFilter()
    for k in range(CLOSING_SPEED_WARMUP_UPDATES - 1):
        filt.predict(0.1)
        filt.correct(30.0 - 0.2 * k)
    for _ in range(5):
        filt.predict(0.1)
        filt.correct(None)

    assert filt.closing_speed is None


@pytest.mark.parametrize("restarts", [False, True])
@pytest.mark.parametrize(
    ("ego_speed", "assumed_speed"),
    [(0.0, 0.0), (4.0, 4.0), (None, FALLBACK_EGO_SPEED_MPS), (math.nan, FALLBACK_EGO_SPEED_MPS)],
)
def test_a_depth_jump_beyond_what_a_vehicle_could_move_restarts_the_filter(
    ego_speed: float | None, assumed_speed: float, restarts: bool
) -> None:
    """Without an ego speed the limit uses the fallback, so the jump protection is never off."""
    dt = 0.2
    limit = (assumed_speed + MAX_TARGET_SPEED_MPS) * dt + JUMP_NOISE_SDS * _DEPTH_MEASUREMENT_SD_M
    jump = limit + 0.5 if restarts else limit - 0.5
    filt = _steady_filter(dt)

    filt.predict(dt)
    filt.correct(30.0 - jump, ego_speed_mps=ego_speed)

    if restarts:
        assert filt.distance_m == pytest.approx(30.0 - jump)  # the new measurement, not a blend
        assert filt.closing_speed is None
    else:
        assert filt.distance_m > 30.0 - jump + 0.1  # fused with the history
        assert filt.closing_speed is not None


def test_the_depth_jump_limit_grows_with_the_time_since_the_last_measurement() -> None:
    filt = _steady_filter(0.2)
    for _ in range(10):  # a second without a measurement
        filt.predict(0.1)
        filt.correct(None)

    filt.correct(30.0 - 10.0, ego_speed_mps=4.0)  # 10 m in 1 s is well within (4 + 20) m/s

    assert filt.distance_m > 30.0 - 10.0 + 0.1
    assert filt.closing_speed is not None


def test_a_restart_begins_the_warm_up_again() -> None:
    dt = 0.2
    filt = _steady_filter(dt)
    filt.predict(dt)
    filt.correct(10.0, ego_speed_mps=4.0)  # a 20 m jump restarts the filter on 10 m
    assert filt.closing_speed is None
    for _ in range(CLOSING_SPEED_WARMUP_UPDATES - 2):
        filt.predict(dt)
        filt.correct(10.0, ego_speed_mps=4.0)
        assert filt.closing_speed is None

    filt.predict(dt)
    filt.correct(10.0, ego_speed_mps=4.0)  # the third update since the restart

    assert filt.closing_speed is not None


@pytest.mark.parametrize("ego_speed", [4.0, None])
def test_a_bad_first_depth_measurement_does_not_stop_the_car(ego_speed: float | None) -> None:
    """The right-bend failure: a 28.2 m first reading, then the same stationary car at 16.5 m.

    The ego drives at 4 m/s and the car is not closing at all. Read as a closing speed, the
    28.2 -> 16.5 m step was 58 m/s over 0.2 s, and the filter still showed 15 m/s when the
    track was confirmed, which read as STOP.
    """
    depths = [28.2, 16.5, 19.2, 20.0, 20.1]
    tracker = SortTracker(max_age=5, n_init=3)
    track_ids = set()
    for k, depth in enumerate(depths):
        out = tracker.update(
            [det(box_at(60, 60))], flat_depth(depth), t=k * 0.2, ego_speed_mps=ego_speed
        )
        track_ids.add(out[0].track_id)
        if k < CLOSING_SPEED_WARMUP_UPDATES:  # 28.2, the restart on 16.5, then 19.2: under three
            assert out[0].closing_speed_mps is None
        assert assess_safety(out, 4.0).level is not SafetyLevel.STOP

    assert len(track_ids) == 1


def test_a_reading_inside_the_jump_limit_does_not_report_a_large_closing_speed() -> None:
    """Pins the warm-up count: 15.0 m after 20.0 m, then the true 4 m/s approach.

    The ego drives at 4 m/s and dt is 0.2 s, so the jump limit is 5.3 m and 15.0 m, 5.0 m
    from the prediction (4.2 m nearer than the true 19.2 m), does not restart the filter. A
    warm-up of two updates would report it at once, about +24.9 m/s and a TTC of 0.6 s. The
    next true reading, 18.4 m, is 8 m from the prediction and restarts the filter, and the
    speed is reported again only after the warm-up on the true depths.
    """
    depths = [20.0, 15.0] + [20.0 - 0.8 * k for k in range(2, 12)]
    tracker = SortTracker(max_age=5, n_init=3)
    closing = []
    for k, depth in enumerate(depths):
        out = tracker.update([det(box_at(60, 60))], flat_depth(depth), t=k * 0.2, ego_speed_mps=4.0)
        closing.append(out[0].closing_speed_mps)

    withheld = CLOSING_SPEED_WARMUP_UPDATES + 1  # 20.0, 15.0, then the restart on 18.4 and two more
    assert closing[:withheld] == [None] * withheld
    assert closing[withheld] == pytest.approx(4.0, abs=0.1)
    assert closing[-1] == pytest.approx(4.0, abs=0.1)


def test_the_tracker_gives_the_filter_the_ego_speed_for_its_jump_limit() -> None:
    """At rest the limit is 4.5 m for 0.2 s, so 6 m nearer restarts the filter; the fallback
    speed would allow 7.5 m and fuse it, reporting about +11.8 m/s."""
    tracker = SortTracker(max_age=5, n_init=3)
    for k in range(3):
        steady = tracker.update(
            [det(box_at(60, 60))], flat_depth(20.0), t=k * 0.2, ego_speed_mps=0.0
        )
    assert steady[0].closing_speed_mps is not None

    out = tracker.update([det(box_at(60, 60))], flat_depth(14.0), t=0.6, ego_speed_mps=0.0)

    assert out[0].distance_m == pytest.approx(14.0, abs=0.01)  # the new reading, not a blend
    assert out[0].closing_speed_mps is None


@pytest.mark.parametrize("ego_speed", [4.0, None])
def test_a_steady_approach_reports_its_closing_speed_once_warmed_up(
    ego_speed: float | None,
) -> None:
    tracker = SortTracker(max_age=5, n_init=3)
    closing = []
    for k in range(20):
        out = tracker.update(
            [det(box_at(60, 60))],
            flat_depth(30.0 - 2.0 * 0.2 * k),  # 2 m/s towards the camera
            t=k * 0.2,
            ego_speed_mps=ego_speed,
        )
        closing.append(out[0].closing_speed_mps)

    warm_up = CLOSING_SPEED_WARMUP_UPDATES - 1
    assert closing[:warm_up] == [None] * warm_up
    assert closing[warm_up] is not None
    assert closing[-1] == pytest.approx(2.0, abs=0.1)


def test_reset_forgets_every_track_and_restarts_ids() -> None:
    tracker = SortTracker(max_age=5, n_init=1)
    tracker.update([det(box_at(60, 60))], None, t=0.0)
    tracker.update([det(box_at(60, 60))], None, t=0.1)

    tracker.reset()

    assert tracker.predict(0.2) == []
    out = tracker.update([det(box_at(60, 60))], None, t=0.2)
    assert [obj.track_id for obj in out] == [0]
    assert out[0].hits == 1


def test_clock_going_backwards_is_a_simulation_reset() -> None:
    """A track from t=30 s must not be continued by a detection at t=1 s of a new run."""
    tracker = SortTracker(max_age=5, n_init=1)
    old = tracker.update([det(box_at(60, 60))], flat_depth(10.0), t=30.0)[0]

    out = tracker.update([det(box_at(60, 60))], flat_depth(10.0), t=1.0)

    assert out[0].hits == 1
    assert out[0].track_id == 0
    assert old.track_id == 0
    assert out[0].closing_speed_mps is None


def test_clock_going_backwards_in_predict_drops_the_old_run() -> None:
    tracker = SortTracker(max_age=5, n_init=1)
    tracker.update([det(box_at(60, 60))], None, t=30.0)

    assert tracker.predict(1.0) == []
    out = tracker.update([det(box_at(60, 60))], None, t=1.1)
    assert out[0].hits == 1


def test_repeated_timestamp_is_not_a_reset() -> None:
    tracker = SortTracker(max_age=5, n_init=1)
    tracker.update([det(box_at(60, 60))], None, t=1.0)

    out = tracker.update([det(box_at(60, 60))], None, t=1.0)

    assert out[0].hits == 2


@pytest.mark.parametrize("bad", [math.nan, math.inf, 0.0, -1.0])
def test_min_closing_speed_must_be_finite_and_positive(bad: float) -> None:
    with pytest.raises(ValueError, match="min_closing_speed_mps"):
        SortTracker(min_closing_speed_mps=bad)


@pytest.mark.parametrize("kwargs", [{"max_age": 2.0}, {"n_init": True}, {"max_age": False}])
def test_max_age_and_n_init_must_be_plain_ints(kwargs: dict) -> None:
    with pytest.raises(TypeError):
        SortTracker(**kwargs)


def test_bytetrack_weak_box_never_starts_a_track() -> None:
    tracker = SortTracker(n_init=1, high_score=0.5)

    assert tracker.update([det(box_at(60, 60), score=0.3)], None, t=0.0) == []


def test_bytetrack_weak_box_continues_a_track() -> None:
    tracker = SortTracker(n_init=1, high_score=0.5)
    first = tracker.update([det(box_at(60, 60), score=0.9)], None, t=0.0)

    out = tracker.update([det(box_at(62, 60), score=0.3)], None, t=0.1)

    assert [(obj.track_id, obj.hits) for obj in out] == [(first[0].track_id, 2)]


def test_bytetrack_matches_a_strong_box_before_a_weak_one() -> None:
    tracker = SortTracker(n_init=1, high_score=0.5)
    first = tracker.update([det(box_at(60, 60), score=0.9)], None, t=0.0)

    weak, strong = det(box_at(60, 60), score=0.3), det(box_at(64, 60), score=0.9)
    out = tracker.update([weak, strong], None, t=0.1)

    assert [obj.track_id for obj in out] == [first[0].track_id]
    assert out[0].score == 0.9


def ped(cx: float, score: float = 0.9) -> TrackedObject:
    # 70 px tall: 40 px a metre for a 1.75 m pedestrian.
    return det(box_at(cx, 120, w=24.0, h=70.0), cls=ObjectClass.PEDESTRIAN, score=score)


def _hidden_pedestrian_ids(
    reappear_cx: float, tracker_class: type[SortTracker] = SortTracker, **tracker_args
) -> tuple[int, int]:
    """Walk right at 2 px a frame, vanish for 4 frames, then reappear at ``reappear_cx``."""
    tracker = tracker_class(n_init=1, **tracker_args)
    for k in range(5):
        before = tracker.update([ped(200 + 2 * k)], None, t=k * 0.1)
    for k in range(5, 9):
        tracker.update([], None, t=k * 0.1)
    after = tracker.update([ped(reappear_cx)], None, t=0.9)
    seen = [obj for obj in after if obj.time_since_update == 0]
    return before[0].track_id, seen[0].track_id


def test_without_recovery_a_shifted_reappearance_takes_a_new_id() -> None:
    # Last seen at 208 px; the prediction runs on to 218, and the box is back at 173.
    before, after = _hidden_pedestrian_ids(173)

    assert after != before


def test_recovery_keeps_a_pedestrian_id_across_a_shifted_reappearance() -> None:
    # 35 px from where it was last seen, within 2 m/s * 0.5 s + 0.5 m = 1.5 m = 60 px.
    before, after = _hidden_pedestrian_ids(173, recovery_speed_mps={ObjectClass.PEDESTRIAN: 2.0})

    assert after == before


def test_recovery_reaches_no_further_than_the_class_can_move() -> None:
    # 100 px is 2.5 m, beyond the 1.5 m reach.
    before, after = _hidden_pedestrian_ids(108, recovery_speed_mps={ObjectClass.PEDESTRIAN: 2.0})

    assert after != before


def test_recovery_restarts_the_motion_from_the_recovered_box() -> None:
    tracker = SortTracker(n_init=1, recovery_speed_mps={ObjectClass.PEDESTRIAN: 2.0})
    for k in range(5):
        tracker.update([ped(200 + 2 * k)], None, t=k * 0.1)
    for k in range(5, 9):
        tracker.update([], None, t=k * 0.1)

    out = tracker.update([ped(173)], None, t=0.9)

    assert len(out) == 1
    assert out[0].bbox == pytest.approx(ped(173).bbox)


def test_recovery_needs_a_nominal_height_for_the_class() -> None:
    with pytest.raises(ValueError, match="nominal height"):
        SortTracker(recovery_speed_mps={ObjectClass.VEHICLE: 10.0})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"high_score": 0.0},
        {"high_score": 1.5},
        {"recovery_speed_mps": {ObjectClass.PEDESTRIAN: -1.0}},
        {"recovery_speed_mps": {ObjectClass.PEDESTRIAN: math.nan}},
        {"recovery_margin_m": -0.1},
    ],
)
def test_bytetrack_and_recovery_settings_are_checked(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SortTracker(**kwargs)


@pytest.mark.parametrize("tracker_class", [SortTracker, OcclusionTracker])
def test_recovery_needs_a_positive_reach(tracker_class: type[SortTracker]) -> None:
    """A zero speed and a zero margin would leave no distance to recover within."""
    with pytest.raises(ValueError, match="positive reach"):
        tracker_class(recovery_speed_mps={ObjectClass.PEDESTRIAN: 0.0}, recovery_margin_m=0.0)


def test_a_zero_speed_with_a_margin_recovers_within_a_fixed_radius() -> None:
    # 18 px from where it was last seen, within the 0.5 m = 20 px margin.
    before, after = _hidden_pedestrian_ids(
        190, recovery_speed_mps={ObjectClass.PEDESTRIAN: 0.0}, recovery_margin_m=0.5
    )

    assert after == before


def test_a_track_last_seen_with_no_height_is_not_recovered() -> None:
    """Its box gives no metre scale: the next box starts its own track, without a crash."""
    tracker = SortTracker(n_init=1, recovery_speed_mps={ObjectClass.PEDESTRIAN: 2.0})
    first = tracker.update(
        [det((190.0, 120.0, 214.0, 120.0), cls=ObjectClass.PEDESTRIAN)], None, t=0.0
    )

    out = tracker.update([ped(260)], None, t=0.1)

    assert [obj.track_id for obj in out if obj.time_since_update == 0] != [first[0].track_id]


def test_a_strong_box_back_elsewhere_beats_a_weak_box_at_the_prediction() -> None:
    """A standing pedestrian is hidden for 3 frames; then a weak box sits at the prediction
    and a strong one 50 px away, within the 2.1 m = 84 px reach but with no overlap. The
    strong box is the person: it must keep the id, not start a new track."""
    tracker = OcclusionTracker()
    for k in range(3):
        before = tracker.update([ped(200)], None, t=k * 0.2)
    for k in range(3, 6):
        tracker.update([], None, t=k * 0.2)

    out = tracker.update([ped(200, score=0.2), ped(150, score=0.9)], None, t=6 * 0.2)

    assert [obj.track_id for obj in out] == [before[0].track_id]
    assert out[0].score == 0.9
    assert out[0].bbox == pytest.approx(ped(150).bbox)


def test_a_weak_box_never_revives_a_lost_track_but_a_strong_one_does() -> None:
    tracker = OcclusionTracker(n_init=1)
    for k in range(3):
        before = tracker.update([ped(200)], None, t=k * 0.2)
    for k in range(3, 10):  # 7 misses: past max_age 5, so lost, kept unreported
        tracker.update([], None, t=k * 0.2)

    weak = tracker.update([ped(200, score=0.2)], None, t=10 * 0.2)
    strong = tracker.update([ped(200)], None, t=11 * 0.2)

    assert weak == []
    assert [obj.track_id for obj in strong] == [before[0].track_id]


def test_occlusion_tracker_keeps_a_pedestrian_id_through_a_shifted_reappearance() -> None:
    before, after = _hidden_pedestrian_ids(173, OcclusionTracker)

    assert after == before


def test_occlusion_tracker_runs_bytetrack_at_the_lecture_split() -> None:
    tracker = OcclusionTracker()

    assert tracker.high_score == 0.5
    assert tracker.recovery_speed_mps == {ObjectClass.PEDESTRIAN: 2.0}
    assert tracker.max_age == 5
    assert tracker.lost_frames == 10


def test_a_distant_pedestrian_is_confirmed_by_distance_when_its_boxes_never_overlap() -> None:
    """5 px wide, 6 px a frame: no IoU between frames, but well within a brisk walk."""
    boxes = [
        det(box_at(200 + 6 * k, 120, w=5.0, h=20.0), cls=ObjectClass.PEDESTRIAN) for k in range(4)
    ]
    sort, occlusion = SortTracker(), OcclusionTracker()
    depth = flat_depth(55.0, shape=(240, 320))
    for k, box in enumerate(boxes):
        sort_out = sort.update([box], depth, t=k * 0.2)
        occlusion_out = occlusion.update([box], depth, t=k * 0.2)

    assert [obj.hits for obj in sort_out] == [1]
    assert [obj.hits for obj in occlusion_out] == [4]


def _long_hidden_pedestrian(tracker: SortTracker) -> tuple[int, list, int]:
    """Seen for 5 frames, hidden for 8 (past max_age 5), then back 30 px away."""
    for k in range(5):
        before = tracker.update([ped(200 + 2 * k)], None, t=k * 0.2)
    hidden = []
    for k in range(5, 13):
        hidden.append(tracker.update([], None, t=k * 0.2))
    after = tracker.update([ped(178)], None, t=13 * 0.2)
    seen = [obj for obj in after if obj.time_since_update == 0]
    return before[0].track_id, hidden, seen[0].track_id


def test_a_lost_pedestrian_is_kept_unreported_and_comes_back_with_its_id() -> None:
    before, hidden, after = _long_hidden_pedestrian(OcclusionTracker(n_init=1))

    assert [len(out) for out in hidden] == [1, 1, 1, 1, 1, 0, 0, 0]  # coasts, then unreported
    assert after == before


def test_without_a_lost_buffer_a_long_occlusion_takes_a_new_id() -> None:
    before, _, after = _long_hidden_pedestrian(
        SortTracker(n_init=1, recovery_speed_mps={ObjectClass.PEDESTRIAN: 2.0})
    )

    assert after != before

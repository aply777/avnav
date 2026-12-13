"""The ID-switch cause classifier of tools/evaluate_occlusion_id_switches.py (#62, T1).

Each test replays a small synthetic scene through the real ``SortTracker``: a pedestrian
stands still, vanishes for a while, and comes back. What differs is why the track and the
person part ways, and the classifier must say which of the three it was.
"""

from __future__ import annotations

from tools.evaluate_occlusion_id_switches import (
    A_EXPIRED,
    B_NOT_DETECTED,
    C_GATE,
    classify,
    find_switches,
    replay,
)

HOME = [100.0, 100.0, 140.0, 200.0]
FAR = [300.0, 100.0, 340.0, 200.0]


def _scene(
    boxes: dict[int, tuple[list[float], float]],
    count: int,
    hidden: set[int],
    moved_from: int | None = None,
):
    """Frames with ground truth, and one detection per frame listed in ``boxes``.

    The person stands at ``HOME``, or from frame ``moved_from`` on at ``FAR``.
    """
    frames, detections = [], []
    for index in range(count):
        place = FAR if moved_from is not None and index >= moved_from else HOME
        truth = [] if index in hidden else [{"webots_id": 7, "class": "pedestrian", "bbox": place}]
        frames.append({"frame_id": index, "time_s": 0.1 * (index + 1), "objects": truth})
        found = boxes.get(index)
        detections.append(
            [] if found is None else [{"bbox": found[0], "score": found[1], "cls": "pedestrian"}]
        )
    return frames, detections


def _one_switch(frames, detections, max_age: int):
    tracker, traces = replay(frames, detections, max_age=max_age)
    switches = find_switches(tracker, traces, frames)
    assert len(switches) == 1
    return classify(switches[0], traces, frames, max_age=max_age, gate=tracker.iou_gate)


def test_a_person_back_where_nothing_predicts_them_is_a_gate_failure() -> None:
    seen = {i: (HOME, 0.9) for i in range(5)}
    # Gone for three frames, within max_age, and back 200 px away: no overlap with the
    # track's prediction, so the old track cannot take them and a new one starts.
    back = {i: (FAR, 0.9) for i in range(8, 13)}
    frames, detections = _scene({**seen, **back}, 13, hidden={5, 6, 7}, moved_from=8)

    switch = _one_switch(frames, detections, max_age=5)

    assert switch.cause == C_GATE
    assert "IoU 0.00" in switch.evidence


def test_a_person_hidden_longer_than_max_age_is_an_expired_track() -> None:
    seen = {i: (HOME, 0.9) for i in range(5)}
    back = {i: (HOME, 0.9) for i in range(15, 20)}
    frames, detections = _scene({**seen, **back}, 20, hidden=set(range(5, 15)))

    switch = _one_switch(frames, detections, max_age=5)

    assert switch.cause == A_EXPIRED
    assert (switch.old_last_update_frame_id, switch.birth_frame_id) == (4, 15)


def test_a_longer_max_age_keeps_the_track_when_the_person_comes_back_in_place() -> None:
    seen = {i: (HOME, 0.9) for i in range(5)}
    back = {i: (HOME, 0.9) for i in range(15, 20)}
    frames, detections = _scene({**seen, **back}, 20, hidden=set(range(5, 15)))

    tracker, traces = replay(frames, detections, max_age=10)

    assert find_switches(tracker, traces, frames) == []


def test_a_visible_person_under_the_score_threshold_is_not_detected() -> None:
    seen = {i: (HOME, 0.9) for i in range(5)}
    weak = {i: (HOME, 0.15) for i in range(5, 15)}
    back = {i: (HOME, 0.9) for i in range(15, 20)}
    frames, detections = _scene({**seen, **weak, **back}, 20, hidden=set())

    switch = _one_switch(frames, detections, max_age=5)

    assert switch.cause == B_NOT_DETECTED
    assert "a box scoring 0.15" in switch.evidence


def test_a_box_the_tracker_was_given_on_the_target_is_a_gate_failure_not_a_missed_detection() -> (
    None
):
    """The person steps out of view at ``FAR`` while the track is still alive: the tracker is
    given a 0.9 box there in frames 5 and 6, which the track does not take (IoU 0 with its
    prediction). The old track is gone by the time the person is back, but the cause is the
    gate, not a detector that gave nothing."""
    seen = {i: (HOME, 0.9) for i in range(5)}
    out = {5: (FAR, 0.9), 6: (FAR, 0.9)}
    back = {i: (FAR, 0.9) for i in range(16, 21)}
    frames, detections = _scene({**seen, **out, **back}, 21, hidden=set(range(8, 16)), moved_from=5)

    switch = _one_switch(frames, detections, max_age=5)

    assert switch.cause == C_GATE
    assert "frame 5: the tracker was given a box scoring 0.90" in switch.evidence


def test_a_box_under_the_threshold_that_hardly_overlaps_the_target_is_worded_as_such() -> None:
    seen = {i: (HOME, 0.9) for i in range(5)}
    weak = {i: ([100.0, 100.0, 110.0, 120.0], 0.15) for i in range(5, 15)}
    back = {i: (HOME, 0.9) for i in range(15, 20)}
    frames, detections = _scene({**seen, **weak, **back}, 20, hidden=set())

    switch = _one_switch(frames, detections, max_age=5)

    assert switch.cause == B_NOT_DETECTED
    assert "below the 0.25 threshold, at IoU" in switch.evidence
    assert "no box at any score" not in switch.evidence

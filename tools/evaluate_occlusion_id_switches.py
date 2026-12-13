"""Count the SORT tracker's ID switches on a recording, and say why each one happened.

Issue #62, T1. The recording is ``tests/data/recordings/07_occlusion_pedestrian``: a
pedestrian walks out from behind a column, and ``labels.json`` keeps one ``webots_id`` for
them throughout. The detector is the project's YOLO26 checkpoint with its runtime settings
(``score_threshold`` 0.25), the tracker is :class:`~avnav.core.perception.tracker.SortTracker`
with its defaults, and frames are replayed in order at the recorded 10 fps, so this measures
what ``tools/run_webots_pipeline.py`` runs, off the control path. Nothing here changes a
default: ``--max-age`` only passes a value to the tracker for this evaluation, and
``--tracker module:Class`` scores another tracker (a subclass of ``SortTracker``, for
example) the same way.

Every ID switch is explained by one of three causes, decided from the tracker's own history
and the ground truth, never guessed:

``a_expired``
    The old track was already deleted when the target came back: it was last updated more
    than ``max_age`` detector frames earlier, and the target was hidden (absent from the
    ground truth) for every frame in which that track could still have matched it.
``b_not_detected``
    The old track was already deleted, but in a frame where it could still have matched, the
    target was visible and the detector gave no box on it at the runtime score threshold. The
    evidence says whether a box existed below it, or only a sliver of one was given.
``c_gate``
    The old track was still alive (coasting) when the target came back, and the detection
    that started the new track overlapped the track's predicted box at an IoU under the
    tracker's gate. The same cause when the old track was gone only after the target had come
    back: in a frame where it could still have matched, the tracker was given a box on the
    target and the track did not take it.

``other`` is reported, with its evidence, when none of the three fits. Detections below
the threshold are kept (down to ``DETECTION_FLOOR``) for the evidence only; the tracker
never sees them.

Usage::

    python tools/evaluate_occlusion_id_switches.py tests/data/recordings/07_occlusion_pedestrian \\
        --weights models/avnav_det_v3b_y26s_640.pt --out docs/evidence/<folder>

Needs ``pip install -e ".[yolo]"`` for inference. With ``--detections`` pointing at a file
this script wrote, it replays without inference. Ground truth is read here only, for
scoring; it never reaches the detector or the tracker.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from avnav.core.common import BBox, ObjectClass, TrackedObject
from avnav.core.evaluation.tracking import (
    TrackingFrame,
    TrackingScores,
    TruthBox,
    box_iou,
    evaluate_tracking,
    match_frame,
)
from avnav.core.perception.tracker import SortTracker

DETECTION_FLOOR = 0.05
"""Lowest detector score kept, so boxes under the runtime threshold can be shown as evidence."""

RUNTIME_SCORE_THRESHOLD = 0.25
"""The detector's score floor at run time (``YoloDetector``'s default); the tracker sees this."""

MATCH_IOU = 0.5
"""Track-to-truth match threshold for scoring, as in ``tools/evaluate_tracking.py``."""

DEFAULT_MAX_AGES = (5, 8, 10)

A_EXPIRED = "a_expired"
B_NOT_DETECTED = "b_not_detected"
C_GATE = "c_gate"
OTHER = "other"
CAUSES = (A_EXPIRED, B_NOT_DETECTED, C_GATE, OTHER)

CONTEXT_FRAMES = 3
"""Frames of the trace shown before the old track's last update and after the switch."""


@dataclass
class FrameTrace:
    """What the tracker saw and did in one frame."""

    index: int
    frame_id: int
    time_s: float
    detections: list[dict[str, Any]]  #: The boxes the tracker was given (at the threshold).
    low_scoring: list[dict[str, Any]]  #: Boxes under the threshold, never given to it.
    tracks: list[TrackedObject]  #: What ``SortTracker.update`` returned.
    predicted: dict[int, BBox]  #: Confirmed tracks advanced to this frame, before the update.
    born: list[int]  #: Track ids created in this frame.


@dataclass
class Switch:
    """One ID switch: ``identity`` was matched to ``old_id``, and now to ``new_id``."""

    identity: int
    frame_id: int
    old_id: int
    new_id: int
    iou: float
    last_matched_frame_id: int
    birth_frame_id: int | None = None
    old_last_update_frame_id: int | None = None
    cause: str = OTHER
    evidence: str = ""
    window: list[dict[str, Any]] = field(default_factory=list)


def load_labels(run: Path) -> list[dict[str, Any]]:
    """The recording's frames in order."""
    labels = json.loads((run / "labels.json").read_text(encoding="utf-8"))
    return sorted(labels["frames"], key=lambda frame: frame["frame_id"])


def truth_for_frame(frame: dict[str, Any]) -> list[TruthBox]:
    """Every labelled object in one frame, with its Webots id as identity."""
    return [
        TruthBox(
            identity=int(obj["webots_id"]),
            cls=ObjectClass(obj["class"]),
            bbox=tuple(float(v) for v in obj["bbox"]),
        )
        for obj in frame["objects"]
    ]


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, to say which checkpoint produced the detections."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def detect_recording(run: Path, frames: list[dict[str, Any]], weights: Path) -> dict[str, Any]:
    """Run the detector once per frame, keeping boxes down to ``DETECTION_FLOOR``.

    A second detector at the runtime threshold runs on the same frames, to check that
    filtering the low-floor boxes at the threshold gives exactly what the runtime keeps.
    ``_predict`` is used because ``detect`` would add the detector's own ids and drop the
    low-scoring boxes this evidence needs.
    """
    import cv2

    from avnav.core.perception.yolo_detector import YoloDetector

    wide = YoloDetector(weights=weights, score_threshold=DETECTION_FLOOR)
    runtime = YoloDetector(weights=weights, score_threshold=RUNTIME_SCORE_THRESHOLD)
    per_frame: list[list[dict[str, Any]]] = []
    identical = True
    for frame in frames:
        path = run / "rgb" / f"{frame['frame_id']:06d}.png"
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(f"cannot read {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes = [
            {"bbox": list(box), "score": score, "cls": cls.value}
            for box, score, cls in wide._predict(rgb)[0]
        ]
        kept = [
            (tuple(b["bbox"]), b["cls"]) for b in boxes if b["score"] >= RUNTIME_SCORE_THRESHOLD
        ]
        expected = [(box, cls.value) for box, _, cls in runtime._predict(rgb)[0]]
        if len(kept) != len(expected) or any(
            a_cls != b_cls or box_iou(a, b) < 0.999
            for (a, a_cls), (b, b_cls) in zip(kept, expected, strict=False)
        ):
            identical = False
        per_frame.append(boxes)
    return {
        "recording": run.name,
        "weights": weights.name,
        "weights_sha256": sha256_of(weights),
        "floor": DETECTION_FLOOR,
        "runtime_threshold": RUNTIME_SCORE_THRESHOLD,
        "floor_filtered_equals_runtime": identical,
        "frames": per_frame,
    }


def load_depth(run: Path, frame_id: int) -> np.ndarray | None:
    """The frame's depth image in metres, or ``None`` when the recording has none."""
    path = run / "depth" / f"{frame_id:06d}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        return data["depth"].astype(np.float32)


def replay(
    frames: list[dict[str, Any]],
    detections: list[list[dict[str, Any]]],
    *,
    max_age: int | None,
    tracker_class: type[SortTracker] = SortTracker,
    depth_for: Any = None,
    ego_speed_mps: float | None = None,
    score_threshold: float = RUNTIME_SCORE_THRESHOLD,
) -> tuple[SortTracker, list[FrameTrace]]:
    """Feed every frame, in order, to a fresh ``SortTracker``; ``None`` keeps its default.

    The tracker is given the detections at ``score_threshold`` as the pipeline gives them.
    Before each update a copy is advanced to the frame's time, which is what the real
    tracker does first, so the track boxes an association is judged against are known even
    when the track is deleted in that very frame.
    """
    tracker = tracker_class() if max_age is None else tracker_class(max_age=max_age)
    traces: list[FrameTrace] = []
    for index, (frame, boxes) in enumerate(zip(frames, detections, strict=True)):
        time_s = float(frame["time_s"])
        given = [b for b in boxes if b["score"] >= score_threshold]
        low = [b for b in boxes if b["score"] < score_threshold]
        predicted = {obj.track_id: obj.bbox for obj in copy.deepcopy(tracker).predict(time_s)}
        first_new_id = tracker._next_track_id  # read-only: which ids this frame creates
        depth = depth_for(frame["frame_id"]) if depth_for is not None else None
        tracks = tracker.update(
            [
                TrackedObject(
                    track_id=0,
                    cls=ObjectClass(b["cls"]),
                    bbox=tuple(b["bbox"]),
                    score=float(b["score"]),
                )
                for b in given
            ],
            depth,
            time_s,
            ego_speed_mps=ego_speed_mps,
        )
        traces.append(
            FrameTrace(
                index=index,
                frame_id=int(frame["frame_id"]),
                time_s=time_s,
                detections=given,
                low_scoring=low,
                tracks=tracks,
                predicted=predicted,
                born=list(range(first_new_id, tracker._next_track_id)),
            )
        )
    return tracker, traces


def scored_tracks(tracker: SortTracker, trace: FrameTrace, *, measured_only: bool):
    """The confirmed tracks of one frame: ``hits >= n_init``, as ``SortTracker.update`` asks."""
    return [
        track
        for track in trace.tracks
        if track.hits >= tracker.n_init and (not measured_only or track.time_since_update == 0)
    ]


def score(
    tracker: SortTracker,
    traces: list[FrameTrace],
    frames: list[dict[str, Any]],
    *,
    measured_only: bool,
    cls: ObjectClass | None = None,
) -> TrackingScores:
    """MOTA, IDF1 and the counts behind them, with the existing tracking metrics.

    ``cls`` keeps only that class, in the tracks and in the ground truth.
    """
    sequence = []
    for trace, frame in zip(traces, frames, strict=True):
        tracks = scored_tracks(tracker, trace, measured_only=measured_only)
        truth = truth_for_frame(frame)
        if cls is not None:
            tracks = [t for t in tracks if t.cls == cls]
            truth = [b for b in truth if b.cls == cls]
        sequence.append(TrackingFrame(tracks, truth, []))
    return evaluate_tracking(sequence, MATCH_IOU)


def find_switches(
    tracker: SortTracker,
    traces: list[FrameTrace],
    frames: list[dict[str, Any]],
    *,
    measured_only: bool = False,
) -> list[Switch]:
    """Every ID switch, by the same matching and bookkeeping as ``evaluate_tracking``."""
    last_track: dict[int, int] = {}
    last_frame: dict[int, int] = {}
    switches: list[Switch] = []
    for trace, frame in zip(traces, frames, strict=True):
        tracks = scored_tracks(tracker, trace, measured_only=measured_only)
        truth = truth_for_frame(frame)
        for t, g, iou in match_frame(tracks, truth, MATCH_IOU):
            identity, track_id = truth[g].identity, tracks[t].track_id
            previous = last_track.get(identity)
            if previous is not None and previous != track_id:
                switches.append(
                    Switch(
                        identity=identity,
                        frame_id=trace.frame_id,
                        old_id=previous,
                        new_id=track_id,
                        iou=iou,
                        last_matched_frame_id=last_frame[identity],
                    )
                )
            last_track[identity] = track_id
            last_frame[identity] = trace.frame_id
    return switches


def _box_text(box: BBox | list[float] | None) -> str:
    return "none" if box is None else "[" + ", ".join(f"{v:.0f}" for v in box) + "]"


def _best_overlap(
    boxes: list[dict[str, Any]], target: BBox, cls: str | None = None
) -> tuple[dict[str, Any] | None, float]:
    best, best_iou = None, 0.0
    for box in boxes:
        if cls is not None and box["cls"] != cls:
            continue
        iou = box_iou(tuple(box["bbox"]), target)
        if iou > best_iou:
            best, best_iou = box, iou
    return best, best_iou


def classify(
    switch: Switch,
    traces: list[FrameTrace],
    frames: list[dict[str, Any]],
    *,
    max_age: int,
    gate: float,
) -> Switch:
    """Fill in ``switch.cause``, its evidence, and the frames around it."""
    by_frame = {trace.frame_id: trace for trace in traces}
    truth_at = {
        trace.frame_id: next(
            (b for b in truth_for_frame(frame) if b.identity == switch.identity), None
        )
        for trace, frame in zip(traces, frames, strict=True)
    }
    birth = next(
        (trace.frame_id for trace in traces if switch.new_id in trace.born),
        None,
    )
    switch.birth_frame_id = birth
    updates = [
        trace.frame_id
        for trace in traces
        if any(t.track_id == switch.old_id and t.time_since_update == 0 for t in trace.tracks)
        and (birth is None or trace.frame_id < birth)
    ]
    last_update = max(updates) if updates else switch.last_matched_frame_id
    switch.old_last_update_frame_id = last_update

    if birth is None:
        switch.evidence = f"track {switch.new_id} was never created in this replay"
        return switch

    before = by_frame.get(birth - 1)
    old_alive = before is not None and any(t.track_id == switch.old_id for t in before.tracks)
    truth_now = truth_at[birth]
    trace = by_frame[birth]

    if old_alive:
        # The detection that started the new track: the one of the new track's class that
        # best overlaps the track's box in the frame it was created (its box is that
        # detection's), or the target's true box when the track was not reported yet.
        new_out = next((t for t in trace.tracks if t.track_id == switch.new_id), None)
        if new_out is not None:
            reference, new_cls = new_out.bbox, new_out.cls.value
        else:
            reference = None if truth_now is None else truth_now.bbox
            new_cls = None if truth_now is None else truth_now.cls.value
        spawning, _ = (
            _best_overlap(trace.detections, reference, new_cls)
            if reference is not None
            else (None, 0.0)
        )
        predicted = trace.predicted.get(switch.old_id)
        old_out = next((t for t in before.tracks if t.track_id == switch.old_id), None)
        missed = 0 if old_out is None else old_out.time_since_update
        if spawning is None or predicted is None:
            switch.evidence = (
                f"track {switch.old_id} was alive entering frame {birth}, but no detection "
                "or no prediction is available to compare"
            )
        else:
            overlap = box_iou(tuple(spawning["bbox"]), predicted)
            if overlap < gate:
                switch.cause = C_GATE
            switch.evidence = (
                f"track {switch.old_id} was alive entering frame {birth} (coasting, "
                f"{missed} detector frames since its last update, max_age {max_age}); the "
                f"detection that started track {switch.new_id} {_box_text(spawning['bbox'])} "
                f"(score {spawning['score']:.2f}) overlaps its predicted box "
                f"{_box_text(predicted)} at IoU {overlap:.2f}, gate {gate:.2f}"
                + ("" if overlap < gate else ": within the gate, so something else kept them apart")
            )
    else:
        chances = range(last_update + 1, last_update + max_age + 2)
        visible = [f for f in chances if truth_at.get(f) is not None]
        if not visible:
            switch.cause = A_EXPIRED
            switch.evidence = (
                f"track {switch.old_id} was last updated in frame {last_update} and deleted in "
                f"frame {last_update + max_age + 1} (max_age {max_age}); the target was "
                f"hidden in every frame it could have matched it (frames "
                f"{chances[0]} to {chances[-1]}), and came back in frame {birth}, "
                f"{birth - last_update - 1} frames later"
            )
        else:
            # Frames in which the target was visible: what the tracker was given, and what
            # the detector found under the threshold, decide between (c) and (b).
            notes, given_match = [], None
            for f in visible:
                truth_box = truth_at[f]
                given, given_iou = _best_overlap(
                    by_frame[f].detections, truth_box.bbox, truth_box.cls.value
                )
                low, low_iou = _best_overlap(
                    by_frame[f].low_scoring, truth_box.bbox, truth_box.cls.value
                )
                if given is not None and given_iou >= MATCH_IOU:
                    given_match = given_match or f
                    notes.append(
                        f"frame {f}: the tracker was given a box scoring {given['score']:.2f} "
                        f"at IoU {given_iou:.2f} with the target"
                    )
                elif given is not None:
                    notes.append(
                        f"frame {f}: the tracker was given a box scoring {given['score']:.2f} "
                        f"but at IoU {given_iou:.2f} with the target"
                    )
                elif low is not None and low_iou >= MATCH_IOU:
                    notes.append(
                        f"frame {f}: a box scoring {low['score']:.2f} at IoU {low_iou:.2f} "
                        f"below the {RUNTIME_SCORE_THRESHOLD:g} threshold"
                    )
                elif low is not None:
                    notes.append(
                        f"frame {f}: a box scoring {low['score']:.2f} below the "
                        f"{RUNTIME_SCORE_THRESHOLD:g} threshold, at IoU {low_iou:.2f} with the "
                        "target"
                    )
                else:
                    notes.append(f"frame {f}: no box overlapping the target at any score")
            lead = (
                f"track {switch.old_id} was last updated in frame {last_update} and deleted in "
                f"frame {last_update + max_age + 1} (max_age {max_age}); the target was visible "
                f"in {len(visible)} of the {len(chances)} frames it could have matched it"
            )
            if given_match is not None:
                switch.cause = C_GATE
                switch.evidence = (
                    f"{lead}. The track was alive and the tracker was given a box on the target "
                    f"in frame {given_match}, but it did not take it (the gate): "
                    + "; ".join(notes)
                )
            else:
                switch.cause = B_NOT_DETECTED
                switch.evidence = f"{lead}, with no detection on it at the threshold: " + "; ".join(
                    notes
                )

    first = max(0, traces[0].frame_id, last_update - CONTEXT_FRAMES)
    last = switch.frame_id + CONTEXT_FRAMES
    for trace in traces:
        if not first <= trace.frame_id <= last:
            continue
        truth = truth_at[trace.frame_id]
        old = next((t for t in trace.tracks if t.track_id == switch.old_id), None)
        new = next((t for t in trace.tracks if t.track_id == switch.new_id), None)
        switch.window.append(
            {
                "frame_id": trace.frame_id,
                "truth": None if truth is None else list(truth.bbox),
                "detections": [
                    {"bbox": b["bbox"], "score": round(b["score"], 3)}
                    for b in trace.detections
                    if b["cls"] == "pedestrian"
                ],
                "below_threshold": [
                    {"bbox": b["bbox"], "score": round(b["score"], 3)}
                    for b in trace.low_scoring
                    if b["cls"] == "pedestrian"
                ],
                "old_track": None
                if old is None
                else {"time_since_update": old.time_since_update, "bbox": list(old.bbox)},
                "old_predicted": trace.predicted.get(switch.old_id),
                "new_track": None if new is None else {"hits": new.hits, "bbox": list(new.bbox)},
            }
        )
    return switch


def evaluate(
    run: Path,
    frames: list[dict[str, Any]],
    detections: list[list[dict[str, Any]]],
    max_ages: list[int | None],
    ego_speed_mps: float | None,
    tracker_class: type[SortTracker] = SortTracker,
) -> list[dict[str, Any]]:
    """Replay once per ``max_age`` and collect scores, switches and their causes."""
    results = []
    for max_age in max_ages:
        tracker, traces = replay(
            frames,
            detections,
            max_age=max_age,
            tracker_class=tracker_class,
            depth_for=lambda frame_id: load_depth(run, frame_id),
            ego_speed_mps=ego_speed_mps,
        )
        entry: dict[str, Any] = {"max_age": tracker.max_age, "n_init": tracker.n_init}
        entry["iou_gate"] = tracker.iou_gate
        for scope, cls in (("pedestrian", ObjectClass.PEDESTRIAN), ("all_classes", None)):
            for name, measured_only in (("as_pipeline_reports", False), ("measured_only", True)):
                scores = score(tracker, traces, frames, measured_only=measured_only, cls=cls)
                entry[f"{scope}__{name}"] = scores.as_dict()
        switches = find_switches(tracker, traces, frames)
        entry["switches"] = [
            classify(s, traces, frames, max_age=tracker.max_age, gate=tracker.iou_gate)
            for s in switches
        ]
        assert len(switches) == entry["all_classes__as_pipeline_reports"]["id_switches"], (
            "the switch list and evaluate_tracking disagree"
        )
        results.append(entry)
    return results


def _fmt(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{value:.3f}"


def _window_table(switch: Switch) -> list[str]:
    """The frames around a switch: the target, what the detector gave, and the two tracks."""
    rows = [
        "  | frame | target (truth) | detections >= threshold | below threshold | "
        f"track {switch.old_id}: frames since update, predicted box | track {switch.new_id} |",
        "  |---:|---|---|---|---|---|",
    ]
    for w in switch.window:
        boxes = "; ".join(f"{_box_text(b['bbox'])} {b['score']:.2f}" for b in w["detections"])
        low = "; ".join(f"{_box_text(b['bbox'])} {b['score']:.2f}" for b in w["below_threshold"])
        old = (
            "gone"
            if w["old_track"] is None and w["old_predicted"] is None
            else (
                f"{w['old_track']['time_since_update']} frames, {_box_text(w['old_predicted'])}"
                if w["old_track"] is not None
                else f"deleted here, predicted {_box_text(w['old_predicted'])}"
            )
        )
        new = "" if w["new_track"] is None else f"hits {w['new_track']['hits']}"
        truth = "hidden" if w["truth"] is None else _box_text(w["truth"])
        rows.append(
            f"  | {w['frame_id']} | {truth} | {boxes or '-'} | {low or '-'} | {old} "
            f"| {new or '-'} |"
        )
    return rows


def format_report(results: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    """The results as Markdown: one summary table, then every switch with its cause."""
    lines = [
        f"# ID switches on {meta['recording']}",
        "",
        f"Detector `{meta['weights']}` (SHA-256 `{meta['weights_sha256'][:12]}...`), score "
        f"threshold {meta['runtime_threshold']:g}; `{meta.get('tracker', 'SortTracker')}` with its "
        f"defaults except "
        f"`max_age`; {meta['frames']} frames at 10 fps; track-to-truth IoU {MATCH_IOU:g}.",
        "",
        "| max_age | scored | tracks reported as | ID switches | MOTA | IDF1 | misses "
        "| false positives |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for entry in results:
        for scope, scope_label in (
            ("pedestrian", "pedestrian only"),
            ("all_classes", "all classes"),
        ):
            for name, label in (
                ("as_pipeline_reports", "as the pipeline reports (coasting included)"),
                ("measured_only", "measured only (no coasting)"),
            ):
                s = entry[f"{scope}__{name}"]
                lines.append(
                    f"| {entry['max_age']} | {scope_label} | {label} | {s['id_switches']} | "
                    f"{_fmt(s['mota'])} | {_fmt(s['idf1'])} | {s['misses']} | "
                    f"{s['false_positives']} |"
                )
    for entry in results:
        lines += ["", f"## max_age {entry['max_age']}: {len(entry['switches'])} ID switch(es)"]
        if not entry["switches"]:
            lines.append("")
            lines.append("None.")
        for s in entry["switches"]:
            lines += [
                "",
                f"- **Truth {s.identity}, frame {s.frame_id}:** track {s.old_id} -> "
                f"track {s.new_id} (IoU {s.iou:.2f}). Cause **{s.cause}**.",
                f"  - Last matched to track {s.old_id} in frame {s.last_matched_frame_id}; "
                f"track {s.old_id} last updated by a detection in frame "
                f"{s.old_last_update_frame_id}; track {s.new_id} created in frame "
                f"{s.birth_frame_id}.",
                f"  - {s.evidence}.",
                "",
                *_window_table(s),
            ]
    return "\n".join(lines) + "\n"


def write_outputs(out: Path, results: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    """Write the report, the JSON, and one CSV row per switch."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(format_report(results, meta), encoding="utf-8")
    serialisable = [
        {**entry, "switches": [s.__dict__ for s in entry["switches"]]} for entry in results
    ]
    (out / "results.json").write_text(
        json.dumps({"meta": meta, "results": serialisable}, indent=2), encoding="utf-8"
    )
    with (out / "id_switches.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "max_age",
                "truth_id",
                "switch_frame",
                "old_track_id",
                "new_track_id",
                "old_last_update_frame",
                "new_track_created_frame",
                "cause",
                "evidence",
            ]
        )
        for entry in results:
            for s in entry["switches"]:
                writer.writerow(
                    [
                        entry["max_age"],
                        s.identity,
                        s.frame_id,
                        s.old_id,
                        s.new_id,
                        s.old_last_update_frame_id,
                        s.birth_frame_id,
                        s.cause,
                        s.evidence,
                    ]
                )


def main() -> None:
    """Replay one recording and write the report."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("recording", type=Path, help="a recording folder with labels.json")
    parser.add_argument(
        "--weights", type=Path, help="YOLO checkpoint (needed without --detections)"
    )
    parser.add_argument("--detections", type=Path, help="detections written by an earlier run")
    parser.add_argument("--out", type=Path, required=True, help="folder for the results")
    parser.add_argument(
        "--max-age",
        type=int,
        nargs="+",
        default=list(DEFAULT_MAX_AGES),
        help="values passed to SortTracker for this evaluation (default 5 8 10)",
    )
    parser.add_argument(
        "--tracker",
        default="avnav.core.perception.tracker:SortTracker",
        metavar="MODULE:CLASS",
        help="the tracker to score, built as CLASS(max_age=...) (default SortTracker)",
    )
    args = parser.parse_args()
    module_name, _, class_name = args.tracker.partition(":")
    tracker_class = getattr(importlib.import_module(module_name), class_name)

    frames = load_labels(args.recording)
    labels = json.loads((args.recording / "labels.json").read_text(encoding="utf-8"))
    speed_kmh = labels.get("settings", {}).get("speed_kmh")
    ego_speed = None if speed_kmh is None else float(speed_kmh) / 3.6

    detections_path = args.out / "detections.json"
    if args.detections is not None:
        record = json.loads(args.detections.read_text(encoding="utf-8"))
    else:
        if args.weights is None:
            parser.error("--weights is needed unless --detections is given")
        record = detect_recording(args.recording, frames, args.weights)
        args.out.mkdir(parents=True, exist_ok=True)
        detections_path.write_text(json.dumps(record), encoding="utf-8")
    if len(record["frames"]) != len(frames):
        parser.error("the detections and the recording have different frame counts")

    results = evaluate(
        args.recording, frames, record["frames"], list(args.max_age), ego_speed, tracker_class
    )
    meta = {
        key: record[key]
        for key in (
            "recording",
            "weights",
            "weights_sha256",
            "floor",
            "runtime_threshold",
            "floor_filtered_equals_runtime",
        )
    }
    meta["frames"] = len(frames)
    meta["tracker"] = class_name
    write_outputs(args.out, results, meta)
    print(format_report(results, meta))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

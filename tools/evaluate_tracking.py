"""Evaluate Stream B's detector and IoU tracker against recorded Webots identities.

Every object in a recording's ``labels.json`` carries the ``webots_id`` Webots assigned
it, which stays the same for the whole run. That is the ground-truth identity a tracker
must preserve. This script runs :class:`~avnav.core.perception.detector.Detector` over
every frame of each recording, in order, and scores the tracks with
:mod:`avnav.core.evaluation.tracking`.

The recordings are 10 fps (one frame per ten 10 ms steps), and the tracker associates
consecutive frames by IoU, so frames are never subsampled here: skipping frames would
measure a different tracker than the one that runs.

Detections are cached as JSON per recording, keyed by recording and detector score
threshold, so re-scoring at another IoU or size filter does not repeat inference::

    python tools/evaluate_tracking.py tests/data/recordings --cache data/tracking_cache
    python tools/evaluate_tracking.py tests/data/recordings --cache data/tracking_cache \\
        --min-height 20 --json tracking.json

Inference needs the optional dependencies (``pip install -e ".[inference]"``). Ground
truth is read only here, for scoring; it never reaches the detector.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

from avnav.core.common import ObjectClass, TrackedObject
from avnav.core.evaluation.tracking import (
    TrackingFrame,
    TrackingScores,
    TruthBox,
    combine,
    evaluate_tracking,
)

CLASSES = (ObjectClass.VEHICLE, ObjectClass.PEDESTRIAN, ObjectClass.OBSTACLE)


def truth_for_frame(frame: dict, min_height_px: float) -> tuple[list[TruthBox], list[TruthBox]]:
    """Split one labelled frame into scored and ignored ground truth.

    Boxes shorter than ``min_height_px`` are ignored rather than dropped: a detector that
    does find them is not penalised for a false positive.
    """
    scored, ignored = [], []
    for obj in frame["objects"]:
        box = TruthBox(
            identity=int(obj["webots_id"]),
            cls=ObjectClass(obj["class"]),
            bbox=tuple(float(v) for v in obj["bbox"]),
        )
        height = box.bbox[3] - box.bbox[1]
        (scored if height >= min_height_px else ignored).append(box)
    return scored, ignored


def tracks_to_json(tracks: list[TrackedObject]) -> list[dict]:
    """Serialise tracker output for the cache."""
    return [
        {"track_id": t.track_id, "cls": t.cls.value, "bbox": list(t.bbox), "score": t.score}
        for t in tracks
    ]


def tracks_from_json(items: list[dict]) -> list[TrackedObject]:
    """Rebuild tracker output from the cache."""
    return [
        TrackedObject(
            track_id=int(item["track_id"]),
            cls=ObjectClass(item["cls"]),
            bbox=tuple(float(v) for v in item["bbox"]),
            score=float(item["score"]),
        )
        for item in items
    ]


def detect_recording(run: Path, frames: list[dict], score_threshold: float) -> list[list[dict]]:
    """Run a fresh detector, so track ids start from zero, over every frame in order."""
    import cv2

    from avnav.core.perception.detector import Detector

    detector = Detector(score_threshold=score_threshold)
    output = []
    started = perf_counter()
    for frame in frames:
        path = run / "rgb" / f"{frame['frame_id']:06d}.png"
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(f"cannot read {path}")
        output.append(tracks_to_json(detector.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
    elapsed = perf_counter() - started
    per_frame = elapsed / len(frames)
    print(f"  inference: {len(frames)} frames in {elapsed:.1f} s ({per_frame:.3f} s/frame)")
    return output


def evaluate_recording(
    run: Path,
    *,
    iou_threshold: float,
    min_height_px: float,
    score_threshold: float,
    cache: Path | None,
) -> dict[str, TrackingScores]:
    """Score one recording, overall and per class."""
    labels = json.loads((run / "labels.json").read_text(encoding="utf-8"))
    frames = sorted(labels["frames"], key=lambda f: f["frame_id"])

    cache_file = None if cache is None else cache / f"{run.name}_score{score_threshold:g}.json"
    if cache_file is not None and cache_file.exists():
        detections = json.loads(cache_file.read_text(encoding="utf-8"))["frames"]
        if len(detections) != len(frames):
            raise ValueError(f"{cache_file} holds {len(detections)} frames, expected {len(frames)}")
        print(f"  detections from cache {cache_file}")
    else:
        detections = detect_recording(run, frames, score_threshold)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps(
                    {
                        "recording": run.name,
                        "score_threshold": score_threshold,
                        "frames": detections,
                    }
                ),
                encoding="utf-8",
            )

    sequence = []
    for frame, items in zip(frames, detections, strict=True):
        scored, ignored = truth_for_frame(frame, min_height_px)
        sequence.append(TrackingFrame(tracks_from_json(items), scored, ignored))

    results = {"all": evaluate_tracking(sequence, iou_threshold)}
    for cls in CLASSES:
        per_class = [
            TrackingFrame(
                [t for t in f.tracks if t.cls == cls],
                [b for b in f.truth if b.cls == cls],
                [b for b in f.ignored if b.cls == cls],
            )
            for f in sequence
        ]
        results[cls.value] = evaluate_tracking(per_class, iou_threshold)
    return results


def _fmt(value: float) -> str:
    return "  n/a" if math.isnan(value) else f"{value:5.2f}"


def format_row(name: str, s: TrackingScores) -> str:
    """One table row: identity metrics first, then the counts they come from."""
    return (
        f"{name:34s} MOTA {_fmt(s.mota)}  IDF1 {_fmt(s.idf1)}  MOTP {_fmt(s.motp)}  "
        f"R {_fmt(s.recall)}  P {_fmt(s.precision)} | GT {s.truth_boxes:4d} "
        f"FN {s.misses:4d} FP {s.false_positives:4d} IDSW {s.id_switches:3d} "
        f"FRAG {s.fragmentations:3d} | objects {s.truth_objects} "
        f"MT/PT/ML {s.mostly_tracked}/{s.partially_tracked}/{s.mostly_lost} "
        f"tracks {s.predicted_tracks}"
    )


def main() -> None:
    """Score every recording under a directory, or a single recording."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("recordings", type=Path, help="tests/data/recordings or one run")
    parser.add_argument("--iou", type=float, default=0.5, help="match threshold (default 0.5)")
    parser.add_argument(
        "--min-height",
        type=float,
        default=0.0,
        help="ignore ground-truth boxes shorter than this many pixels (default 0: score all)",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.25,
        help="detector confidence floor, as in the runtime default (default 0.25)",
    )
    parser.add_argument("--cache", type=Path, help="directory for cached detections")
    parser.add_argument("--json", type=Path, help="also write all scores to this file")
    args = parser.parse_args()

    runs = (
        [args.recordings]
        if (args.recordings / "labels.json").exists()
        else sorted(p for p in args.recordings.iterdir() if (p / "labels.json").exists())
    )
    if not runs:
        parser.error(f"no recordings with labels.json under {args.recordings}")

    print(f"IoU >= {args.iou}, ground truth shorter than {args.min_height:g} px ignored\n")
    report: dict[str, dict] = {}
    per_run: dict[str, list[TrackingScores]] = {"all": [], **{c.value: [] for c in CLASSES}}
    for run in runs:
        print(run.name)
        results = evaluate_recording(
            run,
            iou_threshold=args.iou,
            min_height_px=args.min_height,
            score_threshold=args.score_threshold,
            cache=args.cache,
        )
        for name, scores in results.items():
            per_run[name].append(scores)
            print("  " + format_row(name, scores))
        report[run.name] = {name: s.as_dict() for name, s in results.items()}

    print("\npooled over all recordings")
    pooled = {name: combine(items) for name, items in per_run.items()}
    for name, scores in pooled.items():
        print("  " + format_row(name, scores))
    report["pooled"] = {name: s.as_dict() for name, s in pooled.items()}

    if args.json is not None:
        settings = {
            "iou": args.iou,
            "min_height_px": args.min_height,
            "score_threshold": args.score_threshold,
        }
        args.json.write_text(
            json.dumps({"settings": settings, "results": report}, indent=2), encoding="utf-8"
        )
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()

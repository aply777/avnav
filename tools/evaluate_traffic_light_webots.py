"""Replay a Webots light recording through the crop classifier.

By default Webots recognition supplies the box for an oracle-box diagnostic.
With ``--detector-weights``, a learned detector supplies the crop instead.
The model reads RGB pixels; simulator state and boxes are scoring truth only.
Neither mode is a closed-loop driving result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import SafetyLevel
from avnav.core.navigation.red_light_rule_state import RedLightRuleState
from avnav.core.navigation.stop_manoeuvre import StopPhase
from avnav.core.perception.distance import estimate_distance
from avnav.core.perception.traffic_light_classifier import (
    MobileNetTrafficLightClassifier,
    TrafficLightColourPrediction,
    TrafficLightReading,
    classify_traffic_light_boxes,
)
from avnav.core.perception.yolo_detector import YoloDetector
from tools.evaluate_traffic_light_detector_boxes import box_iou, required_iou_for_truth, short_side
from tools.train_traffic_light_classifier import CLASSES, _metrics

TRANSITION_MARGIN_S = 0.2
EXPECTED_FRAME_INTERVAL_S = 0.1
FRAME_INTERVAL_TOLERANCE_S = 0.001
DETECTOR_CONFIDENCE = 0.25


def _reading_from_detection(detection: dict[str, object]) -> TrafficLightReading:
    """Rebuild one rule input from a saved runtime detection, without truth fields."""

    state = str(detection["predicted"])
    if state not in CLASSES:
        raise ValueError(f"invalid saved traffic-light colour: {state}")
    confidence = float(detection["colour_confidence"])
    probabilities = tuple(confidence if name == state else 0.0 for name in CLASSES)
    touches_image_border = detection.get("touches_image_border", False)
    if not isinstance(touches_image_border, bool):
        raise ValueError("touches_image_border must be a bool")
    return TrafficLightReading(
        bbox=tuple(float(value) for value in detection["bbox"]),
        detector_score=float(detection["detector_confidence"]),
        colour=TrafficLightColourPrediction(
            state,  # type: ignore[arg-type]
            confidence,
            probabilities,
        ),
        distance_m=(
            None if detection.get("distance_m") is None else float(detection["distance_m"])
        ),
        touches_image_border=touches_image_border,
    )


def replay_red_light_rule(
    rows: list[dict[str, object]],
    *,
    speed_mps: float,
) -> dict[str, object]:
    """Shadow the candidate rule on saved runtime outputs without controlling the car.

    Detector boxes, colour predictions and aligned depth are the only rule inputs.  The
    recorded lamp truth and stop-line distance are copied into transition rows afterward
    for scoring; they never enter :class:`RedLightRuleState`.
    """

    if not math.isfinite(speed_mps) or speed_mps < 0.0:
        raise ValueError("speed_mps must be finite and non-negative")
    rule = RedLightRuleState()
    camera = webots_camera_intrinsics()
    previous_phase = rule.phase
    transitions: list[dict[str, object]] = []
    first_must_stop: dict[str, object] | None = None
    for row in rows:
        readings = [_reading_from_detection(item) for item in row["detections"]]
        directive = rule.update(
            readings,
            timestamp_s=float(row["time_s"]),
            ego_speed_mps=speed_mps,
            safety_level=SafetyLevel.CLEAR,
            perception_fresh=True,
            perception_frame_id=int(row["frame_id"]),
            camera=camera,
        )
        if directive.must_stop and first_must_stop is None:
            first_must_stop = {
                "frame_id": row["frame_id"],
                "time_s": row["time_s"],
                "truth": row["truth"],
                "stop_line_from_front_m": row["stop_line_from_front_m"],
                "reason": directive.reason,
            }
        if directive.phase != previous_phase:
            transitions.append(
                {
                    "frame_id": row["frame_id"],
                    "time_s": row["time_s"],
                    "from_phase": previous_phase.value,
                    "to_phase": directive.phase.value,
                    "reason": directive.reason,
                    "truth": row["truth"],
                    "stop_line_from_front_m": row["stop_line_from_front_m"],
                }
            )
            previous_phase = directive.phase
    return {
        "decision_inputs": "detector boxes, colour predictions and aligned depth only",
        "recorded_speed_mps": speed_mps,
        "transitions": transitions,
        "first_must_stop": first_must_stop,
        "false_approach_transitions": sum(
            item["to_phase"] == StopPhase.APPROACH.value and item["truth"] != "red"
            for item in transitions
        ),
        "unsafe_proceed_transitions": sum(
            item["to_phase"] == StopPhase.PROCEED.value and item["truth"] != "green"
            for item in transitions
        ),
    }


def training_size_floor(manifest: dict[str, object]) -> int:
    """Find the smallest labelled training light, without consulting test data."""
    sides = [
        int(record["short_side_px"])
        for record in manifest["records"]
        if record["split"] == "train" and record["state"] in CLASSES
    ]
    if not sides or min(sides) <= 0:
        raise ValueError("manifest has no valid training light sizes")
    return min(sides)


def summarise(rows: list[dict[str, object]]) -> dict[str, object]:
    """Keep missing Webots boxes separate from colour errors on available boxes."""
    known = [row for row in rows if row["truth"] in CLASSES]
    boxed = [row for row in known if row["bbox"] is not None]
    confusion = [[0 for _ in CLASSES] for _ in CLASSES]
    for row in boxed:
        confusion[CLASSES.index(str(row["truth"]))][CLASSES.index(str(row["predicted"]))] += 1
    correct = sum(confusion[index][index] for index in range(len(CLASSES)))
    return {
        "sampled_frames": len(rows),
        "known_state_frames": len(known),
        "off_frames": len(rows) - len(known),
        "frames_with_oracle_box": len(boxed),
        "correct_colour_with_oracle_box": correct,
        "conditional_colour_metrics": _metrics(confusion),
    }


def red_encounter_timing(rows: list[dict[str, object]]) -> dict[str, object]:
    """Find two-sample red confirmations before the car crosses the stop line.

    Every sampled frame participates: a missing box or non-red prediction breaks
    the pair. This is diagnostic only, not a proposed traffic-light state rule.
    """
    encounters: list[dict[str, object]] = []
    false_red_confirmations: list[dict[str, object]] = []
    active_red: dict[str, object] | None = None
    red_run = 0
    false_red_run = 0
    previous_false_red: dict[str, object] | None = None
    for row in rows:
        distance = row["stop_line_from_front_m"]
        if distance is None or float(distance) <= 0:
            active_red = None
            red_run = 0
            false_red_run = 0
            previous_false_red = None
            continue
        if row["truth"] == "red":
            false_red_run = 0
            previous_false_red = None
            if active_red is None:
                active_red = {
                    "start_frame_id": row["frame_id"],
                    "start_time_s": row["time_s"],
                    "start_stop_line_from_front_m": distance,
                    "confirmed_frame_id": None,
                    "confirmed_time_s": None,
                    "confirmed_stop_line_from_front_m": None,
                    "confirmation_latency_s": None,
                }
                encounters.append(active_red)
            red_run = red_run + 1 if row["predicted"] == "red" else 0
            if red_run == 2 and active_red["confirmed_frame_id"] is None:
                active_red["confirmed_frame_id"] = row["frame_id"]
                active_red["confirmed_time_s"] = row["time_s"]
                active_red["confirmed_stop_line_from_front_m"] = distance
                active_red["confirmation_latency_s"] = float(row["time_s"]) - float(
                    active_red["start_time_s"]
                )
        else:
            active_red = None
            red_run = 0
            if row["predicted"] == "red":
                false_red_run += 1
                if false_red_run == 2:
                    false_red_confirmations.append(
                        {
                            "frame_id": row["frame_id"],
                            "time_s": row["time_s"],
                            "truth": row["truth"],
                            "stop_line_from_front_m": distance,
                            "near_transition": bool(row["near_transition"])
                            or bool(previous_false_red["near_transition"]),
                        }
                    )
                previous_false_red = row
            else:
                false_red_run = 0
                previous_false_red = None
    return {
        "confirmation_samples": 2,
        "red_encounters_before_line": encounters,
        "false_red_confirmations_before_line": false_red_confirmations,
    }


def _crop_box(box: list[float], image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    if len(box) != 4 or not all(math.isfinite(value) for value in box):
        raise ValueError(f"invalid traffic-light box: {box}")
    left, top, right, bottom = box
    width, height = image_size
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"traffic-light box outside image: {box}")
    return math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)


def validate_recording_cadence(frames: list[dict[str, object]]) -> None:
    """Require contiguous 10 Hz frames before reporting 10/5 Hz sampling phases."""
    if len(frames) < 2:
        raise ValueError("10 Hz sampling requires at least two recorded frames")
    previous_id = int(frames[0]["frame_id"])
    previous_time = float(frames[0]["time_s"])
    if not math.isfinite(previous_time):
        raise ValueError("recording has a non-finite frame timestamp")
    for frame in frames[1:]:
        frame_id = int(frame["frame_id"])
        time_s = float(frame["time_s"])
        if frame_id != previous_id + 1:
            raise ValueError("recording frame IDs must be contiguous for 5 Hz phase sampling")
        if not math.isfinite(time_s) or not math.isclose(
            time_s - previous_time,
            EXPECTED_FRAME_INTERVAL_S,
            rel_tol=0.0,
            abs_tol=FRAME_INTERVAL_TOLERANCE_S,
        ):
            raise ValueError("recording must contain consecutive 0.1-second (10 Hz) frames")
        previous_id, previous_time = frame_id, time_s


def _load_colour_checkpoint_metadata(dataset: Path, weights: Path) -> tuple[dict, int]:
    """Validate the checkpoint provenance needed for scoring reports."""
    import torch

    manifest_bytes = (dataset / "manifest.json").read_bytes()
    minimum_trained_side = training_size_floor(json.loads(manifest_bytes))
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if tuple(checkpoint.get("classes", ())) != CLASSES:
        raise ValueError("checkpoint class order does not match the traffic-light dataset")
    if checkpoint.get("source_manifest_sha256") != hashlib.sha256(manifest_bytes).hexdigest():
        raise ValueError("checkpoint was trained from a different crop manifest")
    return checkpoint, minimum_trained_side


def _load_colour_model(dataset: Path, weights: Path) -> tuple[Any, Any, Any, dict, int]:
    import torch
    from torchvision import transforms
    from torchvision.models import mobilenet_v3_small

    checkpoint, minimum_trained_side = _load_colour_checkpoint_metadata(dataset, weights)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    size = int(checkpoint["image_size"])
    transform = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    return model, transform, device, checkpoint, minimum_trained_side


def evaluate(recording: Path, dataset: Path, weights: Path, output: Path) -> dict[str, object]:
    """Score one independent recording at 10 Hz and both 5 Hz phases."""
    import torch

    labels = json.loads((recording / "labels.json").read_text(encoding="utf-8"))
    frames = labels["frames"]
    validate_recording_cadence(frames)
    transitions = [float(item["time_s"]) for item in labels["traffic_light_transitions"]]
    model, transform, device, checkpoint, minimum_trained_side = _load_colour_model(
        dataset, weights
    )

    rows: list[dict[str, object]] = []
    inputs = []
    input_rows = []
    image_size = tuple(labels["image_size"])
    for frame in frames:
        light = frame["traffic_light"]
        frame_id = int(frame["frame_id"])
        time_s = float(frame["time_s"])
        row: dict[str, object] = {
            "frame_id": frame_id,
            "time_s": time_s,
            "truth": light["state"],
            "bbox": light["bbox"],
            "short_side_px": None
            if light["bbox"] is None
            else min(
                float(light["bbox"][2]) - float(light["bbox"][0]),
                float(light["bbox"][3]) - float(light["bbox"][1]),
            ),
            "stop_line_from_front_m": light["stop_line_from_front_m"],
            "near_transition": any(
                abs(time_s - transition) <= TRANSITION_MARGIN_S for transition in transitions
            ),
            "predicted": None,
            "confidence": None,
        }
        rows.append(row)
        if light["bbox"] is None:
            continue
        box = _crop_box(light["bbox"], image_size)
        with Image.open(recording / "rgb" / f"{frame_id:06d}.png") as image:
            inputs.append(transform(image.convert("RGB").crop(box)))
        input_rows.append(row)

    for start in range(0, len(inputs), 64):
        chunk = inputs[start : start + 64]
        with torch.inference_mode():
            probabilities = torch.softmax(model(torch.stack(chunk).to(device)), dim=1).cpu()
        for row, scores in zip(input_rows[start : start + 64], probabilities, strict=True):
            confidence, class_index = scores.max(dim=0)
            row["predicted"] = CLASSES[int(class_index)]
            row["confidence"] = float(confidence)

    def phase_metrics(phase: list[dict[str, object]]) -> dict[str, object]:
        return {
            "all_frames": summarise(phase),
            "red_encounter_timing": red_encounter_timing(phase)
            if float(labels["settings"]["speed_kmh"]) > 0
            else None,
            "away_from_transitions": summarise(
                [row for row in phase if not row["near_transition"]]
            ),
            "at_or_above_training_size": summarise(
                [
                    row
                    for row in phase
                    if row["short_side_px"] is not None
                    and float(row["short_side_px"]) >= minimum_trained_side
                ]
            ),
            "below_training_size": summarise(
                [
                    row
                    for row in phase
                    if row["short_side_px"] is not None
                    and float(row["short_side_px"]) < minimum_trained_side
                ]
            ),
        }

    report: dict[str, object] = {
        "recording": str(recording),
        "world": labels["world"],
        "checkpoint_epoch": checkpoint["epoch"],
        "evaluation": "colour classifier on Webots oracle boxes; no learned detector or control",
        "transition_margin_s": TRANSITION_MARGIN_S,
        "minimum_training_short_side_px": minimum_trained_side,
        "sampling": {
            "10_hz": phase_metrics(rows),
            "5_hz_even": phase_metrics([row for row in rows if row["frame_id"] % 2 == 0]),
            "5_hz_odd": phase_metrics([row for row in rows if row["frame_id"] % 2 == 1]),
        },
        "predictions": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def select_single_light(detections: list[dict[str, object]]) -> dict[str, object] | None:
    """Choose a box without looking at Webots truth in the single-light world."""
    return max(detections, key=lambda item: float(item["detector_confidence"]), default=None)


def detector_coverage_by_stop_line_distance(
    rows: list[dict[str, object]],
) -> dict[str, dict[str, object]]:
    """Count visible and matched lights in stopping-relevant distance bands."""
    bands = {
        "0_to_20_m": (0.0, 20.0),
        "20_to_40_m": (20.0, 40.0),
        "over_40_m": (40.0, math.inf),
    }
    report: dict[str, dict[str, object]] = {}
    for name, (lower, upper) in bands.items():
        visible = [
            row
            for row in rows
            if row["oracle_bbox"] is not None
            and row.get("stop_line_from_front_m") is not None
            and math.isfinite(float(row["stop_line_from_front_m"]))
            and lower <= float(row["stop_line_from_front_m"]) < upper
        ]
        matched = sum(bool(row["matches_oracle"]) for row in visible)
        report[name] = {
            "visible_frames": len(visible),
            "matched_detector_frames": matched,
            "detector_recall": matched / len(visible) if visible else None,
        }
    return report


def summarise_learned(rows: list[dict[str, object]]) -> dict[str, object]:
    """Separate a missing or misplaced detector box from a colour mistake."""
    known = [row for row in rows if row["truth"] in CLASSES]
    visible = [row for row in known if row["oracle_bbox"] is not None]
    matched = [row for row in known if row["matches_oracle"]]
    confusion = [[0 for _ in CLASSES] for _ in CLASSES]
    for row in matched:
        confusion[CLASSES.index(str(row["truth"]))][CLASSES.index(str(row["predicted"]))] += 1
    joint_correct = sum(row["truth"] == row["predicted"] for row in matched)
    visible_count = len(visible)
    return {
        "sampled_frames": len(rows),
        "known_state_frames": len(known),
        "frames_with_oracle_box": visible_count,
        "frames_with_detected_light": sum(row["bbox"] is not None for row in known),
        "matched_detector_frames": len(matched),
        "detector_misses_on_visible_lights": sum(row["bbox"] is None for row in visible),
        "detector_mismatches_on_visible_lights": sum(
            row["bbox"] is not None and not row["matches_oracle"] for row in visible
        ),
        "colour_errors_on_matched_boxes": len(matched) - joint_correct,
        "detector_recall_on_visible_lights": (
            len(matched) / visible_count if visible_count else None
        ),
        "joint_correct_frames": joint_correct,
        "joint_correct_rate_on_visible_lights": (
            joint_correct / visible_count if visible_count else None
        ),
        "false_red_on_known_non_red": sum(
            row["truth"] in ("amber", "green") and row["predicted"] == "red" for row in rows
        ),
        "selected_red_without_oracle_match": sum(
            row["predicted"] == "red" and not row["matches_oracle"] for row in rows
        ),
        "detector_coverage_by_stop_line_distance_m": detector_coverage_by_stop_line_distance(known),
        "colour_metrics_on_matched_boxes": _metrics(confusion),
    }


def evaluate_with_detector(
    recording: Path,
    dataset: Path,
    colour_weights: Path,
    detector_weights: Path,
    output: Path,
) -> dict[str, object]:
    """Replay one single-light world through the same detector/classifier runtime."""
    labels = json.loads((recording / "labels.json").read_text(encoding="utf-8"))
    frames = labels["frames"]
    validate_recording_cadence(frames)
    checkpoint, minimum_trained_side = _load_colour_checkpoint_metadata(dataset, colour_weights)
    detector = YoloDetector(
        weights=detector_weights,
        score_threshold=DETECTOR_CONFIDENCE,
    )
    classifier = MobileNetTrafficLightClassifier(colour_weights)
    transitions = [float(item["time_s"]) for item in labels["traffic_light_transitions"]]
    image_size = tuple(labels["image_size"])
    rows: list[dict[str, object]] = []
    for frame in frames:
        frame_id = int(frame["frame_id"])
        time_s = float(frame["time_s"])
        image_path = recording / "rgb" / f"{frame_id:06d}.png"
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
            if image.size != image_size:
                raise ValueError(f"unexpected RGB image size: {image_path}")
            rgb = np.asarray(image, dtype=np.uint8)
        detector.detect(rgb)
        frame_boxes = list(detector.last_traffic_lights)
        raw_readings = classify_traffic_light_boxes(rgb, frame_boxes, classifier)
        depth_path = recording / "depth" / f"{frame_id:06d}.npz"
        if not depth_path.is_file():
            raise FileNotFoundError(f"missing aligned depth frame: {depth_path}")
        with np.load(depth_path) as payload:
            if "depth" not in payload:
                raise ValueError(f"depth frame has no depth array: {depth_path}")
            depth = payload["depth"].astype(np.float32)
        readings = [
            replace(reading, distance_m=estimate_distance(reading.bbox, depth))
            for reading in raw_readings
        ]
        detections = [
            {
                "bbox": list(reading.bbox),
                "detector_confidence": reading.detector_score,
                "predicted": reading.colour.state,
                "colour_confidence": reading.colour.confidence,
                "distance_m": reading.distance_m,
                "touches_image_border": reading.touches_image_border,
            }
            for reading in readings
        ]
        selected = select_single_light(detections)
        light = frame["traffic_light"]
        oracle_box = light["bbox"]
        selected_box = None if selected is None else selected["bbox"]
        matches_oracle = False
        if selected_box is not None and oracle_box is not None:
            required_iou = required_iou_for_truth(tuple(oracle_box))
            matches_oracle = box_iou(tuple(selected_box), tuple(oracle_box)) >= required_iou
        rows.append(
            {
                "frame_id": frame_id,
                "time_s": time_s,
                "truth": light["state"],
                "oracle_bbox": oracle_box,
                "bbox": selected_box,
                "matches_oracle": matches_oracle,
                "short_side_px": None if oracle_box is None else short_side(tuple(oracle_box)),
                "stop_line_from_front_m": light["stop_line_from_front_m"],
                "near_transition": any(
                    abs(time_s - transition) <= TRANSITION_MARGIN_S for transition in transitions
                ),
                "predicted": None if selected is None else selected["predicted"],
                "detector_confidence": (
                    None if selected is None else selected["detector_confidence"]
                ),
                "colour_confidence": None if selected is None else selected["colour_confidence"],
                "detections": detections,
            }
        )

    moving = float(labels["settings"]["speed_kmh"]) > 0
    recorded_speed_mps = abs(float(labels["settings"]["speed_kmh"])) / 3.6

    def phase_metrics(phase: list[dict[str, object]]) -> dict[str, object]:
        return {
            "all_frames": summarise_learned(phase),
            "away_from_transitions": summarise_learned(
                [row for row in phase if not row["near_transition"]]
            ),
            "red_encounter_timing": red_encounter_timing(phase) if moving else None,
        }

    report: dict[str, object] = {
        "recording": str(recording),
        "world": labels["world"],
        "evaluation": (
            "YoloDetector boxes plus MobileNetTrafficLightClassifier runtime; no vehicle control"
        ),
        "detector_weights": str(detector_weights),
        "colour_weights": str(colour_weights),
        "checkpoint_epoch": checkpoint["epoch"],
        "detector_confidence": DETECTOR_CONFIDENCE,
        "box_selection": "highest-confidence traffic_light; no oracle used for selection",
        "minimum_training_short_side_px": minimum_trained_side,
        "transition_margin_s": TRANSITION_MARGIN_S,
        "sampling": {
            "10_hz": phase_metrics(rows),
            "5_hz_even": phase_metrics([row for row in rows if row["frame_id"] % 2 == 0]),
            "5_hz_odd": phase_metrics([row for row in rows if row["frame_id"] % 2 == 1]),
        },
        "red_light_rule_shadow": {
            "10_hz": replay_red_light_rule(rows, speed_mps=recorded_speed_mps),
            "5_hz_even": replay_red_light_rule(
                [row for row in rows if row["frame_id"] % 2 == 0],
                speed_mps=recorded_speed_mps,
            ),
            "5_hz_odd": replay_red_light_rule(
                [row for row in rows if row["frame_id"] % 2 == 1],
                speed_mps=recorded_speed_mps,
            ),
        },
        "predictions": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument(
        "--dataset", type=Path, default=Path("runs/traffic_light/avnav_det_v1_crops")
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("models/avnav_traffic_light_colour_epoch5.pt"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector-weights", type=Path)
    args = parser.parse_args()
    if args.detector_weights is None:
        report = evaluate(args.recording, args.dataset, args.weights, args.output)
    else:
        report = evaluate_with_detector(
            args.recording, args.dataset, args.weights, args.detector_weights, args.output
        )
    for phase, results in report["sampling"].items():
        all_frames = results["all_frames"]
        if args.detector_weights is None:
            print(
                f"{phase}: {all_frames['correct_colour_with_oracle_box']}/"
                f"{all_frames['frames_with_oracle_box']} correct colour on oracle boxes"
            )
        else:
            print(
                f"{phase}: {all_frames['joint_correct_frames']}/"
                f"{all_frames['frames_with_oracle_box']} jointly correct on visible lights; "
                f"{all_frames['false_red_on_known_non_red']} false-red frames"
            )


if __name__ == "__main__":
    main()

"""Score detector-box plus colour-classifier performance on validation only.

The detector checkpoint must come from Member B's shared eight-class dataset.
Unlike oracle-box diagnostics, this includes missed lights, unmatched boxes and
images with no traffic lights. The held-out test split is never opened here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image

from tools.train_traffic_light_classifier import CLASSES

MIN_IOU = 0.5
SMALL_LIGHT_MIN_IOU = 0.3
SMALL_LIGHT_SHORT_SIDE_PX = 8


def short_side(box: tuple[float, ...]) -> float:
    """Return the shorter side of an xyxy box in image pixels."""
    return min(box[2] - box[0], box[3] - box[1])


def size_band(box: tuple[float, ...]) -> str:
    """Group lights by the size of their visible ground-truth box."""
    side = short_side(box)
    if side < 4:
        return "under_4_px"
    if side < 8:
        return "4_to_7_px"
    if side < 16:
        return "8_to_15_px"
    return "16_px_and_up"


def box_iou(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    """Return intersection-over-union for two xyxy boxes."""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def required_iou_for_truth(box: tuple[float, ...]) -> float:
    """Use a lower matching threshold for lights under 8 px on their short side."""
    return SMALL_LIGHT_MIN_IOU if short_side(box) < SMALL_LIGHT_SHORT_SIDE_PX else MIN_IOU


def match_boxes(
    truth_boxes: list[tuple[float, ...]],
    detected_boxes: list[tuple[float, ...]],
    minimum_iou: float | None = None,
) -> list[tuple[int, int]]:
    """Match once at the highest IoU, with a documented tiny-light tolerance.

    A one-pixel shift can dominate the IoU of a light under 8 px wide. An
    explicit ``minimum_iou`` overrides the size-based policy for comparisons.
    """
    candidates = sorted(
        (
            (box_iou(truth, detected), truth_index, detected_index)
            for truth_index, truth in enumerate(truth_boxes)
            for detected_index, detected in enumerate(detected_boxes)
        ),
        reverse=True,
    )
    matches: list[tuple[int, int]] = []
    used_truth: set[int] = set()
    used_detections: set[int] = set()
    for overlap, truth_index, detected_index in candidates:
        required = minimum_iou
        if required is None:
            required = required_iou_for_truth(truth_boxes[truth_index])
        if overlap < required:
            continue
        if truth_index not in used_truth and detected_index not in used_detections:
            matches.append((truth_index, detected_index))
            used_truth.add(truth_index)
            used_detections.add(detected_index)
    return sorted(matches)


def overlaps_ignored_light(
    detected: tuple[float, ...], ignored_boxes: list[tuple[float, ...]]
) -> bool:
    """Ignore a detection centred on a real light excluded from source labels."""
    centre_x = (detected[0] + detected[2]) / 2
    centre_y = (detected[1] + detected[3]) / 2
    return any(
        box[0] <= centre_x <= box[2]
        and box[1] <= centre_y <= box[3]
        or box_iou(detected, box) >= SMALL_LIGHT_MIN_IOU
        for box in ignored_boxes
    )


def score_frames(frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Count end-to-end misses and false red separately from colour errors."""
    counts: dict[str, int] = {
        "frames": len(frames),
        "truth_known": 0,
        "truth_unknown": 0,
        "matched_known": 0,
        "correct_known": 0,
        "red_total": 0,
        "red_correct": 0,
        "false_red_known_non_red": 0,
        "unknown_matched": 0,
        "unknown_predicted_red": 0,
        "unmatched_detections": 0,
        "unmatched_predicted_red": 0,
        "ignored_detections": 0,
        "ignored_predicted_red": 0,
    }
    by_size = {
        band: {"truth_known": 0, "matched_known": 0, "correct_known": 0}
        for band in ("under_4_px", "4_to_7_px", "8_to_15_px", "16_px_and_up")
    }
    for frame in frames:
        truths = frame["truth"]
        detections = frame["detections"]
        ignored_boxes = [tuple(item["bbox"]) for item in frame.get("ignored_regions", [])]
        matches = match_boxes(
            [tuple(item["bbox"]) for item in truths],
            [tuple(item["bbox"]) for item in detections],
        )
        matched_detections = {detected_index for _, detected_index in matches}
        for item in truths:
            if item["state"] == "unknown":
                counts["truth_unknown"] += 1
            else:
                counts["truth_known"] += 1
                by_size[size_band(tuple(item["bbox"]))]["truth_known"] += 1
                if item["state"] == "red":
                    counts["red_total"] += 1
        for truth_index, detected_index in matches:
            truth = truths[truth_index]["state"]
            predicted = detections[detected_index]["state"]
            if truth == "unknown":
                counts["unknown_matched"] += 1
                counts["unknown_predicted_red"] += predicted == "red"
            else:
                counts["matched_known"] += 1
                counts["correct_known"] += predicted == truth
                band_counts = by_size[size_band(tuple(truths[truth_index]["bbox"]))]
                band_counts["matched_known"] += 1
                band_counts["correct_known"] += predicted == truth
                counts["red_correct"] += truth == predicted == "red"
                counts["false_red_known_non_red"] += truth != "red" and predicted == "red"
        for index, item in enumerate(detections):
            if index not in matched_detections:
                if overlaps_ignored_light(tuple(item["bbox"]), ignored_boxes):
                    counts["ignored_detections"] += 1
                    counts["ignored_predicted_red"] += item["state"] == "red"
                else:
                    counts["unmatched_detections"] += 1
                    counts["unmatched_predicted_red"] += item["state"] == "red"
    return {
        **counts,
        "by_short_side": {
            band: {
                **band_counts,
                "detection_recall": (
                    band_counts["matched_known"] / band_counts["truth_known"]
                    if band_counts["truth_known"]
                    else None
                ),
                "joint_recall": (
                    band_counts["correct_known"] / band_counts["truth_known"]
                    if band_counts["truth_known"]
                    else None
                ),
            }
            for band, band_counts in by_size.items()
        },
        "known_detection_recall": (
            counts["matched_known"] / counts["truth_known"] if counts["truth_known"] else None
        ),
        "joint_known_recall": (
            counts["correct_known"] / counts["truth_known"] if counts["truth_known"] else None
        ),
        "joint_red_recall": (
            counts["red_correct"] / counts["red_total"] if counts["red_total"] else None
        ),
    }


def evaluate(
    source: Path, crop_dataset: Path, detector_weights: Path, colour_weights: Path, output: Path
) -> dict[str, Any]:
    """Run both learned models on every validation image, including negatives."""
    if not detector_weights.is_file():
        raise FileNotFoundError(f"shared detector checkpoint is missing: {detector_weights}")
    if not colour_weights.is_file():
        raise FileNotFoundError(f"colour classifier checkpoint is missing: {colour_weights}")
    try:
        import torch
        from torchvision import transforms
        from torchvision.models import mobilenet_v3_small
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("detector-box evaluation needs the inference dependencies") from error

    manifest_bytes = (crop_dataset / "manifest.json").read_bytes()
    checkpoint = torch.load(colour_weights, map_location="cpu", weights_only=True)
    if tuple(checkpoint.get("classes", ())) != CLASSES:
        raise ValueError("colour checkpoint has the wrong class order")
    if checkpoint.get("source_manifest_sha256") != hashlib.sha256(manifest_bytes).hexdigest():
        raise ValueError("colour checkpoint was trained from a different crop manifest")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifier = mobilenet_v3_small(weights=None)
    classifier.classifier[-1] = torch.nn.Linear(classifier.classifier[-1].in_features, len(CLASSES))
    classifier.load_state_dict(checkpoint["model_state"])
    classifier.to(device).eval()
    transform = transforms.Compose(
        [
            transforms.Resize((int(checkpoint["image_size"]), int(checkpoint["image_size"]))),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    detector = YOLO(str(detector_weights.resolve()))
    if "traffic_light" not in detector.names.values():
        raise ValueError("shared detector checkpoint has no traffic_light class")
    image_dir = source / "images" / "val"
    meta_dir = source / "meta" / "val"
    images = sorted(image_dir.glob("*.png"))
    if not images or {path.stem for path in images} != {
        path.stem for path in meta_dir.glob("*.json")
    }:
        raise ValueError("validation images and metadata are missing or unpaired")

    frames: list[dict[str, Any]] = []
    for image_path in images:
        meta = json.loads((meta_dir / f"{image_path.stem}.json").read_text(encoding="utf-8"))
        truths = [
            {"bbox": item["visible_bbox"], "state": item["traffic_light_state"]}
            for item in meta["objects"]
            if item.get("class_name") == "traffic_light"
        ]
        ignored_regions = [
            {"bbox": item["visible_bbox"], "reason": item["dropped_reason"]}
            for item in meta.get("dropped_instances", [])
            if item.get("class_name") == "traffic_light"
            and item.get("visible_bbox") is not None
            and short_side(tuple(item["visible_bbox"])) > 0
        ]
        result = detector.predict(source=str(image_path), conf=0.25, imgsz=640, verbose=False)[0]
        detections: list[dict[str, Any]] = []
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
            for box in result.boxes if result.boxes is not None else ():
                class_id = int(box.cls.item())
                name = result.names[class_id]
                if name != "traffic_light":
                    continue
                raw = [float(value) for value in box.xyxy[0].tolist()]
                if not all(math.isfinite(value) for value in raw):
                    continue
                raw = [
                    max(0.0, min(float(limit), value))
                    for value, limit in zip(
                        raw, (image.width, image.height, image.width, image.height), strict=True
                    )
                ]
                if raw[2] <= raw[0] or raw[3] <= raw[1]:
                    continue
                left = max(0, min(image.width, math.floor(raw[0])))
                top = max(0, min(image.height, math.floor(raw[1])))
                right = max(0, min(image.width, math.ceil(raw[2])))
                bottom = max(0, min(image.height, math.ceil(raw[3])))
                if right <= left or bottom <= top:
                    continue
                crop = transform(image.crop((left, top, right, bottom))).unsqueeze(0).to(device)
                with torch.inference_mode():
                    scores = torch.softmax(classifier(crop), dim=1)[0]
                confidence, state_index = scores.max(dim=0)
                detections.append(
                    {
                        "bbox": raw,
                        "crop_bbox": [left, top, right, bottom],
                        "detector_confidence": float(box.conf.item()),
                        "state": CLASSES[int(state_index)],
                        "colour_confidence": float(confidence),
                    }
                )
        frames.append(
            {
                "image": image_path.name,
                "recording": meta["recording"],
                "truth": truths,
                "ignored_regions": ignored_regions,
                "detections": detections,
            }
        )

    report = {
        "source_split": "val",
        "detector_weights": str(detector_weights),
        "colour_weights": str(colour_weights),
        "detector_confidence": 0.25,
        "match_iou": {
            "under_8_px": SMALL_LIGHT_MIN_IOU,
            "8_px_and_up": MIN_IOU,
        },
        "ignored_region_policy": (
            "unmatched detection centred on or IoU >= 0.3 with a dropped light"
        ),
        "metrics": score_frames(frames),
        "frames": frames,
        "test_evaluated": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/avnav_det_v1"))
    parser.add_argument(
        "--crop-dataset", type=Path, default=Path("runs/traffic_light/avnav_det_v1_crops")
    )
    parser.add_argument("--detector-weights", type=Path, required=True)
    parser.add_argument(
        "--colour-weights",
        type=Path,
        default=Path("runs/traffic_light/mobilenet_v3_small_lights_v1/best.pt"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = evaluate(
            args.source, args.crop_dataset, args.detector_weights, args.colour_weights, args.output
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()

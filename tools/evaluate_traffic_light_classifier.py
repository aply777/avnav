"""Diagnose the traffic-light crop classifier on validation data only.

This deliberately does not expose a test-split option: the held-out split is
reserved for the final, separately documented evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

from tools.train_traffic_light_classifier import CLASSES, _metrics


def size_band(short_side_px: int) -> str:
    """Bin apparent size without imposing an unvalidated runtime gate."""
    return "<8 px" if short_side_px < 8 else "8-15 px" if short_side_px < 16 else ">=16 px"


def distance_band(distance_m: float | None) -> str:
    if distance_m is None:
        return "unknown distance"
    if distance_m < 10:
        return "0-10 m"
    if distance_m < 20:
        return "10-20 m"
    if distance_m < 40:
        return "20-40 m"
    return ">=40 m"


def _empty_confusion() -> list[list[int]]:
    return [[0 for _ in CLASSES] for _ in CLASSES]


def selective_metrics(
    predictions: list[dict[str, object]], minimum_short_side_px: int, minimum_confidence: float
) -> dict[str, object]:
    """Measure abstention against all readable and unknown validation labels."""
    known = [item for item in predictions if item["truth"] in CLASSES]
    unknown = [item for item in predictions if item["truth"] == "unknown"]

    def accepted(item: dict[str, object]) -> bool:
        return (
            int(item["short_side_px"]) >= minimum_short_side_px
            and float(item["confidence"]) >= minimum_confidence
        )

    accepted_known = [item for item in known if accepted(item)]
    accepted_unknown = [item for item in unknown if accepted(item)]
    correct = sum(item["predicted"] == item["truth"] for item in accepted_known)
    red_total = sum(item["truth"] == "red" for item in known)
    red_true_positive = sum(
        item["truth"] == "red" and item["predicted"] == "red" for item in accepted_known
    )
    non_red_accepted = sum(item["truth"] != "red" for item in accepted_known)
    false_red_on_known_non_red = sum(
        item["truth"] != "red" and item["predicted"] == "red" for item in accepted_known
    )
    accepted_by_true_state = {
        state: sum(item["truth"] == state for item in accepted_known) for state in CLASSES
    }
    return {
        "minimum_short_side_px": minimum_short_side_px,
        "minimum_confidence": minimum_confidence,
        "known_total": len(known),
        "known_accepted": len(accepted_known),
        "known_correct_accepted": correct,
        "known_coverage": len(accepted_known) / len(known) if known else None,
        "accepted_accuracy": correct / len(accepted_known) if accepted_known else None,
        "correct_over_all_known": correct / len(known) if known else None,
        "accepted_by_true_state": accepted_by_true_state,
        "red_total": red_total,
        "red_true_positive": red_true_positive,
        "red_recall_over_all": red_true_positive / red_total if red_total else None,
        "non_red_accepted": non_red_accepted,
        "false_red_on_known_non_red": false_red_on_known_non_red,
        "false_red_rate_on_accepted_non_red": (
            false_red_on_known_non_red / non_red_accepted if non_red_accepted else None
        ),
        "unknown_total": len(unknown),
        "unknown_accepted": len(accepted_unknown),
        "unknown_predicted_red_accepted": sum(
            item["predicted"] == "red" for item in accepted_unknown
        ),
    }


def evaluate(dataset: Path, source: Path, weights: Path, output: Path) -> dict[str, object]:
    """Score known colours and inspect unknowns without choosing a threshold."""
    import torch
    from torchvision import transforms
    from torchvision.models import mobilenet_v3_small

    manifest_bytes = (dataset / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if tuple(checkpoint.get("classes", ())) != CLASSES:
        raise ValueError("checkpoint class order does not match the traffic-light dataset")
    if checkpoint.get("source_manifest_sha256") != hashlib.sha256(manifest_bytes).hexdigest():
        raise ValueError("checkpoint was trained from a different crop manifest")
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

    records = [record for record in manifest["records"] if record["split"] == "val"]
    overall = _empty_confusion()
    by_size: dict[str, list[list[int]]] = {}
    by_distance: dict[str, list[list[int]]] = {}
    unknown_confidences: list[float] = []
    errors: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    for start in range(0, len(records), 64):
        chunk = records[start : start + 64]
        inputs = []
        for record in chunk:
            crop_path = record["crop_path"]
            if crop_path is None:
                with Image.open(source / str(record["source_image"])) as image:
                    image = image.convert("RGB")
                    crop = image.crop(record["visible_bbox"])
                    inputs.append(transform(crop))
            else:
                with Image.open(dataset / str(crop_path)) as crop:
                    inputs.append(transform(crop.convert("RGB")))
        with torch.inference_mode():
            probabilities = torch.softmax(model(torch.stack(inputs).to(device)), dim=1).cpu()
        for record, probabilities_for_crop in zip(chunk, probabilities, strict=True):
            confidence, predicted_index = probabilities_for_crop.max(dim=0)
            predicted = CLASSES[int(predicted_index)]
            score = float(confidence)
            truth = record["state"]
            predictions.append(
                {
                    "recording": record["recording"],
                    "frame_id": record["frame_id"],
                    "source_image": record["source_image"],
                    "visible_bbox": record["visible_bbox"],
                    "short_side_px": record["short_side_px"],
                    "distance_m": record["distance_m"],
                    "truth": truth,
                    "predicted": predicted,
                    "confidence": score,
                }
            )
            if truth == "unknown":
                unknown_confidences.append(score)
                continue
            true_index = CLASSES.index(truth)
            overall[true_index][int(predicted_index)] += 1
            size_key = size_band(int(record["short_side_px"]))
            distance_key = distance_band(record["distance_m"])
            by_size.setdefault(size_key, _empty_confusion())[true_index][int(predicted_index)] += 1
            by_distance.setdefault(distance_key, _empty_confusion())[true_index][
                int(predicted_index)
            ] += 1
            if predicted != truth:
                errors.append(
                    {
                        "source_image": record["source_image"],
                        "visible_bbox": record["visible_bbox"],
                        "short_side_px": record["short_side_px"],
                        "distance_m": record["distance_m"],
                        "truth": truth,
                        "predicted": predicted,
                        "confidence": score,
                    }
                )

    report: dict[str, object] = {
        "source_split": "val",
        "checkpoint_epoch": checkpoint["epoch"],
        "classes": CLASSES,
        "known": _metrics(overall),
        "by_short_side": {key: _metrics(value) for key, value in sorted(by_size.items())},
        "by_distance": {key: _metrics(value) for key, value in sorted(by_distance.items())},
        "unknown": {
            "samples": len(unknown_confidences),
            "confidence_at_least_0_9": sum(value >= 0.9 for value in unknown_confidences),
            "mean_top_confidence": sum(unknown_confidences) / len(unknown_confidences)
            if unknown_confidences
            else None,
        },
        "high_confidence_errors": sorted(errors, key=lambda item: -item["confidence"])[:30],
        "selective_metrics": [
            selective_metrics(predictions, size, confidence)
            for size in (0, 4, 6, 8, 10, 12, 16)
            for confidence in (0.0, 0.9, 0.99)
        ],
        "predictions": predictions,
        "test_evaluated": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("runs/traffic_light/avnav_det_v1_crops")
    )
    parser.add_argument("--source", type=Path, default=Path("data/avnav_det_v1"))
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("runs/traffic_light/mobilenet_v3_small_lights_v1/best.pt"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/traffic_light/mobilenet_v3_small_lights_v1/validation_diagnostics.json"),
    )
    args = parser.parse_args()
    report = evaluate(args.dataset, args.source, args.weights, args.output)
    print(json.dumps({key: report[key] for key in ("known", "unknown")}, indent=2))


if __name__ == "__main__":
    main()

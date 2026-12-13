"""Export reconciled traffic-light colour crops from Member E's avnav_det_v1.

The source dataset supplies recording-level train/val/test splits. This tool
preserves them, excludes ambiguous ``unknown`` states from classifier targets,
and keeps a manifest linking every crop back to its RGB frame and visible box.
Generated files belong under the git-ignored ``runs/`` directory.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

SPLITS = ("train", "val", "test")
COLOURS = ("red", "amber", "green")
ALL_STATES = frozenset((*COLOURS, "unknown"))


def _visible_box(value: object, image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Return a valid pixel box with the dataset's exclusive upper bounds."""
    if not isinstance(value, list) or len(value) != 4 or any(type(v) is not int for v in value):
        raise ValueError(f"invalid visible_bbox: {value!r}")
    x1, y1, x2, y2 = value
    width, height = image_size
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"visible_bbox outside {image_size}: {value!r}")
    return x1, y1, x2, y2


def _preview(output: Path, records: list[dict[str, object]]) -> None:
    """Make a small, deterministic QA sheet across colour and apparent size."""
    tile_width, tile_height = 180, 175
    sheet = Image.new("RGB", (tile_width * 3, tile_height * 3), "#202020")
    draw = ImageDraw.Draw(sheet)
    for row, state in enumerate(COLOURS):
        candidates = sorted(
            (
                record
                for record in records
                if record["split"] == "train" and record["state"] == state
            ),
            key=lambda record: (record["short_side_px"], record["crop_path"]),
        )
        if not candidates:
            raise ValueError(f"no training crop for {state}")
        for col, quantile in enumerate((0.1, 0.5, 0.9)):
            record = candidates[round((len(candidates) - 1) * quantile)]
            with Image.open(output / str(record["crop_path"])) as crop:
                crop = crop.convert("RGB")
                crop.thumbnail((tile_width - 16, tile_height - 45), Image.Resampling.NEAREST)
                scaled = crop.resize(
                    (
                        max(1, crop.width * max(1, (tile_width - 16) // crop.width)),
                        max(1, crop.height * max(1, (tile_height - 45) // crop.height)),
                    ),
                    Image.Resampling.NEAREST,
                )
                scaled.thumbnail((tile_width - 16, tile_height - 45), Image.Resampling.NEAREST)
                x = col * tile_width + (tile_width - scaled.width) // 2
                y = row * tile_height + (tile_height - 45 - scaled.height) // 2
                sheet.paste(scaled, (x, y))
            draw.text(
                (col * tile_width + 8, row * tile_height + tile_height - 36),
                f"{state}  {record['short_side_px']} px",
                fill="white",
            )
            draw.text(
                (col * tile_width + 8, row * tile_height + tile_height - 20),
                str(record["source_image"]).split("/")[-1][-26:],
                fill="#cccccc",
            )
    sheet.save(output / "preview_train.jpg", quality=92)


def _experimental_tiny_candidate(
    item: dict, image_size: tuple[int, int]
) -> tuple[int, int, int, int] | None:
    """Select 3 px train-only candidates for an isolated, unverified ablation."""
    if (
        item.get("class_name") != "traffic_light"
        or item.get("dropped_reason") != "short_side_under_4"
    ):
        return None
    state = item.get("traffic_light_state")
    raw = item.get("traffic_light_state_raw")
    if state not in COLOURS or {"orange": "amber"}.get(raw, raw) != state:
        return None
    if item.get("visible_pixels", 0) < 20:
        return None
    box = _visible_box(item.get("visible_bbox"), image_size)
    return box if min(box[2] - box[0], box[3] - box[1]) == 3 else None


def tiny_priority_reasons(
    box: tuple[int, int, int, int], state: str, image: Image.Image
) -> list[str]:
    """Flag weak 3 px RGB evidence for review, not as an annotation verdict."""
    x1, y1, x2, y2 = box
    reasons = []
    if x1 == 0 or y1 == 0 or x2 == image.width or y2 == image.height:
        reasons.append("clipped_at_image_edge")
    channel = 0 if state == "red" else 1
    if image.crop(box).getchannel(channel).getextrema()[1] < 150:
        reasons.append("weak_expected_channel")
    return reasons


def prepare_crops(
    source: Path,
    output: Path,
    *,
    include_tiny_train: bool = False,
    exclude_priority_tiny: bool = False,
) -> dict[str, object]:
    """Export readable targets, optionally adding unverified tiny train-only crops."""
    if exclude_priority_tiny and not include_tiny_train:
        raise ValueError("exclude_priority_tiny requires include_tiny_train")
    source = source.resolve()
    output = output.resolve()
    if not (source / "meta").is_dir() or not (source / "images").is_dir():
        raise FileNotFoundError("expected avnav_det_v1/meta and images directories")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output must be empty to avoid mixing exports: {output}")

    counts: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    recordings_by_split: dict[str, set[str]] = {split: set() for split in SPLITS}
    records: list[dict[str, object]] = []
    excluded_tiny: Counter[str] = Counter()
    for split in SPLITS:
        meta_dir = source / "meta" / split
        image_dir = source / "images" / split
        if not meta_dir.is_dir() or not image_dir.is_dir():
            raise FileNotFoundError(f"missing {split} metadata or images")
        for meta_path in sorted(meta_dir.glob("*.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            recording = meta.get("recording")
            if not isinstance(recording, str) or not recording:
                raise ValueError(f"missing recording in {meta_path}")
            recordings_by_split[split].add(recording)
            image_path = image_dir / f"{meta_path.stem}.png"
            lights = [
                (index, item)
                for index, item in enumerate(meta.get("objects", []))
                if item.get("class_name") == "traffic_light"
            ]
            tiny = (
                list(enumerate(meta.get("dropped_instances", [])))
                if include_tiny_train and split == "train"
                else []
            )
            if not lights and not tiny:
                continue
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                for index, item in lights:
                    state = item.get("traffic_light_state")
                    if state not in ALL_STATES:
                        raise ValueError(f"invalid light state {state!r} in {meta_path}")
                    box = _visible_box(item.get("visible_bbox"), image.size)
                    short_side = min(box[2] - box[0], box[3] - box[1])
                    relative_crop: str | None = None
                    if state in COLOURS:
                        relative_crop = f"{split}/{state}/{meta_path.stem}__{index:03d}.png"
                        destination = output / relative_crop
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        image.crop(box).save(destination)
                    counts[split][str(state)] += 1
                    records.append(
                        {
                            "split": split,
                            "recording": recording,
                            "frame_id": meta.get("frame_id"),
                            "timestamp_s": meta.get("timestamp_s"),
                            "source_image": f"images/{split}/{image_path.name}",
                            "object_index": index,
                            "visible_bbox": list(box),
                            "short_side_px": short_side,
                            "distance_m": item.get("distance_m"),
                            "state": state,
                            "crop_path": relative_crop,
                        }
                    )
                for index, item in tiny:
                    box = _experimental_tiny_candidate(item, image.size)
                    if box is None:
                        continue
                    state = str(item["traffic_light_state"])
                    if exclude_priority_tiny:
                        reasons = tiny_priority_reasons(box, state, image)
                        if reasons:
                            excluded_tiny.update(reasons)
                            excluded_tiny["total"] += 1
                            continue
                    relative_crop = f"train/{state}/{meta_path.stem}__tiny__{index:03d}.png"
                    destination = output / relative_crop
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    image.crop(box).save(destination)
                    counts["train"][state] += 1
                    records.append(
                        {
                            "split": "train",
                            "recording": recording,
                            "frame_id": meta.get("frame_id"),
                            "timestamp_s": meta.get("timestamp_s"),
                            "source_image": f"images/train/{image_path.name}",
                            "object_index": index,
                            "visible_bbox": list(box),
                            "short_side_px": 3,
                            "distance_m": item.get("distance_m"),
                            "state": state,
                            "crop_path": relative_crop,
                            "source_annotation": "dropped_instance_unverified",
                        }
                    )

    owners: dict[str, set[str]] = defaultdict(set)
    for split, recordings in recordings_by_split.items():
        for recording in recordings:
            owners[recording].add(split)
    leaks = {recording: sorted(splits) for recording, splits in owners.items() if len(splits) > 1}
    if leaks:
        raise ValueError(f"recordings cross split boundaries: {leaks}")

    output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "source_dataset": "avnav_det_v1",
        "split_unit": "recording",
        "classes": list(COLOURS),
        "counts_by_split": {split: dict(counts[split]) for split in SPLITS},
        "recordings_by_split": {split: sorted(recordings_by_split[split]) for split in SPLITS},
        "records": records,
    }
    if include_tiny_train:
        manifest["experimental_tiny_train"] = True
    if exclude_priority_tiny:
        manifest["excluded_priority_tiny"] = dict(excluded_tiny)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _preview(output, records)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/avnav_det_v1"))
    parser.add_argument(
        "--output", type=Path, default=Path("runs/traffic_light/avnav_det_v1_crops")
    )
    parser.add_argument(
        "--include-tiny-train",
        action="store_true",
        help="Experimental only: add unverified 3 px dropped instances to train; "
        "validation and test stay unchanged. Do not deploy these labels without QA.",
    )
    parser.add_argument(
        "--exclude-priority-tiny",
        action="store_true",
        help="Ablation only: omit edge-clipped or dim 3 px train candidates; "
        "not a substitute for manual label review.",
    )
    args = parser.parse_args()
    manifest = prepare_crops(
        args.source,
        args.output,
        include_tiny_train=args.include_tiny_train,
        exclude_priority_tiny=args.exclude_priority_tiny,
    )
    print(json.dumps(manifest["counts_by_split"], indent=2))
    print(f"Saved {len(manifest['records'])} labelled lights under {args.output}")


if __name__ == "__main__":
    main()

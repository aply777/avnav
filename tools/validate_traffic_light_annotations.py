"""Validate Member C's manually reviewed traffic-light pilot annotations.

This checks annotation structure and image references only. It does not derive lamp
states from Webots metadata, train a model, or change any driving behaviour.

Run ``python -m tools.validate_traffic_light_annotations path/to/lights.json``.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

STATES = frozenset({"red", "amber", "green", "unknown"})
RELEVANCES = frozenset({"ego_route", "other_direction", "uncertain"})
VISIBILITIES = frozenset({"clear", "partly_occluded", "too_small_or_obscured"})
LABEL_SOURCES = frozenset({"manual_visual", "simulator_oracle_verified"})


def _positive_image_size(value: object) -> tuple[int, int]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(type(side) is not int or side <= 0 for side in value)
    ):
        raise ValueError("image_size must be [positive width, positive height]")
    return value[0], value[1]


def _bbox(value: object, width: int, height: int, location: str) -> None:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{location}.bbox_xyxy must contain four pixel coordinates")
    if any(type(coord) not in (int, float) or not math.isfinite(coord) for coord in value):
        raise ValueError(f"{location}.bbox_xyxy must contain four finite numbers")
    x1, y1, x2, y2 = value
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"{location}.bbox_xyxy must have positive area inside the image")


def validate_annotations(data: object, recording_dir: Path) -> Counter[str]:
    """Check one recording's head labels and return frame/state counts.

    Every included frame must declare ``lights``, using ``[]`` for a checked
    negative. The caller still needs to verify that all intended frames were
    included; this file cannot infer the desired sampling schedule.
    """
    if not isinstance(data, dict):
        raise ValueError("annotation root must be an object")
    recording_id = data.get("recording_id")
    if not isinstance(recording_id, str) or not recording_id.strip():
        raise ValueError("recording_id must be a non-empty string")
    width, height = _positive_image_size(data.get("image_size"))
    frames = data.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("frames must be a non-empty list including negative frames")

    counts: Counter[str] = Counter()
    frame_ids: set[int] = set()
    image_paths: set[Path] = set()
    previous_frame_id = -1
    previous_timestamp = -1.0
    resolved_root = recording_dir.resolve()
    for position, frame in enumerate(frames):
        location = f"frames[{position}]"
        if not isinstance(frame, dict):
            raise ValueError(f"{location} must be an object")
        frame_id = frame.get("frame_id")
        if type(frame_id) is not int or frame_id < 0 or frame_id in frame_ids:
            raise ValueError(f"{location}.frame_id must be a unique non-negative integer")
        if frame_id <= previous_frame_id:
            raise ValueError(f"{location}.frame_id must increase through the recording")
        frame_ids.add(frame_id)
        previous_frame_id = frame_id
        timestamp = frame.get("timestamp_s")
        if type(timestamp) not in (int, float) or not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError(f"{location}.timestamp_s must be finite and non-negative")
        if timestamp <= previous_timestamp:
            raise ValueError(f"{location}.timestamp_s must increase through the recording")
        previous_timestamp = timestamp
        image_path = frame.get("image_path")
        if not isinstance(image_path, str) or not image_path:
            raise ValueError(f"{location}.image_path must be a relative RGB image path")
        relative_image = Path(image_path)
        if relative_image.is_absolute():
            raise ValueError(f"{location}.image_path must be relative to the recording")
        image = (resolved_root / relative_image).resolve()
        if not image.is_relative_to(resolved_root) or not image.is_file():
            raise ValueError(f"{location}.image_path must name an image in the recording")
        if image in image_paths:
            raise ValueError(f"{location}.image_path must be unique within the recording")
        image_paths.add(image)
        lights = frame.get("lights")
        if not isinstance(lights, list):
            raise ValueError(f"{location}.lights must be a list (empty for negatives)")
        counts["frames"] += 1
        if not lights:
            counts["negative_frames"] += 1
        for light_index, light in enumerate(lights):
            light_location = f"{location}.lights[{light_index}]"
            if not isinstance(light, dict):
                raise ValueError(f"{light_location} must be an object")
            _bbox(light.get("bbox_xyxy"), width, height, light_location)
            for field, allowed in (
                ("state", STATES),
                ("relevance", RELEVANCES),
                ("visibility", VISIBILITIES),
                ("label_source", LABEL_SOURCES),
            ):
                label = light.get(field)
                if not isinstance(label, str) or label not in allowed:
                    raise ValueError(f"{light_location}.{field} must be one of {sorted(allowed)}")
            counts["heads"] += 1
            counts[f"state:{light['state']}"] += 1
            counts[f"relevance:{light['relevance']}"] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, help="JSON labels in a recording folder")
    args = parser.parse_args()
    data = json.loads(args.annotations.read_text(encoding="utf-8"))
    counts = validate_annotations(data, args.annotations.parent)
    print(json.dumps(dict(sorted(counts.items())), indent=2))


if __name__ == "__main__":
    main()

"""Export recordings for two-stage traffic-sign recognition.

The Webots recorder intentionally stores the project-facing category
``speed_limit`` rather than pretending it has read the printed number.  This exporter
therefore creates two related datasets: a YOLO detector with generic ``stop`` and
``speed_limit`` classes, and speed-panel crops grouped into ``45``, ``55`` and ``65``
directories for a later classifier.  The operator declares the known speed value for
each recording, and the source recording is never edited.

Recordings, rather than individual frames, are assigned to train/validation/test
splits.  This prevents adjacent frames from the same drive appearing on both sides of
an evaluation split.

Example::

    python -m tools.export_sign_dataset \
        --output data/sign_recognition \
        --recording train=tests/data/recordings/01_left_bend_clear \
        --recording test=tests/data/recordings/05_cluttered_left_bend \
        --speed-limit-value 01_left_bend_clear=45 \
        --speed-limit-value 05_cluttered_left_bend=45

The classifier crops are stored under ``speed_classifier/<split>/<value>/``.  Record
independent train, validation and test drives for every numeric class before presenting
the classifier as a general result.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import cv2

DETECTOR_CLASS_NAMES = ("stop", "speed_limit")
DETECTOR_CLASS_ID = {name: index for index, name in enumerate(DETECTOR_CLASS_NAMES)}
VALID_SPLITS = frozenset({"train", "val", "test"})
SUPPORTED_SPEED_LIMITS = frozenset({45, 55, 65})
SPEED_CLASS_NAMES = tuple(str(speed) for speed in sorted(SUPPORTED_SPEED_LIMITS))


def _parse_assignment(value: str, *, option: str) -> tuple[str, str]:
    """Parse one ``NAME=VALUE`` command-line assignment."""
    name, separator, assigned = value.partition("=")
    if not separator or not name.strip() or not assigned.strip():
        raise argparse.ArgumentTypeError(f"{option} must use NAME=VALUE, got {value!r}")
    return name.strip(), assigned.strip()


def parse_recording(value: str) -> tuple[str, Path]:
    """Parse ``SPLIT=PATH`` while rejecting frame-level or unknown splits."""
    split, path = _parse_assignment(value, option="--recording")
    if split not in VALID_SPLITS:
        choices = ", ".join(sorted(VALID_SPLITS))
        raise argparse.ArgumentTypeError(f"split must be one of {choices}, got {split!r}")
    return split, Path(path)


def parse_speed_limit(value: str) -> tuple[str, int]:
    """Parse ``RECORDING=KMH`` for one known numeric speed-limit class."""
    recording, raw_value = _parse_assignment(value, option="--speed-limit-value")
    try:
        speed_kmh = int(raw_value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"speed limit must be an integer, got {raw_value!r}"
        ) from error
    if speed_kmh not in SUPPORTED_SPEED_LIMITS:
        choices = ", ".join(str(speed) for speed in sorted(SUPPORTED_SPEED_LIMITS))
        raise argparse.ArgumentTypeError(f"speed limit must be one of {choices}, got {speed_kmh}")
    return recording, speed_kmh


def normalise_bbox(
    bbox: list[float] | tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """Convert a pixel ``xyxy`` box to clamped YOLO ``cx, cy, w, h`` values."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    if len(bbox) != 4 or not all(math.isfinite(float(value)) for value in bbox):
        raise ValueError(f"bbox must contain four finite values, got {bbox!r}")

    x1, y1, x2, y2 = (float(value) for value in bbox)
    x1 = min(float(image_width), max(0.0, x1))
    y1 = min(float(image_height), max(0.0, y1))
    x2 = min(float(image_width), max(0.0, x2))
    y2 = min(float(image_height), max(0.0, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox has no positive area after clamping: {bbox!r}")

    return (
        ((x1 + x2) / 2.0) / image_width,
        ((y1 + y2) / 2.0) / image_height,
        (x2 - x1) / image_width,
        (y2 - y1) / image_height,
    )


def crop_bbox(
    image,
    bbox: list[float] | tuple[float, float, float, float],
):
    """Return the annotated pixel crop after clamping it to ``image`` bounds."""
    if image is None or image.ndim < 2:
        raise ValueError("cannot crop an unreadable image")
    image_height, image_width = image.shape[:2]
    centre_x, centre_y, width, height = normalise_bbox(bbox, image_width, image_height)
    x1 = max(0, int(math.floor((centre_x - width / 2.0) * image_width)))
    y1 = max(0, int(math.floor((centre_y - height / 2.0) * image_height)))
    x2 = min(image_width, int(math.ceil((centre_x + width / 2.0) * image_width)))
    y2 = min(image_height, int(math.ceil((centre_y + height / 2.0) * image_height)))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError(f"bbox produced an empty crop: {bbox!r}")
    return crop


def _target_class(sign: dict, speed_limit_kmh: int | None, recording: str) -> str | None:
    """Map one project sign label to the generic detector class."""
    sign_class = sign.get("class")
    if sign_class == "stop":
        return "stop"
    if sign_class != "speed_limit":
        return None
    if speed_limit_kmh is None:
        raise ValueError(
            f"recording {recording!r} contains speed_limit labels but has no declared "
            "--speed-limit-value"
        )
    return "speed_limit"


def export_dataset(
    recordings: list[tuple[str, Path]],
    output: Path,
    speed_limit_values: dict[str, int],
) -> dict:
    """Export detector frames and classifier crops, returning their manifest."""
    if not recordings:
        raise ValueError("at least one recording is required")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory must be empty: {output}")

    seen_paths: set[Path] = set()
    seen_names: set[str] = set()
    manifest_recordings: list[dict] = []
    detector_totals = {name: 0 for name in DETECTOR_CLASS_NAMES}
    classifier_totals = {name: 0 for name in SPEED_CLASS_NAMES}

    for split, recording in recordings:
        if split not in VALID_SPLITS:
            raise ValueError(f"unknown split {split!r}")
        resolved = recording.resolve()
        if resolved in seen_paths:
            raise ValueError(f"recording assigned more than once: {recording}")
        seen_paths.add(resolved)

        recording_name = recording.name
        if recording_name in seen_names:
            raise ValueError(f"recording names must be unique, duplicated {recording_name!r}")
        seen_names.add(recording_name)

        labels_path = recording / "labels.json"
        if not labels_path.is_file():
            raise FileNotFoundError(f"recording has no labels.json: {recording}")
        metadata = json.loads(labels_path.read_text(encoding="utf-8"))
        image_size = metadata.get("image_size")
        if (
            not isinstance(image_size, list)
            or len(image_size) != 2
            or not all(isinstance(value, int) and value > 0 for value in image_size)
        ):
            raise ValueError(f"recording {recording_name!r} has invalid image_size")
        image_width, image_height = image_size
        speed_limit_kmh = speed_limit_values.get(recording_name)

        image_output = output / "images" / split
        label_output = output / "labels" / split
        image_output.mkdir(parents=True, exist_ok=True)
        label_output.mkdir(parents=True, exist_ok=True)
        classifier_outputs = {
            class_name: output / "speed_classifier" / split / class_name
            for class_name in SPEED_CLASS_NAMES
        }
        for directory in classifier_outputs.values():
            directory.mkdir(parents=True, exist_ok=True)

        frame_count = 0
        detector_counts = {name: 0 for name in DETECTOR_CLASS_NAMES}
        classifier_counts = {name: 0 for name in SPEED_CLASS_NAMES}
        for frame in sorted(metadata.get("frames", []), key=lambda item: item["frame_id"]):
            frame_id = int(frame["frame_id"])
            stem = f"{recording_name}__{frame_id:06d}"
            source_image = recording / "rgb" / f"{frame_id:06d}.png"
            if not source_image.is_file():
                raise FileNotFoundError(f"recording image is missing: {source_image}")
            shutil.copy2(source_image, image_output / f"{stem}.png")

            lines: list[str] = []
            source_pixels = None
            for sign_index, sign in enumerate(frame.get("signs", [])):
                class_name = _target_class(sign, speed_limit_kmh, recording_name)
                if class_name is None:
                    continue
                box = normalise_bbox(sign["bbox"], image_width, image_height)
                lines.append(
                    f"{DETECTOR_CLASS_ID[class_name]} " + " ".join(f"{value:.8f}" for value in box)
                )
                detector_counts[class_name] += 1
                detector_totals[class_name] += 1

                if class_name == "speed_limit":
                    classifier_class = str(speed_limit_kmh)
                    if source_pixels is None:
                        source_pixels = cv2.imread(str(source_image), cv2.IMREAD_COLOR)
                        if source_pixels is None:
                            raise ValueError(f"recording image is unreadable: {source_image}")
                        if source_pixels.shape[:2] != (image_height, image_width):
                            raise ValueError(
                                f"recording image size disagrees with labels.json: {source_image}"
                            )
                    crop = crop_bbox(source_pixels, sign["bbox"])
                    crop_path = (
                        classifier_outputs[classifier_class] / f"{stem}__sign{sign_index:02d}.png"
                    )
                    if not cv2.imwrite(str(crop_path), crop):
                        raise OSError(f"could not write classifier crop: {crop_path}")
                    classifier_counts[classifier_class] += 1
                    classifier_totals[classifier_class] += 1

            (label_output / f"{stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )
            frame_count += 1

        manifest_recordings.append(
            {
                "name": recording_name,
                "source": str(resolved),
                "split": split,
                "speed_limit_kmh": speed_limit_kmh,
                "frames": frame_count,
                "labels": detector_counts,
                "classifier_crops": classifier_counts,
            }
        )

    splits = sorted({split for split, _ in recordings})
    # Ultralytics resolves a relative ``path`` against its configured datasets
    # directory/current process rather than reliably against this YAML file.  The
    # exported dataset is a local, git-ignored artifact, so record its resolved root
    # explicitly and avoid a silent lookup in the repository root.
    dataset_root = output.resolve().as_posix()
    yaml_lines = [f"path: {json.dumps(dataset_root)}"]
    yaml_lines.extend(f"{split}: images/{split}" for split in splits)
    yaml_lines.append("names:")
    yaml_lines.extend(f"  {index}: {name}" for index, name in enumerate(DETECTOR_CLASS_NAMES))
    (output / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    manifest = {
        "classes": list(DETECTOR_CLASS_NAMES),
        "speed_classifier_classes": list(SPEED_CLASS_NAMES),
        "split_unit": "recording",
        "source_recordings_are_unchanged": True,
        "recordings": manifest_recordings,
        "label_totals": detector_totals,
        "classifier_crop_totals": classifier_totals,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    """Parse command-line arguments and export the requested recordings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--recording",
        type=parse_recording,
        action="append",
        required=True,
        metavar="SPLIT=PATH",
        help="Assign one complete recording to train, val, or test; repeat as needed.",
    )
    parser.add_argument(
        "--speed-limit-value",
        type=parse_speed_limit,
        action="append",
        default=[],
        metavar="RECORDING=KMH",
        help="Declare the known printed value for a recording containing a speed sign.",
    )
    args = parser.parse_args()
    speed_limit_values = dict(args.speed_limit_value)
    if len(speed_limit_values) != len(args.speed_limit_value):
        parser.error("each recording may have only one --speed-limit-value")
    try:
        manifest = export_dataset(args.recording, args.output, speed_limit_values)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

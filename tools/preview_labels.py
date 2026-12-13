"""Draw recorded labels onto the recorded frames, so they can be eyeballed.

A recording is only trustworthy if the boxes land on the objects. This renders each
frame with its bounding boxes, class names and distances burnt in, which is the cheapest
way to catch a convention error: a box offset by half its own size is obvious in a
picture and invisible in a JSON file.

Usage::

    python tools/preview_labels.py --data /tmp/smoke --out /tmp/smoke/preview
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def annotate(image: np.ndarray, objects: list[dict], scale: int = 3) -> np.ndarray:
    """Draw one frame's labelled objects onto an upscaled copy of it.

    Args:
        image: The recorded frame as an ``(H, W, 3)`` RGB array.
        objects: The ``objects`` list for this frame from ``labels.json``.
        scale: Integer upscale factor, so 256x128 frames are legible.

    Returns:
        A BGR image ready for ``cv2.imwrite``.
    """
    canvas = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    for obj in objects:
        x_min, y_min, x_max, y_max = (v * scale for v in obj["bbox"])
        cv2.rectangle(canvas, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 255, 255), 1)
        label = f"{obj['model']} {obj['distance_m']:.2f}m"
        cv2.putText(
            canvas,
            label,
            (int(x_min), max(9, int(y_min) - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def main() -> None:
    """Render every recorded frame with its labels drawn on top."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Recording directory")
    parser.add_argument("--out", type=Path, default=None, help="Where to write previews")
    parser.add_argument(
        "--stride", type=int, default=1, help="Render one frame in N, for a long recording"
    )
    args = parser.parse_args()

    out = args.out or args.data / "preview"
    out.mkdir(parents=True, exist_ok=True)

    labels = json.loads((args.data / "labels.json").read_text(encoding="utf-8"))
    # Context and surfaces are skipped: neither is a project target, and a road box covers
    # most of the frame. Signs are included because they are a project target.
    by_frame = {f["frame_id"]: [*f["objects"], *f.get("signs", [])] for f in labels["frames"]}

    written = 0
    for path in sorted((args.data / "rgb").glob("*.png"))[:: args.stride]:
        frame_id = int(path.stem)
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        cv2.imwrite(str(out / path.name), annotate(image, by_frame.get(frame_id, [])))
        written += 1

    print(f"wrote {written} annotated frames to {out}")
    print(f"image size {labels['image_size']}, distance is {labels['distance_convention']}")


if __name__ == "__main__":
    main()

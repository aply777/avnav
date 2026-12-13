"""Create a train-only, stratified human-review queue for tiny light crops.

This is an audit aid, not a label generator. The colour in the metadata is a
simulator-derived *candidate*; reviewers must inspect the RGB before approving
it. Validation, test, and independent Webots recordings are never read.
"""

from __future__ import annotations

import argparse
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from tools.prepare_traffic_light_crops import (
    COLOURS,
    _experimental_tiny_candidate,
    tiny_priority_reasons,
)

IMAGE_SIZE = (640, 320)  # avnav_det_v1 camera resolution
BANDS = ("<40 m", "40-60 m", ">=60 m", "unknown")


def _distance_band(distance_m: float | None) -> str:
    if distance_m is None:
        return "unknown"
    if distance_m < 40:
        return "<40 m"
    return "40-60 m" if distance_m < 60 else ">=60 m"


def build_audit_queue(source: Path, *, include_priority: bool = False) -> dict[str, object]:
    """Balance recordings/colours, optionally adding visibly weak train candidates."""
    meta_dir = source / "meta" / "train"
    image_dir = source / "images" / "train"
    if not meta_dir.is_dir() or not image_dir.is_dir():
        raise FileNotFoundError("expected avnav_det_v1 train metadata and RGB images")
    groups: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
    priority_rows: list[dict[str, object]] = []
    candidate_count = 0
    for meta_path in sorted(meta_dir.glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        recording = meta["recording"]
        image_path = image_dir / f"{meta_path.stem}.png"
        rgb_image = None
        for index, item in enumerate(meta.get("dropped_instances", [])):
            box = _experimental_tiny_candidate(item, IMAGE_SIZE)
            if box is None:
                continue
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            candidate_count += 1
            state = item["traffic_light_state"]
            band = _distance_band(item.get("distance_m"))
            row: dict[str, object] = {
                "source_split": "train",
                "recording": recording,
                "frame_id": meta["frame_id"],
                "source_image": str(image_path.resolve()),
                "visible_bbox": list(box),
                "visible_pixels": item["visible_pixels"],
                "distance_m": item.get("distance_m"),
                "distance_band": band,
                "candidate_state": state,
                "raw_state": item["traffic_light_state_raw"],
                "def_name": item.get("def_name"),
                "object_index": index,
                "reviewed_state": None,
                "review_notes": "",
            }
            if include_priority:
                if rgb_image is None:
                    with Image.open(image_path) as image:
                        rgb_image = image.convert("RGB")
                reasons = tiny_priority_reasons(box, state, rgb_image)
                row["triage_reasons"] = reasons
                if reasons:
                    priority_rows.append(row)
            groups[(recording, state, band)].append(row)

    recordings = sorted({key[0] for key in groups})
    selected: list[dict[str, object]] = []
    for recording_index, recording in enumerate(recordings):
        for state_index, state in enumerate(COLOURS):
            start = (recording_index + state_index) % 3
            preferred = (*BANDS[start:3], *BANDS[:start], "unknown")
            choices = next(
                (
                    groups[(recording, state, band)]
                    for band in preferred
                    if groups[(recording, state, band)]
                ),
                [],
            )
            if not choices:
                continue
            ordered = sorted(
                choices,
                key=lambda row: (
                    int(row["frame_id"]),
                    str(row["def_name"]),
                    int(row["object_index"]),
                ),
            )
            selected.append(ordered[len(ordered) // 2])

    balanced_count = len(selected)
    if include_priority:
        selected_keys = {
            (row["recording"], row["frame_id"], row["object_index"]) for row in selected
        }
        for row in priority_rows:
            key = (row["recording"], row["frame_id"], row["object_index"])
            if key not in selected_keys:
                selected.append(row)
                selected_keys.add(key)

    return {
        "source_dataset": "avnav_det_v1",
        "source_split": "train",
        "purpose": "manual audit only; candidate states are not verified labels",
        "sampling": "one per recording and colour, cycling available distance bands"
        + ("; plus edge-clipped or dim candidates for manual triage" if include_priority else ""),
        "candidate_count": candidate_count,
        "recording_count": len(recordings),
        "balanced_sample_count": balanced_count,
        "priority_candidate_count": len(priority_rows),
        "priority_extra_count": len(selected) - balanced_count,
        "sample_count": len(selected),
        "sample_counts_by_state": dict(Counter(row["candidate_state"] for row in selected)),
        "sample_counts_by_distance": dict(Counter(row["distance_band"] for row in selected)),
        "items": selected,
    }


def render_audit_html(report: dict[str, object], output: Path) -> None:
    """Show original RGB and a pixelated zoom without altering the source image."""
    cards = []
    for index, row in enumerate(report["items"]):
        x1, y1, x2, y2 = row["visible_bbox"]
        image_uri = html.escape(Path(row["source_image"]).as_uri(), quote=True)
        centre_x = (x1 + x2) / 2
        centre_y = (y1 + y2) / 2
        zoom_x = 80 - centre_x * 16
        zoom_y = 80 - centre_y * 16
        title = html.escape(
            f"{index + 1}. {row['recording']} / {row['candidate_state']} / "
            f"{row['distance_band']} / frame {row['frame_id']}"
        )
        reasons = row.get("triage_reasons") or []
        priority = (
            "<p>Priority triage: " + html.escape(", ".join(reasons)) + "</p>" if reasons else ""
        )
        cards.append(
            f'<article data-index="{index}"><h2>{title}</h2>'
            + priority
            + '<div class="views"><div class="frame">'
            f'<img loading="lazy" src="{image_uri}" width="320" height="160" alt="Original RGB">'
            f'<span class="box" style="left:{x1 / 2:.1f}px;top:{y1 / 2:.1f}px;'
            f'width:{max(2, (x2 - x1) / 2):.1f}px;height:{max(2, (y2 - y1) / 2):.1f}px"></span>'
            "</div>"
            f'<div class="zoom" style="background-image:url(\'{image_uri}\');'
            f'background-position:{zoom_x:.1f}px {zoom_y:.1f}px"></div></div>'
            f"<p>Box [{x1}, {y1}, {x2}, {y2}], {row['visible_pixels']} visible pixels. "
            f'<a href="{image_uri}">Open original</a></p>'
            '<label>Review: <select><option value="">Pending</option>'
            '<option value="red">Red</option><option value="amber">Amber</option>'
            '<option value="green">Green</option><option value="unreadable">Unreadable</option>'
            '<option value="wrong_box">Wrong box</option></select></label> '
            '<label>Notes: <input type="text"></label></article>'
        )
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Tiny light audit</title>'
        "<style>body{font:15px system-ui;margin:24px;max-width:1000px}"
        "article{border:1px solid #bbb;padding:14px;margin:16px 0;border-radius:8px}"
        "h2{font-size:16px}.views{display:flex;gap:16px;align-items:center}"
        ".frame{width:320px;height:160px;position:relative}.box{position:absolute;"
        "border:2px solid magenta;box-sizing:border-box}.zoom{width:160px;height:160px;"
        "border:1px solid #777;background-size:10240px 5120px;"
        "image-rendering:pixelated}input{width:300px}</style>"
        "<h1>Tiny traffic-light training candidate audit</h1>"
        "<p>Simulator colour is a candidate only. Inspect the original RGB and choose"
        " red, amber, green, unreadable, or wrong box. Export your reviews before"
        " closing the page; this HTML does not change the training data.</p>"
        '<button onclick="exportReviews()">Download review decisions</button>'
        + "".join(cards)
        + "<script>function exportReviews(){const reviews=["
        '...document.querySelectorAll("article")].map('
        'a=>({index:Number(a.dataset.index),reviewed_state:a.querySelector("select").value||null,'
        'review_notes:a.querySelector("input").value}));const blob=new Blob('
        '[JSON.stringify({reviews},null,2)],{type:"application/json"});const link='
        'document.createElement("a");link.href=URL.createObjectURL(blob);'
        'link.download="tiny_train_audit_reviews.json";link.click();'
        "URL.revokeObjectURL(link.href)}</script></html>"
    )
    output.write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/avnav_det_v1"))
    parser.add_argument(
        "--output", type=Path, default=Path("runs/traffic_light/tiny_train_audit.json")
    )
    parser.add_argument(
        "--include-priority",
        action="store_true",
        help="Append train-only edge-clipped or dim candidates not in the balanced sample; "
        "for manual triage, not automatic relabelling.",
    )
    args = parser.parse_args()
    html_output = args.output.with_suffix(".html")
    if args.output.exists() or html_output.exists():
        raise FileExistsError(f"refusing to overwrite an existing review queue: {args.output}")
    report = build_audit_queue(args.source, include_priority=args.include_priority)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    render_audit_html(report, html_output)
    print(
        f"Selected {report['sample_count']} of {report['candidate_count']} train candidates "
        f"from {report['recording_count']} recordings: {args.output} and {html_output}"
    )


if __name__ == "__main__":
    main()

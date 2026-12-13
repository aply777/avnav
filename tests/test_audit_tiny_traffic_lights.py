"""The tiny-light review queue must not draw from held-out data."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from tools.audit_tiny_traffic_lights import build_audit_queue, render_audit_html


def _example(root: Path, recording: str, state: str, band: int) -> None:
    stem = f"{recording}_{state}_{band}"
    meta_dir = root / "meta" / "train"
    image_dir = root / "images" / "train"
    meta_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (640, 320), "black").save(image_dir / f"{stem}.png")
    raw = "orange" if state == "amber" else state
    meta = {
        "recording": recording,
        "frame_id": band * 10,
        "dropped_instances": [
            {
                "class_name": "traffic_light",
                "dropped_reason": "short_side_under_4",
                "traffic_light_state": state,
                "traffic_light_state_raw": raw,
                "visible_bbox": [2, 3, 5, 11],
                "visible_pixels": 24,
                "distance_m": (30, 50, 70)[band],
            }
        ],
    }
    (meta_dir / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")


def test_review_queue_balances_recordings_colours_and_distances(tmp_path: Path) -> None:
    for recording in ("r0", "r1", "r2"):
        for state in ("red", "amber", "green"):
            for band in range(3):
                _example(tmp_path, recording, state, band)

    report = build_audit_queue(tmp_path)

    assert report["candidate_count"] == 27
    assert report["recording_count"] == 3
    assert report["sample_count"] == 9
    assert report["sample_counts_by_state"] == {"red": 3, "amber": 3, "green": 3}
    assert report["sample_counts_by_distance"] == {
        "<40 m": 3,
        "40-60 m": 3,
        ">=60 m": 3,
    }
    assert {(r["recording"], r["candidate_state"]) for r in report["items"]} == {
        (recording, state)
        for recording in ("r0", "r1", "r2")
        for state in ("red", "amber", "green")
    }
    assert all(
        r["source_split"] == "train" and r["reviewed_state"] is None for r in report["items"]
    )

    html_path = tmp_path / "audit.html"
    render_audit_html(report, html_path)
    page = html_path.read_text(encoding="utf-8")
    assert "Download review decisions" in page
    assert 'value="unreadable"' in page
    assert "file:///" in page
    assert page.count("<article") == 9


def test_priority_queue_adds_dim_candidates_without_changing_labels(tmp_path: Path) -> None:
    for band in range(3):
        _example(tmp_path, "recording", "green", band)

    report = build_audit_queue(tmp_path, include_priority=True)

    assert report["balanced_sample_count"] == 1
    assert report["priority_candidate_count"] == 3
    assert report["priority_extra_count"] == 2
    assert report["sample_count"] == 3
    assert all(row["triage_reasons"] == ["weak_expected_channel"] for row in report["items"])
    assert all(row["reviewed_state"] is None for row in report["items"])


def test_priority_queue_flags_edge_clipping_even_with_bright_pixels(tmp_path: Path) -> None:
    _example(tmp_path, "edge", "green", 0)
    meta_path = tmp_path / "meta/train/edge_green_0.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["dropped_instances"][0]["visible_bbox"] = [0, 3, 3, 11]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    image_path = tmp_path / "images/train/edge_green_0.png"
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    image.putpixel((1, 5), (0, 255, 0))
    image.save(image_path)

    report = build_audit_queue(tmp_path, include_priority=True)

    assert report["priority_candidate_count"] == 1
    assert report["items"][0]["triage_reasons"] == ["clipped_at_image_edge"]

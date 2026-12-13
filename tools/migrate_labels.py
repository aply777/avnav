"""Bring existing recording labels into the project target taxonomy.

Raw Webots recognition labels use simulator model names. The project instead evaluates
detector targets (vehicle, pedestrian, obstacle) and traffic-sign targets separately.
This script splits old label files into ``objects``, ``signs``, ``context`` and
``surfaces`` while preserving the original ``model`` on every entry.

Usage::

    python tools/migrate_labels.py /tmp/road/*/labels.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    # Import as a package when called by tests or another repository module.
    from tools.record_dataset import label_partition
except ModuleNotFoundError:
    # ``python tools/migrate_labels.py`` puts tools/, not the repository root, on sys.path.
    from record_dataset import label_partition


WORLD_BY_RUN = {
    "01_left_bend_clear": "avnav_baseline.wbt",
    "02_left_bend_drift_left": "avnav_baseline.wbt",
    "03_left_bend_drift_right_SLOWED": "avnav_baseline.wbt",
    "04_lead_vehicle_approach_stop": "avnav_lead_vehicle.wbt",
    "05_cluttered_left_bend": "avnav_cluttered.wbt",
    "06_right_bend": "avnav_right_bend.wbt",
}
"""Which world each of the six original recordings came from.

Needed only for those six. They predate the recorder asking the simulator for its own
world path, so the association is written down once here. Anything recorded since says
which world it came from in its own metadata.
"""


def migrate(path: Path) -> tuple[int, int]:
    """Split raw recognition entries into project-facing label partitions.

    Args:
        path: The ``labels.json`` to rewrite in place.

    Returns:
        The number of frames changed and entries relabelled. A file already carrying all
        four partitions is left unchanged.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    frames = data.get("frames", [])
    partitions_required = {"objects", "signs", "context", "surfaces"}
    if not frames or partitions_required <= set(frames[0]):
        return 0, 0

    relabelled = 0
    for frame in frames:
        raw_entries = [*frame.get("objects", []), *frame.get("surfaces", [])]
        partitions = {"objects": [], "signs": [], "context": [], "surfaces": []}
        for entry in raw_entries:
            partition, project_class = label_partition(entry["model"])
            entry = dict(entry)
            if project_class is None:
                entry.pop("class", None)
            else:
                entry["class"] = project_class
            partitions[partition].append(entry)
            relabelled += 1
        frame.update(partitions)

    data["objects"] = "detector targets with class vehicle, pedestrian, or obstacle"
    data["signs"] = "traffic-sign targets with class speed_limit, stop, yield, or unknown"
    data["context"] = (
        "recognised scene context outside the baseline target taxonomy; never scored as a "
        "detector or sign target"
    )
    data["surfaces"] = (
        "road and lane markings, whose boxes span most of the frame and are not "
        "detection targets; use the segmentation mask for these"
    )
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return len(frames), relabelled


def add_lane_offsets(path: Path) -> tuple[int, str | None]:
    """Fill in ``lane_offset_true`` for every frame of a recording.

    This is what ``LaneResult.lateral_offset`` is measured against. Through the bend it
    cannot be had from the ego position alone: the lane centre is an arc, so the truth
    needs the route geometry and the direction of travel. Deriving it once here beats
    leaving each consumer to work it out and arrive somewhere slightly different.

    Args:
        path: The ``labels.json`` to rewrite in place.

    Returns:
        The number of frames filled, and the world used, or ``None`` if it is unknown.
    """
    from avnav.core.evaluation.route import lane_offset_for_world

    data = json.loads(path.read_text(encoding="utf-8"))
    world = data.get("world") or WORLD_BY_RUN.get(path.parent.name)
    if world is None:
        return 0, None

    filled = 0
    for frame in data.get("frames", []):
        pose = frame.get("ego_position")
        if not pose:
            continue
        frame["lane_offset_true"] = lane_offset_for_world(pose[0], pose[1], world)
        filled += 1

    data.setdefault("world", world)
    data["lane_offset_true"] = (
        "metres from the ego lane centre, positive to its left, "
        "per avnav.core.evaluation.route; evaluation only"
    )
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return filled, world


def main() -> None:
    """Migrate every labels file given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path, nargs="+", help="labels.json files to rewrite")
    args = parser.parse_args()

    for path in args.labels:
        frames, relabelled = migrate(path)
        if frames:
            print(f"{path}: relabelled {relabelled} entries across {frames} frames")

        filled, world = add_lane_offsets(path)
        if world is None:
            print(f"{path}: world unknown, lane offsets not filled")
        else:
            print(f"{path}: lane offsets for {filled} frames against {world}")


if __name__ == "__main__":
    main()

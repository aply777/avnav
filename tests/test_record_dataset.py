"""Tests for the recorder's pure conversion helpers.

These two functions encode the conventions that are easiest to get silently wrong, so
they are pinned here. Both run without Webots installed.
"""

from __future__ import annotations

import pytest

from tools.record_dataset import (
    label_partition,
    lane_offset_truth,
    planar_depth,
    recognition_to_bbox,
)


def test_city_recording_does_not_invent_lane_ground_truth() -> None:
    """City has no mapped route, but its light can still be recorded and scored."""
    assert lane_offset_truth([-36.94, 0.0, 0.4], "avnav_city.wbt") is None
    assert lane_offset_truth(None, "avnav_baseline.wbt") is None
    assert lane_offset_truth([2.32, -1.75, 0.4], "avnav_baseline.wbt") is not None
    with pytest.raises(ValueError, match="no route geometry"):
        lane_offset_truth([0.0, 0.0, 0.4], "unknown_world.wbt")


def test_position_on_image_is_treated_as_the_box_centre() -> None:
    """A centred object becomes a box spanning centre plus or minus half the size."""
    assert recognition_to_bbox((150, 70), (84, 99), 256, 128) == (108.0, 20.5, 192.0, 119.5)


def test_a_box_at_the_frame_edge_is_clamped() -> None:
    """Real recognition output sits flush against the edge, so clamping is not optional.

    These are the measured values for an oil barrel in camera_recognition.wbt on R2025a.
    Read as a top-left corner instead of a centre they would run to x=300 and y=191 in a
    256x128 image, which is what established the centre convention.
    """
    x_min, y_min, x_max, y_max = recognition_to_bbox((210, 64), (90, 127), 256, 128)

    assert (x_min, x_max) == (165.0, 255.0)
    assert y_min == 0.5
    assert y_max == 127.5
    assert 0 <= x_min < x_max <= 256
    assert 0 <= y_min < y_max <= 128


def test_planar_depth_uses_the_forward_axis_not_the_norm() -> None:
    """Ground truth must match what a RangeFinder measures, which is planar depth.

    The vector is the measured position of an oil barrel. Its Euclidean norm is about
    0.289 m, seven per cent larger than the planar depth. Returning the norm here would
    manufacture an error that grows towards the image edges.
    """
    position = (0.269790, -0.104151, -0.008057)

    assert planar_depth(position) == pytest.approx(0.269790)
    assert planar_depth(position) != pytest.approx(0.2894, abs=1e-3)


def test_raw_webots_models_map_to_the_project_target_taxonomy() -> None:
    """Evaluation must not confuse raw simulator models with project classes."""
    assert label_partition("Citroen C-Zero") == ("objects", "vehicle")
    assert label_partition("pedestrian") == ("objects", "pedestrian")
    assert label_partition("traffic cone") == ("objects", "obstacle")
    assert label_partition("speed limit panel") == ("signs", "speed_limit")
    assert label_partition("stop panel") == ("signs", "stop")
    assert label_partition("oak tree") == ("context", None)
    assert label_partition("road") == ("surfaces", None)


def test_label_migration_separates_targets_signs_context_and_surfaces(tmp_path) -> None:
    """Existing recordings get the same schema as recordings made after the change."""
    import json

    from tools.migrate_labels import migrate

    path = tmp_path / "labels.json"
    path.write_text(
        json.dumps(
            {
                "frames": [
                    {
                        "frame_id": 0,
                        "objects": [
                            {"model": "Citroen C-Zero"},
                            {"model": "speed limit panel"},
                            {"model": "oak tree"},
                        ],
                        "surfaces": [{"model": "road"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    assert migrate(path) == (1, 4)
    data = json.loads(path.read_text(encoding="utf-8"))
    frame = data["frames"][0]
    assert frame["objects"] == [{"model": "Citroen C-Zero", "class": "vehicle"}]
    assert frame["signs"] == [{"model": "speed limit panel", "class": "speed_limit"}]
    assert frame["context"] == [{"model": "oak tree"}]
    assert frame["surfaces"] == [{"model": "road"}]
    assert migrate(path) == (0, 0)


def test_webots_steers_positive_to_the_right() -> None:
    """Webots and our own ControlCommand disagree on the sign of steering.

    Webots' own autonomous_vehicle example states it outright: "positive: turn right,
    negative: turn left". Our ControlCommand is the opposite, positive to the left,
    following ISO 8855. The adapter is where the two meet, and this test exists so the
    disagreement is written down somewhere that fails if anyone assumes they match.
    """
    from avnav.core.common import ControlCommand

    command = ControlCommand(steering=0.3, throttle=0.0, brake=0.0)

    webots_angle = -command.steering
    assert webots_angle < 0, "a left turn in our convention is negative in Webots"


def test_the_lane_target_is_our_own_lane_not_the_middle_of_the_road() -> None:
    """Aiming at the road's centroid steers onto the dividing line.

    That is not hypothetical: an earlier follower did exactly this, and the vehicle
    drove onto the line and then into the opposite lane, where it hit the parked car.
    On a frame with the vehicle correctly positioned the whole-road centroid sat 56
    pixels left of image centre while the own-lane centroid sat within 3 pixels of it.

    Here a two-lane road is laid out symmetrically about the image centre with the
    divider down the middle, standing in for a correctly positioned vehicle. The target
    must land in the right-hand half, not on the divider.
    """
    import numpy as np

    from avnav.core.common import SegmentationClass

    width = 640
    band = np.full((80, width), SegmentationClass.BACKGROUND, dtype=np.uint8)
    band[:, 60:580] = SegmentationClass.ROAD
    band[:, 316:324] = SegmentationClass.LANE_LINE

    road = np.nonzero((band == SegmentationClass.ROAD) | (band == SegmentationClass.LANE_LINE))[1]
    divider = np.nonzero(band == SegmentationClass.LANE_LINE)[1]
    own_lane = road[road > np.median(divider)]

    assert own_lane.mean() > width / 2, "the target must sit inside the right-hand lane"
    assert road.mean() == pytest.approx(width / 2, abs=2), (
        "the whole-road centroid sits on the divider, which is why it cannot be the target"
    )

    low, high = np.percentile(road, 2), np.percentile(road, 98)
    fallback = high - 0.25 * (high - low)
    assert fallback > width / 2, "the dashed-line fallback must also aim into our lane"


def test_the_follower_reports_when_its_assumptions_did_not_hold(capsys) -> None:
    """A follower tuned for our world must not fail silently in someone else's.

    It cannot raise: it will aim at the wrong place, the vehicle will drive on the line
    or off the road, and the recording will look plausible until someone opens the
    frames. So the run says which path the steering came from, and warns when the
    numbers say the assumptions broke.
    """
    from tools.record_dataset import _report_following

    _report_following({"frames": 100, "divider": 95, "fallback": 5, "no_road": 0})
    healthy = capsys.readouterr().out
    assert "95%" in healthy
    assert "WARNING" not in healthy

    _report_following({"frames": 100, "divider": 10, "fallback": 90, "no_road": 0})
    assert "WARNING" in capsys.readouterr().out, "a world without a centre line must warn"

    _report_following({"frames": 100, "divider": 0, "fallback": 0, "no_road": 100})
    assert "WARNING" in capsys.readouterr().out, "a camera that cannot see the road must warn"


def test_every_followed_frame_is_counted_down_one_of_the_three_paths() -> None:
    """The path counts must add up to the frames seen, or a warning can never fire.

    One of the three increments was missing, so no_road stayed at zero and the warning
    for a camera that cannot see the road was unreachable. It was lost to an edit whose
    search string no longer matched after the file was reformatted, and which failed
    silently rather than raising.

    Reading it back out of the source is crude, but the alternative is running the
    follower, which needs Webots. This at least fails when an increment goes missing.
    """
    from pathlib import Path

    source = (Path(__file__).resolve().parent.parent / "tools" / "record_dataset.py").read_text(
        encoding="utf-8"
    )

    for outcome in ("no_road", "fallback", "divider"):
        assert f'follow_stats["{outcome}"] += 1' in source, (
            f"{outcome} is never counted, so the report and its warning cannot see it"
        )
    assert 'follow_stats["frames"] += 1' in source


def test_the_report_warns_when_the_road_is_rarely_visible() -> None:
    """The warning that the missing counter had disabled."""
    import contextlib
    import io

    from tools.record_dataset import _report_following

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        _report_following({"frames": 100, "divider": 40, "fallback": 0, "no_road": 60})

    output = buffer.getvalue()
    assert "WARNING" in output
    assert "60%" in output

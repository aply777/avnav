from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from tools.prepare_sign_recording_worlds import (
    ORIGINAL_SIGN_BLOCK,
    PANEL_PROTO,
    SPEED_LIMIT_PROTO,
    prepare_worlds,
    rewrite_speed_limit_panel,
)

WORLDS = Path(__file__).resolve().parent.parent / "worlds"


def _source_world(path: Path) -> Path:
    path.write_text(
        f"#VRML_SIM R2025a utf8\n\n{SPEED_LIMIT_PROTO}\n\n{ORIGINAL_SIGN_BLOCK}\n",
        encoding="utf-8",
    )
    return path


def test_rewrite_adds_explicit_numeric_panel_without_changing_pose() -> None:
    source = f"#VRML_SIM R2025a utf8\n\n{SPEED_LIMIT_PROTO}\n\n{ORIGINAL_SIGN_BLOCK}\n"

    rewritten = rewrite_speed_limit_panel(source, 55)

    assert PANEL_PROTO in rewritten
    assert "speed_limit_55.jpg" in rewritten
    assert 'name "speed limit 55 sign"' in rewritten
    assert "translation 20 -5.5 0" in rewritten
    assert "rotation 0 0 1 3.14159" in rewritten
    assert "held-out test evidence" in rewritten


def test_rewrite_can_move_the_panel_farther_for_small_target_recording() -> None:
    source = f"#VRML_SIM R2025a utf8\n\n{SPEED_LIMIT_PROTO}\n\n{ORIGINAL_SIGN_BLOCK}\n"

    rewritten = rewrite_speed_limit_panel(source, 65, sign_x_m=35.0)

    assert "translation 35 -5.5 0" in rewritten
    assert "at x=35 m" in rewritten
    assert "translation 20 -5.5 0" not in rewritten


def test_prepare_writes_each_speed_but_preserves_source_filenames(tmp_path: Path) -> None:
    baseline = _source_world(tmp_path / "avnav_baseline.wbt")
    cluttered = _source_world(tmp_path / "avnav_cluttered.wbt")
    output = tmp_path / "generated"

    manifest = prepare_worlds([baseline, cluttered], output, [55, 65])

    assert len(manifest["generated_worlds"]) == 4
    for speed in (55, 65):
        for name in ("avnav_baseline.wbt", "avnav_cluttered.wbt"):
            world = output / f"speed_{speed}" / "worlds" / name
            assert world.is_file()
            assert f"speed_limit_{speed}.jpg" in world.read_text(encoding="utf-8")
    saved_manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert saved_manifest == manifest
    assert manifest["held_out_test"] is False
    assert all(item["recommended_split"] == "development" for item in manifest["generated_worlds"])
    assert all(item["sign_x_m"] == 20.0 for item in manifest["generated_worlds"])


def test_prepare_separates_multiple_sign_position_profiles(tmp_path: Path) -> None:
    source = _source_world(tmp_path / "avnav_baseline.wbt")
    output = tmp_path / "generated"

    manifest = prepare_worlds([source], output, [55], sign_x_positions=[28.0, 35.0])

    assert len(manifest["generated_worlds"]) == 2
    assert (output / "speed_55" / "sign_x_28" / "worlds" / "avnav_baseline.wbt").is_file()
    assert (output / "speed_55" / "sign_x_35" / "worlds" / "avnav_baseline.wbt").is_file()
    assert {item["sign_x_m"] for item in manifest["generated_worlds"]} == {28.0, 35.0}


def test_held_out_worlds_are_explicitly_marked_test_only(tmp_path: Path) -> None:
    source = _source_world(tmp_path / "avnav_right_bend.wbt")
    output = tmp_path / "generated"

    manifest = prepare_worlds([source], output, [55, 65], held_out_test=True)

    assert manifest["held_out_test"] is True
    assert "held-out test collection" in manifest["purpose"]
    assert all(item["recommended_split"] == "test" for item in manifest["generated_worlds"])
    for item in manifest["generated_worlds"]:
        world_text = (output / item["world"]).read_text(encoding="utf-8")
        assert "held-out test world" in world_text
        assert "Keep every recording from this world out of training" in world_text


def test_prepare_refuses_a_nonempty_output_directory(tmp_path: Path) -> None:
    source = _source_world(tmp_path / "avnav_baseline.wbt")
    output = tmp_path / "generated"
    output.mkdir()
    (output / "keep.txt").write_text("user data", encoding="utf-8")

    with pytest.raises(ValueError, match="not empty"):
        prepare_worlds([source], output, [55])


def test_prepare_rejects_duplicate_speed_or_source_name(tmp_path: Path) -> None:
    source = _source_world(tmp_path / "avnav_baseline.wbt")

    with pytest.raises(ValueError, match="speed may be requested only once"):
        prepare_worlds([source], tmp_path / "speeds", [55, 55])

    duplicate = tmp_path / "copy" / source.name
    duplicate.parent.mkdir()
    duplicate.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="filename is duplicated"):
        prepare_worlds([source, duplicate], tmp_path / "sources", [55])

    with pytest.raises(ValueError, match="sign x position may be requested only once"):
        prepare_worlds([source], tmp_path / "positions", [55], sign_x_positions=[35.0, 35.0])


def _pose(world_text: str, def_name: str) -> tuple[float, float, float]:
    """World ``(x, y, yaw)`` of a top-level node from its translation and z rotation."""
    block = world_text[world_text.index(f"DEF {def_name} ") :]
    x, y = (float(v) for v in re.search(r"translation ([-\d.]+) ([-\d.]+)", block).groups())
    yaw = float(re.search(r"rotation 0 0 1 ([-\d.]+)", block).group(1))
    return x, y, yaw


@pytest.mark.parametrize("world", ["avnav_baseline.wbt", "avnav_right_bend.wbt"])
def test_the_sign_stands_ahead_right_of_the_ego_lane_and_faces_the_ego(world: str) -> None:
    """Checked against the real worlds, forward and reversed.

    The panel's front faces along its rotation angle (the checked-in sign, at pi, faces
    -X towards the forward ego), so it faces the ego when it points against the ego's
    heading. A reversed world used to get the forward position: across the road on the
    ego's left, facing away, so the car never saw the digits.
    """
    rewritten = rewrite_speed_limit_panel(
        (WORLDS / world).read_text(encoding="utf-8"), 45, world_name=world
    )
    ego_x, ego_y, ego_yaw = _pose(rewritten, "EGO")
    sign_x, sign_y, sign_yaw = _pose(rewritten, "SPEED_SIGN")
    dx, dy = sign_x - ego_x, sign_y - ego_y
    ahead = math.cos(ego_yaw) * dx + math.sin(ego_yaw) * dy
    left = -math.sin(ego_yaw) * dx + math.cos(ego_yaw) * dy
    assert ahead > 15.0
    assert left == pytest.approx(-3.75, abs=0.01)
    assert math.cos(sign_yaw - ego_yaw) == pytest.approx(-1.0, abs=1e-4)


def test_a_reversed_world_puts_the_sign_on_the_second_straight() -> None:
    source = f"#VRML_SIM R2025a utf8\n\n{SPEED_LIMIT_PROTO}\n\n{ORIGINAL_SIGN_BLOCK}\n"

    rewritten = rewrite_speed_limit_panel(
        source, 55, sign_x_m=35.0, world_name="avnav_right_bend.wbt"
    )

    assert "translation 74.5 35 0" in rewritten
    assert "rotation 0 0 1 1.5708" in rewritten
    assert "at x=74.5, y=35 m" in rewritten


def test_prepare_uses_reversed_positions_for_reversed_worlds(tmp_path: Path) -> None:
    forward = _source_world(tmp_path / "avnav_lead_vehicle.wbt")
    reversed_world = _source_world(tmp_path / "avnav_right_bend.wbt")
    output = tmp_path / "generated"

    manifest = prepare_worlds(
        [forward, reversed_world],
        output,
        [45],
        held_out_test=True,
        sign_x_positions=[20.0],
        reversed_sign_y_positions=[30.0, 40.0],
    )

    by_route = {
        (item["route"], item["sign_pose"]["y_m"]): item for item in manifest["generated_worlds"]
    }
    assert set(by_route) == {("forward", -5.5), ("reversed", 30.0), ("reversed", 40.0)}
    assert by_route[("reversed", 30.0)]["sign_pose"] == {
        "x_m": 74.5,
        "y_m": 30.0,
        "rotation_rad": "1.5708",
    }
    assert (output / "speed_45" / "sign_y_40" / "worlds" / "avnav_right_bend.wbt").is_file()


@pytest.mark.parametrize("sign_y", [20.0, 75.0])
def test_a_reversed_sign_off_the_second_straight_is_refused_before_writing(
    tmp_path: Path, sign_y: float
) -> None:
    source = _source_world(tmp_path / "avnav_right_bend.wbt")
    output = tmp_path / "generated"

    with pytest.raises(ValueError, match="second straight"):
        prepare_worlds([source], output, [45], reversed_sign_y_positions=[sign_y])
    assert not output.exists() or not any(output.iterdir())

"""The two worlds must stay identical apart from where the lead car stands.

They exist as a pair because neither recording contains what the other does: with the
lane clear the ego drives the full route through the bend, and with it blocked the ego
approaches, slows and stops. Everything else about the scene has to match, or a
measurement taken in one world stops being comparable with the same measurement in the
other. Two files that are meant to differ in one line will drift apart the moment
someone edits only one of them, so the difference is pinned here.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from avnav.adapters.webots_adapter import (
    WEBOTS_CAMERA_HEIGHT_M,
    WEBOTS_CAMERA_HEIGHT_PX,
    WEBOTS_CAMERA_HORIZONTAL_FOV_RAD,
    WEBOTS_CAMERA_LOCAL_X_M,
    WEBOTS_CAMERA_LOCAL_Z_M,
    WEBOTS_CAMERA_PITCH_RAD,
    WEBOTS_CAMERA_WIDTH_PX,
    WEBOTS_EGO_Z_M,
    WEBOTS_ROAD_SURFACE_Z_M,
    WEBOTS_SENSOR_SLOT_TOP_X_M,
    WEBOTS_SENSOR_SLOT_TOP_Z_M,
    webots_camera_intrinsics,
)
from avnav.adapters.webots_hud import HUD_DEVICE_NAME

WORLDS = Path(__file__).resolve().parent.parent / "worlds"
BASELINE = WORLDS / "avnav_baseline.wbt"
LEAD_VEHICLE = WORLDS / "avnav_lead_vehicle.wbt"
CLUTTERED = WORLDS / "avnav_cluttered.wbt"
SIGN_DEMO = WORLDS / "avnav_sign_demo.wbt"
WORLD_FILES = tuple(sorted(WORLDS.glob("*.wbt")))

EGO_LANE_Y = -1.75


def _nodes(path: Path) -> list[str]:
    """Return the world's node lines, without comments, blank lines or the info block."""
    lines = []
    in_info = False
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("info ["):
            in_info = True
            continue
        if in_info:
            in_info = not stripped.startswith("]")
            continue
        if stripped and not stripped.startswith("#") and not stripped.startswith("title "):
            lines.append(line)
    return lines


def _lead_car_y(path: Path) -> float:
    """Return the lateral position of the lead car in a world."""
    text = path.read_text(encoding="utf-8")
    block = text[text.index("DEF LEAD_CAR") :]
    match = re.search(r"translation ([-\d.]+) ([-\d.]+) ([-\d.]+)", block)
    assert match, f"{path.name} has no lead car translation"
    return float(match.group(2))


def test_both_worlds_exist() -> None:
    """Recording either scenario depends on both files being present."""
    assert BASELINE.is_file()
    assert LEAD_VEHICLE.is_file()


@pytest.mark.parametrize("world", WORLD_FILES, ids=lambda path: path.stem)
def test_world_camera_matches_the_e_owned_calibration(world: Path) -> None:
    """World edits cannot silently invalidate the adapter's metric calibration."""
    text = world.read_text(encoding="utf-8")
    # Every node with a road surface, so a world without our DEF ROAD_1 (the Webots city
    # sample) is checked too. Crossroad nodes are excluded: they are SUMO junction markers
    # with no surface geometry, and the city sample leaves them at z = 0.
    road_zs = [
        float(z)
        for z in re.findall(
            r"(?:StraightRoadSegment|CurvedRoadSegment|RoadIntersection) \{\n"
            r"\s+translation [-\d.e]+ [-\d.e]+ ([-\d.e]+)",
            text,
        )
    ]
    assert road_zs, f"{world.name} has no road segments"
    ego_block = text[text.index("DEF EGO") :]
    camera_block = ego_block[ego_block.index("Camera {") : ego_block.index("Recognition {")]

    def translation_z(block: str) -> float:
        match = re.search(r"translation [-\d.]+ [-\d.]+ ([-\d.]+)", block)
        assert match is not None
        return float(match.group(1))

    def translation_x(block: str) -> float:
        match = re.search(r"translation ([-\d.]+) [-\d.]+ [-\d.]+", block)
        assert match is not None
        return float(match.group(1))

    def scalar(block: str, field: str) -> float:
        match = re.search(rf"\b{field} ([-\d.]+)", block)
        assert match is not None
        return float(match.group(1))

    ego_z = translation_z(ego_block)
    road_z = road_zs[0]
    camera_local_z = translation_z(camera_block)
    camera_local_x = translation_x(camera_block)
    width = int(scalar(camera_block, "width"))
    height = int(scalar(camera_block, "height"))
    field_of_view = scalar(camera_block, "fieldOfView")

    assert ego_z == pytest.approx(WEBOTS_EGO_Z_M)
    assert road_zs == pytest.approx([WEBOTS_ROAD_SURFACE_Z_M] * len(road_zs))
    assert camera_local_z == pytest.approx(WEBOTS_CAMERA_LOCAL_Z_M)
    assert camera_local_x == pytest.approx(WEBOTS_CAMERA_LOCAL_X_M)
    assert width == WEBOTS_CAMERA_WIDTH_PX
    assert height == WEBOTS_CAMERA_HEIGHT_PX
    assert field_of_view == pytest.approx(WEBOTS_CAMERA_HORIZONTAL_FOV_RAD)
    assert "rotation" not in camera_block, "camera rotation changed but pitch calibration did not"
    assert WEBOTS_CAMERA_PITCH_RAD == 0.0

    height_from_world_and_proto = ego_z + WEBOTS_SENSOR_SLOT_TOP_Z_M + camera_local_z - road_z
    camera = webots_camera_intrinsics(width=width, height=height)
    assert camera.height_m == pytest.approx(height_from_world_and_proto)
    assert camera.height_m == pytest.approx(WEBOTS_CAMERA_HEIGHT_M)

    # The lane map moves camera-relative lane points into the vehicle frame with this
    # offset; it must follow the world if the camera is moved along the car.
    forward_from_world_and_proto = WEBOTS_SENSOR_SLOT_TOP_X_M + camera_local_x
    assert camera.forward_offset_m == pytest.approx(forward_from_world_and_proto)


def test_the_worlds_differ_only_in_the_lead_car() -> None:
    """Every node line matches except the one placing the lead car."""
    differences = [
        (a, b) for a, b in zip(_nodes(BASELINE), _nodes(LEAD_VEHICLE), strict=True) if a != b
    ]

    assert len(differences) == 1, (
        f"expected one difference, found {len(differences)}: {differences}"
    )
    assert "translation" in differences[0][0]


def test_the_baseline_keeps_the_ego_lane_clear() -> None:
    """A run through the bend needs nothing standing in the way to stop it early."""
    assert abs(_lead_car_y(BASELINE) - EGO_LANE_Y) > 2.0


def test_the_lead_vehicle_world_blocks_the_ego_lane() -> None:
    """The approach and stop scenario needs the car actually in the ego's path."""
    assert _lead_car_y(LEAD_VEHICLE) == EGO_LANE_Y


def test_the_cluttered_world_exists_and_shares_the_route() -> None:
    """Clutter is added beside the road, not on it.

    The point of this world is to measure perception somewhere harder than the sparse
    scene it was tuned in. That only works if the route is otherwise the same, so a
    recording can be compared against the baseline rather than merely being different.
    """
    assert CLUTTERED.is_file()

    cluttered = CLUTTERED.read_text(encoding="utf-8")
    baseline = BASELINE.read_text(encoding="utf-8")

    for node in ("DEF ROAD_1", "DEF ROAD_CURVE", "DEF ROAD_2", "DEF EGO"):
        assert node in cluttered, f"{node} must match the baseline route"

    assert _lead_car_y(CLUTTERED) == _lead_car_y(BASELINE)
    assert cluttered.count("Camera {") == baseline.count("Camera {")
    assert cluttered.count("RangeFinder {") == baseline.count("RangeFinder {")


def test_nothing_cluttered_stands_in_the_ego_lane() -> None:
    """Buildings and trees must clear the carriageway, or the route is not the same.

    The ego sweeps roughly y in [-2.75, -0.75]; the road itself spans [-3.5, 3.5]. Every
    added object sits outside the road entirely.
    """
    import re

    text = CLUTTERED.read_text(encoding="utf-8")
    clutter = text[text.index("# --- Clutter") :]

    positions = re.findall(r"translation ([-\d.]+) ([-\d.]+) ([-\d.]+)", clutter)
    assert positions, "no clutter found"
    for _, y, _z in positions:
        assert abs(float(y)) > 3.5, f"an object at y={y} stands on the road"


def test_sign_demo_is_explicitly_presentation_only_and_keeps_signs_off_road() -> None:
    """The sign-rich scene must stay a visual rehearsal, not accidental dataset evidence."""
    assert SIGN_DEMO.is_file()
    text = SIGN_DEMO.read_text(encoding="utf-8")
    assert "not training or held-out evidence" in text
    assert text.count("SpeedLimitSign {") == 5
    assert text.count("StopSign {") == 5

    signs = text[text.index("# All panels sit outside") :]
    positions = re.findall(r"translation ([-\d.]+) ([-\d.]+) ([-\d.]+)", signs)
    assert len(positions) == 10
    assert all(abs(float(y)) > 3.5 for _, y, _z in positions)
    assert signs.count("rotation 0 0 1 3.14159") == 10


def test_sign_demo_keeps_the_baseline_vehicle_contact_configuration() -> None:
    """A presentation-only sign change must not alter vehicle-ground dynamics."""
    text = SIGN_DEMO.read_text(encoding="utf-8")
    ego = text[text.index("DEF EGO") : text.index("sensorsSlotTop")]

    assert "ERP 0.6" in text
    assert "coulombFriction [\n        8" in text
    assert "softCFM 1e-05" in text
    assert "rotation 0 0 1 0" in ego


def test_the_right_bend_world_moves_only_the_ego_and_its_camera() -> None:
    """The right-hander is the same corner taken from the other side.

    Every other scene turns left, which leaves a lane follower's asymmetries untested.
    Authoring a second curve would have meant getting the CurvedRoadSegment convention
    right, which has caused trouble before; reversing along the route needs no new
    geometry at all.

    Two things move together and nothing else may: the ego's pose, and the Viewpoint
    that chases it. The first version of this test allowed only the ego, and caught the
    viewpoint being left eighty metres away pointing at empty road.
    """
    right_bend = WORLDS / "avnav_right_bend.wbt"
    assert right_bend.is_file()

    differences = [
        (a, b) for a, b in zip(_nodes(BASELINE), _nodes(right_bend), strict=True) if a != b
    ]

    assert len(differences) == 4, f"expected the ego and viewpoint poses, found: {differences}"
    pose_fields = ("translation", "rotation", "position", "orientation")
    assert all(any(f in a for f in pose_fields) for a, _ in differences)


def test_the_chase_camera_follows_the_ego_into_the_reversed_world() -> None:
    """The viewpoint must keep its offset relative to the car, not its world position.

    Checked for the reversed route and for the city world, whose ego faces +Y.

    Left where the baseline put it, the camera looks at a stretch of road eighty metres
    from the vehicle. The transform is rigid, so the body-relative offset is the thing
    that has to match.
    """
    import math
    import re

    def pose(path, node):
        text = path.read_text(encoding="utf-8")
        block = text[text.index(node) :][:400]
        t = re.search(r"position ([-\d.]+) ([-\d.]+) ([-\d.]+)", block) or re.search(
            r"translation ([-\d.]+) ([-\d.]+) ([-\d.]+)", block
        )
        return tuple(float(v) for v in t.groups())

    def offset(world, yaw):
        car = pose(world, "DEF EGO")
        cam = pose(world, "Viewpoint")
        dx, dy = cam[0] - car[0], cam[1] - car[1]
        c, s = math.cos(-yaw), math.sin(-yaw)
        return (dx * c - dy * s, dx * s + dy * c, cam[2] - car[2])

    base = offset(BASELINE, 0.0)
    reversed_ = offset(WORLDS / "avnav_right_bend.wbt", -1.5708)
    city = offset(WORLDS / "avnav_city.wbt", 1.5708)

    for a, b, c in zip(base, reversed_, city, strict=True):
        assert a == pytest.approx(b, abs=0.01)
        assert a == pytest.approx(c, abs=0.01)


@pytest.mark.parametrize("world", WORLD_FILES, ids=lambda path: path.stem)
def test_the_chase_camera_turns_with_the_car(world: Path) -> None:
    """Webots' default follow, "Tracking Shot", only moves the camera with the car.

    It kept facing the way the car started, so after the left bend the view showed the
    car's side. "Mounted Shot" turns it with the car as well.
    """
    viewpoint = world.read_text(encoding="utf-8").split("\nViewpoint {", 1)[1]
    viewpoint = viewpoint.split("\n}", 1)[0]

    assert 'follow "vehicle"' in viewpoint
    assert 'followType "Mounted Shot"' in viewpoint


def test_the_reversed_ego_starts_in_the_correct_lane() -> None:
    """Driving back along the second straight, our lane is the one at x = 78.25.

    The first version of this test asserted 81.75 and so enshrined a mistake: that is
    the lane for traffic heading +Y, which is where the earlier recordings drove, and
    a car heading -Y sitting there is in oncoming traffic.

    Derived rather than reasoned about in prose. With z up, a vehicle's left is
    up x forward, so its right is the negative of that. Heading +X gives right = -Y,
    which puts the baseline ego at y = -1.75 and matches the world that works. Heading
    -Y gives right = -X, so on a road centred at x = 80 our lane centre is 78.25.
    """
    import math

    def right_of(forward):
        up = (0.0, 0.0, 1.0)
        left = (
            up[1] * forward[2] - up[2] * forward[1],
            up[2] * forward[0] - up[0] * forward[2],
            up[0] * forward[1] - up[1] * forward[0],
        )
        return tuple(-c for c in left)

    assert right_of((1.0, 0.0, 0.0))[1] * 1.75 == pytest.approx(-1.75), (
        "the method must reproduce the baseline lane it was checked against"
    )
    assert 80 + right_of((0.0, -1.0, 0.0))[0] * 1.75 == pytest.approx(78.25)
    assert math.isclose(80 + right_of((0.0, -1.0, 0.0))[0] * 1.75, 78.25)
    import re

    text = (WORLDS / "avnav_right_bend.wbt").read_text(encoding="utf-8")
    block = text[text.index("DEF EGO") :]
    match = re.search(r"translation ([-\d.]+) ([-\d.]+) ([-\d.]+)", block)
    assert match

    assert float(match.group(1)) == 78.25
    assert "rotation 0 0 1 -1.5708" in block[: block.index("controller")]


@pytest.mark.parametrize("world", WORLD_FILES, ids=lambda path: path.stem)
def test_every_ego_mounts_the_speedometer_display(world: Path) -> None:
    """The live runner draws its overlay on this Display; without it the demo shows none."""
    text = world.read_text(encoding="utf-8")
    ego = text[text.index("DEF EGO") :]
    centre = ego[ego.index("sensorsSlotCenter") :]
    display = re.search(r'Display \{\s*name "(\w+)"\s*width (\d+)\s*height (\d+)', centre)
    assert display, f"{world.name} has no Display in the ego's sensorsSlotCenter"
    assert display.groups() == (HUD_DEVICE_NAME, "320", "160")


@pytest.mark.parametrize("world", WORLD_FILES, ids=lambda path: path.stem)
def test_every_ego_mounts_the_evaluation_inertial_unit(world: Path) -> None:
    """tools/validate_ego_motion.py scores heading drift against its yaw."""
    text = world.read_text(encoding="utf-8")
    ego = text[text.index("DEF EGO") :]
    centre = ego[ego.index("sensorsSlotCenter") : ego.index("]", ego.index("sensorsSlotCenter"))]
    assert "InertialUnit {" in centre, f"{world.name} has no InertialUnit beside the GPS"

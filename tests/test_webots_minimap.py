"""The minimap overlay (#62, V3): the map north-up, the route, and the car's stand-in pose."""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pytest

from avnav.adapters.webots_minimap import (
    MARGIN_PX,
    MinimapPose,
    car_polygon,
    draw_minimap,
    fit_layout,
    prepare_minimap,
    render_background,
    road_lines,
)
from avnav.core.common import EgoMotion, GpsFix
from tools.run_webots_pipeline import PLUGIN_OPTIONS, REPO_ROOT, minimap_route

SHOWCASE_MAP = REPO_ROOT / "maps" / "avnav_city_showcase.json"
ROUTE = ("road(8)", "road(7)", "road(6)", "road(5)", "road(11)", "road(12)", "road(13)", "road(14)")


def _map() -> dict:
    return json.loads(SHOWCASE_MAP.read_text(encoding="utf-8"))


def _bgr(image: np.ndarray, column: float, row: float) -> tuple[int, int, int]:
    return tuple(int(v) for v in image[round(row), round(column), :3])


def test_roads_follow_their_shapes_or_else_their_ends() -> None:
    data = _map()
    lines = road_lines(data)
    assert len(lines["road(6)"]) > 2  # road(6) is a curve: many points, not a chord

    for chain in data["chains"]:
        del chain["road_shapes"]  # a map built before road_shapes
    chords = road_lines(data)
    assert all(len(points) == 2 for points in chords.values())
    assert chords["road(6)"][0] == pytest.approx(lines["road(6)"][0], abs=0.2)


def test_the_layout_fits_the_network_north_up_inside_the_margin() -> None:
    lines = road_lines(_map()).values()
    layout = fit_layout(lines, 220, 220)

    pixels = [layout.pixel(x, y) for line in lines for x, y in line]
    assert min(c for c, _ in pixels) >= MARGIN_PX - 1e-6
    assert max(c for c, _ in pixels) <= 220 - MARGIN_PX + 1e-6
    assert min(r for _, r in pixels) >= MARGIN_PX - 1e-6
    assert max(r for _, r in pixels) <= 220 - MARGIN_PX + 1e-6
    assert layout.pixel(0.0, 100.0)[1] < layout.pixel(0.0, -100.0)[1]  # north is up
    assert layout.pixel(100.0, 0.0)[0] > layout.pixel(-100.0, 0.0)[0]  # east is right


def test_the_background_draws_the_route_over_the_other_roads() -> None:
    data = _map()
    image, layout = render_background(data, ROUTE, 220, 220)
    lines = road_lines(data)

    def middle(road: str) -> tuple[float, float]:
        points = lines[road]
        return layout.pixel(*points[len(points) // 2])

    assert image.shape == (220, 220, 4) and (image[..., 3] == 255).all()
    on_route = _bgr(image, *middle("road(12)"))
    off_route = _bgr(image, *middle("road(1)"))
    panel = _bgr(image, 1, 1)
    assert len({on_route, off_route, panel}) == 3


def test_the_route_runs_through_the_intersections_it_crosses() -> None:
    """road(8) ends at intersection 17's south arm; the route goes on, through the centre."""
    data = _map()
    lines = road_lines(data)
    image, layout = render_background(data, ROUTE, 220, 220)
    no_route, _ = render_background(data, (), 220, 220)
    node = next(n for n in data["intersections"] if n["id"] == "17")
    arm = next(a for a in node["arms"] if a["arm"] == "south")
    # Halfway from the arm's end to the centre: the route's colour, the roads' without one.
    halfway = layout.pixel((arm["x"] + node["x"]) / 2.0, (arm["y"] + node["y"]) / 2.0)

    def middle(road: str) -> tuple[float, float]:
        return layout.pixel(*lines[road][len(lines[road]) // 2])

    assert _bgr(image, *halfway) == _bgr(image, *middle("road(12)"))
    assert _bgr(no_route, *halfway) == _bgr(no_route, *middle("road(1)"))


def test_the_car_arrow_points_along_its_heading() -> None:
    layout = fit_layout([[(-100.0, -100.0), (100.0, 100.0)]], 220, 220)
    column, row = layout.pixel(0.0, 0.0)

    east_x, east_y = car_polygon(layout, 0.0, 0.0, 0.0)
    north_x, north_y = car_polygon(layout, 0.0, 0.0, math.pi / 2.0)

    assert east_x[0] > column and east_y[0] == pytest.approx(row, abs=1)
    assert north_y[0] < row and north_x[0] == pytest.approx(column, abs=1)


class _Display:
    """The ``Display`` methods the minimap uses, recording the calls."""

    BGRA = 4

    def __init__(self, width: int = 220, height: int = 220) -> None:
        self.width, self.height, self.calls = width, height, []

    def getWidth(self) -> int:
        return self.width

    def getHeight(self) -> int:
        return self.height

    def imageNew(self, data, image_format, width, height):
        self.calls.append(("imageNew", len(data), image_format, width, height))
        return "background"

    def imagePaste(self, image, x, y, blend):
        self.calls.append(("imagePaste", image, x, y, blend))

    def setColor(self, colour):
        self.calls.append(("setColor", colour))

    def fillPolygon(self, xs, ys):
        self.calls.append(("fillPolygon", list(xs), list(ys)))

    def fillOval(self, cx, cy, a, b):
        self.calls.append(("fillOval", cx, cy, a, b))


def test_the_background_is_handed_over_once_and_pasted_on_every_draw() -> None:
    display = _Display()
    prepared = prepare_minimap(display, _map(), ROUTE)
    assert display.calls == [("imageNew", 220 * 220 * 4, display.BGRA, 220, 220)]

    display.calls.clear()
    draw_minimap(display, prepared, None)
    assert display.calls == [("imagePaste", "background", 0, 0, False)]

    display.calls.clear()
    draw_minimap(display, prepared, (-37.0, 0.0, math.pi / 2.0))
    assert [call[0] for call in display.calls] == ["imagePaste", "setColor", "fillPolygon"]

    display.calls.clear()
    draw_minimap(display, prepared, (-37.0, 0.0, None))
    assert [call[0] for call in display.calls] == ["imagePaste", "setColor", "fillOval"]


def _fix(t: float, x: float, y: float) -> GpsFix:
    return GpsFix(x_m=x, y_m=y, timestamp=t, std_m=2.5)


def _ahead(t: float, metres: float, dpsi: float = 0.0) -> EgoMotion:
    return EgoMotion(t - 0.1, t, metres, 0.0, dpsi, valid=True)


def test_the_first_fix_places_the_car_and_the_motion_carries_it() -> None:
    pose = MinimapPose(math.pi / 2.0)
    pose.update(None, None)
    assert pose.pose is None

    pose.update(None, _fix(0.0, 10.0, 20.0))
    pose.update(_ahead(0.1, 1.0), None)  # 1 m north

    x, y, heading = pose.pose
    assert (x, y) == pytest.approx((10.0, 21.0))
    assert heading == pytest.approx(math.pi / 2.0)


def test_each_new_fix_pulls_the_car_part_of_the_way() -> None:
    pose = MinimapPose(0.0, gain=0.25)
    pose.update(None, _fix(0.0, 0.0, 0.0))

    pose.update(None, _fix(0.2, 4.0, 0.0))
    assert pose.pose[0] == pytest.approx(1.0)
    pose.update(None, _fix(0.2, 4.0, 0.0))  # the same fix again: no second pull
    assert pose.pose[0] == pytest.approx(1.0)


def test_a_straight_run_turns_a_drifted_heading_towards_the_gps_course() -> None:
    """Driving east with the odometry heading 0.3 rad off: the course pulls it back."""
    pose = MinimapPose(0.3, heading_gain=0.2, baseline_m=12.0)
    pose.update(None, _fix(0.0, 0.0, 0.0))

    pose.update(None, _fix(2.0, 15.0, 0.0))

    assert pose.pose[2] == pytest.approx(0.3 * 0.8)


def test_a_turn_restarts_the_baseline_instead_of_using_a_curved_course() -> None:
    pose = MinimapPose(0.0, straight_rad=0.05)
    pose.update(None, _fix(0.0, 0.0, 0.0))
    pose.update(_ahead(1.0, 10.0, dpsi=0.5), None)  # a turn

    pose.update(None, _fix(2.0, 10.0, 10.0))

    assert pose.pose[2] == pytest.approx(0.5)  # the odometry's turn, no course correction


def test_without_a_start_heading_the_first_course_gives_it() -> None:
    pose = MinimapPose()
    pose.update(None, _fix(0.0, 0.0, 0.0))
    assert pose.pose[2] is None

    pose.update(None, _fix(2.0, 0.0, 15.0))

    assert pose.pose[2] == pytest.approx(math.pi / 2.0)


@pytest.mark.parametrize(
    "kwargs", [{"gain": 0.0}, {"gain": 1.5}, {"baseline_m": math.nan}, {"heading_rad": math.inf}]
)
def test_the_pose_refuses_bad_parameters(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        MinimapPose(**kwargs)


def test_the_adapter_asks_for_the_minimap_once_and_draws_it() -> None:
    from avnav.adapters.webots_adapter import WebotsAdapter

    display = _Display()

    class Robot:
        asked = 0

        def getDevice(self, name):
            Robot.asked += 1
            return display if name == "minimap" else None

    adapter = WebotsAdapter()
    adapter._robot = Robot()
    assert adapter.show_minimap(_map(), ROUTE, None)
    assert adapter.show_minimap(_map(), ROUTE, (-37.0, 0.0, 1.57))
    assert Robot.asked == 1

    missing = WebotsAdapter()
    missing._robot = type("Bare", (), {"getDevice": lambda self, name: None})()
    assert not missing.show_minimap(_map(), ROUTE, None)
    assert not missing.show_minimap(_map(), ROUTE, None)


def _args(**values) -> argparse.Namespace:
    options = dict.fromkeys(PLUGIN_OPTIONS)
    options.update(
        road_map=SHOWCASE_MAP, start="road(8):17", destination="road(14):17", no_hud=False
    )
    options.update(values)
    return argparse.Namespace(**options)


def test_the_runner_gives_the_minimap_the_planned_roads_and_the_start_heading() -> None:
    data, roads, heading = minimap_route(_args())

    assert data["world"] == "avnav_city_showcase"
    assert roads == ROUTE
    assert heading == pytest.approx(math.pi / 2.0, abs=0.01)  # road(8), northbound


@pytest.mark.parametrize("values", [{"road_map": None}, {"no_hud": True}])
def test_no_map_or_no_overlays_means_no_minimap(values: dict) -> None:
    assert minimap_route(_args(**values)) is None

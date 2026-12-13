"""The route geometry of the Webots worlds, and the signed lane offset it defines.

``LaneResult.lateral_offset`` is reported in metres from the centre of the ego's lane,
and ``GroundTruthSample.lane_offset_true`` is the value it is measured against. On a
straight that is a subtraction. Through a bend it is not: the lane centre is an arc, so
the truth depends on the curve's centre, the lane's radius and which way round the
vehicle is going. Leaving each consumer to rederive that from the world file invites
four slightly different answers.

The geometry here describes the worlds in ``worlds/``. All of them share one route:

* a straight along +X with its centreline at y = 0, from x = 0 to x = 60
* a quarter circle of radius 20 about (60, 20)
* a straight along +Y with its centreline at x = 80, from y = 20 to y = 80

The carriageway is 7 m wide, so a lane centre sits 1.75 m from the middle. Which side
depends on the direction of travel, and ``avnav_right_bend.wbt`` drives the route
backwards, which puts the ego in the mirrored lane and turns the left-hander into a
right-hander.

Sign convention follows :mod:`avnav.core.common.types`: **positive means the ego is left
of the lane centre**.
"""

from __future__ import annotations

import math

CURVE_CENTRE = (60.0, 20.0)
"""World position the bend turns about."""

ROAD_HALF_WIDTH_M = 3.5
LANE_OFFSET_M = 1.75
"""Distance from the carriageway's centreline to the centre of one lane."""

CURVE_RADIUS_M = 20.0
"""Radius of the carriageway's centreline through the bend."""

FORWARD_WORLDS = frozenset(
    {
        "avnav_baseline.wbt",
        "avnav_cluttered.wbt",
        "avnav_lead_vehicle.wbt",
        "avnav_sign_demo.wbt",
    }
)
"""Worlds whose ego drives the route as laid out: +X, then the bend, then +Y."""

REVERSED_WORLDS = frozenset({"avnav_right_bend.wbt"})
"""Worlds whose ego drives the route backwards, in the mirrored lane."""

STRAIGHT_WORLDS = frozenset(
    {"avnav_traffic_light.wbt", "avnav_occlusion.wbt", "avnav_sign_route.wbt"}
)
"""Worlds of one straight road along +X, the ego in the right-hand lane at y = -1.75.

Not the avnav route: the traffic-light and occlusion worlds' road runs on for 200 m, and the
sign route's for 440 m, past the x = 60 where the route turns into its bend, so the route's
geometry would score their far half against a bend that is not there.
"""

UNMAPPED_WORLDS = frozenset({"avnav_city.wbt", "avnav_city_demo.wbt", "avnav_city_showcase.wbt"})
"""Worlds in the repository that this geometry deliberately does not describe.

The city world is the Webots sample city: four-lane roads and intersections, not the
avnav route. It serves live runs and qualitative evidence; scoring a lane offset there
would need its own route geometry, so asking for one raises. Its demonstration copy,
the city with one parked car added, is the same.
"""

KNOWN_WORLDS = FORWARD_WORLDS | REVERSED_WORLDS | STRAIGHT_WORLDS
"""Every world this geometry describes.

Listed rather than inferred. Treating anything unrecognised as forward would give a
renamed or newly added world a plausible answer that happens to be wrong, and a lane
offset carries no sign that it came from the wrong route: it is a small number either
way. A world that is not here raises.
"""


def segment_at(x: float, y: float) -> str:
    """Name the part of the route a world position lies on.

    Decided by bearing from the curve's centre rather than by bounding boxes, which do
    not separate cleanly where the straights meet the arc. The bend spans -90 degrees,
    where the first straight ends, to 0, where the second begins.
    """
    bearing = math.degrees(math.atan2(y - CURVE_CENTRE[1], x - CURVE_CENTRE[0]))
    if bearing < -90.0:
        return "first_straight"
    if bearing <= 0.0:
        return "bend"
    return "second_straight"


def lane_offset(x: float, y: float, *, reversed_route: bool = False) -> float:
    """Signed distance from the centre of the ego's lane, in metres.

    Args:
        x: Ego world x position.
        y: Ego world y position.
        reversed_route: True for a world whose ego drives the route backwards, which
            mirrors the lane and reverses the sense of the bend.

    Returns:
        Metres from the lane centre, positive when the ego is to its left.
    """
    lane_side = -1.0 if not reversed_route else 1.0
    segment = segment_at(x, y)

    if segment == "first_straight":
        # Centreline y = 0, lane centre at 1.75 m to the driver's right. Travelling +X
        # left is +Y; travelling -X it is -Y.
        centre = lane_side * LANE_OFFSET_M
        return (y - centre) if not reversed_route else (centre - y)

    if segment == "second_straight":
        # Centreline x = 80. Travelling +Y left is -X; travelling -Y it is +X.
        centre = 80.0 - lane_side * LANE_OFFSET_M
        return (centre - x) if not reversed_route else (x - centre)

    # Through the bend the lane is an arc. Going forwards the ego is on the outside, at
    # radius 21.75, and the curve centre lies to its left, so a smaller radius means
    # further left. Reversed it is on the inside, at 18.25, with the centre to its
    # right, and the sign flips with it.
    radius = math.hypot(x - CURVE_CENTRE[0], y - CURVE_CENTRE[1])
    lane_radius = CURVE_RADIUS_M - lane_side * LANE_OFFSET_M
    return (lane_radius - radius) if not reversed_route else (radius - lane_radius)


def lane_offset_for_world(x: float, y: float, world: str) -> float:
    """Signed lane offset, choosing the route direction from the world's file name.

    Args:
        x: Ego world x position.
        y: Ego world y position.
        world: World file name, for example ``avnav_baseline.wbt``.

    Returns:
        Metres from the lane centre, positive when the ego is to its left.

    Raises:
        ValueError: If the world is not one this geometry describes. A world laid out
            differently would still produce a number here, and nothing about that number
            would reveal it was measured against the wrong route.
    """
    if world in UNMAPPED_WORLDS:
        raise ValueError(
            f"{world!r} has no lane ground truth: it is not the avnav route, so use it for "
            f"live runs, not lane-offset metrics."
        )
    if world not in KNOWN_WORLDS:
        raise ValueError(
            f"no route geometry for {world!r}. Known worlds: "
            f"{', '.join(sorted(KNOWN_WORLDS))}. Add it to FORWARD_WORLDS, "
            f"REVERSED_WORLDS or STRAIGHT_WORLDS once its lane layout has been checked."
        )
    if world in STRAIGHT_WORLDS:
        # Travelling +X, left is +Y, and the lane centre is 1.75 m right of y = 0.
        return y + LANE_OFFSET_M
    return lane_offset(x, y, reversed_route=world in REVERSED_WORLDS)

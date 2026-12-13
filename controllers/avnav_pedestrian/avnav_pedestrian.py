"""A pedestrian who starts to walk when the ego comes near: a scenario script for a world.

Derived from Webots R2025a's ``projects/humans/pedestrian/controllers/pedestrian/
pedestrian.py`` (Copyright 1996-2024 Cyberbotics Ltd., Apache License 2.0), whose gait
tables are kept. Two things differ:

* ``--trigger`` and ``--trigger-distance``: the pedestrian waits at the trajectory's first
  point until the node with that ``DEF`` comes within the distance of its last point. So
  the scene happens when the car arrives, whatever the route took to get there, as Euro
  NCAP's pedestrian targets are triggered by the vehicle's position.
* The trajectory is walked once, and the pedestrian then stands at its last point; the
  stock controller loops it.

Webots runs this as the Pedestrian's own controller, with whatever Python it is set to use,
so it keeps to Python 3.9. It reads the ego's position through
the supervisor, as the stock controller moves its own body: a scenario script on the world
side. Nothing here reaches ``avnav/core``, which never sees simulator ground truth.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence

ROOT_HEIGHT_M = 1.27
CYCLE_TO_DISTANCE_RATIO = 0.22
"""Metres walked per gait frame, from the stock controller."""

JOINT_NAMES = (
    "leftArmAngle",
    "leftLowerArmAngle",
    "leftHandAngle",
    "rightArmAngle",
    "rightLowerArmAngle",
    "rightHandAngle",
    "leftLegAngle",
    "leftLowerLegAngle",
    "leftFootAngle",
    "rightLegAngle",
    "rightLowerLegAngle",
    "rightFootAngle",
    "headAngle",
)

# The stock controller's empirical gait: eight frames per cycle, one row per joint.
HEIGHT_OFFSETS = (-0.02, 0.04, 0.08, -0.03, -0.02, 0.04, 0.08, -0.03)
ANGLES = (
    (-0.52, -0.15, 0.58, 0.7, 0.52, 0.17, -0.36, -0.74),
    (0.0, -0.16, -0.7, -0.38, -0.47, -0.3, -0.58, -0.21),
    (0.12, 0.0, 0.12, 0.2, 0.0, -0.17, -0.25, 0.0),
    (0.52, 0.17, -0.36, -0.74, -0.52, -0.15, 0.58, 0.7),
    (-0.47, -0.3, -0.58, -0.21, 0.0, -0.16, -0.7, -0.38),
    (0.0, -0.17, -0.25, 0.0, 0.12, 0.0, 0.12, 0.2),
    (-0.55, -0.85, -1.14, -0.7, -0.56, 0.12, 0.24, 0.4),
    (1.4, 1.58, 1.71, 0.49, 0.84, 0.0, 0.14, 0.26),
    (0.07, 0.07, -0.07, -0.36, 0.0, 0.0, 0.32, -0.07),
    (-0.56, 0.12, 0.24, 0.4, -0.55, -0.85, -1.14, -0.7),
    (0.84, 0.0, 0.14, 0.26, 1.4, 1.58, 1.71, 0.49),
    (0.0, 0.0, 0.42, -0.07, 0.07, 0.07, -0.07, -0.36),
    (0.18, 0.09, 0.0, 0.09, 0.18, 0.09, 0.0, 0.09),
)

Point = tuple[float, float]


def parse_trajectory(text: str) -> list[Point]:
    """Read ``"x1 y1, x2 y2, ..."`` into at least two distinct points."""
    points = []
    for item in text.split(","):
        x, y = (float(value) for value in item.split())
        points.append((x, y))
    if len(points) < 2 or any(points[i] == points[i + 1] for i in range(len(points) - 1)):
        raise ValueError("the trajectory needs at least two points, each unlike the last")
    return points


def path_length(points: Sequence[Point]) -> float:
    return sum(math.dist(points[i], points[i + 1]) for i in range(len(points) - 1))


def position_along(points: Sequence[Point], walked_m: float) -> tuple[float, float, float]:
    """The ``x``, ``y`` and heading after ``walked_m`` along the path, held at its end."""
    remaining = max(0.0, walked_m)
    for i in range(len(points) - 1):
        start, end = points[i], points[i + 1]
        length = math.dist(start, end)
        heading = math.atan2(end[1] - start[1], end[0] - start[0])
        if remaining <= length:
            ratio = remaining / length
            x = start[0] + ratio * (end[0] - start[0])
            y = start[1] + ratio * (end[1] - start[1])
            return x, y, heading
        remaining -= length
    return points[-1][0], points[-1][1], heading


def triggered(ego_xy: Point, points: Sequence[Point], trigger_distance_m: float) -> bool:
    """Whether the ego is within ``trigger_distance_m`` of where the pedestrian will stop."""
    return math.dist(ego_xy, points[-1]) <= trigger_distance_m


def gait(walked_m: float) -> tuple[list[float], float]:
    """Joint angles and the body's height offset at ``walked_m`` into the walk."""
    phase = walked_m / CYCLE_TO_DISTANCE_RATIO
    frame = int(phase) % len(HEIGHT_OFFSETS)
    following = (frame + 1) % len(HEIGHT_OFFSETS)
    ratio = phase - int(phase)
    angles = [row[frame] * (1 - ratio) + row[following] * ratio for row in ANGLES]
    height = HEIGHT_OFFSETS[frame] * (1 - ratio) + HEIGHT_OFFSETS[following] * ratio
    return angles, height


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trajectory", required=True, help='"x1 y1, x2 y2, ..." in metres')
    parser.add_argument("--speed", type=float, default=1.2, help="walking speed, m/s")
    parser.add_argument("--trigger", help="DEF of the node whose approach starts the walk")
    parser.add_argument(
        "--trigger-distance",
        type=float,
        default=60.0,
        help="start when the trigger node is this close to the trajectory's last point, m",
    )
    args = parser.parse_args(argv)
    if not (math.isfinite(args.speed) and args.speed > 0.0):
        parser.error("--speed must be positive")
    if not (math.isfinite(args.trigger_distance) and args.trigger_distance > 0.0):
        parser.error("--trigger-distance must be positive")
    return args


def main(argv: Sequence[str]) -> None:
    from controller import Supervisor  # Webots' own module, present only under Webots

    args = parse_args(argv)
    points = parse_trajectory(args.trajectory)
    total_m = path_length(points)
    robot = Supervisor()
    time_step = int(robot.getBasicTimeStep())
    body = robot.getSelf()
    translation = body.getField("translation")
    rotation = body.getField("rotation")
    joints = [body.getField(name) for name in JOINT_NAMES]
    trigger = robot.getFromDef(args.trigger) if args.trigger else None
    if args.trigger and trigger is None:
        print(f"avnav_pedestrian: no DEF {args.trigger}; walking at once", file=sys.stderr)
    started_s = None if trigger is not None else 0.0

    while robot.step(time_step) != -1:
        now_s = robot.getTime()
        if started_s is None and triggered(
            trigger.getPosition()[:2], points, args.trigger_distance
        ):
            started_s = now_s
            print(f"avnav_pedestrian: walking from {now_s:.2f} s", flush=True)
        walked_m = 0.0 if started_s is None else min(args.speed * (now_s - started_s), total_m)
        x, y, heading = position_along(points, walked_m)
        walking = started_s is not None and walked_m < total_m
        angles, height_m = gait(walked_m) if walking else ([0.0] * len(JOINT_NAMES), 0.0)
        for index, joint in enumerate(joints):
            joint.setSFFloat(angles[index])
        translation.setSFVec3f([x, y, ROOT_HEIGHT_M + height_m])
        rotation.setSFRotation([0.0, 0.0, 1.0, heading])


if __name__ == "__main__":
    main(sys.argv[1:])

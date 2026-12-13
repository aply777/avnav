"""Record a labelled dataset from Webots.

A one-off data-generation tool, not library code. It drives a Webots vehicle, captures
RGB, depth and segmentation, and writes the ground truth that workstreams A, B and C need
to measure the domain gap before wiring their modules into the control chain.

Run it as an extern controller **with your virtual environment activated**, so it uses
your own Python rather than whichever interpreter happens to be first on ``PATH``::

    source .venv/bin/activate
    export WEBOTS_HOME=/Applications/Webots.app
    $WEBOTS_HOME/Contents/MacOS/webots-controller tools/record_dataset.py \
        --out <dir> --frames 50 --speed 20

Pass ``--speed`` to drive the vehicle while recording. A stationary robot records the
same frame fifty times, which is worthless as a dataset, so this is almost always what
you want. It requires the robot to be a Car; leave the speed at zero for a device demo
world with a plain Robot.

On macOS ``WEBOTS_HOME`` is the ``.app`` bundle itself, not the ``Contents`` directory
inside it: the Webots Python module appends ``Contents/`` on its own, so pointing at
``Contents`` yields a doubled path and a ``dlopen`` failure. The launcher binary does live
under ``Contents/MacOS/``, so the two paths genuinely differ.

Output layout::

    <out>/rgb/000000.png       RGB frame
    <out>/depth/000000.npz     float16 planar depth in metres under key "depth",
                               NaN where unusable, compressed
    <out>/seg/000000.png       segmentation mask
    <out>/labels.json          per-frame object ground truth

The bounding boxes and distances in ``labels.json`` use the conventions frozen in
:mod:`avnav.core.common.types`, so an evaluation script can compare them against
``TrackedObject`` values without converting anything.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

from avnav.adapters.webots_adapter import (
    WEBOTS_CAMERA_FORWARD_M,
    WEBOTS_CAMERA_HEIGHT_M,
    decode_camera_image,
    decode_range_image,
    decode_segmentation_mask,
)
from avnav.core.common import ObjectClass, SegmentationClass, SignClass
from avnav.core.evaluation.route import UNMAPPED_WORLDS, lane_offset_for_world

# Index of the camera-forward coordinate in ``CameraRecognitionObject.position``.
FORWARD_AXIS = 0

BLOCKING_MIN_DISTANCE_M = 4.0
"""Closest range trusted by the recorder-only blocking check.

Measured while a run braked for a car in the opposite lane. Its true lateral offset was
3.47 m throughout, and recognition reported it as 3.45 to 3.47 from 24 m in to about
11 m. Inside 7 m the value drifted, and between 2.9 m and 2.2 m it jumped to 1.49 m
while the bounding box abruptly changed size, so the reading had latched onto something
other than the whole car. That put an oncoming vehicle a full lane away inside the
blocking corridor.

The floor also has a physical justification: nothing useful comes of braking for an
object two metres away at 20 km/h, and by then it is alongside rather than ahead.

This uses Webots recognition ground truth only to collect a useful recording. It is not
a distance threshold for the live perception or safety pipeline.
"""

BLOCKING_HALF_WIDTH_M = 1.5
"""Half-width of the corridor the ego sweeps, in metres.

The BmwX5 is roughly 1.9 m across, so 0.95 m plus a small margin. Anything further to
the side is passed rather than braked for: the verge is full of cones, signs and
pedestrians that a run should drive past.
"""

SURFACE_MODELS = frozenset({"road", "road line", "stop line"})
"""Recognised objects that are the road itself rather than something standing on it.

Webots labels the road surface and its lane markings, which is what makes segmentation
ground truth useful, but it means every frame reports objects lying dead ahead. Anything
reasoning about obstacles has to exclude them by name.
"""

OBJECT_CLASS_BY_MODEL = {
    "Citroen C-Zero": ObjectClass.VEHICLE,
    "pedestrian": ObjectClass.PEDESTRIAN,
    "traffic cone": ObjectClass.OBSTACLE,
}
"""Known Webots model names mapped to baseline detector classes.

The raw ``model`` remains in every label as source provenance. The mapped ``class`` is
the project-facing category used to evaluate :class:`TrackedObject`; buildings and trees
are deliberately absent because the baseline detector is not asked to recognise them.
"""

SIGN_CLASS_BY_MODEL = {
    "speed limit panel": SignClass.SPEED_LIMIT,
    "stop panel": SignClass.STOP,
}
"""Known Webots sign model names mapped to baseline sign classes.

The current baseline recognises the sign category only; it does not read a speed-limit
number from sign pixels.
"""


def label_partition(model: str) -> tuple[str, str | None]:
    """Map a raw Webots model to its project label partition and class.

    Returns ``objects`` for detector targets, ``signs`` for traffic-sign targets,
    ``surfaces`` for road geometry, or ``context`` for recognised scene context outside
    the Assignment 1 target taxonomy.
    """
    if model in OBJECT_CLASS_BY_MODEL:
        return "objects", OBJECT_CLASS_BY_MODEL[model].value
    if model in SIGN_CLASS_BY_MODEL:
        return "signs", SIGN_CLASS_BY_MODEL[model].value
    if model in SURFACE_MODELS:
        return "surfaces", None
    return "context", None


def recognition_to_bbox(
    centre: tuple[int, int], size: tuple[int, int], width: int, height: int
) -> tuple[float, float, float, float]:
    """Convert a recognition object's image position into a bounding box.

    Webots reports ``position_on_image`` as the **centre** of the box, not its top-left
    corner. This was established empirically on R2025a: reading it as a corner places
    boxes outside the image for objects near the frame edge, which is impossible for a
    box computed on that image.

    Args:
        centre: ``position_on_image`` as ``(x, y)`` in pixels.
        size: ``size_on_image`` as ``(width, height)`` in pixels.
        width: Image width, used to clamp the box to the frame.
        height: Image height, used to clamp the box to the frame.

    Returns:
        The box as ``(x_min, y_min, x_max, y_max)``, clamped to the image bounds.
    """
    cx, cy = centre
    w, h = size
    return (
        max(0.0, cx - w / 2),
        max(0.0, cy - h / 2),
        min(float(width), cx + w / 2),
        min(float(height), cy + h / 2),
    )


EGO_FRONT_FROM_REAR_AXLE_M = 3.68
"""How far the front of the BmwX5's collision box lies ahead of its rear axle, in metres.

From the BmwX5 PROTO (Webots R2025a): the front box of its ``boundingObject`` is 2 m long
and centred 2.6775 m ahead of the rear axle, the vehicle origin where the GPS sits. The
traffic-light labels give the distance to the stop line from both.
"""


def lane_offset_truth(pose: list[float] | None, world_name: str) -> float | None:
    """Return lane ground truth only for worlds with a mapped route."""
    if pose is None or world_name in UNMAPPED_WORLDS:
        return None
    return lane_offset_for_world(pose[0], pose[1], world_name)


TRAFFIC_LIGHT_LABELS = {"green": "green", "orange": "amber", "red": "red", "off": "off"}
"""Webots ``GenericTrafficLight`` states, from its ``state`` field, as label names.

Webots calls the amber lamp orange; the project's traffic-light labels say amber. ``off``
is the state before the light's controller first runs, which is neither red nor a frame
without a light, so it keeps a label of its own.
"""


def traffic_light_label(webots_state: str) -> str:
    """Return the label for a Webots traffic-light state.

    Raises:
        ValueError: For a state that Webots' ``GenericTrafficLight`` never reports.
    """
    try:
        return TRAFFIC_LIGHT_LABELS[webots_state]
    except KeyError:
        raise ValueError(f"unknown traffic-light state {webots_state!r}") from None


def along_road_m(origin, target, road_direction) -> float:
    """Return how far ``target`` lies ahead of ``origin`` along the road, in metres.

    Positions are world ``(x, y, ...)``; ``road_direction`` is a unit ``(x, y)`` vector.
    """
    return (target[0] - origin[0]) * road_direction[0] + (target[1] - origin[1]) * road_direction[1]


def traffic_light_truth(
    *,
    webots_state: str,
    time_s: float,
    state_since_s: float,
    rear_axle,
    stop_line,
    light,
    road_direction,
    bbox: list[float] | None,
) -> dict:
    """Return one frame's ground truth about the light, for evaluation only.

    Distances run along the road: to the stop line's near edge from the rear axle (the
    GPS position) and from the front of the collision box, and to the light's pole from
    the camera. The lamps hang 0.12 m nearer the car than the pole in Webots'
    ``GenericTrafficLight``. ``state_age_s`` is the time since the state last changed, so
    that frames within a step of a change can be told apart: the image and the state
    field may disagree there by one simulation step.
    """
    to_stop_line = along_road_m(rear_axle, stop_line, road_direction)
    return {
        "state": traffic_light_label(webots_state),
        "webots_state": webots_state,
        "state_age_s": round(time_s - state_since_s, 6),
        "stop_line_from_rear_axle_m": to_stop_line,
        "stop_line_from_front_m": to_stop_line - EGO_FRONT_FROM_REAR_AXLE_M,
        "light_pole_from_camera_m": along_road_m(rear_axle, light, road_direction)
        - WEBOTS_CAMERA_FORWARD_M,
        "bbox": bbox,
    }


def start_position(rear_axle, stop_line, road_direction, front_to_stop_line_m: float) -> list:
    """Return the rear-axle position that puts the car's front this far before the stop line.

    The car moves along the road only, keeping its lateral position and its height.
    """
    shift = (
        along_road_m(rear_axle, stop_line, road_direction)
        - EGO_FRONT_FROM_REAR_AXLE_M
        - front_to_stop_line_m
    )
    return [
        rear_axle[0] + shift * road_direction[0],
        rear_axle[1] + shift * road_direction[1],
        rear_axle[2],
    ]


def planar_depth(position: tuple[float, float, float]) -> float:
    """Return the planar depth of a recognised object.

    This is forward-axis distance, distinct from lateral offset and Euclidean distance,
    so that ground truth matches what a ``RangeFinder`` measures.
    The two agree at the image centre and diverge towards the edges, so mixing them
    manufactures an error that looks like an estimator degrading off-axis.

    Args:
        position: ``CameraRecognitionObject.position``, in metres relative to the camera.

    Returns:
        Planar depth in metres.
    """
    return float(position[FORWARD_AXIS])


def _save_png(path: Path, rgb: np.ndarray) -> None:
    """Write an RGB array as a PNG without pulling in an image library.

    Args:
        path: Destination file.
        rgb: ``(H, W, 3)`` ``uint8`` array.
    """
    import zlib

    height, width, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def _report_following(stats: dict[str, int]) -> None:
    """Say how the road follower did, loudly enough that a bad world cannot hide.

    The follower is tuned for our own worlds. Recorded somewhere else it will not raise;
    it will quietly aim at the wrong place and the vehicle will drive on the line or off
    the road, and the recording will look plausible until someone opens the frames. So
    the run reports which path it took, and warns when the numbers say the assumptions
    did not hold.
    """
    seen = stats["frames"]
    if not seen:
        return

    fallback = stats["fallback"] / seen
    missing = stats["no_road"] / seen
    print(
        f"  road follower: dividing line used on {stats['divider'] / seen:.0%} of frames, "
        f"width fallback on {fallback:.0%}, no road visible on {missing:.0%}"
    )
    if missing > 0.1:
        print(
            "  WARNING: the road was not visible in a tenth of frames or more. Check "
            "--lookahead and --camera-height against this camera's mounting, and that "
            "the world's road carries "
            "recognitionColors."
        )
    elif fallback > 0.5:
        print(
            "  WARNING: the dividing line was rarely found, so most steering came from "
            "--lane-fraction, which assumes our own road geometry. Check that this world "
            "has a marked centre line and that --lane-fraction suits its width."
        )


def _traffic_light_scene(robot, args) -> dict:
    """Find the light and its stop line, and move the car if ``--start-distance`` asks.

    Called on the first step, once the supervisor can report node positions.
    """
    light_node = robot.getFromDef(args.traffic_light)
    stop_node = robot.getFromDef(args.stop_line)
    for name, node in ((args.traffic_light, light_node), (args.stop_line, stop_node)):
        if node is None:
            raise SystemExit(f"the world has no node DEF {name}")
    orientation = stop_node.getOrientation()
    road_direction = (orientation[0], orientation[3])
    norm = math.hypot(*road_direction)
    road_direction = (road_direction[0] / norm, road_direction[1] / norm)
    scene = {
        "state_field": light_node.getField("state"),
        "stop_line": list(stop_node.getPosition()),
        "position": list(light_node.getPosition()),
        "road_direction": road_direction,
    }
    if args.start_distance is not None:
        ego = robot.getSelf()
        translation = ego.getField("translation")
        translation.setSFVec3f(
            start_position(
                translation.getSFVec3f(), scene["stop_line"], road_direction, args.start_distance
            )
        )
        ego.resetPhysics()
    return scene


def main() -> None:
    """Drive the simulation and record frames until the frame budget is reached."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Clear an existing recording in --out before starting. Without it a "
        "non-empty directory is refused, since a shorter run would otherwise leave the "
        "tail of the previous one behind with nothing in labels.json describing it.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=150,
        help="Frames to record. Reaching the bend needs both enough of them and a "
        "follower steering through it: at 25 km/h the first straight takes 8.6 s and "
        "the curve another 4.5 s, so fewer than about 130 frames at the default "
        "sampling rate stops before the road turns.",
    )
    parser.add_argument(
        "--every",
        type=int,
        default=10,
        help="Record one frame in N simulation steps. With a 10 ms step this is 10 fps, "
        "so 150 frames is 15 s of driving.",
    )
    parser.add_argument("--camera", default="camera", help="Camera device name")
    parser.add_argument("--range", dest="range_name", default="range-finder")
    parser.add_argument(
        "--speed",
        type=float,
        default=0.0,
        help="Cruising speed in km/h. Above zero the vehicle is driven while recording, "
        "which requires the robot to be a Car. Leave at zero for a stationary robot.",
    )
    parser.add_argument(
        "--stop-distance",
        type=float,
        default=6.0,
        help="Stop the run if a recognised object comes closer than this, in metres. "
        "The recorder has no perception driving it, so anything left in the lane would "
        "be hit, and frames after a collision are worthless. Set to 0 to disable.",
    )
    parser.add_argument(
        "--brake-distance",
        type=float,
        default=18.0,
        help="Begin easing off the throttle once a blocking object is this close, in "
        "metres. Speed then falls linearly to zero at --stop-distance, so the approach "
        "is recorded at a range of speeds instead of ending in an abrupt halt.",
    )
    parser.add_argument(
        "--steering",
        type=float,
        default=0.0,
        help="Constant steering bias in radians, added to whatever the road follower asks "
        "for. Webots steers positive to the right, the opposite of our own ControlCommand "
        "convention. A small value makes the vehicle drift across its lane while still "
        "following the road, which is how recordings covering a range of lane offsets are "
        "produced.",
    )
    parser.add_argument(
        "--lane-fraction",
        type=float,
        default=0.25,
        help="Fallback only, used when the dividing line is not visible: where our lane "
        "centre sits across the road, as a fraction in from the near edge. The default "
        "is the geometry of our worlds, 1.75 m into a 7 m carriageway. A road of a "
        "different width or lane count needs a different value.",
    )
    parser.add_argument(
        "--lookahead",
        type=float,
        nargs=2,
        default=(8.0, 15.0),
        metavar=("NEAR", "FAR"),
        help="How far ahead, in metres, to look for the road. The image rows to sample "
        "are computed from this and the camera's own geometry, so the follower adapts to "
        "a different resolution, field of view or mounting height without being retuned. "
        "Look too far and the vehicle cuts corners: our bend has a 20 m radius, and a "
        "band reaching 65 m aims past the whole curve.",
    )
    parser.add_argument(
        "--camera-height",
        type=float,
        default=WEBOTS_CAMERA_HEIGHT_M,
        help="Camera height above the road in metres. For our worlds: the BmwX5 sits at "
        "z=0.40, its roof slot at 1.45, the camera at -0.05 within it, and the road "
        "surface at 0.02.",
    )
    parser.add_argument(
        "--follow-gain",
        type=float,
        default=0.5,
        help="Proportional gain of the road follower. Zero disables following, leaving "
        "only the constant --steering bias, which drives straight off the road at the "
        "first bend.",
    )
    parser.add_argument(
        "--traffic-light",
        metavar="DEF",
        help="DEF name of a GenericTrafficLight whose state to record with every frame, "
        "as ground truth, with the distances to it and to the stop line; for example "
        "TRAFFIC_LIGHT in worlds/avnav_traffic_light.wbt. The ego must be a supervisor "
        "to read it. Every change of state is logged too, to the simulation step.",
    )
    parser.add_argument(
        "--stop-line",
        metavar="DEF",
        default="STOP_LINE",
        help="DEF name of the stop line the light controls. Its translation is taken as "
        "the near edge, where the car's front must stop, and its +X as the road's "
        "direction. Used with --traffic-light.",
    )
    parser.add_argument(
        "--start-distance",
        type=float,
        help="With --traffic-light: first move the car along the road so that its front "
        "is this many metres before the stop line. With --speed 0 it stays there, to "
        "record the light from a fixed distance through its cycle.",
    )
    args = parser.parse_args()
    if args.start_distance is not None and args.traffic_light is None:
        parser.error("--start-distance needs --traffic-light")

    # Imported here, not at module scope, so that --help and the pure helpers above stay
    # usable on a machine with no Webots installation.
    #
    # A stationary robot records the same frame N times, which is worthless as a dataset,
    # so anything above zero speed uses the Driver API. Driver subclasses Robot, so every
    # sensor call below is identical either way.
    driving = args.speed > 0
    if driving:
        from vehicle import Driver

        robot = Driver()
        robot.setCruisingSpeed(args.speed)
        robot.setSteeringAngle(args.steering)
    elif args.traffic_light is not None:
        # The light's state is read through the supervisor API. A stationary car is
        # worth recording here: the light changes even though the view does not.
        from controller import Supervisor

        robot = Supervisor()
    else:
        from controller import Robot

        robot = Robot()

    timestep = int(robot.getBasicTimeStep())
    if args.traffic_light is not None and not robot.getSupervisor():
        raise SystemExit(
            "--traffic-light reads the light's state as a supervisor: set "
            "`supervisor TRUE` on the ego, as worlds/avnav_traffic_light.wbt does"
        )

    # Driver is not a drop-in for Robot here. It subclasses Supervisor and overrides
    # step() to take no argument, advancing by the basic time step on its own, whereas
    # Robot.step() wants the step in milliseconds. Passing one to a Driver raises a
    # TypeError, so the call is chosen once rather than at every iteration.
    if driving:

        def advance() -> int:
            return robot.step()

    else:

        def advance() -> int:
            return robot.step(timestep)

    camera = robot.getDevice(args.camera)
    camera.enable(timestep)
    camera.recognitionEnable(timestep)
    if camera.hasRecognitionSegmentation():
        camera.enableRecognitionSegmentation()

    range_finder = robot.getDevice(args.range_name)
    if range_finder is not None:
        range_finder.enable(timestep)

    # Ego pose, recorded for evaluation and never fed to the core. A forward camera
    # cannot measure its own lateral position in a curve: the nearest ground it sees is
    # about 6.5 m ahead, where a 20 m radius has already displaced the road by a metre,
    # so road offset and road curvature are indistinguishable from the image alone.
    # The pose settles that, and it is also what GroundTruthSample.pose exists for.
    world_name = Path(robot.getWorldPath()).name
    gps = robot.getDevice("gps")
    if gps is not None:
        gps.enable(timestep)

    # Writing into a directory that already holds a recording leaves the frames of the
    # longer previous run behind, with no entry in labels.json, so the set quietly
    # contains images nothing describes. Refuse rather than mix the two.
    existing = sorted((args.out / "rgb").glob("*.png")) if (args.out / "rgb").is_dir() else []
    if existing and not args.overwrite:
        raise SystemExit(
            f"{args.out} already holds {len(existing)} frames. Recording here would leave "
            f"any frames beyond this run in place, unlabelled. Choose another --out, or "
            f"pass --overwrite to clear it first."
        )
    if existing and args.overwrite:
        for sub in ("rgb", "depth", "seg"):
            for stale in (args.out / sub).glob("*"):
                stale.unlink()
        print(f"cleared {len(existing)} frames from {args.out}")

    width, height = camera.getWidth(), camera.getHeight()

    # Turn the look-ahead distances into image rows using the camera's own geometry
    # rather than fixed fractions of the frame. For a pinhole looking level at flat
    # ground, a point d metres ahead projects to row cy + fy * (h / d).
    focal_y = (width / 2) / math.tan(camera.getFov() / 2)
    near, far = sorted(args.lookahead)
    band_bottom = min(height, int(height / 2 + focal_y * args.camera_height / near))
    band_top = max(0, int(height / 2 + focal_y * args.camera_height / far))
    if band_top >= band_bottom:
        raise SystemExit(
            f"--lookahead {near}-{far} m maps to rows {band_top}-{band_bottom}, which is "
            f"empty for a {width}x{height} camera {args.camera_height} m above the road"
        )
    for sub in ("rgb", "depth", "seg"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    def road_steering() -> float | None:
        """Steer towards the centre of the road, using the segmentation ground truth.

        Driving at a fixed steering angle cannot follow a road that bends: it leaves the
        carriageway at the first curve, whatever the angle. Rather than encode the curve
        geometry here, which would have to be rederived every time the world changes,
        the follower looks at where the road actually is in the image.

        Aim at the centre of **our own lane**, not of the road. An earlier version took
        the centroid of every road pixel, which is the middle of a two-lane carriageway,
        so the vehicle obediently drove onto the dividing line and then into the opposite
        lane. Measured on a frame where the car was correctly positioned, the whole-road
        centroid sits about 56 pixels left of image centre while the own-lane centroid
        sits within 3 pixels of it.

        The lane is taken as the road pixels on our side of the dividing line. Where the
        line is dashed and momentarily absent, the target falls back to a fixed fraction
        of the road's apparent width in from its near edge, which needs no line at all
        and lands within 8 pixels of centre on that same frame.

        Using ground truth is a deliberate cheat, available only because this is a
        data-collection tool: the pipeline under test has to find the road for itself.

        Returns:
            A steering angle in radians, positive to the right per the Webots convention,
            or ``None`` when no road is visible.
        """
        if not camera.isRecognitionSegmentationEnabled():
            return None
        data = camera.getRecognitionSegmentationImage()
        if not data:
            return None
        follow_stats["frames"] += 1

        mask = decode_segmentation_mask(data, width, height)
        band = mask[band_top:band_bottom]
        road = np.nonzero((band == SegmentationClass.ROAD) | (band == SegmentationClass.LANE_LINE))[
            1
        ]
        if road.size == 0:
            follow_stats["no_road"] += 1
            return None

        divider = np.nonzero(band == SegmentationClass.LANE_LINE)[1]
        target = None
        if divider.size > 20:
            own_lane = road[road > np.median(divider)]
            if own_lane.size:
                target = float(own_lane.mean())
        if target is None:
            follow_stats["fallback"] += 1
            low, high = np.percentile(road, 2), np.percentile(road, 98)
            target = float(high - args.lane_fraction * (high - low))
        else:
            follow_stats["divider"] += 1

        error = (target - width / 2) / (width / 2)
        return max(-0.4, min(0.4, args.follow_gain * error))

    def blocking_distance(objects: list) -> float | None:
        """Return the range to the nearest recognised object standing in the ego's path.

        Uses simulator ground truth rather than perception, which is legitimate here:
        this is a data-collection tool, not the pipeline under test.

        Blocking is decided from the object's lateral position in metres, not from where
        its bounding box sits in the image. An image-space test was tried and failed on
        the cluttered world: a building fifteen metres to the side spans the full frame
        width, so its box centre lands on the image centre by construction and it counted
        as standing in the road. Nineteen frames of a run were spent braking for it.

        Readings closer than ``BLOCKING_MIN_DISTANCE_M`` are ignored, because recognition
        stops being reliable there: a car a full lane away was reported at 1.49 m once it
        came within three metres, which is inside the corridor. ``BLOCKING_HALF_WIDTH_M``
        is the corridor the vehicle actually sweeps. An earlier
        attempt used two metres, which is wider than the car and caught cones on the
        verge; the failure then looked like a wrong axis, but the axis was right and the
        threshold merely generous.

        The road surface and its markings are recognised objects too, always directly
        ahead by construction, so they are excluded by name.
        """
        blocking = [
            planar_depth(o.getPosition())
            for o in objects
            if o.getModel() not in SURFACE_MODELS
            and planar_depth(o.getPosition()) > BLOCKING_MIN_DISTANCE_M
            and abs(o.getPosition()[1]) < BLOCKING_HALF_WIDTH_M
        ]
        return min(blocking) if blocking else None

    follow_stats = dict.fromkeys(("frames", "divider", "fallback", "no_road"), 0)
    labels: list[dict] = []
    captured = 0
    step = 0
    halted = ""
    stopped_frames = 0
    light = None
    transitions: list[dict] = []

    while advance() != -1 and captured < args.frames:
        step += 1
        if args.traffic_light is not None:
            if light is None:
                light = _traffic_light_scene(robot, args)
            # Every step, not only recorded frames, so that each change is timed to the
            # simulation step and the amber phase can be measured.
            state = light["state_field"].getSFString()
            if not transitions or transitions[-1]["webots_state"] != state:
                transitions.append(
                    {
                        "time_s": robot.getTime(),
                        "state": traffic_light_label(state),
                        "webots_state": state,
                    }
                )
        if step % args.every:
            continue

        stem = f"{captured:06d}"
        rgb = decode_camera_image(camera.getImage(), width, height)
        _save_png(args.out / "rgb" / f"{stem}.png", rgb)

        if range_finder is not None:
            depth = decode_range_image(range_finder.getRangeImage(), width, height)
            # float16 compressed, which is about five times smaller than a raw float32
            # .npy. Depth is committed alongside the frames, so size decides whether a
            # useful recording can live in the repository at all. The precision cost is
            # about 5 cm at 100 m and 5 mm at 10 m, far below the accuracy we claim.
            np.savez_compressed(args.out / "depth" / f"{stem}.npz", depth=depth.astype(np.float16))

        if camera.isRecognitionSegmentationEnabled():
            data = camera.getRecognitionSegmentationImage()
            if data:
                seg = decode_camera_image(data, width, height)
                _save_png(args.out / "seg" / f"{stem}.png", seg)

        if driving and args.follow_gain != 0:
            follow = road_steering()
            if follow is not None:
                robot.setSteeringAngle(follow + args.steering)

        objects = list(camera.getRecognitionObjects())
        if driving and args.stop_distance > 0:
            nearest = blocking_distance(objects)
            if nearest is not None and nearest < args.brake_distance:
                # Linear ramp from full speed at --brake-distance to zero at
                # --stop-distance. Slowing down rather than cutting the throttle keeps
                # the approach in the recording: frames of the same obstacle at a range
                # of distances and speeds are exactly what distance estimation and the
                # safety logic need to be checked against.
                span = max(args.brake_distance - args.stop_distance, 1e-6)
                ratio = (nearest - args.stop_distance) / span
                robot.setCruisingSpeed(args.speed * max(0.0, min(1.0, ratio)))
                if nearest < args.stop_distance:
                    halted = f"stopped: object {nearest:.1f} m ahead"

        pose = list(gps.getValues()) if gps is not None else None

        def described(obj: object, project_class: str | None) -> dict:
            label = {
                "model": obj.getModel(),
                "webots_id": obj.getId(),
                "bbox": recognition_to_bbox(
                    obj.getPositionOnImage(), obj.getSizeOnImage(), width, height
                ),
                "distance_m": planar_depth(obj.getPosition()),
                "position": list(obj.getPosition()),
            }
            if project_class is not None:
                label["class"] = project_class
            return label

        # Surfaces are separated from objects because a road's bounding box is not a
        # detection target. Each road segment is one Solid spanning the whole visible
        # stretch, so its box covers 75 per cent of the frame on average and 99 per cent
        # at worst, and there are more of these entries than of everything else combined.
        # Scored as objects they would sink any detector's recall for reasons that have
        # nothing to do with the detector. Where the road is belongs in the segmentation
        # mask, which is where it is.
        partitions = {"objects": [], "signs": [], "context": [], "surfaces": []}
        for obj in objects:
            partition, project_class = label_partition(obj.getModel())
            partitions[partition].append(described(obj, project_class))
        # The signed offset from the lane centre, which is what LaneResult.lateral_offset
        # is measured against. On a straight it is a subtraction, but through the bend the
        # lane centre is an arc, so deriving it needs the route geometry and the direction
        # of travel. Recorded here so every consumer gets the same answer rather than four
        # slightly different ones.
        offset = lane_offset_truth(pose, world_name)
        frame_label = {
            "frame_id": captured,
            "time_s": robot.getTime(),
            "ego_position": pose,
            "lane_offset_true": offset,
            **partitions,
        }
        if light is not None:
            lamps = [o for o in objects if o.getModel() == "traffic light"]
            nearest = min(lamps, key=lambda o: planar_depth(o.getPosition()), default=None)
            frame_label["traffic_light"] = traffic_light_truth(
                webots_state=transitions[-1]["webots_state"],
                time_s=robot.getTime(),
                state_since_s=transitions[-1]["time_s"],
                rear_axle=pose,
                stop_line=light["stop_line"],
                light=light["position"],
                road_direction=light["road_direction"],
                bbox=None
                if nearest is None
                else recognition_to_bbox(
                    nearest.getPositionOnImage(), nearest.getSizeOnImage(), width, height
                ),
            )
        labels.append(frame_label)
        captured += 1
        # Keep recording for a moment after the vehicle has stopped, so the run ends
        # with the obstacle held at close range rather than cutting off at the instant
        # of arrival.
        if halted:
            stopped_frames += 1
            if stopped_frames >= 5:
                break

    (args.out / "labels.json").write_text(
        json.dumps(
            {
                "source": "webots R2025a",
                # Provenance, so a recording says how it was made rather than relying on
                # someone remembering. Reconstructing the arguments for six existing runs
                # took longer than writing this line.
                "recorded_with": " ".join(sys.argv),
                # The world is launched in a separate terminal, so it never appears in
                # sys.argv and the command alone cannot say which scene a recording came
                # from. Asked of the simulator rather than passed as an argument: a
                # --world-name flag can be typed wrongly or forgotten, this cannot.
                "world": Path(robot.getWorldPath()).name,
                "world_path": robot.getWorldPath(),
                "settings": {
                    "frames": args.frames,
                    "every": args.every,
                    "speed_kmh": args.speed,
                    "steering_bias_rad": args.steering,
                    "lookahead_m": list(args.lookahead),
                    "follow_gain": args.follow_gain,
                    "lane_fraction": args.lane_fraction,
                    "camera_height_m": args.camera_height,
                    "stop_distance_m": args.stop_distance,
                    "brake_distance_m": args.brake_distance,
                    "traffic_light": args.traffic_light,
                    "stop_line": args.stop_line if args.traffic_light else None,
                    "start_distance_m": args.start_distance,
                },
                "image_size": [width, height],
                "bbox_format": "x_min,y_min,x_max,y_max pixels, origin top-left",
                "distance_convention": "planar depth in metres along the camera forward axis",
                "depth_format": "npz, key 'depth', float16 metres, NaN where unusable",
                "ego_position": "world xyz in metres from the ego GPS, evaluation only",
                "lane_offset_true": "metres from the ego lane centre, positive to its left, "
                "per avnav.core.evaluation.route; evaluation only",
                "objects": "detector targets with class vehicle, pedestrian, or obstacle",
                "signs": "traffic-sign targets with class speed_limit, stop, yield, or unknown",
                "context": "recognised scene context outside the baseline target taxonomy; "
                "preserved for inspection, never scored as a detector or sign target",
                "surfaces": "road and lane markings, whose boxes span most of the frame and "
                "are not detection targets; use the segmentation mask for these",
                "time_s": "simulation time of the frame in seconds",
                "traffic_light": "with --traffic-light, evaluation only: the light's state "
                "(red, amber, green, or off before its controller starts; Webots' orange is "
                "amber), the state's age in seconds, distances along the road to the stop "
                "line's near edge from the rear axle and from the front of the collision box "
                f"({EGO_FRONT_FROM_REAR_AXLE_M} m ahead of the axle) and to the light's pole "
                "from the camera, and the light's box when Webots recognises it",
                "traffic_light_transitions": transitions,
                "frames": labels,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"recorded {captured} frames to {args.out}")
    _report_following(follow_stats)
    if halted:
        print(f"  {halted}; slowed to a halt rather than driving into it")


if __name__ == "__main__":
    main()

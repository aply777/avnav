"""Run the merged perception-to-control Pipeline against a live Webots world.

Run this through Webots' controller launcher, not ordinary Python, for example::

    $WEBOTS_HOME/Contents/MacOS/webots-controller \\
      --robot-name=vehicle tools/run_webots_pipeline.py

The terminal status is intentionally based only on Pipeline telemetry.  It makes the
current lane, safety decision, signs and command inspectable during the demonstration
without reading simulator ground truth.  Open the appropriate project ``.wbt`` world
in Webots first.

Assignment 2 modules are loaded by import path, so a member can test their own class
from their own branch without changes here::

    ... tools/run_webots_pipeline.py \\
      --stop-rule avnav.core.navigation.sign_rule_state:StopSignRuleState \\
      --telemetry /tmp/stop_run.csv

``--telemetry`` writes one CSV row per control tick, built only from Pipeline outputs,
which is the evidence to attach to a pull request. ``--objects-log`` adds one row per
object the tick's safety check judged, to find out why safety stopped or slowed the car.

By default each perception refresh holds the simulation still while it runs, 0.12 s
typically and up to 0.57 s on an M3 laptop, which shows as a freeze five times a second.
``--async-perception`` (with an ``--ego-motion`` source) perceives on a worker thread
instead, so the simulation keeps moving; see :class:`avnav.core.pipeline.Pipeline`.

A speedometer overlay in the Webots 3D view shows the speed the core received, the
planner's target and limit, and what the car is doing (:mod:`avnav.adapters.webots_hud`);
``--no-hud`` turns it off.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import inspect
import json
import math
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path

import cv2
import numpy as np

from avnav.adapters.gps_receiver import NoisyGpsReceiver
from avnav.adapters.webots_adapter import (
    MAX_STEERING_ANGLE_RAD,
    MAX_TARGET_SPEED_MPS,
    WEBOTS_CAMERA_FORWARD_M,
    WEBOTS_FRONT_BUMPER_M,
    WEBOTS_WHEELBASE_M,
    WebotsAdapter,
)
from avnav.adapters.webots_hud import HudReading, Tone
from avnav.adapters.webots_minimap import MinimapPose
from avnav.core.common import (
    CameraIntrinsics,
    ControlCommand,
    DrivingMode,
    LaneResult,
    SafetyLevel,
    SegmentationClass,
    SensorFrame,
)
from avnav.core.control.pid_controller import PIDController
from avnav.core.localisation.map_position import MapPositionTracker
from avnav.core.navigation.route_planner import Place, RoadMap, RoutePlan, plan_route
from avnav.core.navigation.speed_planner import SpeedPlanner
from avnav.core.perception.classical_lane import ClassicalLaneExtractor
from avnav.core.perception.detector import Detector
from avnav.core.perception.distance import in_ego_path, lateral_span_m
from avnav.core.perception.lane_tracker import LaneTracker
from avnav.core.perception.segmenter import Segmenter
from avnav.core.perception.sign_recogniser import SignRecogniser
from avnav.core.perception.speed_limit_classifier import MobileNetSpeedLimitClassifier
from avnav.core.perception.traffic_light_classifier import MobileNetTrafficLightClassifier
from avnav.core.pipeline import Pipeline

_SEGMENTATION_COLOURS_BGR = {
    SegmentationClass.BACKGROUND: (40, 30, 25),
    SegmentationClass.ROAD: (100, 100, 100),
    SegmentationClass.LANE_LINE: (245, 245, 245),
    SegmentationClass.VEHICLE: (30, 160, 255),
    SegmentationClass.PEDESTRIAN: (220, 80, 220),
    SegmentationClass.OBSTACLE: (30, 130, 255),
}
_DASH_PX = 8
"""Length of each dash, and of the gap after it, on a predicted box's outline."""
_OBJECT_COLOURS_BGR = {
    "vehicle": (30, 160, 255),
    "pedestrian": (220, 80, 220),
    "obstacle": (30, 130, 255),
}
_SIGN_COLOUR_BGR = (210, 80, 40)
_RUNTIME_PATH_COLOURS_BGR = {
    "lane": (0, 255, 0),
    "lane_map": (255, 255, 0),
    "route": (255, 0, 0),
}
# The key in each view's top-right corner, in the order the paths are drawn.
_PATH_LEGEND = (
    ("detected lane", _RUNTIME_PATH_COLOURS_BGR["lane"]),
    ("lane map", _RUNTIME_PATH_COLOURS_BGR["lane_map"]),
    ("route", _RUNTIME_PATH_COLOURS_BGR["route"]),
)
# --record-views writes this many video frames per second of simulation time.
RECORD_VIEWS_FPS = 25.0
# Its codec by file suffix: FFV1 is lossless, for a video to be edited or stacked later;
# MPEG-4 Part 2 plays anywhere but smears the small status text.
RECORD_VIEWS_CODECS = {".mkv": "FFV1", ".avi": "MJPG"}

REPO_ROOT = Path(__file__).resolve().parents[1]
"""Where relative output paths start; the launcher runs this script from tools/."""


def build_sign_recogniser(
    detector_weights: Path | None,
    classifier_weights: Path | None,
) -> SignRecogniser:
    """Build Workstream C's learned sign stack from local checkpoints.

    Paths are checked before Webots starts so a typo cannot silently turn a learned
    evaluation into the OpenCV fallback. Supplying neither path intentionally builds
    the existing classical recogniser.
    """
    if detector_weights is not None and not detector_weights.is_file():
        raise ValueError(f"sign detector weights not found: {detector_weights}")
    if classifier_weights is not None and not classifier_weights.is_file():
        raise ValueError(f"speed-limit classifier weights not found: {classifier_weights}")

    classifier = (
        None if classifier_weights is None else MobileNetSpeedLimitClassifier(classifier_weights)
    )
    return SignRecogniser(
        weights=detector_weights,
        speed_limit_classifier=classifier,
    )


def build_detector_sign_recogniser(detector, classifier_weights: Path | None) -> SignRecogniser:
    """Signs from the object detector's own boxes: one YOLO for objects, lights and signs.

    The detector must be :class:`~avnav.core.perception.yolo_detector.YoloDetector`; its
    stop, give-way, speed-limit and other-sign boxes reach Workstream C's
    ``SignRecogniser`` through ``YoloSignBackend``, with the OpenCV colour rules switched
    off (they called oil barrels and a red advertising board STOP in the city). The
    speed-limit value still comes from C's classifier when its checkpoint is given.

    Raises:
        ValueError: If ``detector`` is not a ``YoloDetector`` or the classifier file is missing.
    """
    from avnav.core.perception.yolo_detector import YoloDetector, YoloSignBackend

    if not isinstance(detector, YoloDetector):
        raise ValueError(
            "--signs-from-detector needs --detector "
            "avnav.core.perception.yolo_detector:YoloDetector"
        )
    if classifier_weights is not None and not classifier_weights.is_file():
        raise ValueError(f"speed-limit classifier weights not found: {classifier_weights}")
    classifier = (
        None if classifier_weights is None else MobileNetSpeedLimitClassifier(classifier_weights)
    )
    return SignRecogniser(
        learned_detector=YoloSignBackend(detector),
        use_classical_fallback=False,
        speed_limit_classifier=classifier,
    )


def build_demo_speed_planner(cruise_mps: float | None) -> SpeedPlanner | None:
    """Build an optional Webots-demo cruise override without changing the default.

    The lower bound preserves the planner's existing 3 m/s safety slow-down target;
    the upper bound matches the Webots adapter's actuator limit. Omitting the option
    returns ``None`` so :class:`Pipeline` continues to construct its normal 8 m/s
    planner.
    """
    if cruise_mps is None:
        return None
    if not math.isfinite(cruise_mps) or not 3.0 <= cruise_mps <= MAX_TARGET_SPEED_MPS:
        raise ValueError(
            f"--demo-cruise-mps must be finite and between 3 and {MAX_TARGET_SPEED_MPS:g}"
        )
    return SpeedPlanner(default_cruise=cruise_mps)


def build_traffic_light_classifier(weights: Path | None) -> MobileNetTrafficLightClassifier | None:
    """Build Member C's colour classifier, refusing a missing checkpoint before Webots."""
    if weights is None:
        return None
    if not weights.is_file():
        raise ValueError(f"traffic-light classifier weights not found: {weights}")
    return MobileNetTrafficLightClassifier(weights)


def _sign_text(sign) -> str:
    """Format one recognised sign for terminal, overlay and CSV evidence."""
    label = sign.cls.value
    if sign.value is not None:
        label += f":{sign.value:g}kmh"
    if sign.distance_m is not None:
        label += f"@{sign.distance_m:.1f}m"
    return label


def _traffic_light_text(reading, *, unknown: bool = False) -> str:
    """Format a classified shared-detector light for terminal and CSV evidence."""
    if unknown or getattr(reading, "touches_image_border", False):
        text = "unknown"
    else:
        text = f"{reading.colour.state}:{reading.colour.confidence:.2f}"
    if reading.distance_m is not None:
        text += f"@{reading.distance_m:.1f}m"
    return text


def _red_light_unknown(pipeline: Pipeline) -> bool:
    """Whether the rule abstained on the latest fresh governing-head reading."""

    return getattr(pipeline.red_light_rule, "observation_status", None) == "unknown"


def _control_state(pipeline: Pipeline, command: ControlCommand | None) -> str:
    """Describe the command path without confusing it with navigation intent."""
    perception = pipeline.last_perception
    decision = pipeline.last_decision
    if perception is None or decision is None or command is None:
        return "unavailable"
    if decision.mode == DrivingMode.STOP:
        return "decision_stop"
    if perception.lane.valid:
        return "lane_tracking"
    if command.steering == 0.0 and command.throttle == 0.0 and command.brake >= 1.0:
        return "lane_lost_stop"
    return "lane_lost_grace"


def _speed_cap_status(pipeline: Pipeline) -> str:
    """The controller's own speed cap when it is lower than the planner's target."""
    cap = getattr(pipeline.controller, "last_speed_cap", None)
    target = getattr(pipeline.controller, "last_target_mps", None)
    if cap is None or target is None or cap == "planner":
        return ""
    return f" cap={cap}@{target:.2f}m/s"


def _status_line(
    pipeline: Pipeline,
    *,
    speed: float | None = None,
    command: ControlCommand | None = None,
) -> str:
    """Render one compact, ground-truth-free line of runtime telemetry."""
    perception = pipeline.last_perception
    decision = pipeline.last_decision
    if perception is None or decision is None:
        return "pipeline has not processed a frame"

    signs = ",".join(_sign_text(sign) for sign in perception.signs) or "none"
    lights = (
        ",".join(
            _traffic_light_text(light, unknown=_red_light_unknown(pipeline))
            for light in pipeline.last_traffic_lights
        )
        or "none"
    )
    safety = perception.safety.level.value
    lane_result = perception.lane
    lane = "valid" if lane_result.valid else "invalid"
    lead = (
        "none"
        if perception.lead is None or perception.lead.distance_m is None
        else f"{perception.lead.cls.value}@{perception.lead.distance_m:.1f}m"
    )
    return (
        f"frame={perception.frame_id} lane={lane} "
        f"offset={lane_result.lateral_offset:+.3f}m "
        f"heading={lane_result.heading_error:+.3f}rad "
        f"confidence={lane_result.confidence:.2f} safety={safety} lead={lead} "
        f"signs={signs} lights={lights} mode={decision.mode.value} "
        f"target={decision.target_speed:.2f}m/s "
        f"reason={decision.reason}{_speed_cap_status(pipeline)} "
        f"speed={'?' if speed is None else f'{speed:.2f}m/s'} "
        f"control={_control_state(pipeline, command)} "
        f"steer={'?' if command is None else f'{command.steering:+.3f}'} "
        f"throttle={'?' if command is None else f'{command.throttle:.3f}'} "
        f"brake={'?' if command is None else f'{command.brake:.3f}'} "
        f"perception={'fresh' if pipeline.perception_refreshed else 'cached'} "
        f"semantic={'fresh' if pipeline.semantic_refreshed else 'cached'} "
        f"latency={pipeline.last_perception_latency_ms or 0.0:.0f}ms"
        f"{_module_status(pipeline)}"
    )


def _nearest_ahead(path) -> float | None:
    """Distance to the path's nearest point ahead of the vehicle origin, in metres.

    Uses the map's own ``nearest_forward_m`` when it reports one (``LocalLanePath``
    does). Otherwise takes the nearest point with ``forward >= 0``: points just behind
    the rear axle are kept by the map but say nothing about coverage ahead.
    """
    reported = getattr(path, "nearest_forward_m", None)
    if reported is not None:
        return float(reported)
    return min((point[0] for point in path.points if point[0] >= 0.0), default=None)


def _module_status(pipeline: Pipeline) -> str:
    """Append the plug-in modules' state, only for those that are loaded."""
    parts = []
    if pipeline.stop_rule is not None:
        directive = pipeline.last_stop_directive
        parts.append(f"stop_rule={'?' if directive is None else directive.reason}")
    if pipeline.zebra_rule is not None:
        directive = pipeline.last_zebra_directive
        parts.append(f"zebra_rule={'?' if directive is None else directive.reason}")
    if pipeline.red_light_rule is not None:
        directive = pipeline.last_red_light_directive
        parts.append(f"red_light_rule={'?' if directive is None else directive.reason}")
    if pipeline.lane_map is not None:
        path = pipeline.last_lane_path
        if path is None:
            parts.append("lane_map=?")
        else:
            nearest = _nearest_ahead(path)
            parts.append(
                f"lane_map={'valid' if path.valid else 'invalid'} points={len(path.points)} "
                f"nearest={'?' if nearest is None else f'{nearest:.1f}m'}"
            )
    return "".join(f" {part}" for part in parts)


def load_module_class(spec: str, **kwargs: object) -> object:
    """Instantiate a plug-in from ``"package.module:ClassName"``.

    Args:
        spec: Import path of the module, a colon, and the class name.
        **kwargs: Keyword arguments for the constructor; none for most plug-ins.

    Returns:
        A new instance of the class.

    Raises:
        ValueError: If the spec is malformed, the module or class cannot be found, or
            the constructor does not take ``kwargs``.
    """
    module_name, separator, class_name = spec.partition(":")
    if not separator or not module_name or not class_name:
        raise ValueError(f"expected 'package.module:ClassName', got {spec!r}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise ValueError(
            f"cannot import {module_name!r}; is the branch that adds it checked out? ({error})"
        ) from error
    cls = getattr(module, class_name, None)
    if not isinstance(cls, type):
        raise ValueError(f"{module_name!r} has no class {class_name!r}")
    try:
        # Checked before the call, so a TypeError raised inside the constructor is not
        # mistaken for a missing parameter.
        inspect.signature(cls).bind(**kwargs)
    except TypeError as error:
        names = ", ".join(f"{name}=" for name in kwargs)
        raise ValueError(f"{class_name} does not take {names} ({error})") from error
    return cls(**kwargs)


PLUGIN_OPTIONS = (
    "stop_rule",
    "lane_map",
    "ego_motion",
    "controller",
    "detector",
    "tracker",
    "navigator",
    "zebra_crossings",
    "zebra_rule",
    "overtaker",
    "red_light_rule",
)
"""The plug-in options, named as the ``Pipeline`` arguments they fill."""

DEFAULT_TRACKER = "avnav.core.perception.tracker:SortTracker"
"""The tracker the runner uses unless told otherwise. ``Pipeline`` itself defaults to none."""

NO_PLUGIN = "none"
"""The value that turns a default plug-in off, for example ``--tracker none``."""


def build_plugins(args: argparse.Namespace) -> dict[str, object]:
    """Build the plug-in modules the options name, keyed by their ``Pipeline`` argument.

    An option left unset, or set to :data:`NO_PLUGIN`, builds nothing.
    ``--detector-weights`` reaches the detector as ``weights=``: ``--detector``'s class
    when one is named, otherwise the Assignment 1 ``Detector``. The weights are checked
    here, so a wrong path fails before Webots is touched rather than on the first frame.

    Raises:
        ValueError: Naming the option, if a module cannot be built or the weights file
            does not exist.
    """
    weights = args.detector_weights
    if weights is not None and not weights.is_file():
        raise ValueError(f"--detector-weights: no file at {weights}")
    loaded: dict[str, object] = {}
    for option in PLUGIN_OPTIONS:
        spec = getattr(args, option)
        if spec is None or spec.lower() == NO_PLUGIN:
            continue
        if option == "controller" and spec == "avnav.core.control.mpc_controller:MPCController":
            loaded[option] = default_controller()
            continue
        detector_weights = option == "detector" and weights is not None
        kwargs: dict[str, object] = {"weights": str(weights)} if detector_weights else {}
        if option == "controller" and spec.endswith((":MPCController", ":PIDController")):
            kwargs.update(
                wheelbase_m=WEBOTS_WHEELBASE_M,
                max_steering_rad=MAX_STEERING_ANGLE_RAD,
                camera_forward_m=WEBOTS_CAMERA_FORWARD_M,
            )
        if option == "navigator":
            # The route: a fixed sequence of turns to test with, or a seeded random one.
            kwargs["seed"] = args.route_seed
            if args.route_turns:
                kwargs["turns"] = tuple(args.route_turns.split(","))
        try:
            loaded[option] = load_module_class(spec, **kwargs)
        except ValueError as error:
            raise ValueError(f"--{option.replace('_', '-')}: {error}") from error
    if weights is not None and "detector" not in loaded:
        loaded["detector"] = Detector(weights=str(weights))
    return loaded


def default_controller() -> PIDController:
    """The controller a run uses when ``--controller`` is not given.

    Member D's lateral MPC is the default. Install its solver dependencies with
    ``pip install -e ".[mpc]"``. Missing dependencies must fail visibly rather than
    silently turning an MPC evaluation into a pure-pursuit run.
    """
    from avnav.core.control.mpc_controller import MPCController

    return MPCController(
        wheelbase_m=WEBOTS_WHEELBASE_M,
        max_steering_rad=MAX_STEERING_ANGLE_RAD,
        camera_forward_m=WEBOTS_CAMERA_FORWARD_M,
        solve_period_s=0.1,
        steering_filter_tau_s=0.0,
        max_steering_rate_rad_s=0.6,
        rate_weight=10.0,
        preview_rate_weight=200.0,
        observed_preview=True,
        minimum_lane_speed_mps=0.5,
        lane_resume_speed_mps=0.6,
    )


def plan_destination(args: argparse.Namespace) -> tuple[RoutePlan, RoutePlan] | None:
    """The turns to ``--destination``, planned by A* on ``--road-map`` from ``--start``.

    Returns the A* plan and, for comparison, Dijkstra's, or ``None`` without
    ``--destination``. The plan's turns become the navigator's fixed route, as
    ``--route-turns`` would; after the last of them the navigator repeats them. The route
    planner itself does not stop at the named destination. With map-position monitoring,
    travel beyond the final chain's length allowance or a successfully completed crossing
    beyond the final planned intersection latches ``map_mismatch`` and stops the car. The
    map is read before Webots is touched; :func:`build_map_position` gives the planned
    topology to the run-time monitor without exposing simulator ground truth.

    Raises:
        ValueError: Naming the option, unless ``--road-map``, ``--start`` and
            ``--destination`` come together with ``--navigator`` and without
            ``--route-turns``; for a map or place the planner refuses; or when the
            destination is ahead on the start road, with no intersection to cross.
    """
    given = {option: getattr(args, option, None) for option in ("road_map", "start", "destination")}
    if all(value is None for value in given.values()):
        return None
    missing = [f"--{option.replace('_', '-')}" for option, value in given.items() if value is None]
    if missing:
        raise ValueError(
            f"--road-map, --start and --destination go together; {', '.join(missing)} missing"
        )
    if args.route_turns:
        raise ValueError("--destination plans the turns; pass it or --route-turns, not both")
    if args.navigator is None or args.navigator.lower() == NO_PLUGIN:
        raise ValueError("--destination needs --navigator to take the planned turns")
    if args.ego_motion is None or args.ego_motion.lower() == NO_PLUGIN:
        raise ValueError("--destination needs --ego-motion to track map position")
    try:
        road_map = RoadMap.from_json(args.road_map)
        start, goal = Place.parse(args.start), Place.parse(args.destination)
        astar = plan_route(road_map, start, goal)
        dijkstra = plan_route(road_map, start, goal, heuristic="zero")
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(f"--destination: {error}") from error
    if not astar.turns:
        raise ValueError(
            f"--destination: {goal.road} is ahead on {start.road}, with no intersection to "
            "cross; drive there without --destination"
        )
    return astar, dijkstra


def minimap_route(args: argparse.Namespace) -> tuple[dict, tuple[str, ...], float] | None:
    """What the minimap draws for ``--road-map`` (#62, V3): the map's data, the planned
    roads, and the start road's heading, which starts :class:`MinimapPose`.

    The plan is A*'s for the same places, so the roads are those the navigator's turns
    take. ``None`` without ``--road-map``, or with ``--no-hud``. Run it after
    :func:`apply_destination`, which has checked the options.
    """
    if args.road_map is None or args.no_hud:
        return None
    data = json.loads(Path(args.road_map).read_text(encoding="utf-8"))
    road_map = RoadMap.from_dict(data)
    start = Place.parse(args.start)
    plan = plan_route(road_map, start, Place.parse(args.destination))
    leg, index = road_map.leg(start)
    (x0, y0), (x1, y1) = leg.points[index], leg.points[index + 1]
    return data, plan.roads, math.atan2(y1 - y0, x1 - x0)


def apply_destination(
    args: argparse.Namespace, plans: tuple[RoutePlan, RoutePlan] | None = None
) -> str | None:
    """Plan ``--destination`` and hand its turns to the navigator as ``--route-turns``.

    Returns the plan to print, or ``None`` without ``--destination``. Raises what
    :func:`plan_destination` raises.
    """
    if plans is None:
        plans = plan_destination(args)
    if plans is None:
        return None
    args.route_turns = ",".join(plans[0].turns)
    return _plan_text(args.start, args.destination, *plans)


def build_map_position(
    args: argparse.Namespace, plan: RoutePlan | None = None
) -> MapPositionTracker | None:
    """Build N4's odometry-and-crossing position monitor for a destination route.

    ``None`` keeps runs without ``--destination`` unchanged. ``plan`` is supplied by
    :func:`main` so route planning happens once there; tests and other callers may omit
    it while the original options are still intact.
    """
    if args.destination is None:
        return None
    if plan is None:
        plans = plan_destination(args)
        if plans is None:  # Defensive for hand-built Namespaces.
            return None
        plan = plans[0]
    try:
        road_map = RoadMap.from_json(args.road_map)
        start = Place.parse(args.start)
        return MapPositionTracker(road_map, start, plan)
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(f"--destination map position: {error}") from error


def _plan_text(start: str, destination: str, astar: RoutePlan, dijkstra: RoutePlan) -> str:
    """The planned route, for the terminal: turns, intersections, cost and the search."""
    turns = ", ".join(
        f"{turn} at {node}" for turn, node in zip(astar.turns, astar.intersections, strict=True)
    )
    return (
        f"route plan {start} -> {destination}: {turns}; {astar.cost_s:.1f} s by "
        f"{' '.join(astar.roads)}; A* expanded {astar.expanded} states, Dijkstra "
        f"{dijkstra.expanded}"
    )


TELEMETRY_FIELDS = (
    "t_s",
    "frame_id",
    "speed_mps",
    "perception",
    "perception_latency_ms",
    "lane_valid",
    "lane_offset_m",
    "lane_heading_rad",
    "lane_confidence",
    "safety",
    "lead_distance_m",
    "signs",
    "traffic_lights",
    "mode",
    "target_mps",
    "reason",
    "steering",
    "throttle",
    "brake",
    "stop_phase",
    "stop_must_stop",
    "stop_reason",
    "ego_valid",
    "ego_dx_m",
    "ego_dy_m",
    "ego_dpsi_rad",
    "gps_x_m",
    "gps_y_m",
    "map_chain",
    "map_distance_m",
    "map_expected_intersection",
    "map_crossings_completed",
    "map_position_valid",
    "map_mismatch",
    "map_position_reason",
    "map_valid",
    "map_points",
    "map_nearest_m",
    "steer_source",
    "route",
    "control_target_mps",
    "speed_cap",
    "mpc_status",
    "mpc_solve_ms",
    "mpc_fallbacks",
    "mpc_preview_x_m",
    "mpc_preview_y_m",
    "mpc_preview_heading_rad",
    "mpc_preview_source",
    "perception_age_s",
    "zebra",
    "zebra_rule",
    "red_light_rule",
    "overtake",
)
"""Columns of ``--telemetry``. Every value comes from Pipeline outputs, never from Webots
ground truth, so a run log can be attached to a pull request as runtime evidence."""


def _zebra_text(crossing) -> str:
    """The zebra crossing ahead: edges from the rear axle, ``?`` on an edge not yet seen."""
    if crossing is None:
        return "none"
    near = f"{crossing.near_m:.1f}{'' if crossing.near_seen else '?'}"
    far = f"{crossing.far_m:.1f}{'' if crossing.far_seen else '?'}"
    source = "measured" if crossing.measured else f"carried {crossing.age_s:.1f}s"
    return f"{near}-{far}m {source}" + (" on_route" if crossing.on_route else "")


def _path_length_m(points) -> float:
    """Length of a path of ``(forward, left)`` points, in metres."""
    return sum(
        ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
        for a, b in zip(points, points[1:], strict=False)
    )


def _route_remaining_m(navigator) -> float:
    """Length of the crossing's path still ahead of the car, in metres."""
    return _path_length_m(navigator.path().points)


def _route_text(navigator) -> str:
    """The navigator's state: the turn and the route left, or idle with the road ahead."""
    if navigator.active:
        text = f"{navigator.path().turn} {_route_remaining_m(navigator):.1f}m left"
        approach = getattr(navigator, "last_approach_m", None)
        if approach is not None:
            text += f" approach={approach:.1f}m"
        heading = getattr(navigator, "last_road_heading_rad", None)
        if heading is not None:
            text += f" road={math.degrees(heading) + 0.0:+.1f}deg"  # + 0.0: no "-0.0"
        return text
    fraction = getattr(navigator, "last_road_fraction", None)
    if fraction is None:
        return "idle"
    text = f"idle road={fraction:.2f}"
    lines = getattr(navigator, "last_line_fraction", None)
    if lines is not None:
        text += f" lines={lines:.3f}"
    if getattr(navigator, "last_side_measured", False):
        approach = getattr(navigator, "last_approach_m", None)
        text += " right=closed" if approach is None else f" open={approach:.1f}m"
    return text


OBJECT_LOG_FIELDS = (
    "t_s",
    "frame_id",
    "perception",
    "safety",
    "trigger",
    "track_id",
    "cls",
    "score",
    "x_min",
    "y_min",
    "x_max",
    "y_max",
    "at_image_edge",
    "distance_m",
    "gap_m",
    "closing_mps",
    "ttc_s",
    "hits",
    "time_since_update",
    "right_m",
    "left_m",
    "in_path",
)
"""Columns of ``--objects-log``: one row per object the tick's safety check judged.

``trigger`` marks the object behind a ``slow_down`` or ``stop``. ``at_image_edge`` says
whether the box touches the left or right edge, where it may be cut off. Safety acts on an
object only while ``time_since_update``, the detector frames since a tracker last matched
it, is at most 2. ``gap_m`` is the distance less the bonnet, which the thresholds use, and
``right_m``/``left_m`` are its lateral span, positive to the left. ``in_path`` is the path
filter's verdict on the same inputs. All of it comes from Pipeline outputs."""


def object_rows(frame: SensorFrame, pipeline: Pipeline) -> list[dict]:
    """Build the ``--objects-log`` rows for the tick that just ran; none without a check."""
    inputs = pipeline.last_safety_inputs
    perception = pipeline.last_perception
    if inputs is None or perception is None:
        return []
    safety = perception.safety
    acted = safety.level is not SafetyLevel.CLEAR
    width = frame.rgb.shape[1] if frame.rgb is not None else None
    rows = []
    for obj in inputs.objects:
        x_min, y_min, x_max, y_max = obj.bbox
        edges = [
            side
            for side, touches in (
                ("left", x_min <= 0.5),
                ("right", width is not None and x_max >= width - 0.5),
            )
            if touches
        ]
        row: dict[str, object] = dict.fromkeys(OBJECT_LOG_FIELDS, "")
        row.update(
            t_s=f"{frame.timestamp:.3f}",
            frame_id=frame.frame_id,
            perception="fresh" if pipeline.perception_refreshed else "cached",
            safety=safety.level.value,
            trigger=int(acted and obj.track_id == safety.trigger_id),
            track_id=obj.track_id,
            cls=obj.cls.value,
            score=f"{obj.score:.3f}",
            x_min=f"{x_min:.1f}",
            y_min=f"{y_min:.1f}",
            x_max=f"{x_max:.1f}",
            y_max=f"{y_max:.1f}",
            at_image_edge="+".join(edges),
            hits=obj.hits,
            time_since_update=obj.time_since_update,
        )
        if obj.closing_speed_mps is not None:
            row["closing_mps"] = f"{obj.closing_speed_mps:.2f}"
        if obj.ttc_s is not None:
            row["ttc_s"] = f"{obj.ttc_s:.2f}"
        distance = obj.distance_m
        if distance is not None and math.isfinite(distance) and distance >= 0.0:
            row["distance_m"] = f"{distance:.2f}"
            row["gap_m"] = f"{distance - inputs.bumper_m:.2f}"
            if frame.camera is not None:
                right, left = lateral_span_m(obj, frame.camera)
                row["right_m"] = f"{right:.2f}"
                row["left_m"] = f"{left:.2f}"
            row["in_path"] = int(in_ego_path(obj, frame.camera, inputs.lane, inputs.route))
        rows.append(row)
    return rows


def telemetry_row(frame: SensorFrame, pipeline: Pipeline, command: ControlCommand) -> dict:
    """Build one ``--telemetry`` row for the tick that produced ``command``.

    Modules that are not loaded leave their columns empty rather than filling in a
    plausible default.
    """
    perception = pipeline.last_perception
    decision = pipeline.last_decision
    row: dict[str, object] = dict.fromkeys(TELEMETRY_FIELDS, "")
    row.update(
        t_s=f"{frame.timestamp:.3f}",
        frame_id=frame.frame_id,
        speed_mps=f"{frame.speed:.3f}",
        perception="fresh" if pipeline.perception_refreshed else "cached",
        steering=f"{command.steering:.4f}",
        throttle=f"{command.throttle:.4f}",
        brake=f"{command.brake:.4f}",
    )
    if pipeline.perception_refreshed and pipeline.last_perception_latency_ms is not None:
        row["perception_latency_ms"] = f"{pipeline.last_perception_latency_ms:.1f}"
    if pipeline.last_perception_age_s is not None:
        row["perception_age_s"] = f"{pipeline.last_perception_age_s:.3f}"
    if perception is not None:
        lane = perception.lane
        row.update(
            lane_valid=int(lane.valid),
            lane_offset_m=f"{lane.lateral_offset:.4f}" if lane.valid else "",
            lane_heading_rad=f"{lane.heading_error:.4f}" if lane.valid else "",
            lane_confidence=f"{lane.confidence:.3f}",
            safety=perception.safety.level.value,
            signs=";".join(_sign_text(sign) for sign in perception.signs),
            traffic_lights=";".join(
                _traffic_light_text(reading, unknown=_red_light_unknown(pipeline))
                for reading in pipeline.last_traffic_lights
            ),
        )
        if perception.lead is not None and perception.lead.distance_m is not None:
            row["lead_distance_m"] = f"{perception.lead.distance_m:.2f}"
    if decision is not None:
        row.update(
            mode=decision.mode.value,
            target_mps=f"{decision.target_speed:.3f}",
            reason=decision.reason,
        )
    directive = pipeline.last_stop_directive
    if directive is not None:
        phase = getattr(directive, "phase", "")
        row.update(
            stop_phase=getattr(phase, "value", phase),
            stop_must_stop=int(directive.must_stop),
            stop_reason=directive.reason,
        )
    motion = pipeline.last_ego_motion
    if motion is not None:
        row["ego_valid"] = int(motion.valid)
        if motion.valid:
            row.update(
                ego_dx_m=f"{motion.dx_m:.4f}",
                ego_dy_m=f"{motion.dy_m:.4f}",
                ego_dpsi_rad=f"{motion.dpsi_rad:.5f}",
            )
    if frame.gps is not None:
        # The noisy fix the core received this tick (--gps-hz), not the true position.
        row.update(gps_x_m=f"{frame.gps.x_m:.3f}", gps_y_m=f"{frame.gps.y_m:.3f}")
    map_position = pipeline.last_map_position
    if map_position is not None:
        row.update(
            map_chain=map_position.chain,
            map_distance_m=f"{map_position.distance_m:.3f}",
            map_expected_intersection=map_position.expected_intersection or "",
            map_crossings_completed=map_position.completed_crossings,
            map_position_valid=int(map_position.valid),
            map_mismatch=int(map_position.mismatch),
            map_position_reason=map_position.reason or "",
        )
    source = getattr(pipeline.controller, "last_steering_source", None)
    mpc_status = getattr(pipeline.controller, "last_mpc_status", None)
    if mpc_status is not None:
        solve_ms = pipeline.controller.last_solve_ms
        row.update(
            mpc_status=mpc_status,
            mpc_solve_ms="" if solve_ms is None else f"{solve_ms:.3f}",
            mpc_fallbacks=pipeline.controller.fallback_count,
        )
        preview = getattr(pipeline.controller, "last_preview", None)
        if preview is not None:
            row.update(
                mpc_preview_x_m=f"{preview[0]:.3f}",
                mpc_preview_y_m=f"{preview[1]:.3f}",
                mpc_preview_heading_rad=f"{preview[2]:.4f}",
                mpc_preview_source=getattr(pipeline.controller, "last_preview_source", "") or "",
            )
    if source is not None:
        row["steer_source"] = source
    navigator = getattr(pipeline, "navigator", None)
    if navigator is not None:
        row["route"] = _route_text(navigator)
    if getattr(pipeline, "zebra_crossings", None) is not None:
        row["zebra"] = _zebra_text(pipeline.last_zebra)
    zebra_directive = getattr(pipeline, "last_zebra_directive", None)
    if zebra_directive is not None:
        remaining = getattr(zebra_directive, "hold_remaining_s", None)
        row["zebra_rule"] = zebra_directive.reason + (
            "" if remaining is None else f" {remaining:.1f}s"
        )
    red_light_directive = getattr(pipeline, "last_red_light_directive", None)
    if red_light_directive is not None:
        row["red_light_rule"] = red_light_directive.reason
    overtaker = getattr(pipeline, "overtaker", None)
    if overtaker is not None:
        row["overtake"] = getattr(overtaker, "last_state", "active" if overtaker.active else "")
    # target_mps is the planner's (and carries a sign's limit); the controller may hold the
    # car lower for a curve, the lane in sight, or a lost lane.
    control_target = getattr(pipeline.controller, "last_target_mps", None)
    if control_target is not None:
        row["control_target_mps"] = f"{control_target:.3f}"
        row["speed_cap"] = getattr(pipeline.controller, "last_speed_cap", None)
    path = pipeline.last_lane_path
    if path is not None:
        nearest = _nearest_ahead(path)
        row.update(
            map_valid=int(path.valid),
            map_points=len(path.points),
            map_nearest_m="" if nearest is None else f"{nearest:.2f}",
        )
    return row


def _backend_line(pipeline: Pipeline) -> str:
    """Report the selected inference backends after their first lazy load."""
    segmenter_device = getattr(pipeline.segmenter, "_device", None) or "unavailable"
    detector_device = getattr(pipeline.detector, "_device", None) or "unavailable"
    detector = type(pipeline.detector).__name__
    return f"inference backends: SegFormer={segmenter_device}, {detector}={detector_device}"


def _segmenter_warning(pipeline: Pipeline) -> str | None:
    """A warning when SegFormer did not load, or ``None`` when it did.

    Without its optional inference dependencies the segmenter raises, and the pipeline
    quietly takes its lanes from the classical extractor instead. That extractor finds no
    lane on the city's four-lane roads, so a run there brakes from the first frame with
    nothing but ``SegFormer=unavailable`` in the backend line to say why (#32). One more
    attempt to segment a tiny image recovers the error to show.
    """
    segmenter = pipeline.segmenter
    if not isinstance(segmenter, Segmenter) or getattr(segmenter, "_device", None) is not None:
        return None
    try:
        segmenter.segment(np.zeros((2, 2, 3), dtype=np.uint8))
    except RuntimeError as error:
        reason = str(error.__cause__ or error)  # the missing module, when one is missing
    else:
        return None
    return (
        f"WARNING: SegFormer is unavailable ({reason}), so lanes come from the classical "
        "extractor, which finds no lane on the city's four-lane roads: the car may brake "
        'from the start. Install it with `python -m pip install -e ".[dev,inference]"`; '
        "the first run downloads its weights."
    )


def _project_ground_points(
    points: Iterable[tuple[float, float]],
    camera: CameraIntrinsics,
    *,
    vehicle_frame: bool,
) -> np.ndarray:
    """Project flat-ground path points into the camera image.

    This is the inverse ground-plane projection used in the Week 7 presentation. Lane
    extraction reports ``(forward, left)`` from the camera's ground point, while the
    lane map and motion routes report them from the rear axle. Rear-axle points therefore
    move back by :attr:`CameraIntrinsics.forward_offset_m` before projection. Points less
    than 1 m in front of the camera are omitted because the pinhole projection becomes
    unstable there.

    Args:
        points: An iterable of ``(forward_m, left_m)`` ground-plane points.
        camera: Camera calibration for the image being drawn.
        vehicle_frame: Whether the input points use the rear axle rather than the camera
            ground point as their origin.

    Returns:
        An ``(N, 2)`` integer array of ``(column, row)`` pixels.
    """
    pixels: list[tuple[int, int]] = []
    for forward, left in points:
        forward = float(forward)
        left = float(left)
        if vehicle_frame:
            forward -= camera.forward_offset_m
        if not (math.isfinite(forward) and math.isfinite(left)) or forward < 1.0:
            continue
        column = round(camera.cx - camera.fx * left / forward)
        row = round(camera.cy + camera.fy * camera.height_m / forward)
        pixels.append((column, row))
    return np.asarray(pixels, dtype=np.int32).reshape((-1, 2))


def _draw_runtime_paths(
    view: np.ndarray,
    pipeline: Pipeline,
    camera: CameraIntrinsics | None,
) -> None:
    """Draw the perceived lane, lane-map path and followed route for V1 (#62)."""
    if camera is None or pipeline.last_perception is None:
        return

    lane = pipeline.last_perception.lane
    route = pipeline.followed_route()
    candidates = (
        (lane.centreline if lane.valid else (), False, _RUNTIME_PATH_COLOURS_BGR["lane"]),
        (
            getattr(pipeline.last_lane_path, "points", ())
            if getattr(pipeline.last_lane_path, "valid", False)
            else (),
            True,
            _RUNTIME_PATH_COLOURS_BGR["lane_map"],
        ),
        (
            getattr(route, "points", ()) if route is not None else (),
            True,
            _RUNTIME_PATH_COLOURS_BGR["route"],
        ),
    )
    for points, vehicle_frame, colour in candidates:
        pixels = _project_ground_points(points, camera, vehicle_frame=vehicle_frame)
        if len(pixels) >= 2:
            cv2.polylines(view, [pixels], False, colour, 2, cv2.LINE_AA)
        elif len(pixels) == 1:
            cv2.circle(view, tuple(pixels[0]), 2, colour, -1, cv2.LINE_AA)
    _draw_path_legend(view)


def _draw_path_legend(view: np.ndarray) -> None:
    """Name the three path colours in the view's top-right corner.

    Drawn before the boxes, so a box in that corner stays on top of the key. The corner
    is darkened rather than the text outlined: OpenCV 5 draws thick text wider than thin,
    so a black outline no longer sits under its letters.
    """
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.4
    text_width = max(cv2.getTextSize(name, font, scale, 1)[0][0] for name, _ in _PATH_LEGEND)
    x = view.shape[1] - 12 - text_width - 24
    corner = view[4:58, x - 6 : view.shape[1] - 4]
    corner[:] = (corner * 0.35).astype(np.uint8)
    for index, (name, colour) in enumerate(_PATH_LEGEND):
        y = 18 + index * 16
        cv2.rectangle(view, (x, y - 6), (x + 17, y - 3), colour, -1)
        cv2.putText(view, name, (x + 24, y), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _semantic_view(
    pipeline: Pipeline,
    image_shape: tuple[int, int, int],
    camera: CameraIntrinsics | None = None,
) -> np.ndarray:
    """Colour project semantic classes for the dedicated segmentation window."""
    height, width = image_shape[:2]
    background = _SEGMENTATION_COLOURS_BGR[SegmentationClass.BACKGROUND]
    view = np.full((height, width, 3), background, np.uint8)
    mask = pipeline.last_segmentation
    if mask is not None:
        for label, colour in _SEGMENTATION_COLOURS_BGR.items():
            view[mask == label] = colour
        title = (
            "semantic segmentation"
            if pipeline.semantic_refreshed
            else "semantic segmentation (cached)"
        )
    elif (
        pipeline.last_perception is not None
        and pipeline.last_perception.lane.drivable_mask is not None
    ):
        view[pipeline.last_perception.lane.drivable_mask] = _SEGMENTATION_COLOURS_BGR[
            SegmentationClass.ROAD
        ]
        title = "classical lane fallback (drivable area only)"
    else:
        title = "no semantic mask"

    _draw_runtime_paths(view, pipeline, camera)

    # White on the dark background class, without a black outline: OpenCV 5 draws thick
    # text wider than thin, so the outline showed as a second, offset title.
    cv2.putText(view, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    legend = (
        ("road", SegmentationClass.ROAD),
        ("lane", SegmentationClass.LANE_LINE),
        ("vehicle", SegmentationClass.VEHICLE),
        ("pedestrian", SegmentationClass.PEDESTRIAN),
        ("obstacle", SegmentationClass.OBSTACLE),
    )
    for index, (name, label) in enumerate(legend):
        x = 12 + index * 115
        cv2.rectangle(
            view,
            (x, height - 24),
            (x + 14, height - 10),
            _SEGMENTATION_COLOURS_BGR[label],
            -1,
        )
        cv2.putText(
            view,
            name,
            (x + 18, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (255, 255, 255),
            1,
        )
    return view


def _dashed_rectangle(
    view: np.ndarray,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    colour: tuple[int, int, int],
) -> None:
    """Draw a box's outline in :data:`_DASH_PX` dashes, 2 px wide, starting at each corner."""
    (x1, y1), (x2, y2) = top_left, bottom_right
    corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1], strict=True):
        length = max(abs(bx - ax), abs(by - ay))
        for start in range(0, length, 2 * _DASH_PX):
            end = min(start + _DASH_PX, length)
            cv2.line(
                view,
                (ax + (bx - ax) * start // length, ay + (by - ay) * start // length),
                (ax + (bx - ax) * end // length, ay + (by - ay) * end // length),
                colour,
                2,
            )


_LIGHT_COLOUR_BGR = (0, 230, 255)
"""Yellow, for traffic-light boxes: distinct from the object, sign and path colours."""


def _draw_traffic_lights(view: np.ndarray, pipeline: Pipeline) -> None:
    """Box classified lights when loaded, otherwise show the detector's raw boxes."""
    readings = pipeline.last_traffic_lights
    raw = getattr(pipeline.detector, "last_traffic_lights", ())
    for light in readings or raw:
        x1, y1, x2, y2 = map(round, light.bbox)
        cv2.rectangle(view, (x1, y1), (x2, y2), _LIGHT_COLOUR_BGR, 2)
        label = (
            _traffic_light_text(light, unknown=_red_light_unknown(pipeline))
            if readings
            else f"traffic light {light.score:.2f}"
        )
        cv2.putText(
            view,
            label,
            (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            _LIGHT_COLOUR_BGR,
            1,
        )


def _overlay_view(
    rgb: np.ndarray,
    pipeline: Pipeline,
    *,
    speed: float | None = None,
    command: ControlCommand | None = None,
    camera: CameraIntrinsics | None = None,
) -> np.ndarray:
    """Draw B/C detections and the current control state on an RGB camera frame."""
    view = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    perception = pipeline.last_perception
    decision = pipeline.last_decision
    if perception is None or decision is None:
        return view

    _draw_runtime_paths(view, pipeline, camera)

    for obj in perception.objects:
        x1, y1, x2, y2 = map(round, obj.bbox)
        colour = _OBJECT_COLOURS_BGR[obj.cls.value]
        distance = "?" if obj.distance_m is None else f"{obj.distance_m:.1f}m"
        # A track that missed its detection coasts on the tracker's prediction: its box
        # is dashed, and it keeps its id, so a short occlusion shows as the same object.
        if obj.time_since_update > 0:
            _dashed_rectangle(view, (x1, y1), (x2, y2), colour)
            distance = f"predicted {distance}"
        else:
            cv2.rectangle(view, (x1, y1), (x2, y2), colour, 2)
        cv2.putText(
            view,
            f"{obj.cls.value} #{obj.track_id} {distance}",
            (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            colour,
            1,
        )
    for sign in perception.signs:
        x1, y1, x2, y2 = map(round, sign.bbox)
        cv2.rectangle(view, (x1, y1), (x2, y2), _SIGN_COLOUR_BGR, 2)
        cv2.putText(
            view,
            _sign_text(sign),
            (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            _SIGN_COLOUR_BGR,
            1,
        )
    _draw_traffic_lights(view, pipeline)
    cv2.putText(
        view,
        "lane="
        f"{'valid' if perception.lane.valid else 'invalid'} "
        f"safety={perception.safety.level.value}",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
    )
    cv2.putText(
        view,
        f"mode={decision.mode.value} target={decision.target_speed:.1f}m/s {decision.reason}",
        (12, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
    )
    lane = perception.lane
    cv2.putText(
        view,
        f"offset={lane.lateral_offset:+.2f}m heading={lane.heading_error:+.2f}rad "
        f"confidence={lane.confidence:.2f}",
        (12, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
    )
    if command is not None:
        speed_text = "?" if speed is None else f"{speed:.2f}m/s"
        cv2.putText(
            view,
            f"speed={speed_text} control={_control_state(pipeline, command)} "
            f"steer={command.steering:+.2f} throttle={command.throttle:.2f} "
            f"brake={command.brake:.2f}",
            (12, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
        )
    return view


def _show_windows(detection: np.ndarray, segmentation: np.ndarray) -> None:
    """Update the two desktop windows requested for the live demonstration."""
    cv2.imshow("AVNAV RGB detections and control", detection)
    cv2.imshow("AVNAV semantic segmentation", segmentation)
    cv2.waitKey(1)


class ViewRecorder:
    """Write the two demonstration views, side by side, to a video timed by simulation time.

    Frame ``k`` shows the views as last drawn by ``k / fps`` seconds of simulation time.
    The video therefore plays at the simulation's speed however fast Webots ran, and lines
    up with a Webots movie of the same run, which is also timed by simulation time.
    """

    def __init__(self, path: Path, fps: float = RECORD_VIEWS_FPS) -> None:
        self.path = path
        self.fps = fps
        self.frames = 0
        self._latest: np.ndarray | None = None
        self._writer: cv2.VideoWriter | None = None

    def show(self, view: np.ndarray) -> None:
        """Make ``view`` the picture for the frames from now on."""
        self._latest = view

    def advance(self, timestamp: float, *, before: bool = False) -> None:
        """Write every frame due by ``timestamp`` seconds of simulation time.

        With ``before``, only the frames due strictly before it: the picture for
        ``timestamp`` itself is not available yet.
        """
        if self._latest is None:
            return
        if self._writer is None:
            height, width = self._latest.shape[:2]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            codec = RECORD_VIEWS_CODECS.get(self.path.suffix.lower(), "mp4v")
            fourcc = cv2.VideoWriter_fourcc(*codec)
            self._writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (width, height))
            if not self._writer.isOpened():
                raise RuntimeError(f"could not open a video writer for {self.path}")
        due = timestamp * self.fps
        while (self.frames < due - 1e-6) if before else (self.frames <= due + 1e-6):
            self._writer.write(self._latest)
            self.frames += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None


class OverlayRecorder:
    """Record the speedometer and the minimap, each to its own video beside the views.

    ``<views>_hud`` and ``<views>_minimap`` are timed as :class:`ViewRecorder` times the
    views, from the PNGs that :meth:`WebotsAdapter.save_overlays` asks Webots for. They are
    read on the next tick. Each image belongs to the time it was asked for: until it
    arrives, its video holds the frames from that time on, so a frame never shows the old
    overlay beside new views.
    """

    NAMES = ("hud", "minimap")
    GIVE_UP_S = 1.0
    """A request still unanswered after this long is dropped, so its video goes on."""

    def __init__(self, views_path: Path) -> None:
        self.directory = Path(tempfile.mkdtemp(prefix="avnav-overlays-"))
        self.recorders = {
            name: ViewRecorder(views_path.with_name(f"{views_path.stem}_{name}{views_path.suffix}"))
            for name in self.NAMES
        }
        self._pending: dict[str, float] = {}

    def request(self, save: Callable[[str], list[str]], timestamp: float) -> None:
        """Ask for new images through ``save`` at ``timestamp``, to read once written.

        ``save`` is :meth:`WebotsAdapter.save_overlays`. The previous files go first, so
        that a file found later is the new image, whether Webots writes it during the call
        or during the next step.
        """
        for name in self.NAMES:
            (self.directory / f"{name}.png").unlink(missing_ok=True)
        for name in save(str(self.directory)):
            self._pending[name] = timestamp

    def collect(self, timestamp: float) -> None:
        """Read every image asked for that Webots has written since."""
        for name, asked_at in sorted(self._pending.items()):
            image = cv2.imread(str(self.directory / f"{name}.png"), cv2.IMREAD_COLOR)
            if image is not None:
                self.recorders[name].show(image)
                del self._pending[name]
            elif timestamp - asked_at > self.GIVE_UP_S:
                del self._pending[name]

    def advance(self, timestamp: float) -> None:
        """Write every frame due by ``timestamp``, but not past an image still to come."""
        for name, recorder in self.recorders.items():
            asked_at = self._pending.get(name)
            if asked_at is None:
                recorder.advance(timestamp)
            else:
                recorder.advance(asked_at, before=True)

    def close(self) -> None:
        for recorder in self.recorders.values():
            recorder.close()
        shutil.rmtree(self.directory, ignore_errors=True)


def _applied_speed_limit_kmh(pipeline: Pipeline) -> float | None:
    """The speed limit the planner is applying, in km/h, or ``None``.

    The planner's own confirmed limit, never a sign merely in view: ``SpeedPlanner``
    applies a limit only after two fresh frames agree, and keeps it after the sign has
    gone. A planner without ``active_speed_limit_kmh`` shows no limit.
    """
    limit = getattr(pipeline.speed_planner, "active_speed_limit_kmh", None)
    return None if limit is None else float(limit)


_STATUS_BY_REASON: dict[str, tuple[str, Tone]] = {
    "safety_stop": ("OBSTACLE: STOP", "alert"),
    "map_mismatch": ("MAP MISMATCH: STOP", "alert"),
    "stop_sign_hold": ("HOLDING AT STOP", "alert"),
    "stop_sign_approach": ("APPROACHING STOP", "alert"),
    "safety_slow_down": ("OBSTACLE: SLOW", "caution"),
    "zebra_crossing_approach": ("APPROACHING CROSSING", "alert"),
    "zebra_crossing_hold": ("GIVING WAY", "alert"),
    "zebra_crossing_tracking_lost": ("ZEBRA: STOP", "alert"),
    "zebra_crossing_crawl": ("ZEBRA: SLOW", "caution"),
    "red_light_approach": ("APPROACHING RED LIGHT", "alert"),
    "red_light_hold": ("RED LIGHT: STOP", "alert"),
}
"""Overlay status for each binding reason ``SpeedPlanner.plan`` reports."""

_CROSSING_STATUS = {
    "left": "TURNING LEFT",
    "right": "TURNING RIGHT",
    "straight": "CROSSING STRAIGHT",
    "overtake": "OVERTAKING",
}
"""Overlay status while the car follows a route, by the route's turn: the navigator's
through an intersection, or the overtaker's past a standing vehicle."""

_STOPPED_MPS = 0.1
"""Below this measured speed the car counts as stopped, as for the navigator's settle and
the STOP rule's hold; above it a full brake is still braking, not waiting."""


def _metres(value: float) -> str:
    """A distance for the overlay: one decimal under 10 m, whole metres from there."""
    return f"{value:.1f} m" if value < 10.0 else f"{value:.0f} m"


def _obstacle_detail(pipeline: Pipeline, camera: CameraIntrinsics | None) -> str:
    """Which object the safety check stopped or slowed for, and how far ahead it is.

    The object is the check's trigger, found by its track ID among the tracked objects.
    The distance is the trigger's, from the front bumper when the pipeline knows where
    that is (``front_bumper_m``, #44) and ``camera`` gives the camera's place, and from the
    camera otherwise.
    """
    perception = pipeline.last_perception
    safety = perception.safety
    if safety.trigger_id is None:
        return ""
    trigger = next((o for o in perception.objects if o.track_id == safety.trigger_id), None)
    name = "object" if trigger is None else trigger.cls.value
    if safety.trigger_distance is None:
        return name
    distance = safety.trigger_distance
    bumper = getattr(pipeline, "front_bumper_m", None)
    if bumper is not None and camera is not None:
        distance = max(0.0, distance - max(0.0, bumper - camera.forward_offset_m))
    return f"{name} {_metres(distance)}"


def _stop_sign_detail(pipeline: Pipeline) -> str:
    """Where the STOP rule is: a sign ahead, the hold left, or the hold waiting for safety."""
    directive = pipeline.last_stop_directive
    phase = getattr(getattr(directive, "phase", None), "value", None)
    if phase == "approach":
        return "STOP sign ahead"
    if phase != "hold":
        return ""
    remaining = getattr(directive, "hold_remaining_s", None)
    if remaining is None:
        return "STOP sign"
    # The hold has run but only ends once the obstacle check is clear.
    return f"STOP: {remaining:.1f} s left" if remaining > 0.0 else "road not clear yet"


def _zebra_detail(pipeline: Pipeline, reason: str) -> str:
    """Where the zebra rule is: the crossing ahead from the bumper, or the hold left."""
    if reason == "zebra_crossing_hold":
        remaining = getattr(pipeline.last_zebra_directive, "hold_remaining_s", None)
        if remaining is None:
            return "zebra crossing"
        return f"zebra: {remaining:.1f} s left" if remaining > 0.0 else "road not clear yet"
    if reason == "zebra_crossing_tracking_lost":
        return "crossing out of sight"
    crossing, bumper = pipeline.last_zebra, pipeline.front_bumper_m
    if crossing is None or bumper is None:
        return "zebra crossing"
    return f"zebra crossing {_metres(max(0.0, crossing.near_m - bumper))}"


def _reason_detail(pipeline: Pipeline, reason: str, camera: CameraIntrinsics | None) -> str:
    """The overlay's second line for a binding reason from :data:`_STATUS_BY_REASON`."""
    if reason.startswith("safety_"):
        return _obstacle_detail(pipeline, camera)
    if reason.startswith("zebra_crossing_"):
        return _zebra_detail(pipeline, reason)
    if reason.startswith("red_light_"):
        if reason == "red_light_hold":
            status = getattr(pipeline.red_light_rule, "observation_status", None)
            return "light not visible" if status in {"unknown", "missing"} else "waiting for green"
        return "red signal ahead"
    if reason == "map_mismatch":
        return ""
    return _stop_sign_detail(pipeline)


def _hud_status(
    pipeline: Pipeline,
    command: ControlCommand | None,
    camera: CameraIntrinsics | None = None,
    speed_mps: float | None = None,
) -> tuple[str, Tone, str]:
    """The overlay's status, its tone and a second line saying why.

    A crossing comes first, but only the route the controller is steering on this tick
    (:meth:`Pipeline.followed_route`): then the lane is invalid by design, so lane loss would
    be the wrong story. An active navigator whose route the controller does not take is no
    turn. Only an obstacle, map mismatch, STOP or zebra-crossing decision outranks the
    turn, and not a crawl over a crossing on the route, which is the route's own speed.
    Then lane loss, because the controller brakes whatever the planner says; stopped
    (``speed_mps`` under :data:`_STOPPED_MPS`) where the navigator sees a junction ahead,
    that is the car waiting to cross, not a lost lane, while still moving it is braking. A
    STOP sign or obstacle the planner also reports then goes on the second line, so the
    approach to a STOP line still says why. Otherwise the line follows ``decision.reason``,
    the constraint
    ``SpeedPlanner.plan`` says bound the target: an obstacle STOP, the STOP rule, the
    obstacle slow-down, a speed limit or the cruise speed. Only a reason the overlay does
    not know, from another planner, falls back to the safety level and the STOP phase, most
    severe first: an obstacle STOP, a STOP hold, a STOP approach (which ends in a stop), an
    obstacle slow.

    The second line names the obstacle and its distance, the STOP hold left, or how much
    of the crossing remains; it is empty when the status says it all.
    """
    decision = pipeline.last_decision
    perception = pipeline.last_perception
    if decision is None or perception is None:
        return "starting", "normal", ""
    reason = decision.reason
    navigator = pipeline.navigator
    route = pipeline.followed_route()
    if route is not None:
        # A crawl over a crossing on the route is the route's own 3 m/s: the turn stays.
        if reason in _STATUS_BY_REASON and reason != "zebra_crossing_crawl":
            return (*_STATUS_BY_REASON[reason], _reason_detail(pipeline, reason, camera))
        status = _CROSSING_STATUS.get(getattr(route, "turn", None), "CROSSING")
        return status, "normal", f"{_path_length_m(route.points):.0f} m of route left"
    control = _control_state(pipeline, command)
    if control in ("lane_lost_stop", "lane_lost_grace"):
        # The controller is braking for the lost lane, so that is the status; what the
        # planner would also have slowed for (a STOP sign ahead, an obstacle) goes under it.
        detail = _reason_detail(pipeline, reason, camera) if reason in _STATUS_BY_REASON else ""
        if (
            control == "lane_lost_stop"
            and speed_mps is not None
            and abs(speed_mps) < _STOPPED_MPS
            and navigator is not None
            and getattr(navigator, "last_junction_ahead", False)
        ):
            return "AT JUNCTION", "caution", detail or "waiting to cross"
        if control == "lane_lost_stop":
            return "LANE LOST: STOP", "alert", detail
        return "LANE LOST", "caution", detail
    if reason in _STATUS_BY_REASON:
        return (*_STATUS_BY_REASON[reason], _reason_detail(pipeline, reason, camera))
    if reason.startswith("sign_speed_limit_"):
        return f"SPEED LIMIT {reason.removeprefix('sign_speed_limit_')}", "normal", ""
    if reason == "default_cruise":
        return decision.mode.value.replace("_", " ").upper(), "normal", ""
    phase = getattr(getattr(pipeline.last_stop_directive, "phase", None), "value", None)
    if perception.safety.level == SafetyLevel.STOP:
        return "OBSTACLE: STOP", "alert", _obstacle_detail(pipeline, camera)
    if phase == "hold":
        return "HOLDING AT STOP", "alert", _stop_sign_detail(pipeline)
    if phase == "approach":
        return "APPROACHING STOP", "alert", _stop_sign_detail(pipeline)
    if perception.safety.level == SafetyLevel.SLOW_DOWN:
        return "OBSTACLE: SLOW", "caution", _obstacle_detail(pipeline, camera)
    if decision.mode == DrivingMode.STOP:
        return "STOP", "alert", ""
    return decision.mode.value.replace("_", " ").upper(), "normal", ""


def hud_reading(
    pipeline: Pipeline,
    speed_mps: float,
    command: ControlCommand,
    camera: CameraIntrinsics | None = None,
) -> HudReading:
    """Build the speedometer overlay from Pipeline outputs and the speed the core saw.

    ``camera``, the frame's calibration, lets the obstacle distance be given from the front
    bumper; without it the distance is from the camera.
    """
    status, tone, detail = _hud_status(pipeline, command, camera, speed_mps)
    decision = pipeline.last_decision
    return HudReading(
        speed_mps=speed_mps,
        target_mps=None if decision is None else decision.target_speed,
        limit_kmh=_applied_speed_limit_kmh(pipeline),
        status=status,
        tone=tone,
        detail=detail,
    )


def _window_due(
    timestamp: float, drawn_at: float | None, period_s: float, perception_refreshed: bool
) -> bool:
    """Whether to redraw the display windows on this tick.

    On every new perception result, and otherwise once ``period_s`` of simulation time
    has passed since the last redraw, or when the clock has gone back.
    """
    if perception_refreshed or drawn_at is None or timestamp < drawn_at:
        return True
    return timestamp - drawn_at >= period_s - 1e-6


def _combined_preview(
    rgb: np.ndarray,
    pipeline: Pipeline,
    *,
    speed: float | None = None,
    command: ControlCommand | None = None,
    camera: CameraIntrinsics | None = None,
) -> np.ndarray:
    """Put the two demonstration views side by side for a saved rehearsal frame."""
    return _side_by_side(
        _overlay_view(rgb, pipeline, speed=speed, command=command, camera=camera),
        _semantic_view(pipeline, rgb.shape, camera),
    )


def _side_by_side(detection: np.ndarray, segmentation: np.ndarray) -> np.ndarray:
    """The detection view, an 8 px divider, then the segmentation view."""
    divider = np.full((detection.shape[0], 8, 3), 25, dtype=np.uint8)
    return np.hstack((detection, divider, segmentation))


def _lane_payload(lane: LaneResult) -> dict[str, object]:
    """Convert one lane result into JSON-safe evidence, including a diagnostic fit."""
    coefficients = None
    if len(lane.centreline) >= 3:
        points = np.asarray(lane.centreline, dtype=np.float64)
        curvature, slope, intercept = np.polyfit(points[:, 0], points[:, 1], deg=2)
        coefficients = {
            "curvature": float(curvature),
            "slope": float(slope),
            "intercept": float(intercept),
        }
    return {
        "valid": lane.valid,
        "lateral_offset_m": lane.lateral_offset,
        "heading_error_rad": lane.heading_error,
        "confidence": lane.confidence,
        "centreline_forward_left_m": [list(point) for point in lane.centreline],
        "diagnostic_refit_coefficients": coefficients,
    }


def _geometry_plot(learned: LaneResult, classical: LaneResult) -> np.ndarray:
    """Plot sampled centre points and diagnostic fits in vehicle coordinates."""
    height, width = 480, 640
    margin = 42
    view = np.full((height, width, 3), 24, dtype=np.uint8)

    def project(forward: float, left: float) -> tuple[int, int]:
        x = round(width / 2 - left / 8.0 * (width / 2 - margin))
        y = round(height - margin - forward / 30.0 * (height - 2 * margin))
        return x, y

    cv2.line(view, project(0.0, 0.0), project(30.0, 0.0), (100, 100, 100), 1)
    cv2.circle(view, project(0.0, 0.0), 6, (255, 255, 255), -1)
    cv2.putText(
        view,
        "ego",
        (width // 2 + 8, height - margin + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1,
    )

    def draw(lane: LaneResult, colour: tuple[int, int, int], label: str) -> None:
        if not lane.centreline:
            return
        points = np.asarray(lane.centreline, dtype=np.float64)
        for forward, left in points:
            cv2.circle(view, project(float(forward), float(left)), 3, colour, -1)
        if len(points) >= 3:
            coefficients = np.polyfit(points[:, 0], points[:, 1], deg=2)
            forward_values = np.linspace(max(0.0, points[:, 0].min()), 30.0, 80)
            left_values = np.polyval(coefficients, forward_values)
            pixels = np.asarray(
                [
                    project(float(x), float(y))
                    for x, y in zip(forward_values, left_values, strict=True)
                ],
                dtype=np.int32,
            )
            cv2.polylines(view, [pixels], False, colour, 2)
        cv2.putText(
            view,
            f"{label}: valid={lane.valid} offset={lane.lateral_offset:+.2f}m "
            f"confidence={lane.confidence:.2f}",
            (12, 22 if label == "learned" else 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            colour,
            1,
        )

    draw(learned, (80, 220, 80), "learned")
    draw(classical, (220, 180, 40), "classical")
    cv2.putText(
        view,
        "vehicle coordinates: forward 0..30m, left -8..+8m",
        (12, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (200, 200, 200),
        1,
    )
    return view


def _write_png(path: Path, image: np.ndarray) -> None:
    """Write a diagnostic PNG and fail clearly instead of silently losing evidence."""
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"could not save diagnostic image to {path}")


def _save_debug_bundle(
    output_dir: Path,
    frame: SensorFrame,
    pipeline: Pipeline,
    command: ControlCommand,
) -> Path:
    """Save aligned fresh-semantic inputs and A-side geometry without affecting control."""
    if frame.camera is None:
        raise ValueError("debug capture requires camera calibration")
    if pipeline.last_perception is None or pipeline.last_decision is None:
        raise ValueError("debug capture requires a processed pipeline frame")
    if pipeline.last_segmentation is None:
        raise ValueError("debug capture requires a learned segmentation mask")

    frame_dir = output_dir / f"frame_{frame.frame_id:06d}"
    frame_dir.mkdir(parents=True, exist_ok=False)
    mask = pipeline.last_segmentation
    learned = LaneTracker(frame.camera).extract(mask)
    classical = ClassicalLaneExtractor(frame.camera).extract(frame.rgb)
    control_lane = pipeline.last_perception.lane

    mask_view = np.full(
        (*mask.shape, 3),
        _SEGMENTATION_COLOURS_BGR[SegmentationClass.BACKGROUND],
        dtype=np.uint8,
    )
    for label, colour in _SEGMENTATION_COLOURS_BGR.items():
        mask_view[mask == label] = colour

    _write_png(frame_dir / "rgb.png", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
    _write_png(frame_dir / "semantic_mask.png", mask_view)
    _write_png(frame_dir / "lane_geometry.png", _geometry_plot(learned, classical))
    np.save(frame_dir / "semantic_mask.npy", mask)

    payload = {
        "frame_id": frame.frame_id,
        "timestamp_s": frame.timestamp,
        "speed_mps": frame.speed,
        "semantic_fresh": pipeline.semantic_refreshed,
        "perception_latency_ms": pipeline.last_perception_latency_ms,
        "navigation": {
            "mode": pipeline.last_decision.mode.value,
            "target_speed_mps": pipeline.last_decision.target_speed,
            "reason": pipeline.last_decision.reason,
        },
        "command": {
            "steering": command.steering,
            "throttle": command.throttle,
            "brake": command.brake,
            "control_state": _control_state(pipeline, command),
        },
        "control_lane": _lane_payload(control_lane),
        "learned_lane": _lane_payload(learned),
        "classical_lane": _lane_payload(classical),
    }
    (frame_dir / "telemetry.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return frame_dir


def main() -> None:
    """Connect the adapter and hand each sensor frame to the passive core."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log-every",
        type=int,
        default=25,
        help=(
            "Print telemetry every N simulation frames and on every fresh semantic sample "
            "(default: 25)."
        ),
    )
    parser.add_argument(
        "--perception-hz",
        type=float,
        default=5.0,
        help="Refresh object detection and signs at this rate while control runs every timestep.",
    )
    parser.add_argument(
        "--semantic-hz",
        type=float,
        default=5.0,
        help="Refresh learned semantic segmentation at this rate (default: 5).",
    )
    parser.add_argument(
        "--no-windows",
        action="store_true",
        help="Disable OpenCV RGB and semantic-segmentation display windows.",
    )
    parser.add_argument(
        "--no-hud",
        action="store_true",
        help=(
            "Do not draw the speedometer overlay, nor the minimap that --road-map adds, in "
            "the Webots 3D view."
        ),
    )
    parser.add_argument(
        "--window-hz",
        type=float,
        default=10.0,
        help=(
            "Redraw the display windows and the speedometer overlay at most this often "
            "in simulation time, and on every new perception result (default: 10). "
            "Drawing the windows at the 100 Hz control rate cost more than the rest of a "
            "control tick."
        ),
    )
    parser.add_argument(
        "--async-perception",
        action="store_true",
        help=(
            "Perceive on a worker thread while the simulation keeps running, and move "
            "each result to the current time with --ego-motion, which it requires. "
            "Results arrive one perception period after capture, at fixed simulation "
            "times, so a run still repeats exactly."
        ),
    )
    parser.add_argument(
        "--save-preview",
        type=Path,
        help="Save the first RGB-plus-segmentation composite frame to this PNG path.",
    )
    parser.add_argument(
        "--record-views",
        type=Path,
        help=(
            "Write the RGB-plus-segmentation composite to this video, "
            f"{RECORD_VIEWS_FPS:g} frames per second of simulation time, so that it plays "
            "at the simulation's speed and lines up with a Webots movie of the same run: "
            ".mkv for a lossless video to edit (FFV1), .mp4 to watch as it is. The "
            "speedometer and the minimap go to <name>_hud and <name>_minimap beside it. "
            "Works with --no-windows. A relative path is taken from the repository root."
        ),
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        help=(
            "Save an aligned RGB, semantic mask, lane geometry plot and JSON record for "
            "every fresh semantic sample. Diagnostics do not affect the control path."
        ),
    )
    modules = parser.add_argument_group(
        "Assignment 2 modules",
        "Each takes 'package.module:ClassName' and builds the class with no arguments.",
    )
    modules.add_argument(
        "--stop-rule",
        metavar="MODULE:CLASS",
        help="STOP-sign rule driven every tick (Workstream C).",
    )
    modules.add_argument(
        "--red-light-rule",
        metavar="MODULE:CLASS",
        help=(
            "Red-light rule driven every tick from classified shared-YOLO boxes "
            "(Workstream C); needs --traffic-light-classifier-weights."
        ),
    )
    modules.add_argument(
        "--sign-detector-weights",
        type=Path,
        metavar="CHECKPOINT",
        help="Local YOLO sign-detector checkpoint (Workstream C).",
    )
    modules.add_argument(
        "--signs-from-detector",
        action="store_true",
        help=(
            "Take signs from --detector's own YOLO boxes (YoloDetector only) instead of a "
            "separate sign detector, with the OpenCV sign rules off. Replaces "
            "--sign-detector-weights; --speed-limit-classifier-weights still reads the value."
        ),
    )
    modules.add_argument(
        "--speed-limit-classifier-weights",
        type=Path,
        metavar="CHECKPOINT",
        help="Local 45/55/65 numeric-classifier checkpoint (Workstream C).",
    )
    modules.add_argument(
        "--traffic-light-classifier-weights",
        type=Path,
        metavar="CHECKPOINT",
        help=(
            "Local red/amber/green classifier checkpoint (Workstream C); reads the "
            "traffic-light boxes from the shared --detector."
        ),
    )
    modules.add_argument(
        "--gps-hz",
        type=float,
        metavar="HZ",
        help=(
            "Hand the core a noisy GPS fix this many times a second of simulation time "
            "(1 to 10), through avnav.adapters.gps_receiver: 2.5 m per axis with a "
            "wandering bias, no heading. For where the car is on the map only (#62); "
            "logged as gps_x_m and gps_y_m. Omitted, the core gets no GPS."
        ),
    )
    modules.add_argument(
        "--demo-cruise-mps",
        type=float,
        metavar="MPS",
        help=(
            "Webots demonstration-only cruise override (3 to 15 m/s); omitted keeps "
            "the normal 8 m/s default."
        ),
    )
    modules.add_argument(
        "--navigator",
        metavar="MODULE:CLASS",
        help=(
            "Navigator that crosses intersections where the lane ends (Workstream E, "
            "#26), e.g. avnav.core.navigation.intersection_navigator:IntersectionNavigator. "
            "Needs --ego-motion."
        ),
    )
    modules.add_argument(
        "--zebra-crossings",
        metavar="MODULE:CLASS",
        help=(
            "Zebra-crossing recognition for the give-way rule (Workstream E, #32), e.g. "
            "avnav.core.navigation.zebra_crossings:ZebraCrossingTracker. Logged in the "
            "telemetry's zebra column; on its own it changes nothing the car does. Needs "
            "--ego-motion."
        ),
    )
    modules.add_argument(
        "--zebra-rule",
        metavar="MODULE:CLASS",
        help=(
            "Zebra-crossing give-way rule driven every tick (Workstream C, #57), e.g. "
            "avnav.core.navigation.zebra_rule_state:ZebraCrossingRuleState: it stops "
            "the car before a crossing met while lane following, holds 2 s, and crawls "
            "over one on the navigator's route. Needs --zebra-crossings."
        ),
    )
    modules.add_argument(
        "--overtaker",
        metavar="MODULE:CLASS",
        help=(
            "Overtake a vehicle standing in the lane, one lane to the left and back (#26, "
            "stage 2), e.g. avnav.core.navigation.overtaker:LaneChangeOvertaker. Off unless "
            "given. Needs --ego-motion; the telemetry's overtake column logs what it does."
        ),
    )
    modules.add_argument(
        "--route-seed",
        type=int,
        default=0,
        help="Seed of the navigator's random turns, so a demo route repeats (default 0).",
    )
    modules.add_argument(
        "--route-turns",
        metavar="TURNS",
        help="A fixed sequence of turns instead, e.g. right,left,straight (repeated).",
    )
    modules.add_argument(
        "--road-map",
        type=Path,
        metavar="JSON",
        help=(
            "Road map for planning the turns to --destination, built offline by "
            "tools/build_road_map.py, e.g. maps/avnav_city_showcase.json. A relative path "
            "is taken from the repository root."
        ),
    )
    modules.add_argument(
        "--start",
        metavar="ROAD:NODE",
        help="Where the car starts: a road, and the intersection it drives towards, e.g. "
        "road(8):17.",
    )
    modules.add_argument(
        "--destination",
        metavar="ROAD:NODE",
        help=(
            "Plan the navigator's turns to this road, driven towards this intersection, by "
            "A* on --road-map from --start (#62), e.g. road(12):17. Replaces --route-turns."
        ),
    )
    modules.add_argument(
        "--lane-map",
        metavar="MODULE:CLASS",
        help=(
            "Local lane map (Workstream A); needs --ego-motion. The default controller "
            "pursues its path when valid."
        ),
    )
    modules.add_argument(
        "--ego-motion",
        metavar="MODULE:CLASS",
        help="Ego-motion estimator (Workstream E).",
    )
    modules.add_argument(
        "--controller",
        metavar="MODULE:CLASS",
        help=(
            "Controller replacing the default MPC (Workstream D). MPCController and "
            "PIDController get the adapter's vehicle geometry automatically."
        ),
    )
    modules.add_argument(
        "--detector",
        metavar="MODULE:CLASS",
        help=(
            "Object detector replacing the Assignment 1 Faster R-CNN (Workstream B); "
            "built with weights= when --detector-weights is given."
        ),
    )
    modules.add_argument(
        "--tracker",
        metavar="MODULE:CLASS",
        default=DEFAULT_TRACKER,
        help=(
            "Object tracker run after the detector (Workstream B); default "
            f"{DEFAULT_TRACKER}. It gives each object a measured closing speed and time to "
            "collision, and lets a short detection miss coast instead of reading as no "
            f"object. '{NO_PLUGIN}' runs without a tracker."
        ),
    )
    modules.add_argument(
        "--detector-weights",
        type=Path,
        metavar="FILE",
        help=(
            "Weights passed to the detector as weights=: to --detector's class, or to the "
            "Assignment 1 Detector without one. A relative path is taken from the "
            "repository root."
        ),
    )
    parser.add_argument(
        "--telemetry",
        type=Path,
        help=(
            "Write one CSV row per control tick, from Pipeline outputs only. A relative "
            "path is taken from the repository root, not from tools/."
        ),
    )
    parser.add_argument(
        "--objects-log",
        type=Path,
        help=(
            "Write one CSV row per object the safety check judged, every control tick: its "
            "box, track, distance, lateral span and whether it was in the path. A relative "
            "path is taken from the repository root."
        ),
    )
    args = parser.parse_args()
    for option in ("telemetry", "objects_log", "road_map", "record_views"):
        path = getattr(args, option)
        if path is not None and not path.is_absolute():
            # webots-controller starts this script with tools/ as its working directory, so
            # a relative path would otherwise land in tools/runs/ rather than runs/.
            setattr(args, option, REPO_ROOT / path)
    for option in (
        "sign_detector_weights",
        "speed_limit_classifier_weights",
        "traffic_light_classifier_weights",
    ):
        path = getattr(args, option)
        if path is not None and not path.is_absolute():
            setattr(args, option, REPO_ROOT / path)
    if args.log_every < 1:
        parser.error("--log-every must be positive")
    if not math.isfinite(args.perception_hz) or args.perception_hz <= 0.0:
        parser.error("--perception-hz must be finite and positive")
    if not math.isfinite(args.semantic_hz) or args.semantic_hz <= 0.0:
        parser.error("--semantic-hz must be finite and positive")
    if not math.isfinite(args.window_hz) or args.window_hz <= 0.0:
        parser.error("--window-hz must be finite and positive")
    if args.gps_hz is not None and not (math.isfinite(args.gps_hz) and 1.0 <= args.gps_hz <= 10.0):
        parser.error("--gps-hz must be between 1 and 10, a real receiver's rate (Week 7)")
    if args.async_perception and args.ego_motion is None:
        parser.error(
            "--async-perception needs --ego-motion to move each result to the current "
            "time, for example avnav.core.localisation.ego_motion:GyroOdometryEgoMotion"
        )
    if args.async_perception and args.debug_dir is not None:
        parser.error(
            "--debug-dir saves the current frame beside the semantic mask, which with "
            "--async-perception belongs to an earlier frame; run it without"
        )

    if args.detector_weights is not None and not args.detector_weights.is_absolute():
        args.detector_weights = REPO_ROOT / args.detector_weights
    try:
        destination_plans = plan_destination(args)
        plan = apply_destination(args, destination_plans)
    except ValueError as error:
        parser.error(str(error))
    if plan is not None:
        print(plan, flush=True)
    try:
        loaded = build_plugins(args)
        if destination_plans is not None:
            loaded["map_position"] = build_map_position(args, destination_plans[0])
    except ValueError as error:
        parser.error(str(error))
    for option, module in loaded.items():
        print(f"loaded {option}: {type(module).__module__}:{type(module).__name__}", flush=True)
    if args.detector_weights is not None:
        print(f"detector weights: {args.detector_weights}", flush=True)

    try:
        traffic_light_classifier = build_traffic_light_classifier(
            args.traffic_light_classifier_weights
        )
    except ValueError as error:
        parser.error(str(error))
    if "red_light_rule" in loaded and traffic_light_classifier is None:
        parser.error("--red-light-rule needs --traffic-light-classifier-weights")
    if traffic_light_classifier is not None:
        loaded["traffic_light_classifier"] = traffic_light_classifier
        print(
            f"loaded traffic-light classifier: {args.traffic_light_classifier_weights}",
            flush=True,
        )

    if args.signs_from_detector:
        if args.sign_detector_weights is not None:
            parser.error("--signs-from-detector replaces --sign-detector-weights; pass one")
        try:
            loaded["sign_recogniser"] = build_detector_sign_recogniser(
                loaded.get("detector"), args.speed_limit_classifier_weights
            )
        except ValueError as error:
            parser.error(str(error))
        print(
            "loaded sign recogniser: detector=YOLO (from --detector) OpenCV rules=off "
            f"classifier={args.speed_limit_classifier_weights or 'none'}",
            flush=True,
        )
    elif args.sign_detector_weights is not None or args.speed_limit_classifier_weights is not None:
        try:
            loaded["sign_recogniser"] = build_sign_recogniser(
                args.sign_detector_weights,
                args.speed_limit_classifier_weights,
            )
        except ValueError as error:
            parser.error(str(error))
        print(
            "loaded sign recogniser: "
            f"detector={args.sign_detector_weights or 'OpenCV'} "
            f"classifier={args.speed_limit_classifier_weights or 'none'}",
            flush=True,
        )

    try:
        demo_speed_planner = build_demo_speed_planner(args.demo_cruise_mps)
    except ValueError as error:
        parser.error(str(error))
    if demo_speed_planner is not None:
        loaded["speed_planner"] = demo_speed_planner
        print(f"loaded demo cruise: {args.demo_cruise_mps:g} m/s", flush=True)

    adapter = WebotsAdapter(
        gps=None if args.gps_hz is None else NoisyGpsReceiver(rate_hz=args.gps_hz)
    )
    if "controller" not in loaded:
        # MPC and pure pursuit both need the vehicle geometry, which the adapter owns as
        # it owns the camera calibration. A --controller class replaces this default.
        loaded["controller"] = default_controller()
    try:
        pipeline = Pipeline(
            perception_period_s=1.0 / args.perception_hz,
            semantic_period_s=1.0 / args.semantic_hz,
            async_perception=args.async_perception,
            front_bumper_m=WEBOTS_FRONT_BUMPER_M,
            **loaded,
        )
    except ValueError as error:
        parser.error(str(error))
    print(f"controller: {type(pipeline.controller).__name__}", flush=True)
    adapter.connect()
    preview_saved = False
    window_drawn_at: float | None = None
    hud_drawn_at: float | None = None
    telemetry_file = None
    telemetry = None
    if args.telemetry is not None:
        args.telemetry.parent.mkdir(parents=True, exist_ok=True)
        telemetry_file = args.telemetry.open("w", newline="", encoding="utf-8")
        telemetry = csv.DictWriter(telemetry_file, fieldnames=TELEMETRY_FIELDS)
        telemetry.writeheader()
    objects_file = None
    objects_log = None
    if args.objects_log is not None:
        args.objects_log.parent.mkdir(parents=True, exist_ok=True)
        objects_file = args.objects_log.open("w", newline="", encoding="utf-8")
        objects_log = csv.DictWriter(objects_file, fieldnames=OBJECT_LOG_FIELDS)
        objects_log.writeheader()

    minimap = minimap_route(args)
    minimap_pose = None if minimap is None else MinimapPose(minimap[2])
    view_recorder = None if args.record_views is None else ViewRecorder(args.record_views)
    overlay_recorder = None if args.record_views is None else OverlayRecorder(args.record_views)
    if minimap is not None and args.gps_hz is None:
        print("minimap: no --gps-hz, so it shows the map and the route without the car")

    def process(frame):
        nonlocal preview_saved, window_drawn_at, hud_drawn_at
        if overlay_recorder is not None:
            overlay_recorder.collect(frame.timestamp)  # what Webots saved during the last step
        command = pipeline.process(frame)
        if minimap_pose is not None:
            minimap_pose.update(pipeline.last_ego_motion, frame.gps)
        if telemetry is not None:
            telemetry.writerow(telemetry_row(frame, pipeline, command))
        if objects_log is not None:
            objects_log.writerows(object_rows(frame, pipeline))
        if args.debug_dir is not None and pipeline.semantic_refreshed:
            saved_dir = _save_debug_bundle(args.debug_dir, frame, pipeline, command)
            print(f"saved fresh-semantic evidence: {saved_dir}", flush=True)
        if (view_recorder is not None or not args.no_windows) and _window_due(
            frame.timestamp, window_drawn_at, 1.0 / args.window_hz, pipeline.perception_refreshed
        ):
            detection = _overlay_view(
                frame.rgb, pipeline, speed=frame.speed, command=command, camera=frame.camera
            )
            segmentation = _semantic_view(pipeline, frame.rgb.shape, frame.camera)
            if not args.no_windows:
                _show_windows(detection, segmentation)
            if view_recorder is not None:
                view_recorder.show(_side_by_side(detection, segmentation))
            window_drawn_at = frame.timestamp
        if view_recorder is not None:
            view_recorder.advance(frame.timestamp)
        if not args.no_hud and _window_due(
            frame.timestamp, hud_drawn_at, 1.0 / args.window_hz, pipeline.perception_refreshed
        ):
            adapter.show_hud(hud_reading(pipeline, frame.speed, command, frame.camera))
            if minimap is not None:
                adapter.show_minimap(minimap[0], minimap[1], minimap_pose.pose)
            if overlay_recorder is not None:
                overlay_recorder.request(adapter.save_overlays, frame.timestamp)
            hud_drawn_at = frame.timestamp
        if overlay_recorder is not None:
            overlay_recorder.advance(frame.timestamp)  # after a new request, not before
        if args.save_preview is not None and not preview_saved:
            preview = _combined_preview(
                frame.rgb,
                pipeline,
                speed=frame.speed,
                command=command,
                camera=frame.camera,
            )
            if not cv2.imwrite(str(args.save_preview), preview):
                raise RuntimeError(f"could not save preview to {args.save_preview}")
            preview_saved = True
        if frame.frame_id == 0:
            print(_backend_line(pipeline), flush=True)
            warning = _segmenter_warning(pipeline)
            if warning is not None:
                print(warning, file=sys.stderr, flush=True)
        if pipeline.semantic_refreshed or frame.frame_id % args.log_every == 0:
            print(_status_line(pipeline, speed=frame.speed, command=command), flush=True)
        return command

    try:
        adapter.run(process)
    finally:
        pipeline.close()
        if telemetry_file is not None:
            telemetry_file.close()
            print(f"telemetry written: {args.telemetry}", flush=True)
        if objects_file is not None:
            objects_file.close()
            print(f"objects log written: {args.objects_log}", flush=True)
        if overlay_recorder is not None:
            overlay_recorder.close()
        if view_recorder is not None:
            view_recorder.close()
            seconds = view_recorder.frames / view_recorder.fps
            print(
                f"views video written: {args.record_views} ({view_recorder.frames} frames, "
                f"{seconds:.1f} s)",
                flush=True,
            )
        if not args.no_windows:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

"""The passive core engine.

The adapter owns the main loop; the core is a passive ``process(frame)`` engine with no
blocking loop of its own. This enforces decoupling from the simulator and prevents the
simulation clock from drifting against inference latency.  The core only receives a
:class:`~avnav.core.common.SensorFrame`: simulator recognition, the noise-free GPS, and
route ground truth are deliberately absent from this path. The one GPS reading a frame
may carry is the adapter's noisy fix (``SensorFrame.gps``), for where the car is on the
road map, never for steering (#62).

Assignment 2 modules plug in through the small protocols below rather than through
imports, so each workstream can be tested in Webots from its own branch (see the
``--stop-rule``, ``--lane-map``, ``--ego-motion``, ``--controller``, ``--detector`` and
``--tracker`` options of ``tools/run_webots_pipeline.py``) before every pull request has
merged. Without any of them the pipeline behaves as in Assignment 1, except that obstacle
safety only counts objects in the ego's path (see
:func:`~avnav.core.perception.distance.assess_safety`).

Perception normally runs inside ``process``, which holds the simulation still while a
frame is perceived: 0.12 s typically and up to 0.57 s on an M3 laptop in Webots, a
visible freeze every perception period. Profiling the whole loop on the laptop, as
Week 5 asks (slide 60: measure the complete pipeline on the target hardware and optimise
the part that limits it), found this to be the limit. ``async_perception=True``
perceives on a worker thread instead while control keeps running, and moves each result
to the current time with the ego-motion (see :mod:`avnav.core.localisation.latency`).
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Protocol

import numpy as np

from avnav.core.common import (
    CameraIntrinsics,
    ControlCommand,
    DrivingMode,
    EgoMotion,
    LaneResult,
    NavigationDecision,
    PerceptionResult,
    SafetyLevel,
    SafetyState,
    SensorFrame,
    TrackedObject,
    TrafficSign,
    ZebraCrossing,
)
from avnav.core.control.pid_controller import PIDController
from avnav.core.localisation.latency import (
    transport_lane,
    transport_observations,
    transport_tracked_objects,
)
from avnav.core.localisation.pose_history import TIME_TOLERANCE_S, PoseHistory
from avnav.core.navigation.speed_planner import SpeedPlanner
from avnav.core.perception.classical_lane import ClassicalLaneExtractor
from avnav.core.perception.detector import Detector
from avnav.core.perception.distance import assess_safety, estimate_distance
from avnav.core.perception.lane_tracker import LaneTracker
from avnav.core.perception.segmenter import Segmenter
from avnav.core.perception.sign_recogniser import SignRecogniser
from avnav.core.perception.traffic_light_classifier import (
    TrafficLightColourClassifier,
    TrafficLightReading,
    classify_traffic_light_boxes,
)


class ObjectDetector(Protocol):
    """Finds and tracks vehicles, pedestrians and obstacles (Workstream B).

    The Assignment 1 :class:`~avnav.core.perception.detector.Detector` is the default; a
    fine-tuned detector replaces it by providing the same method. It is called once per
    perception refresh, on the perception worker thread when perception is asynchronous.
    """

    def detect(self, rgb: np.ndarray) -> list[TrackedObject]:
        """Return this frame's objects.

        Each ``track_id`` should stay the same while an object stays in view; reusing
        :func:`~avnav.core.perception.detector.update_tracks` gives that. Leave
        ``distance_m`` and ``ttc_s`` unset: the pipeline fills them from aligned depth.
        """


class ObjectTracker(Protocol):
    """Turns each frame's detections into tracked objects with closing speed (Workstream B).

    :class:`~avnav.core.perception.tracker.SortTracker` is the implementation. It is
    called once per perception refresh, after the detector and on the same thread, with
    the frame's aligned depth and timestamp. It replaces the detector's own ids and the
    pipeline's depth attachment: the objects it returns carry ``distance_m``,
    ``closing_speed_mps``, ``ttc_s`` and ``time_since_update`` already.

    An implementation's ``update`` must accept the keyword-only ``ego_speed_mps``: the
    pipeline passes it on every call, so an old three-argument
    ``update(detections, depth, t)`` raises ``TypeError`` there.
    """

    def reset(self) -> None:
        """Forget every track, for a simulation reset."""

    def update(
        self,
        detections: Sequence[TrackedObject],
        depth: np.ndarray | None,
        t: float,
        *,
        ego_speed_mps: float | None = None,
    ) -> list[TrackedObject]:
        """Associate one detector frame with the tracks and return them.

        ``ego_speed_mps`` is the ego speed at the frame's capture, not at the tick that
        installs the result.
        """


class Controller(Protocol):
    """Lateral and longitudinal control for one tick (Workstream D)."""

    def reset(self) -> None:
        """Forget held commands and integrator state, for a simulation reset."""

    def step(self, lane: LaneResult, decision: NavigationDecision, speed: float) -> ControlCommand:
        """Turn lane geometry and a navigation target into one actuator command.

        A controller whose ``step`` also takes a ``path`` keyword gets the lane map's
        current path (:class:`LanePathLike`, from the rear axle) on every tick, or
        ``None`` without a lane map; one that does not is called as above. One that takes a
        ``route`` gets a crossing's route (see :class:`Navigator`). A controller that may
        ignore the route says so with a ``follows_route`` attribute that is false; without
        one it is taken to follow it.
        """


class StopDirectiveLike(Protocol):
    """The part of a STOP-rule output that the pipeline and planner rely on."""

    must_stop: bool
    reason: str
    target_speed_mps: float | None
    # Approach speed cap for the planner while slowing for the sign; None when none.


def _stop_rule_acts(directive: StopDirectiveLike | None) -> bool:
    """Whether a STOP or zebra rule's directive governs the car: it stops it or caps its speed."""
    return directive is not None and (directive.must_stop or directive.target_speed_mps is not None)


def _stricter_directive(
    first: StopDirectiveLike | None, second: StopDirectiveLike | None
) -> StopDirectiveLike | None:
    """The stricter of two traffic-rule directives.

    A directive that stops the car wins, ``first`` if both do; otherwise the lower speed
    cap wins. When neither acts, ``first`` goes through unchanged. Calling this twice lets
    the STOP-sign, zebra and red-light rules share the planner without changing the
    planner's obstacle-safety priority.
    """
    acting = [d for d in (first, second) if _stop_rule_acts(d)]
    if not acting:
        return first if first is not None else second
    stopping = [d for d in acting if d.must_stop]
    if stopping:
        return stopping[0]
    return min(acting, key=lambda d: d.target_speed_mps)


class StopRule(Protocol):
    """A STOP-sign behaviour rule (Workstream C).

    Called on every control tick. Only ticks with ``perception_fresh`` true carry new
    evidence; the others let the rule advance its timers in simulation time. The
    pipeline fills each sign's ``distance_m`` from aligned depth before the call (planar
    depth from the camera, which sits ``camera.forward_offset_m`` ahead of the vehicle
    origin) and passes the frame's calibration, so the rule validates its own measured
    evidence, such as a physical-size check. ``safety_level`` is the current obstacle
    safety level, so the rule can wait for clear traffic before leaving a stop. The
    planner must accept the result as ``SpeedPlanner.plan(..., stop_directive=...)``.
    """

    def reset(self) -> None:
        """Forget all evidence and timers, for a new run or a simulation reset."""

    def update(
        self,
        signs: Sequence[TrafficSign],
        *,
        timestamp_s: float,
        ego_speed_mps: float,
        safety_level: SafetyLevel,
        perception_fresh: bool,
        perception_frame_id: int | None = None,
        camera: CameraIntrinsics,
    ) -> StopDirectiveLike:
        """Advance the rule by one control tick and return its current directive."""


class RedLightRule(Protocol):
    """A red-light behaviour rule driven by Member C's classified YOLO boxes."""

    def reset(self) -> None:
        """Forget all evidence and timers, for a new run or simulation reset."""

    def update(
        self,
        readings: Sequence[TrafficLightReading],
        *,
        timestamp_s: float,
        ego_speed_mps: float,
        safety_level: SafetyLevel,
        perception_fresh: bool,
        perception_frame_id: int | None = None,
        camera: CameraIntrinsics,
    ) -> StopDirectiveLike:
        """Advance the rule by one control tick and return its current directive."""


class LanePathLike(Protocol):
    """The part of a local lane path that the pipeline reports."""

    valid: bool
    points: Sequence[tuple[float, float]]


class Navigator(Protocol):
    """Takes the car across intersections, where the lane ends (Workstream E, issue #26).

    Called on every control tick after the lane map. While :attr:`active`, its
    :meth:`path` is the route the controller follows, whether or not a lane is seen;
    :class:`~avnav.core.navigation.intersection_navigator.IntersectionNavigator` is the
    implementation. A controller receives it only when its ``step`` takes a ``route``.
    """

    @property
    def active(self) -> bool:
        """Whether a crossing is under way."""

    def reset(self) -> None:
        """Forget any crossing, for a simulation reset."""

    def update(
        self,
        *,
        lane: LaneResult,
        mask: np.ndarray | None,
        motion: EgoMotion | None,
        timestamp: float,
        speed: float,
        lane_fresh: bool,
        camera: CameraIntrinsics | None = None,
        since_capture: EgoMotion | None = None,
    ) -> None:
        """Advance by one control tick; may start or end a crossing.

        ``camera`` is the calibration the mask was taken with, to place it on the ground.
        ``since_capture`` is the motion from a fresh mask's capture to this tick, for an
        asynchronous mask, and ``None`` when the mask was captured on this tick.
        """

    def path(self) -> LanePathLike:
        """The rest of the crossing's route, from the rear axle; invalid when idle."""


class Overtaker(Protocol):
    """Overtakes a vehicle standing in the lane, one lane to the left and back (#26, stage 2).

    Called on every control tick after the zebra crossings, with the objects and the lane
    moved to that tick. While :attr:`active`, its :meth:`path` is the route the controller
    follows and the safety check judges, as a navigator's is; a crossing under way takes
    precedence. A manoeuvre it starts becomes the route from the next tick, and only if
    the STOP rule does not act on the tick it started: otherwise the pipeline calls
    :meth:`reset`. :class:`~avnav.core.navigation.overtaker.LaneChangeOvertaker` is the
    implementation.
    """

    @property
    def active(self) -> bool:
        """Whether a manoeuvre is under way."""

    def reset(self) -> None:
        """Forget any manoeuvre, for a simulation reset or a start called off."""

    def update(
        self,
        *,
        objects: Sequence[TrackedObject],
        lane: LaneResult,
        mask: np.ndarray | None,
        camera: CameraIntrinsics | None,
        motion: EgoMotion | None,
        timestamp: float,
        speed: float,
        fresh: bool,
        blocked: bool,
        front_bumper_m: float | None = None,
    ) -> None:
        """Advance by one control tick; may start or end a manoeuvre.

        ``fresh`` is whether ``objects`` come from a new detector frame; ``blocked`` whether
        something else governs the car now (a crossing, a STOP rule, a zebra crossing).
        """

    def path(self) -> LanePathLike:
        """The rest of the manoeuvre's route, from the rear axle; invalid when idle."""


class ZebraCrossings(Protocol):
    """Recognises the zebra crossing ahead, for the give-way rule (Workstream E, #30, #32).

    Called on every control tick after the navigator: :meth:`advance` with the motion
    since the previous tick, then :meth:`observe` only when a fresh semantic mask exists,
    then :meth:`crossing`. ``None`` or invalid motion must drop a tracked crossing rather
    than keep it at a stale distance.
    :class:`~avnav.core.navigation.zebra_crossings.ZebraCrossingTracker` is the
    implementation.
    """

    def reset(self) -> None:
        """Forget any crossing, for a simulation reset."""

    def advance(self, motion: EgoMotion | None) -> None:
        """Move the tracked crossing into the current vehicle frame, or drop it."""

    def observe(
        self,
        mask: np.ndarray,
        camera: CameraIntrinsics,
        timestamp: float,
        since_capture: EgoMotion | None = None,
    ) -> None:
        """Measure a fresh mask; ``since_capture`` moves it from its capture to now."""

    def crossing(self, timestamp: float, *, on_route: bool) -> ZebraCrossing | None:
        """The crossing ahead now, from the rear axle; ``None`` when there is none."""


class ZebraRule(Protocol):
    """Gives way at a zebra crossing (Workstream C, #32, #57).

    Called on every control tick, after the STOP rule, with :attr:`Pipeline.last_zebra`.
    ``perception_fresh`` says a new semantic mask was installed, the evidence the crossing
    is measured on. Its directive reaches the planner as a STOP rule's does, the stricter
    of the two when both run (:func:`_stricter_directive`).
    :class:`~avnav.core.navigation.zebra_rule_state.ZebraCrossingRuleState` is the
    implementation.
    """

    def reset(self) -> None:
        """Forget the crossing and its hold, for a simulation reset."""

    def update(
        self,
        crossing: ZebraCrossing | None,
        *,
        timestamp_s: float,
        ego_speed_mps: float,
        safety_level: SafetyLevel,
        front_bumper_m: float,
        perception_fresh: bool,
    ) -> StopDirectiveLike:
        """Advance the rule by one control tick and return its current directive."""


class LaneMap(Protocol):
    """A local lane map that carries lane evidence across frames (Workstream A).

    Every control tick the pipeline calls :meth:`advance` with the vehicle's motion
    since the previous tick, then :meth:`observe` only when a fresh lane result exists,
    then :meth:`path`. ``None`` motion means the motion is unknown, and the map must
    discard what it holds rather than keep points in a stale frame. Observed lane points
    are relative to the camera's ground point; the map adds
    ``camera.forward_offset_m`` to move them into the vehicle frame, and :meth:`path`
    returns points in the vehicle frame. A controller that takes a ``path`` (see
    :class:`Controller`) steers on it; the default ``PIDController`` pursues it when it is
    valid and falls back to the frame's own centre line otherwise.
    """

    def reset(self) -> None:
        """Discard all retained lane evidence."""

    def advance(self, motion: EgoMotion | None) -> None:
        """Move retained points into the current vehicle frame."""

    def observe(self, lane: LaneResult, camera: CameraIntrinsics) -> None:
        """Fuse a fresh lane observation measured in the current frame."""

    def path(self) -> LanePathLike:
        """Return the current local path in the vehicle frame."""


class EgoMotionSource(Protocol):
    """Estimates the vehicle's motion from permitted sensors (Workstream E)."""

    def reset(self) -> None:
        """Forget the motion history, for a new run or a simulation reset."""

    def update(self, frame: SensorFrame) -> EgoMotion | None:
        """Return the motion since the previous call; ``None`` on the first call."""


class MapPositionLike(Protocol):
    """The map-localisation state exposed to safety, telemetry and displays (#62, N4)."""

    chain: str
    distance_m: float
    expected_intersection: str | None
    completed_crossings: int
    valid: bool
    mismatch: bool
    reason: str | None


class MapPositionSource(Protocol):
    """Tracks progress along a planned route from ego-motion and completed crossings."""

    @property
    def position(self) -> MapPositionLike:
        """Return the current immutable estimate."""

    def reset(self) -> None:
        """Return to the planned start, for a new run or simulation reset."""

    def update(
        self,
        motion: EgoMotion | None,
        *,
        crossing_active: bool = False,
        crossing_completed: bool = False,
    ) -> MapPositionLike:
        """Advance by one control tick."""


@dataclass(frozen=True)
class SafetyInputs:
    """What one control tick's obstacle-safety check judged, kept for logs and tests.

    :func:`~avnav.core.perception.distance.assess_safety` sets each object's ``ttc_s``,
    so after the check the objects carry the TTC it acted on.
    """

    objects: list[TrackedObject]  # Moved to the tick, as the check saw them.
    lane: LaneResult  # The lane the check filtered by, in the objects' frame.
    route: Sequence[tuple[float, float]] | None  # A crossing's route, from the rear axle.
    bumper_m: float  # The front bumper's distance ahead of the camera.


@dataclass(frozen=True)
class _Captured:
    """One frame's perception from the worker thread, as measured at its capture."""

    perception: PerceptionResult  # Timestamped at the frame's capture.
    camera: CameraIntrinsics  # The calibration the frame was measured with.
    lane_timestamp: float  # Capture time of the frame the lane came from.
    segmentation: np.ndarray | None  # The mask the lane came from, if learned.
    semantic_fresh: bool  # Whether this frame refreshed the lane.
    latency_ms: float  # Worker time spent on the frame.
    traffic_lights: list[TrafficLightReading]  # Boxes and colours from that exact frame.


@dataclass(frozen=True)
class _Perceived:
    """Core perception plus Member C's side-channel traffic-light readings."""

    perception: PerceptionResult
    traffic_lights: list[TrafficLightReading]


class Pipeline:
    """Runs perception, navigation and control over one frame at a time.

    Components are optional constructor arguments solely to make integration tests
    deterministic and to let a caller substitute an approved implementation.  The
    defaults are the merged A/B/C/D baselines.  No default constructor performs model
    inference or imports Webots; the learned backends still load lazily on first use.
    """

    def __init__(
        self,
        *,
        segmenter: Segmenter | None = None,
        detector: ObjectDetector | None = None,
        sign_recogniser: SignRecogniser | None = None,
        speed_planner: SpeedPlanner | None = None,
        controller: Controller | None = None,
        perception_period_s: float = 0.10,
        semantic_period_s: float | None = None,
        stop_rule: StopRule | None = None,
        lane_map: LaneMap | None = None,
        ego_motion: EgoMotionSource | None = None,
        async_perception: bool = False,
        tracker: ObjectTracker | None = None,
        navigator: Navigator | None = None,
        front_bumper_m: float | None = None,
        zebra_crossings: ZebraCrossings | None = None,
        overtaker: Overtaker | None = None,
        zebra_rule: ZebraRule | None = None,
        traffic_light_classifier: TrafficLightColourClassifier | None = None,
        red_light_rule: RedLightRule | None = None,
        map_position: MapPositionSource | None = None,
    ) -> None:
        """Construct the A/B/C/D data-flow graph.

        ``LaneTracker`` and its classical fallback are created only once a frame has a
        camera calibration.  The calibration comes from the adapter in
        ``SensorFrame.camera`` rather than being duplicated in the core.  The controller
        runs for every simulator timestep. Object/sign perception is refreshed at the
        requested cadence; when ``semantic_period_s`` is supplied, learned semantic
        segmentation may run less often and its latest lane result is held between
        refreshes. This avoids a control input that alternates between two differently
        calibrated lane estimators merely to obtain a higher display rate. At 10 Hz, an
        8 m/s baseline moves at most 0.8 m between fresh depth measurements, rather
        than attempting two neural inferences at the 100 Hz Webots physics rate.

        ``stop_rule``, ``lane_map`` and ``ego_motion`` are the optional Assignment 2
        modules described by :class:`StopRule`, :class:`LaneMap` and
        :class:`EgoMotionSource`. Each defaults to ``None``, which leaves the
        Assignment 1 behaviour untouched.

        With ``async_perception`` a frame due for perception is handed to a worker
        thread, and its result is installed at the next perception refresh, one period
        later, waiting for the worker only if it has not finished. Results therefore
        arrive at fixed simulation times whatever the machine's speed, so a run repeats
        exactly; a fast enough machine never waits. Each tick, the installed result is
        moved from its capture time to the current time with the ego-motion, through a
        :class:`~avnav.core.localisation.pose_history.PoseHistory`. The STOP rule sees
        a result as fresh on the tick it is installed, under its capture frame's ID.
        Call :meth:`close` to stop the worker.

        Obstacle safety always judges objects against the ego's lane and the camera's
        calibration, so an object in the next lane or on the shoulder does not slow the
        car. Without a ``tracker`` the detector's objects carry no measured closing speed,
        so their TTC is distance over ego speed, and a missed detection reads as no
        object. With a ``tracker`` each object's TTC comes from its own measured closing
        speed, and a track that misses up to a few detector frames keeps its predicted
        distance (see :func:`~avnav.core.perception.distance.assess_safety`). The
        detector's own ids are then ignored. Between perception refreshes an object's
        distance is advanced by its closing speed times the sample's age (asynchronous
        mode: also moved by the ego's lateral motion and turn); an object without a
        closing speed is advanced by the ego's motion, in synchronous mode its speed
        straight ahead. Lateral motion of the object is not modelled, and in synchronous
        mode the lane is the latest sample, not moved.

        With ``front_bumper_m``, the front bumper's distance ahead of the rear axle,
        obstacle safety measures its distances and TTC from the bumper, the room the car
        has left, rather than from the camera.

        ``zebra_crossings`` (:class:`ZebraCrossings`) recognises the zebra crossing ahead
        on each fresh semantic mask and carries it with the ego-motion; the result is
        :attr:`last_zebra`, for the give-way rule (#32). On its own it changes nothing the
        car does. ``zebra_rule`` (:class:`ZebraRule`) is that give-way rule: it needs
        ``zebra_crossings`` and ``front_bumper_m``, and its directive is
        :attr:`last_zebra_directive`.

        ``traffic_light_classifier`` reads the shared detector's traffic-light boxes from
        the same RGB frame. ``red_light_rule`` turns those readings into a directive and
        needs the classifier. A baseline detector without ``last_traffic_lights`` is
        refused rather than silently making the red-light rule see no lights.

        ``overtaker`` (:class:`Overtaker`) overtakes a vehicle standing in the lane; while
        it does, its path is the route, as a navigator's is through an intersection.

        Raises:
            ValueError: If a period is negative or not finite, a lane map is given
                without an ego-motion source (with no motion it could only reset every
                tick, which would look like a working map that never remembers
                anything), or asynchronous perception, a navigator, zebra crossings or an
                overtaker are asked for without one (a stale result, a route or a crossing
                could not be moved to the present), ``front_bumper_m`` is not finite
                and positive, or a zebra rule is given without zebra crossings or
                ``front_bumper_m``, a red-light rule is given without a classifier, or a
                traffic-light classifier is given with a detector that does not expose
                the shared YOLO traffic-light boxes, or map localisation is given without
                ego-motion and a navigator.
        """
        if not math.isfinite(perception_period_s) or perception_period_s < 0.0:
            raise ValueError("perception_period_s must be finite and non-negative")
        if semantic_period_s is not None and (
            not math.isfinite(semantic_period_s) or semantic_period_s < 0.0
        ):
            raise ValueError("semantic_period_s must be finite and non-negative")
        if front_bumper_m is not None and not (
            math.isfinite(front_bumper_m) and front_bumper_m > 0.0
        ):
            raise ValueError("front_bumper_m must be finite and positive")
        if navigator is not None and ego_motion is None:
            raise ValueError("a navigator needs an ego_motion source to move its route")
        if zebra_crossings is not None and ego_motion is None:
            raise ValueError("zebra crossings need an ego_motion source to carry a crossing")
        if overtaker is not None and ego_motion is None:
            raise ValueError("an overtaker needs an ego_motion source to move its path")
        if map_position is not None and (ego_motion is None or navigator is None):
            raise ValueError("map position needs ego_motion and a navigator")
        if zebra_rule is not None and (zebra_crossings is None or front_bumper_m is None):
            raise ValueError(
                "a zebra rule needs zebra_crossings to see the crossing and front_bumper_m "
                "to stop the front of the car before it"
            )
        if lane_map is not None and ego_motion is None:
            raise ValueError("a lane map needs an ego_motion source to carry points forward")
        if async_perception and ego_motion is None:
            raise ValueError(
                "asynchronous perception needs an ego_motion source to move each result "
                "to the current time"
            )
        self.segmenter = segmenter or Segmenter()
        self.detector = detector or Detector()
        if red_light_rule is not None and traffic_light_classifier is None:
            raise ValueError("a red-light rule needs a traffic-light classifier")
        if traffic_light_classifier is not None and not hasattr(
            self.detector, "last_traffic_lights"
        ):
            raise ValueError("a traffic-light classifier needs a detector with last_traffic_lights")
        self.tracker = tracker
        self.sign_recogniser = sign_recogniser or SignRecogniser()
        self.speed_planner = speed_planner or SpeedPlanner()
        self.controller = controller or PIDController()
        # Older controllers take no path; they keep working without one.
        controller_parameters = inspect.signature(self.controller.step).parameters
        self._controller_takes_path = "path" in controller_parameters
        self._controller_takes_route = "route" in controller_parameters
        self._controller_takes_timestamp = "timestamp" in controller_parameters
        self._lane_tracker: LaneTracker | None = None
        self._classical_lane: ClassicalLaneExtractor | None = None
        self._camera = None
        self.front_bumper_m = front_bumper_m
        self.perception_period_s = perception_period_s
        # Matching the perception cadence keeps the default fully backward-compatible.
        self.semantic_period_s = (
            perception_period_s if semantic_period_s is None else semantic_period_s
        )
        self._last_perception_timestamp: float | None = None
        self._last_semantic_timestamp: float | None = None
        self.last_perception: PerceptionResult | None = None
        self.last_decision: NavigationDecision | None = None
        self.last_safety_inputs: SafetyInputs | None = None
        """The last tick's safety check, or ``None`` when that tick made none."""
        self.last_segmentation: np.ndarray | None = None
        self.last_perception_latency_ms: float | None = None
        self.perception_refreshed = False
        self.semantic_refreshed = False
        self.stop_rule = stop_rule
        self.lane_map = lane_map
        self.navigator = navigator
        self.zebra_crossings = zebra_crossings
        self.zebra_rule = zebra_rule
        self.traffic_light_classifier = traffic_light_classifier
        self.red_light_rule = red_light_rule
        self.overtaker = overtaker
        self.map_position = map_position
        # A manoeuvre the overtaker started on this tick, before the STOP rule ran.
        self._overtake_starting = False
        self.last_zebra: ZebraCrossing | None = None
        # Capture time of the mask in last_segmentation, to move a crossing measured on it.
        self._segmentation_captured_s: float | None = None
        self.ego_motion = ego_motion
        self.last_stop_directive: StopDirectiveLike | None = None
        self.last_zebra_directive: StopDirectiveLike | None = None
        """The zebra rule's directive on the last tick, or ``None`` without a zebra rule."""
        self.last_traffic_lights: list[TrafficLightReading] = []
        """Classified shared-detector boxes from the perception sample currently in use."""
        self.last_red_light_directive: StopDirectiveLike | None = None
        """The red-light rule's directive on the last tick, or ``None`` without the rule."""
        self.last_lane_path: LanePathLike | None = None
        self.last_ego_motion: EgoMotion | None = None
        self.last_map_position: MapPositionLike | None = None
        """The planned-route position on the last tick, or ``None`` when not configured."""
        self.last_perception_age_s: float | None = None
        # Simulation time since the frame behind last_perception was captured.
        self._last_tick_timestamp: float | None = None
        self._perception_frame_id: int | None = None
        self.async_perception = async_perception
        self._executor: ThreadPoolExecutor | None = None
        self._pose_history: PoseHistory | None = None
        if async_perception:
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="avnav-perception"
            )
            # A lane can be up to two semantic periods old when it is last used.
            slowest = max(self.perception_period_s, self.semantic_period_s)
            self._pose_history = PoseHistory(horizon_s=max(3.0, 4.0 * slowest))
        self._pending: Future[_Captured] | None = None
        self._captured: _Captured | None = None
        # The worker's latest lane, its capture time and mask; touched only by the worker.
        self._worker_lane: tuple[LaneResult, float, np.ndarray | None] | None = None

    def close(self) -> None:
        """Stop the perception worker. Does nothing for synchronous perception."""
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        self._pending = None

    @staticmethod
    def _safe_stop(frame: SensorFrame) -> ControlCommand:
        """Return the only safe command when metric lane geometry is unavailable."""
        return ControlCommand(steering=0.0, throttle=0.0, brake=1.0, timestamp=frame.timestamp)

    def _initialise_lane_extractors(self, frame: SensorFrame) -> None:
        """Create metric lane components whenever the adapter calibration changes."""
        if frame.camera is None:
            raise ValueError("SensorFrame.camera is required for metric lane extraction")

        if self._camera != frame.camera:
            self._camera = frame.camera
            self._lane_tracker = LaneTracker(frame.camera)
            self._classical_lane = ClassicalLaneExtractor(frame.camera)

        if self._classical_lane is None:
            raise RuntimeError("lane extractors were not initialised")

    def _lane_from_rgb(self, frame: SensorFrame) -> LaneResult:
        """Run learned lane extraction, then A's classical fallback if needed."""
        lane, self.last_segmentation = self._lane_and_mask(frame)
        return lane

    def _lane_and_mask(self, frame: SensorFrame) -> tuple[LaneResult, np.ndarray | None]:
        """Return the lane and the learned mask it came from, or ``None`` for no mask.

        Sets no attribute the control loop reads, so the perception worker can call it.
        """
        self._initialise_lane_extractors(frame)

        try:
            mask = self.segmenter.segment(frame.rgb)
        except RuntimeError:
            # Segmenter uses optional, lazily loaded inference dependencies.  A failed
            # load is a known availability failure, so use A's declared classical
            # fallback rather than turning it into a simulator-specific workaround.
            return self._classical_lane.extract(frame.rgb), None
        if self._lane_tracker is None:
            raise RuntimeError("lane tracker was not initialised")
        lane = self._lane_tracker.extract(mask)
        if lane.valid:
            return lane, mask
        return self._classical_lane.extract(frame.rgb), mask

    @staticmethod
    def _attach_distances(items: Sequence[TrackedObject | TrafficSign], depth) -> None:
        """Populate tracks and signs from aligned depth without fabricating estimates.

        Signs get the same median planar depth inside their box as objects do, which is
        what a STOP rule's activation distance is measured against.
        """
        if depth is None:
            return
        for item in items:
            item.distance_m = estimate_distance(item.bbox, depth)

    @staticmethod
    def _traffic_light_distances(
        readings: Sequence[TrafficLightReading], depth: np.ndarray | None
    ) -> list[TrafficLightReading]:
        """Return immutable traffic-light readings with aligned planar depth attached."""
        if depth is None:
            return list(readings)
        return [
            replace(reading, distance_m=estimate_distance(reading.bbox, depth))
            for reading in readings
        ]

    @staticmethod
    def _nearest_measured_object(objects: list[TrackedObject]) -> TrackedObject | None:
        """Expose the nearest finite measurement for telemetry, not route reasoning."""
        measured = [
            obj
            for obj in objects
            if obj.distance_m is not None
            and math.isfinite(obj.distance_m)
            and obj.distance_m >= 0.0
        ]
        return min(measured, key=lambda obj: obj.distance_m) if measured else None

    def _perceive(self, frame: SensorFrame, *, refresh_semantic: bool) -> _Perceived:
        """Run the A/B/C perception modules once on a calibrated sensor frame."""
        if refresh_semantic:
            lane = self._lane_from_rgb(frame)
        elif self.last_perception is not None:
            # The classical extractor is intentionally a failed-segmentation fallback,
            # not an alternating control source. It has a distinct noise profile from
            # the learned mask and made the vehicle oscillate when the two were mixed.
            lane = self.last_perception.lane
        else:
            raise RuntimeError("a first perception sample must refresh semantic lanes")
        return self._perceive_with_lane(frame, lane)

    def _bumper_ahead_of_camera(self, camera: CameraIntrinsics | None) -> float:
        """How far the front bumper is ahead of the camera, for safety; 0 when unknown."""
        if self.front_bumper_m is None or camera is None:
            return 0.0
        return max(0.0, self.front_bumper_m - camera.forward_offset_m)

    def _perceive_with_lane(self, frame: SensorFrame, lane: LaneResult) -> _Perceived:
        """Detect objects and signs in a frame and pair them with ``lane``."""
        objects = self.detector.detect(frame.rgb)
        traffic_lights: list[TrafficLightReading] = []
        if self.traffic_light_classifier is not None:
            # Copy now: the detector replaces this mutable side channel on its next
            # inference, which may run on an asynchronous worker.
            boxes = list(self.detector.last_traffic_lights)
            traffic_lights = classify_traffic_light_boxes(
                frame.rgb, boxes, self.traffic_light_classifier
            )
            traffic_lights = self._traffic_light_distances(traffic_lights, frame.depth)
        if self.tracker is None:
            self._attach_distances(objects, frame.depth)
        else:
            objects = self.tracker.update(
                objects, frame.depth, frame.timestamp, ego_speed_mps=frame.speed
            )
        safety = assess_safety(
            objects,
            frame.speed,
            camera=frame.camera,
            lane=lane,
            bumper_m=self._bumper_ahead_of_camera(frame.camera),
        )
        signs = self.sign_recogniser.recognise(frame.rgb)
        self._attach_distances(signs, frame.depth)
        return _Perceived(
            perception=PerceptionResult(
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                lane=lane,
                objects=objects,
                signs=signs,
                lead=self._nearest_measured_object(objects),
                safety=safety,
            ),
            traffic_lights=traffic_lights,
        )

    def _perceive_captured(self, frame: SensorFrame, refresh_semantic: bool) -> _Captured:
        """Perceive one frame on the worker thread, as measured at its capture."""
        started = perf_counter()
        if refresh_semantic:
            lane, mask = self._lane_and_mask(frame)
            self._worker_lane = (lane, frame.timestamp, mask)
        if self._worker_lane is None:
            raise RuntimeError("a first perception sample must refresh semantic lanes")
        lane, lane_timestamp, mask = self._worker_lane
        perceived = self._perceive_with_lane(frame, lane)
        return _Captured(
            perception=perceived.perception,
            camera=frame.camera,
            lane_timestamp=lane_timestamp,
            segmentation=mask,
            semantic_fresh=refresh_semantic,
            latency_ms=(perf_counter() - started) * 1000.0,
            traffic_lights=perceived.traffic_lights,
        )

    def _reset_modules_if_time_went_back(self, timestamp: float) -> None:
        """Treat backwards simulation time as a reset, as the perception cadence does.

        Webots restarts its clock when a world is reset; the plug-in modules keep
        timers and frame histories that would otherwise compare times across runs.
        """
        if self._last_tick_timestamp is not None and timestamp < self._last_tick_timestamp:
            if self._pending is not None:
                self._pending.result()  # Let the worker finish before any state is reset.
                self._pending = None
            for module in (
                self.controller,
                self.speed_planner,
                self.stop_rule,
                self.lane_map,
                self.ego_motion,
                self.navigator,
                self.map_position,
                self.zebra_crossings,
                self.zebra_rule,
                self.red_light_rule,
                self.overtaker,
                self._lane_tracker,  # Its remembered lane width belongs to the old run.
            ):
                if module is not None:
                    module.reset()
            if self.tracker is not None:
                self.tracker.reset()
            self._captured = None
            self._worker_lane = None
            self.last_zebra = None
            self.last_zebra_directive = None
            self.last_traffic_lights = []
            self.last_red_light_directive = None
            self.last_map_position = None
            self._overtake_starting = False
            if self._pose_history is not None:
                self._pose_history.reset()
        self._last_tick_timestamp = timestamp

    def _update_ego_motion(self, frame: SensorFrame) -> EgoMotion | None:
        """Estimate the motion since the previous tick and keep it for latency compensation."""
        motion = self.ego_motion.update(frame) if self.ego_motion is not None else None
        self.last_ego_motion = motion
        if self._pose_history is not None:
            self._pose_history.add(motion)
        return motion

    def _update_lane_map(self, frame: SensorFrame, motion: EgoMotion | None) -> None:
        """Advance the lane map every tick and feed it fresh lane results."""
        if self.lane_map is None:
            return
        if frame.camera is None or self.last_perception is None:
            raise RuntimeError("the lane map runs only on calibrated, perceived frames")
        self.lane_map.advance(motion)
        if self.semantic_refreshed:
            self.lane_map.observe(self.last_perception.lane, frame.camera)
        self.last_lane_path = self.lane_map.path()

    def followed_route(self) -> LanePathLike | None:
        """The route the controller steers on this tick, as :meth:`process` hands it over.

        Read-only, for displays: the speedometer overlay says the car is turning only when
        this is not ``None``. See :meth:`_followed_route` for when it is.
        """
        return self._followed_route()

    def _followed_route(self) -> LanePathLike | None:
        """The navigator's route, or else the overtaker's, when the controller will steer on
        it this tick.

        ``None`` while neither is under way, and also when the controller does not
        follow the route: its ``step`` takes no ``route``, or it says ``follows_route`` is
        false (a :class:`PIDController` without the vehicle geometry for pure pursuit), or
        the route has fewer than two finite points. The car then keeps to the lane, so the
        route must not judge obstacles either.
        """
        if self.navigator is not None and self.navigator.active:
            route = self.navigator.path()
        elif self.overtaker is not None and self.overtaker.active and not self._overtake_starting:
            route = self.overtaker.path()
        else:
            return None
        if not self._controller_takes_route or not getattr(self.controller, "follows_route", True):
            return None
        finite = [p for p in route.points if math.isfinite(p[0]) and math.isfinite(p[1])]
        if not route.valid or len(finite) < 2 or len(finite) != len(route.points):
            return None
        return route

    def _update_navigator(self, frame: SensorFrame, motion: EgoMotion | None) -> bool:
        """Advance the navigator; clear the lane map when a crossing starts or ends.

        The map's points belong to the road before the intersection. Moved through a turn
        they lie across the new road and would be pursued as if they were its lane.

        The lane is new only when the semantic mask is: between semantic refreshes,
        perception holds the last lane, which must not count again towards a handover,
        as the lane map's observations do not. An asynchronous mask was captured before
        this tick, so the navigator also gets the motion since, to place what it
        measures on the mask where the car is now.

        While the overtaker is under way the navigator waits: one manoeuvre at a time. Out
        in the other lane the lane is lost and the road opens on the right, which it
        would take for an intersection if the car stood.
        """
        if self.navigator is None or self.last_perception is None:
            return False
        if self.overtaker is not None and self.overtaker.active:
            return False
        since = None
        if self.semantic_refreshed and self.async_perception and self._captured is not None:
            captured_s = self._captured.lane_timestamp
            if abs(frame.timestamp - captured_s) > TIME_TOLERANCE_S:
                since = self._motion_to(captured_s, frame.timestamp)
        was_active = self.navigator.active
        self.navigator.update(
            lane=self.last_perception.lane,
            mask=self.last_segmentation,
            motion=motion,
            timestamp=frame.timestamp,
            speed=frame.speed,
            lane_fresh=self.semantic_refreshed,
            camera=frame.camera,
            since_capture=since,
        )
        if was_active != self.navigator.active and self.lane_map is not None:
            self.lane_map.reset()
            self.last_lane_path = self.lane_map.path()
        return bool(getattr(self.navigator, "last_crossing_completed", False))

    def _update_map_position(
        self, motion: EgoMotion | None, *, crossing_completed: bool = False
    ) -> None:
        """Advance planned-route progress after the navigator has run for this tick."""
        if self.map_position is None or self.navigator is None:
            return
        self.last_map_position = self.map_position.update(
            motion,
            crossing_active=self.navigator.active,
            crossing_completed=crossing_completed,
        )

    def _update_overtaker(
        self,
        frame: SensorFrame,
        motion: EgoMotion | None,
        objects: Sequence[TrackedObject],
        lane: LaneResult,
    ) -> None:
        """Advance the overtaker; clear the lane map when a manoeuvre ends.

        It is blocked while a crossing is under way, map-position has latched a mismatch,
        the STOP or zebra rule's last directive acts (it stops the car or caps its speed),
        or a zebra crossing is ahead. The zebra rule acts without a crossing ahead when it
        has lost one it committed to: it then stops the car until the crossing is seen
        again. The map's points belong to the lane the car leaves; observed from the other
        lane they would mix the two.

        A manoeuvre that starts here is only started: the rules have not run on this tick
        yet, so :meth:`_settle_overtake_start` decides after them whether it goes ahead.
        """
        if self.overtaker is None or self.last_perception is None:
            return
        blocked = (
            (self.navigator is not None and self.navigator.active)
            or self.last_zebra is not None
            or _stop_rule_acts(self.last_stop_directive)
            or _stop_rule_acts(self.last_zebra_directive)
            or _stop_rule_acts(self.last_red_light_directive)
            or bool(self.last_map_position and self.last_map_position.mismatch)
        )
        was_active = self.overtaker.active
        self.overtaker.update(
            objects=objects,
            lane=lane,
            mask=self.last_segmentation,
            camera=frame.camera,
            motion=motion,
            timestamp=frame.timestamp,
            speed=frame.speed,
            fresh=self.perception_refreshed,
            blocked=blocked,
            front_bumper_m=self.front_bumper_m,
        )
        if not was_active and self.overtaker.active:
            self._overtake_starting = True
        elif was_active and not self.overtaker.active and self.lane_map is not None:
            self.lane_map.reset()
            self.last_lane_path = self.lane_map.path()

    def _settle_overtake_start(self) -> None:
        """Go ahead with a manoeuvre the overtaker started on this tick, or call it off.

        Called once the STOP and zebra rules have run on this tick and the controller has
        stepped: a rule that acts now calls the manoeuvre off, before the car has moved on
        its path, so the overtaker never starts on the tick a rule first stops the car or
        caps its speed. Otherwise the manoeuvre goes ahead, the lane map is cleared, and
        from the next tick its path is the route.
        """
        if not self._overtake_starting:
            return
        self._overtake_starting = False
        if (
            _stop_rule_acts(self.last_stop_directive)
            or _stop_rule_acts(self.last_zebra_directive)
            or _stop_rule_acts(self.last_red_light_directive)
        ):
            self.overtaker.reset()
        elif self.lane_map is not None:
            self.lane_map.reset()
            self.last_lane_path = self.lane_map.path()

    def _update_zebra_crossings(self, frame: SensorFrame, motion: EgoMotion | None) -> None:
        """Carry the zebra crossing with the motion; measure it again on a fresh mask.

        An asynchronous mask was captured before this tick, so the crossing measured on
        it is moved by the motion since its capture, as the installed lane is.
        """
        if self.zebra_crossings is None:
            return
        self.zebra_crossings.advance(motion)
        if (
            self.semantic_refreshed
            and self.last_segmentation is not None
            and frame.camera is not None
            and self._segmentation_captured_s is not None
        ):
            since = None
            if abs(frame.timestamp - self._segmentation_captured_s) > TIME_TOLERANCE_S:
                since = self._motion_to(self._segmentation_captured_s, frame.timestamp)
            self.zebra_crossings.observe(
                self.last_segmentation, frame.camera, frame.timestamp, since_capture=since
            )
        on_route = self.navigator is not None and self.navigator.active
        self.last_zebra = self.zebra_crossings.crossing(frame.timestamp, on_route=on_route)

    def _plan(
        self, frame: SensorFrame, safety: SafetyState, signs: list[TrafficSign]
    ) -> NavigationDecision:
        """Run all traffic rules, then let the planner arbitrate with obstacle safety."""
        directive = None
        if self.stop_rule is not None:
            directive = self.stop_rule.update(
                signs,
                timestamp_s=frame.timestamp,
                ego_speed_mps=frame.speed,
                safety_level=safety.level,
                perception_fresh=self.perception_refreshed,
                perception_frame_id=self._perception_frame_id,
                camera=frame.camera,
            )
        self.last_stop_directive = directive
        if self.zebra_rule is not None:
            self.last_zebra_directive = self.zebra_rule.update(
                self.last_zebra,
                timestamp_s=frame.timestamp,
                ego_speed_mps=frame.speed,
                safety_level=safety.level,
                front_bumper_m=self.front_bumper_m,
                perception_fresh=self.semantic_refreshed,
            )
            directive = _stricter_directive(directive, self.last_zebra_directive)
        if self.red_light_rule is not None:
            self.last_red_light_directive = self.red_light_rule.update(
                self.last_traffic_lights,
                timestamp_s=frame.timestamp,
                ego_speed_mps=frame.speed,
                safety_level=safety.level,
                perception_fresh=self.perception_refreshed,
                perception_frame_id=self._perception_frame_id,
                camera=frame.camera,
            )
            directive = _stricter_directive(directive, self.last_red_light_directive)
        if directive is None:
            decision = self.speed_planner.plan(
                safety,
                signs,
                perception_fresh=self.perception_refreshed,
                perception_frame_id=self._perception_frame_id,
            )
        else:
            # Arbitration stays with the planner: obstacle safety outranks every rule.
            decision = self.speed_planner.plan(
                safety,
                signs,
                stop_directive=directive,
                perception_fresh=self.perception_refreshed,
                perception_frame_id=self._perception_frame_id,
            )
        if (
            self.last_map_position is not None
            and self.last_map_position.mismatch
            and decision.reason != "safety_stop"
        ):
            return NavigationDecision(
                mode=DrivingMode.STOP,
                target_speed=0.0,
                reason="map_mismatch",
            )
        return decision

    def _should_refresh_perception(self, timestamp: float) -> bool:
        """Refresh immediately at startup/reset, then at the configured cadence."""
        if self.last_perception is None or self._last_perception_timestamp is None:
            return True
        if timestamp < self._last_perception_timestamp:
            return True
        # Within a tolerance: in floating point 0.6 - 0.4 < 0.2, which would otherwise
        # push every other 5 Hz refresh one tick late.
        elapsed = timestamp - self._last_perception_timestamp
        return elapsed >= self.perception_period_s - TIME_TOLERANCE_S

    def _should_refresh_semantic(self, timestamp: float) -> bool:
        """Refresh semantic masks at their own cadence, including after a clock reset."""
        if self._last_semantic_timestamp is None:
            return True
        if timestamp < self._last_semantic_timestamp:
            return True
        elapsed = timestamp - self._last_semantic_timestamp
        return elapsed >= self.semantic_period_s - TIME_TOLERANCE_S

    def _perceive_in_step(self, frame: SensorFrame) -> None:
        """Perceive the frame here, holding the simulation, when the cadence says so."""
        self.perception_refreshed = self._should_refresh_perception(frame.timestamp)
        self.semantic_refreshed = False
        if self.perception_refreshed:
            self.semantic_refreshed = self._should_refresh_semantic(frame.timestamp)
            started = perf_counter()
            perceived = self._perceive(frame, refresh_semantic=self.semantic_refreshed)
            self.last_perception = perceived.perception
            self.last_traffic_lights = perceived.traffic_lights
            self.last_perception_latency_ms = (perf_counter() - started) * 1000.0
            self._last_perception_timestamp = frame.timestamp
            if self.semantic_refreshed:
                self._last_semantic_timestamp = frame.timestamp
                self._segmentation_captured_s = frame.timestamp
        if self.last_perception is None or self._last_perception_timestamp is None:
            raise RuntimeError("perception cache was not populated")
        self._perception_frame_id = frame.frame_id
        self.last_perception_age_s = frame.timestamp - self._last_perception_timestamp

    def _install_async_perception(self, frame: SensorFrame) -> bool:
        """Hand a due frame to the worker and install the previous result.

        Returns:
            Whether a new result was installed on this tick.
        """
        if self._executor is None:
            raise RuntimeError("the pipeline is closed")
        if not self._should_refresh_perception(frame.timestamp):
            return False
        refresh_semantic = self._should_refresh_semantic(frame.timestamp)
        installed = False
        if self._pending is not None:
            # Waits only when the worker is slower than one perception period.
            self._captured = self._pending.result()
            self._pending = None
            installed = True
        job = self._executor.submit(self._perceive_captured, frame, refresh_semantic)
        self._last_perception_timestamp = frame.timestamp
        if refresh_semantic:
            self._last_semantic_timestamp = frame.timestamp
        if self._captured is None:
            # Nothing to drive on yet, at start-up or after a reset: wait for this frame.
            self._captured = job.result()
            installed = True
        else:
            self._pending = job
        return installed

    def _motion_to(self, t_from_s: float, t_to_s: float) -> EgoMotion:
        """Return the motion between two tick times, including none for the same tick."""
        if abs(t_to_s - t_from_s) <= TIME_TOLERANCE_S:
            return EgoMotion(t_from_s, t_from_s, 0.0, 0.0, 0.0, valid=True)
        if self._pose_history is None:
            raise RuntimeError("latency compensation needs the pose history")
        return self._pose_history.motion_between(t_from_s, t_to_s)

    def _perception_now(self, frame: SensorFrame) -> PerceptionResult:
        """Return the installed asynchronous result moved to this tick's time.

        Without known motion since the capture the lane is marked invalid, so the
        controller follows its lane-lost path, and objects and signs keep their
        captured distances; an object with a closing speed is still advanced by it.
        """
        installed = self._install_async_perception(frame)
        captured = self._captured
        if captured is None:
            raise RuntimeError("perception cache was not populated")
        self.perception_refreshed = installed
        self.semantic_refreshed = installed and captured.semantic_fresh
        if installed:
            self.last_perception_latency_ms = captured.latency_ms
            self.last_segmentation = captured.segmentation
            self._segmentation_captured_s = captured.lane_timestamp
        perception = captured.perception
        self._perception_frame_id = perception.frame_id
        self.last_perception_age_s = frame.timestamp - perception.timestamp
        motion = self._motion_to(perception.timestamp, frame.timestamp)
        # ``transport_observations`` operates on frozen dataclasses with ``bbox`` and
        # ``distance_m`` as well as on signs. Keeping this here avoids putting a
        # perception-specific light type into the shared common module.
        self.last_traffic_lights = transport_observations(
            captured.traffic_lights, motion, captured.camera
        )
        lane_motion = (
            motion
            if captured.lane_timestamp == perception.timestamp
            else self._motion_to(captured.lane_timestamp, frame.timestamp)
        )
        return replace(
            perception,
            timestamp=frame.timestamp,
            lane=transport_lane(perception.lane, lane_motion, captured.camera),
            objects=transport_tracked_objects(perception.objects, motion, captured.camera),
            signs=transport_observations(perception.signs, motion, captured.camera),
        )

    def _straight_motion(self, frame: SensorFrame, age_s: float) -> EgoMotion:
        """The ego driving straight at its current speed for ``age_s`` up to this tick."""
        speed = frame.speed if math.isfinite(frame.speed) else 0.0
        return EgoMotion(frame.timestamp - age_s, frame.timestamp, speed * age_s, 0.0, 0.0, True)

    def _safety_inputs(self, frame: SensorFrame) -> tuple[list[TrackedObject], LaneResult]:
        """Return the cached objects and lane, both moved to this tick, for the safety check.

        Asynchronous results are already moved to the tick. A synchronous sample is older:
        each object's distance is shortened by its closing speed over ``last_perception_age_s``,
        or by the ego speed when it has none, to no less than zero. The lane is moved by the
        ego speed over its own age, which exceeds the objects' when ``semantic_period_s`` is
        longer than the perception period. The objects and the lane must be in the same
        frame, or the lane filter looks the lane up at a distance that is not where the lane
        is. The ego is taken to drive straight, as there is no pose history here; that is the
        same assumption the objects are moved under.
        """
        if self.last_perception is None:
            raise RuntimeError("perception cache was not populated")
        objects = self.last_perception.objects
        lane = self.last_perception.lane
        if self.async_perception:
            return objects, lane
        object_age_s = self.last_perception_age_s
        lane_age_s = (
            None
            if self._last_semantic_timestamp is None
            else frame.timestamp - self._last_semantic_timestamp
        )
        moves_objects = object_age_s is not None and object_age_s > TIME_TOLERANCE_S
        moves_lane = lane_age_s is not None and lane_age_s > TIME_TOLERANCE_S
        if (moves_objects or moves_lane) and frame.camera is None:
            raise RuntimeError("advancing cached results needs the frame's camera calibration")
        if moves_objects:
            objects = transport_tracked_objects(
                objects, self._straight_motion(frame, object_age_s), frame.camera
            )
        if moves_lane:
            lane = transport_lane(lane, self._straight_motion(frame, lane_age_s), frame.camera)
        return objects, lane

    def process(self, frame: SensorFrame) -> ControlCommand:
        """Turn one sensor frame into one actuator command.

        This is the single entry point the adapter calls. Ground truth is deliberately
        not a parameter: excluding it from the control path is what makes the
        closed-loop claim meaningful.

        Args:
            frame: The current synchronised sensor sample.

        Returns:
            The command to apply to the vehicle.
        """
        self._reset_modules_if_time_went_back(frame.timestamp)
        self.last_safety_inputs = None
        if frame.camera is None:
            # A missing calibration means a metre-valued lane offset cannot be measured.
            # Do not replace it with image coordinates or a simulator truth value.
            self.last_perception = PerceptionResult(
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                lane=LaneResult(lateral_offset=0.0, heading_error=0.0, valid=False),
            )
            self.last_decision = NavigationDecision(
                mode=DrivingMode.STOP,
                target_speed=0.0,
                reason="missing_camera_calibration",
            )
            self.last_segmentation = None
            self.last_perception_latency_ms = None
            self.last_traffic_lights = []
            self.perception_refreshed = False
            self.semantic_refreshed = False
            return self._safe_stop(frame)

        motion = self._update_ego_motion(frame)
        if self.async_perception:
            self.last_perception = self._perception_now(frame)
        else:
            self._perceive_in_step(frame)

        # Re-assess TTC against the current ego speed on every control tick.  Objects, signs
        # and the lane are the most recent perception sample.  The safety check gets the
        # objects and the lane both moved to the current time (``_safety_inputs``),
        # objects by their closing speed or the ego's motion; the controller still steers
        # on the cached lane when perception is synchronous.  Ground truth is never used to
        # fill the intervening frames.
        objects_now, lane_now = self._safety_inputs(frame)
        signs = self.last_perception.signs
        # The lane map and the navigator move first, so that the safety check and the
        # controller use the same, current route: a crossing that ends on this tick no
        # longer filters obstacles while the controller is already back on the lane.
        self._update_lane_map(frame, motion)
        crossing_completed = self._update_navigator(frame, motion)
        self._update_map_position(motion, crossing_completed=crossing_completed)
        self._update_zebra_crossings(frame, motion)
        self._update_overtaker(frame, motion, objects_now, lane_now)
        # Through an intersection the lane is lost, and the route is the car's path, but
        # only while the controller follows it.
        route = self._followed_route()
        route_points = None if route is None else route.points
        bumper_m = self._bumper_ahead_of_camera(frame.camera)
        self.last_safety_inputs = SafetyInputs(objects_now, lane_now, route_points, bumper_m)
        safety = assess_safety(
            objects_now,
            frame.speed,
            camera=frame.camera,
            lane=lane_now,
            route=route_points,
            bumper_m=bumper_m,
        )
        decision = self._plan(frame, safety, signs)

        self.last_perception = PerceptionResult(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            lane=self.last_perception.lane,
            objects=self.last_perception.objects,
            signs=signs,
            lead=self._nearest_measured_object(self.last_perception.objects),
            safety=safety,
        )
        self.last_decision = decision
        # Each keyword goes only to a controller whose step() takes it: a plug-in may
        # follow a navigator's route without taking a lane map's path, or the reverse.
        guidance = {}
        if self._controller_takes_timestamp:
            guidance["timestamp"] = frame.timestamp
        if self._controller_takes_path:
            guidance["path"] = self.last_lane_path
        if route is not None:
            guidance["route"] = route
        command = self.controller.step(self.last_perception.lane, decision, frame.speed, **guidance)
        self._settle_overtake_start()
        return ControlCommand(
            steering=command.steering,
            throttle=command.throttle,
            brake=command.brake,
            timestamp=frame.timestamp,
        )

"""Shared data structures crossing module boundaries.

These are the contracts every workstream depends on. They are plain dataclasses and
must never contain simulator-specific objects.

Conventions frozen for version 0.1 (see the team master plan, section 7.7):

* Units: distance in metres, speed in metres per second, angles in radians,
  time in seconds. Values posted in km/h are converted at the speed-planner
  boundary and only there.
* Vehicle frame: ISO 8855, ``x`` forward, ``y`` left, ``z`` up. Its origin is the
  vehicle reference point, the centre of the rear axle. That is the origin of the
  Webots ``Car`` PROTO (the rear wheels sit at ``x = 0``, the front wheels at
  ``x = wheelbase``), where the ego GPS is mounted and where the recorded
  ``lane_offset_true`` is measured. It is also the point the kinematic bicycle model
  describes without a slip-angle term, so motion integrated there needs no correction.
* Sensor frames: a sensor measures in its own frame, and a fixed mounting offset moves
  the measurement into the vehicle frame. Lane geometry from the camera is measured
  relative to the camera's ground point, which lies
  :attr:`CameraIntrinsics.forward_offset_m` ahead of the vehicle origin; add that
  offset to ``forward`` before combining lane points with :class:`EgoMotion`.
* Ego-motion: :class:`EgoMotion` moves the vehicle frame between two times. A point
  fixed in the world at ``p`` in the earlier frame is at
  ``R(-dpsi) * (p - (dx, dy))`` in the later one.
* Evaluation origin: lane offsets are scored against ground truth at the vehicle
  origin, never at the camera point. See :meth:`LaneResult.lateral_offset_at_vehicle_origin`.
* ``lateral_offset`` is positive when the ego vehicle is left of the lane centre line.
* ``heading_error`` is positive counter-clockwise, i.e. the ego points left of the lane.
* ``steering`` is positive to the left, so a controller applies
  ``steering ~= -(k_e * lateral_offset + k_h * heading_error)``.
* Image coordinates are ``(x, y)`` with the origin at the top left, ``+x`` right and
  ``+y`` down.
* Bounding boxes are ``(x_min, y_min, x_max, y_max)`` in pixels, everywhere.
* A module that cannot measure something reports ``None`` or ``valid=False``.
  It never fabricates a plausible number.
* Anything reported in metres needs a calibration to get there. A pixel mask alone
  cannot yield a metric offset, so the lane extractors take a
  :class:`CameraIntrinsics` describing both the lens and its height and pitch above
  the road.

Compute device: prefer an accelerator, never require one. Nothing in the assignment
forbids a GPU, and the demonstration machine should use whatever it has. But a marker
clones this repository and runs it on a machine we know nothing about, so any module
that hard-codes ``.cuda()`` breaks the reproducibility requirement outright. Select the
device at runtime and fall back to the CPU::

    def pick_device() -> str:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

Continuous integration is the one place with no accelerator at all, which is why the
mandatory tests avoid inference and the inference tests sit behind the ``inference``
marker.

Distance conventions, which differ by field and must not be mixed:

* ``distance_m`` is **planar depth**: the perpendicular distance from the sensor plane to
  the object, along the camera's viewing axis. This is chosen to match what a Webots
  ``RangeFinder`` returns, which the documentation defines as the distance from the object
  to the plane ``z = 0`` in the range finder's frame. Ground truth extracted from
  ``CameraRecognitionObject.position`` must therefore use the **forward axis component**,
  not the Euclidean norm of the position vector.
* ``ttc_s`` is derived from ``distance_m`` and the closing speed along the same forward
  axis, so the two are consistent by construction.

Mixing the two is a silent and expensive error. Euclidean norm and planar depth agree at
the image centre and diverge towards the edges, so a mismatch shows up as an estimator
that appears to degrade for off-centre objects. The apparent finding is entirely an
artefact of the convention, and it looks plausible enough to survive review.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, IntEnum

import numpy as np

BBox = tuple[float, float, float, float]
"""Bounding box as ``(x_min, y_min, x_max, y_max)`` in pixels."""


class SegmentationClass(IntEnum):  # Per-pixel semantic classes; IntEnum stores integer values.
    """Class indices for a semantic segmentation mask.

    A ``Segmenter`` returns a ``(H, W)`` array of these values. Ground truth recorded
    from Webots arrives as RGB, coloured by each object's ``recognitionColors``, and is
    converted to these indices by
    :func:`avnav.adapters.webots_adapter.decode_segmentation_mask`.

    ``ROAD`` and ``LANE_LINE`` are deliberately separate. Webots labels them separately
    too, so lane markings have their own ground truth rather than being a texture inside
    the road region, which is what makes mask-based lane extraction possible at all.
    """

    BACKGROUND = 0  # label as background. An unrecognized item semantic class.
    ROAD = 1  # label as road. A recognized item semantic class.
    LANE_LINE = 2
    VEHICLE = 3
    PEDESTRIAN = 4
    OBSTACLE = 5


class ObjectClass(Enum):  # Object categories used for bounding boxes and tracking.
    """Object categories the baseline perception pipeline must handle."""

    VEHICLE = "vehicle"
    PEDESTRIAN = "pedestrian"
    OBSTACLE = "obstacle"


class SignClass(Enum):  # Categories assigned to detected traffic-sign bounding boxes.
    """Traffic sign categories recognised by the baseline."""

    SPEED_LIMIT = "speed_limit"
    STOP = "stop"
    YIELD = "yield"  # Give Way
    UNKNOWN = "unknown"


class SafetyLevel(Enum):
    """Discrete safety state driving longitudinal control."""

    CLEAR = "clear"
    SLOW_DOWN = "slow_down"
    STOP = "stop"


class DrivingMode(Enum):
    """Navigation modes. ``AVOID`` is a tier-three stretch goal, not baseline."""

    LANE_FOLLOW = "lane_follow"
    SLOW = "slow"
    STOP = "stop"
    AVOID = "avoid"


@dataclass  # Generates __init__, __repr__, __eq__, and similar methods.
class CameraIntrinsics:  # Lens and mounting parameters used to map pixels to metres.
    """Pinhole camera parameters and its mounting pose above the road.

    Required, not optional, wherever a pixel measurement has to become a metric one.
    ``LaneResult.lateral_offset`` is in metres, and a mask alone cannot produce metres:
    the extractor needs these values to map image pixels onto the ground plane. Both
    lane extractors therefore take a ``CameraIntrinsics`` at construction.

    ``height_m`` and ``pitch_rad`` describe where the camera sits relative to the road
    surface, which is what turns the intrinsics into a flat-ground homography.
    ``forward_offset_m`` places the camera along the vehicle's ``x`` axis. The lane
    extractors measure from the camera's ground point and do not use it; a consumer that
    combines lane points with vehicle motion adds it to move them into the vehicle frame.

    Every field is required. They carried defaults at first, which contradicted the
    contract this docstring states: a caller could satisfy the type while leaving
    ``height_m`` at zero, and a ground-plane mapping from a camera at zero height is
    not merely inaccurate but undefined. The failure would have surfaced as implausible
    lane offsets rather than as an error at the point of the mistake.

    Raises:
        ValueError: If the focal lengths or the mounting height are not positive, or the
            forward offset is not finite.
    """

    fx: float  # Focal length along the image x-axis (columns), in pixels.
    fy: float  # Focal length along the image y-axis (rows), in pixels.
    cx: float  # Straight-ahead centre x-coordinate, in pixels.
    cy: float  # Straight-ahead centre y-coordinate, in pixels.
    height_m: float  # Camera height above the road, in metres.
    pitch_rad: float  # Camera pitch relative to the road, in radians.
    forward_offset_m: float
    # Distance the camera sits ahead of the vehicle origin (rear-axle centre), in metres.

    def __post_init__(self) -> None:
        """Reject a calibration that cannot describe a real camera."""
        # Check values after initialisation so invalid calibrations fail early.
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError(f"focal lengths must be positive, got fx={self.fx}, fy={self.fy}")
        if self.height_m <= 0:
            raise ValueError(
                f"height_m must be positive: a camera on the road surface cannot define "
                f"a ground plane, got {self.height_m}"
            )
        if not math.isfinite(self.forward_offset_m):
            raise ValueError(f"forward_offset_m must be finite, got {self.forward_offset_m}")


@dataclass
class VehicleGeometry:
    """Fixed dimensions of the ego vehicle that a motion model needs.

    Supplied by the adapter, like :class:`CameraIntrinsics`, so the core never hard-codes
    one simulator's car. The kinematic bicycle model turns a measured speed ``v`` and
    steering angle ``delta`` into a yaw rate ``v * tan(delta) / wheelbase_m`` about the
    vehicle origin (Week 8).

    Raises:
        ValueError: If the wheelbase is not finite and positive.
    """

    wheelbase_m: float  # Distance from the rear axle to the front axle, in metres.

    def __post_init__(self) -> None:
        """Reject a wheelbase no vehicle can have."""
        if not math.isfinite(self.wheelbase_m) or self.wheelbase_m <= 0:
            raise ValueError(f"wheelbase_m must be finite and positive, got {self.wheelbase_m}")


@dataclass(frozen=True)
class GpsFix:
    """One position fix from a satellite receiver, as a real one reports it.

    A sensor reading, like the gyro's yaw rate: it carries the receiver's noise, and the
    producer states that noise as ``std_m``. Week 7 (slide 13): a fix comes at 1 to 10 Hz,
    is good to metres and gives no heading, so it is a coarse global reference for where
    the car is, never an input to steering. Fuse it with odometry (slide 18; Lab 8
    Optional B) rather than using it alone.

    Raises:
        ValueError: If a coordinate or the time is not finite, or ``std_m`` is not finite
            and positive.
    """

    x_m: float  # East, in the world frame of the producer's maps, metres.
    y_m: float  # North, in the same frame, metres.
    timestamp: float  # When the fix was taken, seconds, on the SensorFrame clock.
    std_m: float  # The producer's stated 1-sigma error per axis, metres.

    def __post_init__(self) -> None:
        for name in ("x_m", "y_m", "timestamp"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite, got {getattr(self, name)}")
        if not math.isfinite(self.std_m) or self.std_m <= 0.0:
            raise ValueError(f"std_m must be finite and positive, got {self.std_m}")


@dataclass
class SensorFrame:  # A single frame of sensor data.
    """One synchronised sensor sample, produced by the adapter and consumed by the core.

    This is the only way simulator data enters the core. ``depth`` is ``None`` only
    when the producer has no range finder; a consumer that needs metric distances from
    such a frame must then use ``camera`` (monocular geometry) and treat the estimate
    accordingly. The Webots adapter always provides depth aligned to the camera, so the
    frames it produces never exercise that fallback.
    """

    frame_id: int  # Sequential frame number.
    timestamp: float  # Capture time in seconds.
    rgb: np.ndarray  # RGB image, shape (H, W, 3), dtype uint8.
    speed: float  # Speed of the vehicle origin (rear-axle centre) along its heading, m/s.
    depth: np.ndarray | None = None
    # Depth image aligned with the RGB image; depth[y, x] gives the forward-axis
    # planar depth of the surface seen at rgb[y, x], in metres. None if unavailable.
    camera: CameraIntrinsics | None = None
    # Camera calibration for converting image pixels into ground-plane distances in metres.
    steering_rad: float | None = None
    # Measured steering angle of the bicycle model's single front wheel, in radians,
    # positive to the left. None if the producer cannot measure it, never 0.0 in its place.
    vehicle: VehicleGeometry | None = None
    # Vehicle dimensions for motion models; None if the producer does not supply them.
    yaw_rate_rps: float | None = None
    # Yaw rate measured by the vehicle's gyro, in rad/s, positive turning left
    # (counter-clockwise seen from above). A sensor reading, so it carries the sensor's
    # offset and noise. None if there is no gyro, never 0.0 in its place.
    gps: GpsFix | None = None
    # A noisy position fix, on the ticks one arrives; None between fixes and without a
    # receiver. For where the car is on a map, never for steering (see GpsFix).


@dataclass(frozen=True)
class EgoMotion:
    """Planar rigid motion of the vehicle frame between two times.

    ``dx_m`` and ``dy_m`` locate the vehicle origin (rear-axle centre) at ``t_to_s`` in
    the vehicle frame it had at ``t_from_s``: ISO 8855, ``x`` forward and ``y`` left.
    ``dpsi_rad`` is the heading change over the same interval, positive to the left
    (counter-clockwise) and within ``[-pi, pi]``.

    A point fixed in the world at ``p`` in the earlier frame is at
    ``R(-dpsi) * (p - (dx, dy))`` in the later one. :meth:`transform_point` applies
    exactly that, so consumers do not re-derive the signs. The point must already be in
    the vehicle frame: transporting a camera-relative lane point with this motion is
    wrong by the camera's lever arm on every heading change. Add
    :attr:`CameraIntrinsics.forward_offset_m` first.

    An estimate that cannot be trusted is built with :meth:`unavailable`: ``valid`` is
    false, ``reason`` says why, and every displacement is NaN, so a consumer that ignores
    ``valid`` meets NaN rather than a plausible-looking standstill.

    Raises:
        ValueError: If a time is not finite or ``t_to_s`` precedes ``t_from_s``; if a
            valid motion has a non-finite displacement or a heading change outside
            ``[-pi, pi]``; or if an invalid motion has no reason or a numeric displacement.
    """

    t_from_s: float  # Start of the interval, in seconds of simulation time.
    t_to_s: float  # End of the interval, in seconds of simulation time.
    dx_m: float  # Forward displacement of the vehicle origin, in metres.
    dy_m: float  # Leftward displacement of the vehicle origin, in metres.
    dpsi_rad: float  # Heading change, in radians; positive turns left.
    valid: bool  # True when the estimate may be used; False when it must not.
    reason: str = ""  # Why the estimate is invalid; empty when valid.

    def __post_init__(self) -> None:
        """Reject a motion that is not internally consistent."""
        if not (math.isfinite(self.t_from_s) and math.isfinite(self.t_to_s)):
            raise ValueError("t_from_s and t_to_s must be finite")
        if self.t_to_s < self.t_from_s:
            raise ValueError(f"t_to_s ({self.t_to_s}) precedes t_from_s ({self.t_from_s})")
        displacement = (self.dx_m, self.dy_m, self.dpsi_rad)
        if self.valid:
            if not all(math.isfinite(value) for value in displacement):
                raise ValueError("a valid EgoMotion needs finite dx_m, dy_m and dpsi_rad")
            if abs(self.dpsi_rad) > math.pi:
                raise ValueError(f"dpsi_rad must lie within [-pi, pi], got {self.dpsi_rad}")
        else:
            if not self.reason:
                raise ValueError("an invalid EgoMotion must say why in reason")
            if not all(math.isnan(value) for value in displacement):
                raise ValueError(
                    "an invalid EgoMotion carries NaN displacements; use unavailable()"
                )

    @classmethod
    def unavailable(cls, t_from_s: float, t_to_s: float, reason: str) -> EgoMotion:
        """Return an invalid motion whose displacements are NaN.

        Args:
            t_from_s: Start of the interval, in seconds.
            t_to_s: End of the interval, in seconds.
            reason: Why no trustworthy estimate exists, for logs and the Q&A.

        Returns:
            A motion with ``valid=False`` that cannot be mistaken for a standstill.
        """
        nan = float("nan")
        return cls(t_from_s, t_to_s, nan, nan, nan, valid=False, reason=reason)

    def transform_point(self, forward_m: float, left_m: float) -> tuple[float, float]:
        """Move a world-fixed point from the earlier vehicle frame into the later one.

        Args:
            forward_m: The point's ``x`` in the vehicle frame at ``t_from_s``, in metres.
            left_m: The point's ``y`` in the vehicle frame at ``t_from_s``, in metres.

        Returns:
            ``(forward_m, left_m)`` of the same point in the vehicle frame at ``t_to_s``.
            Both are NaN when the motion is invalid.
        """
        shifted_forward = forward_m - self.dx_m
        shifted_left = left_m - self.dy_m
        cosine = math.cos(self.dpsi_rad)
        sine = math.sin(self.dpsi_rad)
        return (
            cosine * shifted_forward + sine * shifted_left,
            -sine * shifted_forward + cosine * shifted_left,
        )


@dataclass
class GroundTruthSample:
    """Simulator ground truth, for evaluation only.

    Produced by the adapter and consumed by :mod:`avnav.core.evaluation`. It must never
    be passed into :func:`avnav.core.pipeline.process`, because excluding it from the
    control path is what makes the closed-loop claim meaningful.
    """

    frame_id: int
    pose: tuple[float, float, float] | None = None
    # True ego position in Webots world coordinates: (x, y, z), in metres.
    lane_offset_true: float | None = None
    # True horizontal offset from the ego-lane centre, in metres; positive means left.
    object_ranges: dict[int, float] = field(default_factory=dict)
    # Simulator object ID -> its true forward-axis depth in metres.


@dataclass
class LaneResult:
    """Road geometry produced by lane extraction.

    ``valid`` is load bearing: it drives the degraded mode described in the master plan,
    so an extractor that is unsure must say so rather than emit a guess.

    The lane extractors measure from the camera's ground point, the road point directly
    below the camera, with vehicle (ISO 8855) axes. ``lateral_offset`` and
    ``heading_error`` are evaluated there, and ``centreline`` is expressed there. Two
    consumers move them to the vehicle origin (rear-axle centre), each at one place:

    * Fusion across frames: whatever combines lane points with :class:`EgoMotion` (the
      local lane map) adds :attr:`CameraIntrinsics.forward_offset_m` to each centreline
      ``forward`` value when it receives the observation, before any transport.
    * Evaluation: lane offsets are scored at the vehicle origin, where the recorded
      ``lane_offset_true`` is measured. :meth:`lateral_offset_at_vehicle_origin` moves
      ``lateral_offset`` there.
    """

    lateral_offset: float
    # lateral means horizontal offset from the lane centre, in metres; positive means left
    heading_error: float
    # Difference between ego heading and lane direction, in radians.
    # Positive means the ego vehicle points to the left of the lane direction.
    centreline: list[tuple[float, float]] = field(default_factory=list)
    # Sampled lane-centre points as (forward_m, left_m) from the camera's ground point.
    drivable_mask: np.ndarray | None = None
    # True for road or lane-line pixels; None if no mask is available.
    confidence: float = 0.0
    # Unitless reliability score for this lane estimate; higher means more support.
    valid: bool = False
    # True when the extractor produced a usable geometric estimate.
    # False means the numeric fields are placeholders, not a measured centred lane.

    def lateral_offset_at_vehicle_origin(self, camera: CameraIntrinsics) -> float:
        """Return the lateral offset at the vehicle origin instead of the camera point.

        The reported lane line is followed back along ``heading_error`` by the camera's
        forward offset ``d``: ``lateral_offset - d * tan(heading_error)``. Lane curvature
        is not reported, so on a bend of radius ``R`` the result keeps an error of about
        ``d**2 / (2 * R)``; that is 0.07 m for our 1.72 m offset on the 20 m avnav bend,
        against up to 0.33 m when the camera-point offset is compared directly.

        Args:
            camera: The calibration the lane was measured with.

        Returns:
            Metres from the lane centre at the rear-axle centre, positive to the left.

        Raises:
            ValueError: If the lane is not valid, so it has no measured offset to move.
        """
        if not self.valid:
            raise ValueError("an invalid LaneResult has no measured offset to move")
        return self.lateral_offset - camera.forward_offset_m * math.tan(self.heading_error)


@dataclass
class TrackedObject:
    """A detected object with a stable identity across frames."""

    track_id: int
    # Project-assigned short-term tracking ID.
    # It is not a Webots object ID and may be lost after a missed detection.
    cls: ObjectClass  # VEHICLE, PEDESTRIAN, or OBSTACLE.
    bbox: BBox  # (x_min, y_min, x_max, y_max), in image pixels.
    score: float  # Detector or fallback score; not always a probability.
    distance_m: float | None = None  # Forward-axis planar depth, in metres; None if unavailable.
    ttc_s: float | None = None  # Time to collision, in seconds; None if unavailable.
    age: int = 0  # Consecutive matched frames; 0 new or coasting through a miss.
    closing_speed_mps: float | None = None  # Positive when the gap shrinks; None if unknown.
    hits: int = 0  # Total matched frames, counting the one that created the track.
    # Frames since this track was last matched to a detection; 0 when this frame's box and
    # distance were measured, >0 when they are Kalman predictions.
    time_since_update: int = 0


@dataclass
class TrafficSign:
    """A traffic sign detected in the current frame."""

    cls: SignClass  # Sign category: SPEED_LIMIT, STOP, YIELD, or UNKNOWN.
    bbox: BBox  # (x_min, y_min, x_max, y_max), in image pixels.
    score: float  # Recognition confidence or rule-based detection score.
    value: float | None = None  # Optional configured speed-limit value in km/h.
    # The baseline does not read this value from sign pixels.
    distance_m: float | None = None  # Planar depth to the sign, in metres; None if unavailable.


@dataclass(frozen=True)
class ZebraCrossing:
    """A zebra crossing ahead of the car, for the give-way rule (#32).

    Distances are planar, along the car's heading (``x`` of the vehicle frame), from the
    vehicle origin (rear-axle centre): the frame the route and the lane map use, and the
    one :class:`EgoMotion` moves. The rule converts them to its own reference, for example
    by subtracting the front bumper's distance ahead of the rear axle, or
    :attr:`CameraIntrinsics.forward_offset_m` for the camera.

    The camera sees no ground nearer than about 8 m ahead of the rear axle. Once an edge
    is in that blind zone it is carried with ego-motion, and the crossing keeps its
    identity: the far part still in view updates it rather than starting a new one.
    Without valid ego-motion the crossing is dropped, never held at a stale distance.

    Raises:
        ValueError: If a distance or ``age_s`` is not finite, ``far_m`` is less than
            ``near_m``, or ``age_s`` is negative.
    """

    near_m: float  # Near edge, metres ahead of the rear axle; negative once the axle is past it.
    far_m: float  # Far edge, same reference; at least near_m.
    # False when the near edge has never been in view (first seen inside the blind zone):
    # near_m is then where the visible stripes began, an upper bound.
    near_seen: bool
    # False while the far edge lies beyond the measured range: far_m is a lower bound.
    far_seen: bool
    measured: bool  # True when this tick's mask measured it; False when only moved.
    age_s: float  # Seconds since a mask last measured it.
    # Whether the navigator is driving a route through an intersection on this tick. The
    # current context, not latched when first seen: the rule latches stop or crawl itself.
    on_route: bool

    def __post_init__(self) -> None:
        """Reject a crossing that is not internally consistent."""
        if not all(math.isfinite(value) for value in (self.near_m, self.far_m, self.age_s)):
            raise ValueError("near_m, far_m and age_s must be finite")
        if self.far_m < self.near_m:
            raise ValueError(f"far_m ({self.far_m}) is less than near_m ({self.near_m})")
        if self.age_s < 0.0:
            raise ValueError(f"age_s must not be negative, got {self.age_s}")


@dataclass
class SafetyState:
    """Safety assessment derived from the nearest relevant object ahead."""

    level: SafetyLevel = SafetyLevel.CLEAR  # CLEAR, SLOW_DOWN, or STOP.
    trigger_id: int | None = None  # Triggering track ID; None if no trigger.
    trigger_distance: float | None = None  # Trigger planar depth; None if no trigger.


@dataclass
class PerceptionResult:
    """Perception outputs inferred from one sensor frame."""

    frame_id: int  # Source sensor frame ID.
    timestamp: float  # Capture time, in seconds.
    lane: LaneResult  # Estimated lane geometry.
    objects: list[TrackedObject] = field(default_factory=list)  # Current tracked objects.
    # Signs in this frame; no tracking.
    signs: list[TrafficSign] = field(default_factory=list)
    lead: TrackedObject | None = None  # Nearest relevant object ahead.
    # Safety level based on the selected lead object.
    safety: SafetyState = field(default_factory=SafetyState)


@dataclass
class NavigationDecision:
    """Driving target selected by the navigation planner."""

    mode: DrivingMode  # Desired driving behaviour: LANE_FOLLOW, SLOW, STOP, or AVOID.
    target_speed: float  # Target ego-vehicle speed in metres per second.
    reason: str  # Human-readable reason for the selected target, for example "ttc=1.6s".
    # Used to explain the decision in logs and the demonstration Q&A.


@dataclass
class ControlCommand:
    """Vehicle control command produced for one control step."""

    steering: float  # Steering command; positive turns the ego vehicle left.
    throttle: float  # Accelerator command requested by the speed controller.
    brake: float  # Brake command requested by the safety or speed controller.
    timestamp: float = 0.0  # Time when this command was produced, in seconds.

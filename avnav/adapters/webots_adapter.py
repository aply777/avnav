"""Webots adapter. Workstream E.

The only module permitted to import the Webots controller library. It owns the main
loop, converts Webots devices into :class:`~avnav.core.common.SensorFrame` objects,
applies :class:`~avnav.core.common.ControlCommand` objects back to the vehicle, and
reads ground truth for the evaluation sink only.

Three constraints on any implementation here. Each is cheap to honour and expensive to
discover having broken.

**The** ``controller`` **import stays inside** :meth:`WebotsAdapter.connect`. Moving it to
module scope makes this file unimportable wherever Webots is absent, which is every CI
run, and takes the whole test suite down with it. A failing pipeline at submission is
assessed as *Needs Improvement* on its own. The deferral is also what lets the pure
conversion helpers below be tested at all.

**Ground truth never reaches the core.** GPS, the inertial unit and recognition are
simulator state.
Read them here by all means, but route them to the evaluation sink; ``process(frame)``
takes a :class:`~avnav.core.common.SensorFrame` and nothing else. A vehicle that still
drives its route with the camera occluded is not a perception system, and the plan calls
for demonstrating exactly that live. The gyro and the GPS are the two exceptions, and
only as the sensors a real car carries. The yaw rate reaches the core with an offset and
noise added here (see :data:`GYRO_BIAS_RPS`), never as Webots' exact angular velocity.
The position reaches it only with a receiver (``gps=``), as the noisy, rate-limited fix of
:class:`~avnav.adapters.gps_receiver.NoisyGpsReceiver`, for where the car is on the road
map (#62, sections 0 and 1a); the noise-free reading stays evaluation only.

**The adapter enables its own devices.** The Webots robot window offers to enable them
for you, which is convenient while exploring and disastrous afterwards: a controller that
only works with that switch on will produce a black frame on another machine, run
headless, or during the demonstration, and the error will point nowhere useful.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from avnav.adapters.gps_receiver import NoisyGpsReceiver
from avnav.adapters.webots_hud import (
    HUD_DEVICE_NAME,
    HudNumbers,
    HudReading,
    draw_hud,
    prepare_hud,
)
from avnav.adapters.webots_minimap import (
    MINIMAP_DEVICE_NAME,
    PreparedMinimap,
    draw_minimap,
    prepare_minimap,
)
from avnav.core.common import (
    CameraIntrinsics,
    ControlCommand,
    GpsFix,
    SegmentationClass,
    SensorFrame,
    VehicleGeometry,
)

# Webots camera calibration. Keep it next to device setup so the world and
# adapter share one source of truth. tests/test_worlds.py checks these values.

WEBOTS_EGO_Z_M = 0.40  #: Vehicle reference-point height in project worlds, m.

WEBOTS_SENSOR_SLOT_TOP_Z_M = 1.45  #: sensorsSlotTop height above vehicle origin, m.

#: sensorsSlotTop distance ahead of the vehicle origin (rear-axle centre) in the BmwX5
#: PROTO, m.
WEBOTS_SENSOR_SLOT_TOP_X_M = 1.0

WEBOTS_CAMERA_LOCAL_Z_M = -0.05  #: Camera offset inside sensorsSlotTop, m.

WEBOTS_CAMERA_LOCAL_X_M = 0.72  #: Camera forward offset inside sensorsSlotTop, m.

#: Computed camera position ahead of the vehicle origin (rear-axle centre), m.
WEBOTS_CAMERA_FORWARD_M = WEBOTS_SENSOR_SLOT_TOP_X_M + WEBOTS_CAMERA_LOCAL_X_M

WEBOTS_ROAD_SURFACE_Z_M = 0.02  #: Road-surface height in project worlds, m.

#: Computed camera height above the road surface, m.
WEBOTS_CAMERA_HEIGHT_M = (
    WEBOTS_EGO_Z_M + WEBOTS_SENSOR_SLOT_TOP_Z_M + WEBOTS_CAMERA_LOCAL_Z_M - WEBOTS_ROAD_SURFACE_Z_M
)

WEBOTS_CAMERA_PITCH_RAD = 0.0  #: Camera pitch relative to the road, rad; positive looks down.

WEBOTS_CAMERA_HORIZONTAL_FOV_RAD = 1.0  #: Shared horizontal field of view, rad.

WEBOTS_CAMERA_WIDTH_PX = 640  #: Camera image width, pixels.

WEBOTS_CAMERA_HEIGHT_PX = 320  #: Camera image height, pixels.

# Vehicle geometry for the controller, which is built before the adapter connects. A
# Webots Car's origin is the centre of its rear axle; the camera's distance ahead of it is
# WEBOTS_CAMERA_FORWARD_M above.

WEBOTS_WHEELBASE_M = 2.995  #: BmwX5 ``wheelbase`` (R2025a PROTO), m.

#: Front of the BmwX5 PROTO's bounding box ahead of the rear axle (its front box is 2 m
#: long, centred 2.6775 m ahead), m.
WEBOTS_FRONT_BUMPER_M = 3.68


def webots_camera_intrinsics(
    width: int = WEBOTS_CAMERA_WIDTH_PX,
    height: int = WEBOTS_CAMERA_HEIGHT_PX,
) -> CameraIntrinsics:
    """Return the documented calibration for the project Webots camera.

    The worlds define a horizontal field of view and square pixels, so both focal
    lengths are derived from the image width.  Keeping the mounting pose here makes
    the adapter the single source of truth for every metric perception consumer.

    Args:
        width: Camera image width in pixels.
        height: Camera image height in pixels.

    Raises:
        ValueError: If either image dimension is not positive.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"camera dimensions must be positive, got {width}x{height}")

    focal = (width / 2.0) / math.tan(WEBOTS_CAMERA_HORIZONTAL_FOV_RAD / 2.0)
    return CameraIntrinsics(
        fx=focal,
        fy=focal,
        cx=width / 2.0,
        cy=height / 2.0,
        height_m=WEBOTS_CAMERA_HEIGHT_M,
        pitch_rad=WEBOTS_CAMERA_PITCH_RAD,
        forward_offset_m=WEBOTS_CAMERA_FORWARD_M,
    )


# Webots Driver follows a target cruising speed, not raw throttle.
# These are demo-tuning values, not measured vehicle physics.
# MPS for metres per second
# MPS2 = m/s²  = metres per second squared

FULL_THROTTLE_ACCELERATION_MPS2 = 2.0  #: Full throttle raises target speed by 2 m/s².

FULL_BRAKE_DECELERATION_MPS2 = 6.0  #: Full brake lowers target speed by 6 m/s².

MAX_TARGET_SPEED_MPS = 15.0  #: Maximum target speed, 15 m/s = 54 km/h.

# Core steering is left-positive in [-1, 1]; Webots steering is right-positive in radians.
# Hence we need mapping and sign flip.
MAX_STEERING_ANGLE_RAD = 0.5  #: Full steering command maps to 0.5 rad.

# The worlds' Gyro nodes have no lookupTable, so Webots returns the body's exact angular
# velocity. A real yaw-rate sensor reads a small rate when the car is not turning and adds
# noise to every reading, so the adapter adds both before the core sees the value. These
# are assumed values, not a datasheet's; tools/validate_ego_motion.py takes
# --gyro-bias-rps and --gyro-noise-std-rps to show how the estimate depends on them.

GYRO_BIAS_RPS = 0.01  #: Constant offset added to every yaw-rate reading, rad/s (0.57 deg/s).

GYRO_NOISE_STD_RPS = 0.005  #: Standard deviation of the white noise per reading, rad/s.

GYRO_YAW_AXIS = 2  #: Index of the vehicle's vertical (z) axis in ``Gyro.getValues()``.

# Webots recognition colours, stored as observed 8-bit RGB values.
# Keep this mapping consistent with recognitionColors in the worlds and PROTOs.

# Webots ground truth only; live perception predicts classes from ordinary RGB frames.
# These RGB values come from simulator recognitionColors, not from a vision model.
SEGMENTATION_PALETTE: dict[tuple[int, int, int], SegmentationClass] = {
    (51, 51, 51): SegmentationClass.ROAD,  # Road: [0.2, 0.2, 0.2].
    (255, 255, 255): SegmentationClass.LANE_LINE,  # Lane line: [1, 1, 1].
    (153, 25, 25): SegmentationClass.VEHICLE,  # Vehicle colour in project worlds.
    (64, 140, 51): SegmentationClass.PEDESTRIAN,  # Pedestrian shirt colour.
    (240, 138, 28): SegmentationClass.OBSTACLE,  # Traffic-cone colour.
}

"""Webots recognition colours, as 8-bit RGB, mapped onto our class indices.

Webots paints its segmentation image using each object's ``recognitionColors``. Those
values are properties of the PROTOs and of our world file, not of the core library, so
the lookup table lives here in the adapter rather than under ``core/``.

Where each entry comes from:

===============  ==================  ==================================================
Class            recognitionColors   Source
===============  ==================  ==================================================
``ROAD``         0.2 0.2 0.2         ``Road.proto``, so the drivable area is free
``LANE_LINE``    1 1 1               ``Road.proto`` road-line children, labelled apart
``VEHICLE``      0.6 0.1 0.1         the lead car's ``color`` in our world
``PEDESTRIAN``   0.25 0.55 0.2       ``Pedestrian`` default ``shirtColor``
``OBSTACLE``     0.94 0.54 0.11      ``TrafficCone.proto``
===============  ==================  ==================================================

Lane markings having their own label is the load-bearing fact here: it is what lets a
mask-based lane extractor exist at all, rather than having to find markings inside an
undifferentiated road region.

Change a colour in the world file and this table must change with it. The mapping is
checked against the world in the test suite.
"""


def steering_to_webots(steering: float) -> float:
    """Convert core steering to a Webots steering angle."""
    # Clamp to [-1, 1], reverse left/right direction, then scale to radians.
    return -float(max(-1.0, min(1.0, steering))) * MAX_STEERING_ANGLE_RAD


def steering_from_webots(webots_angle_rad: float) -> float | None:
    """Convert the angle the Webots driver applies into core convention.

    Webots steers positive to the right; the core's vehicle frame is positive to the
    left, so the sign flips here, as it does in :func:`steering_to_webots`. The result
    is the bicycle model's single front-wheel angle in radians. ``None`` stands for an
    unusable reading, never ``0.0``.
    """
    angle = float(webots_angle_rad)
    return -angle if math.isfinite(angle) else None


def next_target_speed(
    target_speed: float,
    throttle: float,
    brake: float,
    dt: float,  # delta time. How many seconds did this simulation take
) -> float:
    """Update the Webots cruise-speed target for one simulation step."""
    # Limit throttle and brake commands to the legal range [0, 1].
    throttle = float(max(0.0, min(1.0, throttle)))
    brake = float(max(0.0, min(1.0, brake)))

    # Convert pedal requests into a change in target speed over dt seconds.
    # MPS = metres per second
    # MPS2 = m/s²  = metres per second squared
    speed = float(target_speed)
    speed += throttle * FULL_THROTTLE_ACCELERATION_MPS2 * dt
    speed -= brake * FULL_BRAKE_DECELERATION_MPS2 * dt

    # A cruising target cannot be negative or exceed the demo speed limit.
    return float(max(0.0, min(MAX_TARGET_SPEED_MPS, speed)))


def decode_camera_image(buffer: bytes, width: int, height: int) -> np.ndarray:
    """Convert Webots BGRA camera bytes to an RGB image."""
    # Each pixel contains four 8-bit channels: blue, green, red, and alpha.
    expected = width * height * 4

    # Reject incomplete or wrongly sized image data before reshaping it.
    if len(buffer) != expected:
        raise ValueError(
            f"camera buffer is {len(buffer)} bytes, expected {expected} "
            f"for a {width}x{height} BGRA image"
        )

    # Reshape the flat byte buffer into an image: (row, column, BGRA channel).
    bgra = np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, 4)

    # Keep red, green, and blue in RGB order; discard the alpha channel.
    # BGRA: [blue (index 0), green (index 1), red (index 2), alpha (index 3)] becomes
    # RGB: [red, green, blue]. OpenCV does this in 0.01 ms at 640x320, where NumPy's
    # channel indexing took 0.65 ms of every 10 ms timestep. The result is a new array.
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)
    # (height, width, 3)


def decode_range_image(buffer: object, width: int, height: int) -> np.ndarray:
    """Convert Webots range samples into a planar-depth image.

    The result is always a copy, so ``buffer`` may be a view of Webots' own sample
    array, which the next simulation step overwrites.
    """
    # Accept any float sequence and store depths consistently as float32.
    array = np.asarray(buffer, dtype=np.float32)

    # One depth value is required for every image pixel.
    if array.size != width * height:
        raise ValueError(
            f"range buffer has {array.size} samples, expected {width * height} "
            f"for a {width}x{height} depth image"
        )

    # given a depth value for every pixel in (height, width)
    depth = array.reshape(height, width).copy()

    # Mark invalid or out-of-range samples as unavailable.
    depth[~np.isfinite(depth)] = np.nan
    return depth


def decode_segmentation_mask(
    buffer: bytes,
    width: int,
    height: int,
    tolerance: int = 12,
) -> np.ndarray:
    """Decode Webots ground-truth segmentation colours into class indices."""
    # Decode getRecognitionSegmentationImage(), not the ordinary live Camera.getImage().
    rgb = decode_camera_image(buffer, width, height).astype(np.int16)

    # Unknown colours remain BACKGROUND unless a palette colour matches.
    mask = np.full((height, width), SegmentationClass.BACKGROUND, dtype=np.uint8)

    # Track the closest valid palette colour for every pixel.
    best = np.full((height, width), tolerance + 1, dtype=np.int16)

    for colour, cls in SEGMENTATION_PALETTE.items():
        # Use the largest difference among the R, G, and B channels.
        distance = np.abs(rgb - np.array(colour, dtype=np.int16)).max(axis=2)

        # Replace a pixel only when this palette colour is closer.
        closer = distance < best
        mask[closer] = cls
        best[closer] = distance[closer]

    return mask


class WebotsAdapter:
    """Bridge between Webots devices and the simulator-independent core."""

    def __init__(
        self,
        camera_name: str = "camera",
        range_name: str = "range-finder",
        gyro_name: str = "gyro",
        *,
        gyro_bias_rps: float = GYRO_BIAS_RPS,
        gyro_noise_std_rps: float = GYRO_NOISE_STD_RPS,
        seed: int | None = 0,
        gps: NoisyGpsReceiver | None = None,
    ) -> None:
        """Store device names and the gyro's noise model, and initialise adapter state.

        Args:
            camera_name: Camera name defined in the Webots world.
            range_name: RangeFinder name defined in the Webots world.
            gyro_name: Gyro name defined in the Webots world.
            gyro_bias_rps: Constant offset added to every yaw-rate reading.
            gyro_noise_std_rps: Standard deviation of the white noise on each reading.
            seed: Seed for the gyro noise, so a run can be repeated; ``None`` draws one.
            gps: Hands the core a noisy fix from the ego GPS through this receiver
                model; ``None``, the default, gives the core no GPS at all.

        Raises:
            ValueError: If the offset is not finite or the noise is negative or not finite.
        """
        if not math.isfinite(gyro_bias_rps):
            raise ValueError(f"gyro_bias_rps must be finite, got {gyro_bias_rps}")
        if not math.isfinite(gyro_noise_std_rps) or gyro_noise_std_rps < 0.0:
            raise ValueError(
                f"gyro_noise_std_rps must be finite and non-negative, got {gyro_noise_std_rps}"
            )
        self.camera_name = camera_name  # Camera name defined in the Webots world.
        self.range_name = range_name  # RangeFinder name defined in the Webots world.
        self.gyro_name = gyro_name  # Gyro name defined in the Webots world.
        self.gyro_bias_rps = gyro_bias_rps
        self.gyro_noise_std_rps = gyro_noise_std_rps
        self._rng = np.random.default_rng(seed)  # Gyro noise source.

        self._robot = None  # Webots Car (a Driver) object, set by connect().
        self._vehicle: VehicleGeometry | None = None  # Wheelbase, read in connect().
        self._rear_wheel_radius_m: float | None = None  # For the speed; read in connect().
        self._camera = None  # Webots Camera device, set by connect().
        self._range = None  # Webots RangeFinder device, set by connect().
        self._gyro = None  # Webots Gyro device, set by connect() when the robot has one.
        self._gps = None  # Ego GPS, enabled only by enable_ground_truth().
        self.gps_receiver = gps  # The noise model between the ego GPS and the core.
        self._gps_sensor = None  # The same GPS, read through gps_receiver; set by connect().
        self._hud = None  # Speedometer Display, set by connect() when the world has one.
        self._hud_numbers: HudNumbers | None = None  # Its number images, made by the 1st draw.
        self._minimap_display = None  # The minimap Display, looked up on the first draw.
        self._minimap: PreparedMinimap | None = None  # Its background, made then too.
        self._minimap_missing = False  # The world mounts no minimap: never ask again.
        self._inertial_unit = None  # Ego InertialUnit, enabled only by enable_ground_truth().

        self._timestep = 0  # Webots simulation step duration, set by connect().
        self._frame_id = 0  # Sequential ID for SensorFrame objects.
        self._target_speed = 0.0  # Internal cruising-speed target, in m/s.
        self._speed_measured = False  # Whether any finite wheel speed has been read yet.
        self.last_speed_source: str | None = None  # Where the last speed came from.

    def connect(self) -> None:
        """Connect to Webots and enable the camera, range finder and gyro."""

        """Initialise the Webots devices.

        The adapter enables every device itself. Do not rely on the robot window's
        ``Override controller`` switch to enable them: a controller that works only with
        that switch on will fail on another machine, as an extern controller, and during
        the live demonstration.

        Import ``controller`` or ``vehicle`` inside this method, never at module scope.
        Continuous integration has no Webots, and a top-level import takes the entire
        test suite down with it.

        Raises:
            RuntimeError: If ``WEBOTS_HOME`` is not set, if no device named
                ``camera_name`` or ``range_name`` exists on the robot, or if the
                camera and range finder do not share width and height. Aligned depth
                decoding needs pixel-identical sensors; a RangeFinder with other
                dimensions is refused rather than silently misread.
        """

        # Import Webots only when connecting, so CI can import this file without Webots.
        import os

        if "WEBOTS_HOME" not in os.environ:
            raise RuntimeError(
                "WEBOTS_HOME is not set. Point it at the Webots installation folder, "
                "or launch this controller through the webots-controller launcher."
            )
        from vehicle import Car

        # Car is Driver plus the vehicle's geometry; every avnav ego is a Car-based BmwX5.
        # Read its basic timestep (ms) and the wheelbase the bicycle model needs.
        robot = Car()
        self._robot = robot
        self._timestep = int(robot.getBasicTimeStep())
        self._vehicle = VehicleGeometry(wheelbase_m=float(robot.getWheelbase()))
        radius = float(robot.getRearWheelRadius())  # Webots gives -1 when it cannot tell.
        self._rear_wheel_radius_m = radius if math.isfinite(radius) and radius > 0.0 else None

        # Find the Camera named in the world file and request a new image each timestep.
        camera = robot.getDevice(self.camera_name)
        if camera is None:
            raise RuntimeError(
                f"no device named '{self.camera_name}' on the robot; the world must "
                f"mount a Camera with that name"
            )
        camera.enable(self._timestep)
        self._camera = camera

        # Find and enable the RangeFinder used to provide aligned depth.
        range_finder = robot.getDevice(self.range_name)
        if range_finder is None:
            raise RuntimeError(
                f"no device named '{self.range_name}' on the robot; the world must "
                f"mount a RangeFinder with that name"
            )
        range_finder.enable(self._timestep)
        self._range = range_finder

        # Reject different image sizes before pairing RGB pixels with depth samples.
        # Depth is decoded against the camera's width and height, so the two sensors
        # must be pixel-aligned; otherwise a bounding box looked up in the depth image
        # returns the range to something else, and that number looks plausible enough
        # to survive review.
        if (range_finder.getWidth(), range_finder.getHeight()) != (
            camera.getWidth(),
            camera.getHeight(),
        ):
            raise RuntimeError(
                "camera and range finder must share width and height for aligned "
                f"depth, got camera {camera.getWidth()}x{camera.getHeight()} and "
                f"range finder {range_finder.getWidth()}x{range_finder.getHeight()}"
            )

        # The gyro is optional: without one the frames carry no yaw rate, and the
        # ego-motion estimate falls back to the bicycle model.
        gyro = robot.getDevice(self.gyro_name)
        if gyro is not None:
            gyro.enable(self._timestep)
        self._gyro = gyro

        # The speedometer overlay is optional too: a world without it just shows none.
        self._hud = robot.getDevice(HUD_DEVICE_NAME)

        # A GPS for the core only when asked for, and then only through the receiver
        # model: as mounted, the device is noise-free.
        if self.gps_receiver is not None:
            gps = robot.getDevice("gps")
            if gps is None:
                raise RuntimeError("a GPS receiver was asked for, but the robot has no 'gps'")
            gps.enable(self._timestep)
            self._gps_sensor = gps

    def show_hud(self, reading: HudReading) -> bool:
        """Draw the speedometer overlay in the Webots 3D view.

        Args:
            reading: What to show, built from Pipeline outputs, never ground truth.

        Returns:
            Whether it was drawn: ``False`` when the world mounts no ``hud`` Display.
        """
        if self._hud is None:
            return False
        if self._hud_numbers is None:
            self._hud_numbers = prepare_hud(self._hud)
        draw_hud(self._hud, reading, self._hud_numbers)
        return True

    def show_minimap(
        self,
        road_map: Mapping,
        route_roads: Sequence[str],
        pose: tuple[float, float, float | None] | None,
    ) -> bool:
        """Draw the minimap overlay in the Webots 3D view (#62, V3).

        The ``minimap`` Display is looked up on the first call, and the background
        rendered then, so a run without a road map never asks the world for one.

        Args:
            road_map: The road map's JSON data, as ``maps/<world>.json`` holds it.
            route_roads: The roads the planned route takes, drawn over the others.
            pose: Where the car is, ``(x, y, heading_rad)``, from
                :class:`~avnav.adapters.webots_minimap.MinimapPose`; ``None`` draws no car.

        Returns:
            Whether it was drawn: ``False`` when the world mounts no ``minimap`` Display.
        """
        if self._minimap_missing:
            return False
        if self._minimap is None:
            if self._robot is None:
                raise RuntimeError("show_minimap() before connect()")
            display = self._robot.getDevice(MINIMAP_DEVICE_NAME)
            if display is None:
                self._minimap_missing = True
                return False
            self._minimap_display = display
            self._minimap = prepare_minimap(display, road_map, route_roads)
        draw_minimap(self._minimap_display, self._minimap, pose)
        return True

    def save_overlays(self, directory: str) -> list[str]:
        """Ask Webots to save the speedometer and the minimap as PNGs, to record a run.

        The 3D view's overlays carry Webots' frame and controls, and Webots rescales them
        when a movie resizes the view, so a recording takes the Displays' own images.
        Webots writes ``<directory>/hud.png`` and ``<directory>/minimap.png`` during the
        next step, so read them after it.

        Returns:
            The names asked for: ``hud`` and ``minimap``, for those the world mounts and
            this adapter has drawn.
        """
        saved = []
        for name, display in (("hud", self._hud), ("minimap", self._minimap_display)):
            if display is None:
                continue
            image = display.imageCopy(0, 0, display.getWidth(), display.getHeight())
            display.imageSave(image, f"{directory}/{name}.png")
            display.imageDelete(image)
            saved.append(name)
        return saved

    def read(self) -> SensorFrame | None:
        # Webots step → RGB → depth → current speed → SensorFrame

        """Advance the simulation by one step and read the sensors.

        Ground truth belongs elsewhere. GPS and recognition may be read here, but they
        go to the evaluation sink; only the sensor frame is handed to the core. The gyro
        enters it as a sensor reading, with the noise model of :meth:`_read_yaw_rate`,
        and so does the GPS, when there is a receiver, through :attr:`gps_receiver`.

        Returns:
            The current sensor frame, or ``None`` when the simulation has ended.

        Raises:
            RuntimeError: If :meth:`connect` has not been called, or a sensor returns
                no data while the simulation is still running.
        """
        if self._robot is None:
            raise RuntimeError("connect() must be called before read()")
        # Webots returns -1 after the simulation ends.
        if self._robot.step() == -1:
            return None

        # Decode the current Webots BGRA camera image into project RGB format.
        camera_buffer = self._camera.getImage()
        if not camera_buffer:
            raise RuntimeError("camera returned no image while the simulation is running")
        width = self._camera.getWidth()
        height = self._camera.getHeight()
        rgb = decode_camera_image(camera_buffer, width, height)

        # Decode one planar-depth value for each RGB pixel. data_type="buffer" returns
        # Webots' own C array, which NumPy views without copying; the default "list"
        # copies every sample into a Python list first, 4.9 ms a frame at 640x320.
        samples = self._range.getRangeImage(data_type="buffer")
        if not samples:  # A NULL pointer: no image yet.
            raise RuntimeError("range finder returned no image while the simulation is running")
        depth = decode_range_image(
            np.ctypeslib.as_array(samples, shape=(width * height,)), width, height
        )

        # The vehicle origin's speed, from the rear wheels, in the core unit: m/s.
        speed = self._read_speed()

        # The steering angle the driver applies, in the core's left-positive radians: the
        # vehicle's own measurement of its control input, not simulator ground truth.
        steering_rad = steering_from_webots(self._robot.getSteeringAngle())

        # The gyro's yaw rate with the sensor's offset and noise; None without a gyro.
        yaw_rate_rps = self._read_yaw_rate()

        # Package only live sensor data; simulator ground truth stays outside the core.
        timestamp = self._robot.getTime()
        frame = SensorFrame(
            frame_id=self._frame_id,
            timestamp=timestamp,
            rgb=rgb,
            speed=speed,
            depth=depth,
            camera=webots_camera_intrinsics(width=width, height=height),
            steering_rad=steering_rad,
            vehicle=self._vehicle,
            yaw_rate_rps=yaw_rate_rps,
            gps=self._read_gps(timestamp),
        )
        self._frame_id += 1
        return frame

    def _read_speed(self) -> float:
        """Return the speed of the vehicle origin, the rear-axle centre, in m/s.

        ``Driver.getCurrentSpeed()`` averages the *front* wheels on the avnav BmwX5, a
        front-wheel-drive ("traction") Car, and in a turn the front axle travels
        ``1 / cos(steering)`` further than the rear axle: about 3 % at 0.25 rad, as
        measured in Webots. The mean of the two rear wheels' speeds is the rear-axle
        centre's speed, and wheels that are not driven do not slip under throttle. These
        are the wheel-speed sensors a car carries for its ABS. Without a rear wheel
        radius, or when the rear wheels give no finite reading, the front-wheel figure
        is used; :attr:`last_speed_source` says which.

        Webots gives NaN before the wheels have turned, and the car starts at rest, so
        that reads as 0.0. Once a finite speed has been read, a NaN is a fault rather
        than a stop, and it is reported as one instead of being passed off as standing
        still.

        Raises:
            RuntimeError: If neither the rear nor the front wheels give a finite speed
                after one has been read.
        """
        robot = self._robot
        speed, source = math.nan, "front_wheels"
        if self._rear_wheel_radius_m is not None:
            spin = robot.getWheelSpeed(robot.WHEEL_REAR_LEFT)
            spin += robot.getWheelSpeed(robot.WHEEL_REAR_RIGHT)
            speed, source = 0.5 * spin * self._rear_wheel_radius_m, "rear_wheels"
        if not math.isfinite(speed):
            speed, source = robot.getCurrentSpeed() / 3.6, "front_wheels"  # Webots: km/h.
        if math.isfinite(speed):
            self._speed_measured = True
            self.last_speed_source = source
            return speed
        if not self._speed_measured:
            self.last_speed_source = "at_rest_before_first_reading"
            return 0.0
        raise RuntimeError("no finite wheel speed while the simulation is running")

    def _read_yaw_rate(self) -> float | None:
        """Return the gyro's yaw rate as a real sensor would report it, or ``None``.

        Webots gives the body's exact angular velocity about the gyro's axes. The
        vehicle's z axis points up, so the z component is the yaw rate, positive turning
        left: already the core's convention. The adapter adds the constant offset and
        the white noise of its noise model, so the core never sees the exact value.
        """
        if self._gyro is None:
            return None
        rate = float(self._gyro.getValues()[GYRO_YAW_AXIS])
        if not math.isfinite(rate):
            return None
        noise = float(self._rng.normal(0.0, self.gyro_noise_std_rps))
        return rate + self.gyro_bias_rps + noise

    def _read_gps(self, timestamp: float) -> GpsFix | None:
        """Return this tick's fix through the receiver model, or ``None``.

        ``None`` without a receiver, between its fixes, during an outage, and before the
        GPS has a reading.
        """
        if self._gps_sensor is None:
            return None
        x, y = (float(value) for value in self._gps_sensor.getValues()[:2])
        return self.gps_receiver.fix(timestamp, x, y)

    def write(self, command: ControlCommand) -> None:
        """Apply one core control command to the Webots vehicle.

        Webots steers positive to the right, stated outright in its own
        ``autonomous_vehicle`` example, while ``ControlCommand.steering`` is positive to
        the left per ISO 8855. The sign is flipped here, and nowhere else. Getting it
        wrong turns every correction into the opposite one, which reads as a diverging
        controller rather than a sign error.

        Args:
            command: The command produced by the core.

        Raises:
            RuntimeError: If :meth:`connect` has not been called.
        """
        if self._robot is None:
            raise RuntimeError("connect() must be called before write()")

        # Convert core left-positive steering to Webots right-positive radians.
        self._robot.setSteeringAngle(steering_to_webots(command.steering))

        # Update the internal cruise target from throttle and brake over this timestep.
        dt = self._timestep / 1000.0
        self._target_speed = next_target_speed(
            self._target_speed, command.throttle, command.brake, dt
        )

        # Webots expects cruising speed in km/h, while the core uses m/s.
        self._robot.setCruisingSpeed(self._target_speed * 3.6)
        # Apply the immediate brake command, limited to Webots' legal range [0, 1].
        self._robot.setBrakeIntensity(float(max(0.0, min(1.0, command.brake))))

    def enable_ground_truth(self) -> None:
        """Enable the ego GPS and inertial unit as ground truth for offline evaluation.

        **Evaluation only.** The GPS and InertialUnit in the avnav worlds are noise-free
        and sit in ``sensorsSlotCenter`` at the vehicle origin (rear-axle centre), so
        they are simulator truth. Read them with :meth:`ground_truth_position` and
        :meth:`ground_truth_yaw` into a log, never into
        :meth:`avnav.core.pipeline.Pipeline.process`. The inertial unit is optional: a
        world without one gives no yaw.

        Raises:
            RuntimeError: If :meth:`connect` has not been called or the robot has no GPS.
        """
        if self._robot is None:
            raise RuntimeError("connect() must be called before enable_ground_truth()")
        gps = self._robot.getDevice("gps")
        if gps is None:
            raise RuntimeError("no device named 'gps' on the robot")
        gps.enable(self._timestep)
        self._gps = gps
        inertial_unit = self._robot.getDevice("inertial unit")
        if inertial_unit is not None:
            inertial_unit.enable(self._timestep)
        self._inertial_unit = inertial_unit

    def ground_truth_position(self) -> tuple[float, float] | None:
        """Return the vehicle origin's world ``(x, y)`` from the ego GPS; evaluation only.

        Returns:
            Metres in Webots world coordinates, or ``None`` when ground truth is not
            enabled or the GPS has no fix yet.
        """
        if self._gps is None:
            return None
        x, y = (float(value) for value in self._gps.getValues()[:2])
        return (x, y) if math.isfinite(x) and math.isfinite(y) else None

    def ground_truth_yaw(self) -> float | None:
        """Return the vehicle's world yaw from the ego InertialUnit; evaluation only.

        Returns:
            Radians counter-clockwise from the world x axis, or ``None`` when ground
            truth is not enabled, the world has no inertial unit, or it has no reading
            yet.
        """
        if self._inertial_unit is None:
            return None
        yaw = float(self._inertial_unit.getRollPitchYaw()[2])
        return yaw if math.isfinite(yaw) else None

    def run(self, process) -> None:
        """Run read, process, and write until the Webots simulation ends."""

        """
        Repeatedly reads one sensor frame, asks ``process`` for the command and applies
        it. ``process`` is the passive core engine, anything mapping a
        :class:`~avnav.core.common.SensorFrame` to a
        :class:`~avnav.core.common.ControlCommand` — a stub that always brakes is the
        minimal way to prove the Webots -> adapter -> core -> actuator pipe is intact
        before any perception exists.

        Args:
            process: Callable ``SensorFrame -> ControlCommand``, called once per step.

        Raises:
            RuntimeError: If :meth:`connect` has not been called.
        """
        while True:
            frame = self.read()
            if frame is None:
                return  # Webots simulation has ended.

            # Pass one sensor frame through the core and apply its command to Webots.
            self.write(process(frame))

"""Adapter conversion tests. Workstream E, CI test 5.

These run without Webots installed, which is the point: the conversion helpers are pure
functions, so continuous integration can check them on a machine that has no simulator.
The actuator mappings (``steering_to_webots`` and ``next_target_speed``) are pure too:
they translate core conventions into the Webots Driver conventions and back nothing, so
they belong to the same no-simulator test family.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from avnav.adapters.webots_adapter import (
    MAX_STEERING_ANGLE_RAD,
    WEBOTS_CAMERA_HEIGHT_M,
    WebotsAdapter,
    decode_camera_image,
    decode_range_image,
    next_target_speed,
    steering_from_webots,
    steering_to_webots,
    webots_camera_intrinsics,
)


class _ReadRobot:
    def step(self) -> int:
        return 0

    def getTime(self) -> float:
        return 4.25

    def getCurrentSpeed(self) -> float:
        return 36.0  # Webots Driver reports km/h.

    def getSteeringAngle(self) -> float:
        return 0.12  # Webots steers positive to the right.


class _Camera:
    def getImage(self) -> bytes:
        return bytes([0, 0, 0, 255] * 6)

    def getWidth(self) -> int:
        return 3

    def getHeight(self) -> int:
        return 2


class _RangeFinder:
    def __init__(self) -> None:
        self.samples = (ctypes.c_float * 6)(*[7.0] * 6)

    def getRangeImage(self, data_type: str = "list"):
        # Webots returns its own C array for any data_type other than "list".
        if data_type == "list":
            return list(self.samples)
        return ctypes.cast(self.samples, ctypes.POINTER(ctypes.c_float))


class _Gyro:
    def getValues(self) -> list[float]:
        return [0.4, -0.2, 0.3]  # Roll, pitch and yaw rate about the vehicle's axes.


def _reading_adapter(**kwargs) -> WebotsAdapter:
    adapter = WebotsAdapter(**kwargs)
    adapter._robot = _ReadRobot()
    adapter._camera = _Camera()
    adapter._range = _RangeFinder()
    return adapter


def test_camera_buffer_is_converted_to_rgb() -> None:
    """A Webots BGRA buffer becomes an RGB array with the channels in the right order."""
    width, height = 2, 1
    # Two pixels in BGRA: pure blue, then pure red.
    buffer = bytes([255, 0, 0, 255, 0, 0, 255, 255])

    rgb = decode_camera_image(buffer, width, height)

    assert rgb.shape == (height, width, 3)
    assert rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb[0, 0], [0, 0, 255])
    np.testing.assert_array_equal(rgb[0, 1], [255, 0, 0])


def test_camera_buffer_of_the_wrong_size_is_rejected() -> None:
    """A truncated buffer raises rather than producing a silently misshapen image."""
    with pytest.raises(ValueError, match="expected 16"):
        decode_camera_image(bytes(8), 2, 2)


def test_project_camera_calibration_is_derived_from_the_e_owned_configuration() -> None:
    """Metric consumers share the geometry documented beside the Webots adapter."""
    camera = webots_camera_intrinsics(width=640, height=320)

    expected_focal = 320.0 / np.tan(0.5)
    assert camera.fx == pytest.approx(expected_focal)
    assert camera.fy == pytest.approx(expected_focal)
    assert camera.cx == pytest.approx(320.0)
    assert camera.cy == pytest.approx(160.0)
    assert camera.height_m == pytest.approx(WEBOTS_CAMERA_HEIGHT_M)
    assert camera.height_m == pytest.approx(1.78)
    assert camera.pitch_rad == pytest.approx(0.0)
    assert camera.forward_offset_m == pytest.approx(1.72)


def test_project_camera_calibration_rejects_invalid_dimensions() -> None:
    """A malformed device size must fail before it can bias metric geometry."""
    with pytest.raises(ValueError, match="dimensions must be positive"):
        webots_camera_intrinsics(width=0, height=320)


def test_read_attaches_the_shared_camera_calibration_to_sensor_frame() -> None:
    """The adapter, rather than the simulator-agnostic core, supplies geometry."""
    adapter = WebotsAdapter()
    adapter._robot = _ReadRobot()
    adapter._camera = _Camera()
    adapter._range = _RangeFinder()

    frame = adapter.read()

    assert frame is not None
    assert frame.speed == pytest.approx(10.0)
    assert frame.camera == webots_camera_intrinsics(width=3, height=2)


def test_read_copies_depth_out_of_the_webots_buffer() -> None:
    """The next simulation step overwrites Webots' sample array, so the frame needs a copy."""
    adapter = _reading_adapter()

    frame = adapter.read()
    adapter._range.samples[0] = 99.0

    assert frame.depth.shape == (2, 3)
    assert np.all(frame.depth == 7.0)


def test_read_reports_steering_left_positive_and_the_wheelbase() -> None:
    """The bicycle model gets the applied steering in core convention and the car's L."""
    from avnav.core.common import VehicleGeometry

    adapter = WebotsAdapter()
    adapter._robot = _ReadRobot()
    adapter._camera = _Camera()
    adapter._range = _RangeFinder()
    adapter._vehicle = VehicleGeometry(wheelbase_m=2.995)

    frame = adapter.read()

    assert frame.steering_rad == pytest.approx(-0.12)
    assert frame.vehicle.wheelbase_m == pytest.approx(2.995)


class _CarRobot(_ReadRobot):
    WHEEL_FRONT_RIGHT, WHEEL_FRONT_LEFT, WHEEL_REAR_RIGHT, WHEEL_REAR_LEFT = range(4)

    def getWheelSpeed(self, index: int) -> float:
        return [30.0, 28.0, 22.0, 20.0][index]  # rad/s; the outer wheels turn faster.


def test_read_reports_the_rear_axle_speed_from_the_rear_wheels() -> None:
    """Not the front-axle speed Webots' getCurrentSpeed gives, which is faster in a turn."""
    adapter = _reading_adapter()
    adapter._robot = _CarRobot()
    adapter._rear_wheel_radius_m = 0.4

    assert adapter.read().speed == pytest.approx(0.5 * (22.0 + 20.0) * 0.4)


class _NanRearWheels(_CarRobot):
    def __init__(self, front_kmh: float = 36.0) -> None:
        self.front_kmh = front_kmh

    def getWheelSpeed(self, index: int) -> float:
        return float("nan")

    def getCurrentSpeed(self) -> float:
        return self.front_kmh


def test_without_finite_rear_wheels_the_front_wheel_speed_is_used_and_said() -> None:
    adapter = _reading_adapter()
    adapter._robot = _NanRearWheels()
    adapter._rear_wheel_radius_m = 0.4

    assert adapter.read().speed == pytest.approx(10.0)
    assert adapter.last_speed_source == "front_wheels"


def test_no_wheel_speed_reads_as_rest_only_before_the_first_reading() -> None:
    """At the start the car is at rest; later, NaN is a fault and must not look like a stop."""
    adapter = _reading_adapter()
    adapter._robot = _NanRearWheels(front_kmh=float("nan"))
    adapter._rear_wheel_radius_m = 0.4

    assert adapter.read().speed == 0.0
    assert adapter.last_speed_source == "at_rest_before_first_reading"

    adapter._robot.front_kmh = 18.0
    assert adapter.read().speed == pytest.approx(5.0)
    adapter._robot.front_kmh = float("nan")
    with pytest.raises(RuntimeError, match="no finite wheel speed"):
        adapter.read()


class _InertialUnit:
    def __init__(self, yaw: float) -> None:
        self.yaw = yaw

    def getRollPitchYaw(self) -> list[float]:
        return [0.01, -0.02, self.yaw]


def test_ground_truth_yaw_is_the_inertial_units_and_none_without_one() -> None:
    adapter = WebotsAdapter()
    assert adapter.ground_truth_yaw() is None

    adapter._inertial_unit = _InertialUnit(1.2)
    assert adapter.ground_truth_yaw() == pytest.approx(1.2)
    adapter._inertial_unit = _InertialUnit(float("nan"))
    assert adapter.ground_truth_yaw() is None


def test_read_reports_the_gyro_z_axis_as_the_yaw_rate() -> None:
    """Without noise, the yaw rate is the gyro's vertical axis, left-positive as it is."""
    adapter = _reading_adapter(gyro_bias_rps=0.0, gyro_noise_std_rps=0.0)
    adapter._gyro = _Gyro()

    assert adapter.read().yaw_rate_rps == pytest.approx(0.3)


def test_the_gyro_reading_carries_the_offset_and_noise_of_a_real_sensor() -> None:
    """The core never sees Webots' exact rate: the offset shifts it, the noise spreads it."""
    adapter = _reading_adapter(gyro_bias_rps=0.01, gyro_noise_std_rps=0.005, seed=3)
    adapter._gyro = _Gyro()

    readings = np.array([adapter.read().yaw_rate_rps for _ in range(4000)])

    assert readings.mean() == pytest.approx(0.31, abs=5e-4)
    assert readings.std() == pytest.approx(0.005, rel=0.1)


def test_the_same_seed_repeats_the_same_gyro_noise() -> None:
    first, second = _reading_adapter(seed=7), _reading_adapter(seed=7)
    first._gyro = second._gyro = _Gyro()

    assert [first.read().yaw_rate_rps for _ in range(5)] == [
        second.read().yaw_rate_rps for _ in range(5)
    ]


def test_without_a_gyro_the_yaw_rate_is_unknown_not_zero() -> None:
    assert _reading_adapter().read().yaw_rate_rps is None


@pytest.mark.parametrize("kwargs", [{"gyro_noise_std_rps": -0.1}, {"gyro_bias_rps": float("nan")}])
def test_an_impossible_gyro_noise_model_is_refused(kwargs) -> None:
    with pytest.raises(ValueError, match="gyro_"):
        WebotsAdapter(**kwargs)


def test_steering_from_webots_inverts_steering_to_webots() -> None:
    """Reading back a command gives the left-positive angle that was asked for."""
    for steering in (-1.0, -0.3, 0.0, 0.5, 1.0):
        webots = steering_to_webots(steering)
        assert steering_from_webots(webots) == pytest.approx(steering * MAX_STEERING_ANGLE_RAD)


def test_an_unusable_steering_reading_is_unknown_not_zero() -> None:
    assert steering_from_webots(float("nan")) is None


def test_range_buffer_becomes_metres_with_invalid_samples_as_nan() -> None:
    """Depth arrives in metres, and non-finite samples survive as NaN for rejection."""
    depth = decode_range_image([1.0, 2.0, float("inf"), 4.0], 2, 2)

    assert depth.shape == (2, 2)
    assert depth.dtype == np.float32
    assert depth[0, 0] == pytest.approx(1.0)
    assert np.isnan(depth[1, 0])


def test_range_buffer_of_the_wrong_size_is_rejected() -> None:
    """A mismatched depth buffer raises instead of reshaping into nonsense."""
    with pytest.raises(ValueError, match="expected 4"):
        decode_range_image([1.0, 2.0], 2, 2)


def test_full_left_lock_is_a_negative_webots_angle() -> None:
    """Our steering is positive to the left, Webots' is positive to the right."""
    assert steering_to_webots(1.0) == pytest.approx(-0.5)


def test_full_right_lock_is_a_positive_webots_angle() -> None:
    """Negative core steering (right) becomes a positive Webots angle (right)."""
    assert steering_to_webots(-1.0) == pytest.approx(0.5)


def test_centred_steering_is_a_zero_webots_angle() -> None:
    """No steering command means a straight-ahead wheel."""
    assert steering_to_webots(0.0) == pytest.approx(0.0)


def test_steering_to_webots_scales_and_clamps() -> None:
    """The mapping is proportional inside [-1, 1] and saturated outside it."""
    assert steering_to_webots(0.4) == pytest.approx(-0.2)
    assert steering_to_webots(2.0) == pytest.approx(-0.5)
    assert steering_to_webots(-2.0) == pytest.approx(0.5)


def test_throttle_raises_the_cruise_target() -> None:
    """Full throttle adds FULL_THROTTLE_ACCELERATION_MPS2 per second of dt."""
    assert next_target_speed(0.0, throttle=1.0, brake=0.0, dt=0.5) == pytest.approx(1.0)


def test_brake_lowers_and_never_undershoots_zero() -> None:
    """Braking drives the target down and it cannot go negative."""
    assert next_target_speed(5.0, throttle=0.0, brake=1.0, dt=0.5) == pytest.approx(2.0)
    assert next_target_speed(0.5, throttle=0.0, brake=1.0, dt=1.0) == pytest.approx(0.0)


def test_target_speed_is_capped_at_the_ceiling() -> None:
    """A sustained full throttle saturates at MAX_TARGET_SPEED_MPS."""
    assert next_target_speed(14.0, throttle=1.0, brake=0.0, dt=1.0) == pytest.approx(15.0)


def test_neutral_pedals_hold_the_target() -> None:
    """No throttle and no brake leaves the cruise target untouched."""
    assert next_target_speed(6.0, throttle=0.0, brake=0.0, dt=0.5) == pytest.approx(6.0)


def test_pedal_model_clamps_out_of_range_inputs() -> None:
    """Hostile pedal values are treated as their nearest legal value."""
    assert next_target_speed(0.0, throttle=5.0, brake=0.0, dt=1.0) == pytest.approx(2.0)
    assert next_target_speed(3.0, throttle=-1.0, brake=-1.0, dt=1.0) == pytest.approx(3.0)

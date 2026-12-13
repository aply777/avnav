"""The noisy GPS the core may get, for where the car is on the map (#62). Workstream E."""

from __future__ import annotations

import ctypes
import math

import numpy as np
import pytest

from avnav.adapters.gps_receiver import (
    GPS_BIAS_STD_M,
    GPS_WHITE_STD_M,
    NoisyGpsReceiver,
)
from avnav.adapters.webots_adapter import WebotsAdapter
from avnav.core.common import (
    ControlCommand,
    DrivingMode,
    GpsFix,
    LaneResult,
    NavigationDecision,
    PerceptionResult,
    SafetyLevel,
    SafetyState,
    SensorFrame,
)
from avnav.core.pipeline import Pipeline
from tools.run_webots_pipeline import TELEMETRY_FIELDS, telemetry_row

STEP_S = 0.01  # the worlds' basic time step


def _fixes(receiver: NoisyGpsReceiver, seconds: float, x: float = 0.0, y: float = 0.0):
    """Every fix over ``seconds`` of 10 ms ticks from t = 0.01, the car standing at (x, y)."""
    ticks = round(seconds / STEP_S)
    return [
        fix
        for k in range(1, ticks + 1)
        if (fix := receiver.fix(round(k * STEP_S, 2), x, y)) is not None
    ]


# --- the receiver ----------------------------------------------------------------------------


@pytest.mark.parametrize(("rate_hz", "count"), [(5.0, 50), (1.0, 10), (10.0, 100)])
def test_fixes_come_at_the_rate_on_a_fixed_schedule(rate_hz, count) -> None:
    fixes = _fixes(NoisyGpsReceiver(rate_hz=rate_hz), 10.0)

    assert len(fixes) == count
    gaps = np.diff([fix.timestamp for fix in fixes])
    assert gaps == pytest.approx(1.0 / rate_hz)


def test_each_fix_states_the_receivers_error() -> None:
    receiver = NoisyGpsReceiver()

    assert receiver.std_m == pytest.approx(math.hypot(GPS_WHITE_STD_M, GPS_BIAS_STD_M))
    assert receiver.std_m == pytest.approx(2.5)
    assert {fix.std_m for fix in _fixes(receiver, 2.0)} == {receiver.std_m}


def test_white_noise_alone_has_its_spread_and_no_offset() -> None:
    errors = np.array(
        [
            (f.x_m - 3.0, f.y_m + 4.0)
            for f in _fixes(NoisyGpsReceiver(bias_std_m=0.0, seed=1), 400.0, 3.0, -4.0)
        ]
    )

    assert errors.mean(axis=0) == pytest.approx([0.0, 0.0], abs=0.1)
    assert errors.std(axis=0) == pytest.approx([GPS_WHITE_STD_M] * 2, rel=0.05)
    lag1 = np.corrcoef(errors[:-1, 0], errors[1:, 0])[0, 1]
    assert abs(lag1) < 0.06  # fresh every fix


def test_the_bias_wanders_with_its_spread_and_correlation_time() -> None:
    receiver = NoisyGpsReceiver(white_std_m=0.0, bias_std_m=2.0, bias_tau_s=2.0, seed=2)
    errors = np.array([f.x_m for f in _fixes(receiver, 2000.0)])

    assert errors.std() == pytest.approx(2.0, rel=0.08)
    # Gauss-Markov: fixes 0.2 s apart correlate by exp(-0.2 / 2.0).
    lag1 = np.corrcoef(errors[:-1], errors[1:])[0, 1]
    assert lag1 == pytest.approx(math.exp(-0.2 / 2.0), abs=0.02)


def test_with_the_default_minute_long_bias_successive_fixes_err_alike() -> None:
    receiver = NoisyGpsReceiver(white_std_m=0.0, seed=3)
    errors = np.array([f.x_m for f in _fixes(receiver, 60.0)])

    # Over a minute the bias moves, but from one fix to the next hardly at all.
    assert np.abs(np.diff(errors)).max() < 0.5
    assert np.ptp(errors) > 0.5


def test_the_same_seed_repeats_the_same_fixes() -> None:
    first, second = _fixes(NoisyGpsReceiver(seed=7), 5.0), _fixes(NoisyGpsReceiver(seed=7), 5.0)
    other = _fixes(NoisyGpsReceiver(seed=8), 5.0)

    assert first == second
    assert first != other


def test_an_outage_gives_no_fixes_and_the_schedule_resumes_after_it() -> None:
    fixes = _fixes(NoisyGpsReceiver(outages=[(2.0, 4.0)]), 6.0)

    times = [fix.timestamp for fix in fixes]
    assert not [t for t in times if 2.0 <= t <= 4.0]
    # Fixes fall at 0.01 + 0.2 k s: ten of them, 2.01 to 3.81 s, fall in the outage.
    assert min(t for t in times if t > 4.0) == pytest.approx(4.01)
    assert len(times) == 30 - 10


def test_no_position_no_fix() -> None:
    receiver = NoisyGpsReceiver()

    assert receiver.fix(0.01, math.nan, 0.0) is None
    assert receiver.fix(0.01, 0.0, math.inf) is None
    assert receiver.fix(0.02, 1.0, 2.0) is not None  # the first real reading


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rate_hz": 0.0},
        {"rate_hz": 200.0},
        {"rate_hz": math.nan},
        {"white_std_m": -1.0},
        {"bias_std_m": math.inf},
        {"white_std_m": 0.0, "bias_std_m": 0.0},
        {"bias_tau_s": 0.0},
        {"outages": [(5.0, 4.0)]},
    ],
)
def test_a_receiver_that_cannot_exist_is_refused(kwargs) -> None:
    with pytest.raises(ValueError):
        NoisyGpsReceiver(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x_m": math.nan},
        {"timestamp": math.inf},
        {"std_m": 0.0},
        {"std_m": -1.0},
    ],
)
def test_a_fix_must_be_finite_and_state_an_error(kwargs) -> None:
    values = {"x_m": 1.0, "y_m": 2.0, "timestamp": 0.1, "std_m": 2.5} | kwargs
    with pytest.raises(ValueError):
        GpsFix(**values)


# --- the adapter -----------------------------------------------------------------------------


class _Robot:
    """A Webots Car whose clock runs 10 ms a step."""

    def __init__(self) -> None:
        self.time = 0.0

    def step(self) -> int:
        self.time = round(self.time + STEP_S, 2)
        return 0

    def getTime(self) -> float:
        return self.time

    def getCurrentSpeed(self) -> float:
        return 36.0

    def getSteeringAngle(self) -> float:
        return 0.0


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
        return ctypes.cast(self.samples, ctypes.POINTER(ctypes.c_float))


class _Device:
    def __init__(self, values) -> None:
        self.values = values

    def getValues(self):
        return self.values


def _adapter(gps: NoisyGpsReceiver | None) -> WebotsAdapter:
    adapter = WebotsAdapter(seed=5, gps=gps)
    adapter._robot = _Robot()
    adapter._camera = _Camera()
    adapter._range = _RangeFinder()
    adapter._gyro = _Device([0.0, 0.0, 0.2])
    if gps is not None:
        adapter._gps_sensor = _Device([12.0, -7.0, 0.4])
    return adapter


def test_without_a_receiver_the_core_gets_no_gps() -> None:
    adapter = _adapter(None)

    assert all(adapter.read().gps is None for _ in range(100))


def test_with_a_receiver_the_frames_carry_its_fixes_at_its_rate() -> None:
    adapter = _adapter(NoisyGpsReceiver(seed=4))
    expected = NoisyGpsReceiver(seed=4)

    frames = [adapter.read() for _ in range(100)]

    fixes = [frame.gps for frame in frames if frame.gps is not None]
    assert len(fixes) == 5
    assert fixes == [
        expected.fix(frame.timestamp, 12.0, -7.0) for frame in frames if frame.gps is not None
    ]
    assert all(fix.timestamp == frame.timestamp for frame in frames if (fix := frame.gps))


def test_a_receiver_leaves_the_gyro_noise_as_it_was() -> None:
    """The receiver draws from its own generator, so adding one changes no other reading."""
    without, with_gps = _adapter(None), _adapter(NoisyGpsReceiver())

    assert [without.read().yaw_rate_rps for _ in range(60)] == [
        with_gps.read().yaw_rate_rps for _ in range(60)
    ]


def test_ground_truth_stays_noise_free_with_a_receiver() -> None:
    adapter = _adapter(NoisyGpsReceiver())
    adapter._gps = adapter._gps_sensor  # what enable_ground_truth() does

    assert adapter.ground_truth_position() == (12.0, -7.0)


# --- the runner's telemetry ------------------------------------------------------------------


def _pipeline() -> Pipeline:
    pipeline = Pipeline()
    pipeline.last_perception = PerceptionResult(
        frame_id=1,
        timestamp=0.2,
        lane=LaneResult(lateral_offset=0.0, heading_error=0.0, valid=True),
        safety=SafetyState(level=SafetyLevel.CLEAR),
    )
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.LANE_FOLLOW, target_speed=8.0, reason="default_cruise"
    )
    return pipeline


def test_the_telemetry_logs_the_fix_the_core_received_on_its_tick() -> None:
    rgb = np.zeros((2, 3, 3), np.uint8)
    with_fix = SensorFrame(1, 0.2, rgb, 5.0, gps=GpsFix(10.25, -3.5, 0.2, 2.5))
    between = SensorFrame(2, 0.21, rgb, 5.0)
    command = ControlCommand(0.0, 0.1, 0.0)

    row = telemetry_row(with_fix, _pipeline(), command)
    empty = telemetry_row(between, _pipeline(), command)

    assert {"gps_x_m", "gps_y_m"} <= set(TELEMETRY_FIELDS)
    assert (row["gps_x_m"], row["gps_y_m"]) == ("10.250", "-3.500")
    assert (empty["gps_x_m"], empty["gps_y_m"]) == ("", "")

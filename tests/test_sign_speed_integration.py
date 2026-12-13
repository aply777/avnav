"""Recorded RGB/depth -> sign rules -> speed planning integration.

The demo supplies the speed-limit value explicitly; this is not OCR.  STOP behaviour
uses measured depth, temporal confirmation and the same planner arbitration that the
pipeline will call after Member E connects the already-tested interfaces.
"""

from functools import cache
from pathlib import Path

import cv2
import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import DrivingMode, SafetyLevel, SafetyState, SignClass, TrafficSign
from avnav.core.navigation.sign_rule_state import StopPhase, StopSignRuleState
from avnav.core.navigation.speed_planner import SpeedPlanner
from avnav.core.perception.distance import estimate_distance
from avnav.core.perception.sign_recogniser import SignRecogniser

RECORDING = Path(__file__).resolve().parent / "data/recordings/01_left_bend_clear"
RECORDINGS = Path(__file__).resolve().parent / "data/recordings"
CAMERA = webots_camera_intrinsics()


@cache
def _recorded_observations(recording: str) -> tuple[tuple[int, tuple[TrafficSign, ...]], ...]:
    """Read and depth-range one recording once for rate-parametrised replay tests."""
    root = RECORDINGS / recording
    observations = []
    for image_path in sorted((root / "rgb").glob("*.png")):
        frame_id = int(image_path.stem)
        bgr = cv2.imread(str(image_path))
        assert bgr is not None, f"Could not read recorded RGB frame: {image_path}"
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with np.load(root / "depth" / f"{frame_id:06d}.npz") as payload:
            depth = payload["depth"].astype(np.float32)
        signs = SignRecogniser().recognise(rgb)
        for sign in signs:
            sign.distance_m = estimate_distance(sign.bbox, depth)
        observations.append((frame_id, tuple(signs)))
    return tuple(observations)


@pytest.fixture
def recorded_signs() -> list[TrafficSign]:
    """Recognise the recorded frame without substituting synthetic detections."""
    image_path = RECORDING / "rgb/000020.png"
    bgr = cv2.imread(str(image_path))
    assert bgr is not None, f"Could not read recorded RGB frame: {image_path}"
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    signs = SignRecogniser(
        speed_limit_value_kmh=72.42,
        min_area=20.0,
    ).recognise(rgb)

    speed_signs = [sign for sign in signs if sign.cls == SignClass.SPEED_LIMIT]
    assert speed_signs, "Recorded frame must produce a speed-limit candidate"
    for sign in speed_signs:
        assert sign.value == pytest.approx(72.42)
    return signs


@pytest.mark.parametrize(
    ("cruise", "safety_level", "expected_speed", "expected_mode", "expected_reason"),
    [
        (8.0, SafetyLevel.CLEAR, 8.0, DrivingMode.LANE_FOLLOW, "default_cruise"),
        (25.0, SafetyLevel.CLEAR, 20.1166666667, DrivingMode.LANE_FOLLOW, "sign_speed_limit_72.42"),
        (25.0, SafetyLevel.SLOW_DOWN, 3.0, DrivingMode.SLOW, "safety_slow_down"),
        (25.0, SafetyLevel.STOP, 0.0, DrivingMode.STOP, "safety_stop"),
    ],
    ids=["default-cruise", "sign-limit-converted-to-mps", "safety-slow-down", "safety-stop"],
)
def test_recorded_signs_drive_speed_decision(
    recorded_signs: list[TrafficSign],
    cruise: float,
    safety_level: SafetyLevel,
    expected_speed: float,
    expected_mode: DrivingMode,
    expected_reason: str,
) -> None:
    """Pass actual recognition output through temporal sign confirmation."""
    planner = SpeedPlanner(default_cruise=cruise, slow_down_speed=3.0)
    planner.plan(
        safety=SafetyState(level=safety_level),
        signs=recorded_signs,
        perception_frame_id=20,
    )
    decision = planner.plan(
        safety=SafetyState(level=safety_level),
        signs=recorded_signs,
        perception_frame_id=21,
    )

    assert decision.target_speed == pytest.approx(expected_speed)
    assert decision.mode == expected_mode
    assert decision.reason == expected_reason


def test_recorded_near_stop_sign_drives_approach_speed_decision() -> None:
    """Two real, depth-ranged observations must activate gradual STOP approach."""
    recogniser = SignRecogniser()
    rules = StopSignRuleState(
        confirmation_frames=2,
        confirmation_iou_threshold=0.3,
        activation_distance_m=10.0,
    )
    signs: list[TrafficSign] = []

    for index, frame_id in enumerate((83, 84)):
        image_path = RECORDING / "rgb" / f"{frame_id:06d}.png"
        depth_path = RECORDING / "depth" / f"{frame_id:06d}.npz"
        bgr = cv2.imread(str(image_path))
        assert bgr is not None, f"Could not read recorded RGB frame: {image_path}"
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with np.load(depth_path) as payload:
            depth = payload["depth"].astype(np.float32)

        signs = recogniser.recognise(rgb)
        for sign in signs:
            sign.distance_m = estimate_distance(sign.bbox, depth)

        stop_signs = [sign for sign in signs if sign.cls == SignClass.STOP]
        assert stop_signs
        assert all(sign.distance_m is not None for sign in stop_signs)
        directive = rules.update(
            signs,
            timestamp_s=index * 0.1,
            ego_speed_mps=5.0,
            safety_level=SafetyLevel.CLEAR,
            perception_fresh=True,
            perception_frame_id=frame_id,
            camera=CAMERA,
        )

    assert directive.phase == StopPhase.APPROACH
    assert directive.must_stop is False
    assert directive.target_speed_mps is not None
    assert directive.target_speed_mps > 0.0

    decision = SpeedPlanner().plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=signs,
        stop_directive=directive,
    )

    assert decision.mode == DrivingMode.SLOW
    assert decision.target_speed == pytest.approx(directive.target_speed_mps)
    assert decision.reason == "stop_sign_approach"


@pytest.mark.parametrize(
    ("recording", "step", "offset"),
    [
        (recording, step, offset)
        for recording in (
            "01_left_bend_clear",
            "02_left_bend_drift_left",
            "03_left_bend_drift_right_SLOWED",
            "04_lead_vehicle_approach_stop",
            "05_cluttered_left_bend",
        )
        for step in (1, 2)
        for offset in range(step)
    ],
    ids=lambda value: str(value),
)
def test_full_recorded_approach_confirms_stop_at_10_and_5_hz(
    recording: str,
    step: int,
    offset: int,
) -> None:
    """Full approaches must confirm despite fast box growth at lower perception rates."""
    rules = StopSignRuleState()
    first_stop_frame = None

    for frame_id, signs in _recorded_observations(recording)[offset::step]:
        directive = rules.update(
            signs,
            timestamp_s=frame_id * 0.1,
            ego_speed_mps=5.5,
            safety_level=SafetyLevel.CLEAR,
            perception_fresh=True,
            perception_frame_id=frame_id,
            camera=CAMERA,
        )
        if directive.phase == StopPhase.APPROACH:
            first_stop_frame = frame_id
            break

    assert first_stop_frame is not None


@pytest.mark.parametrize("offset", [0, 1])
def test_recording_05_retains_early_confirmation_at_5_hz(offset: int) -> None:
    """Distant stable evidence must survive until recording 05 reaches trigger range."""
    rules = StopSignRuleState()
    first_stop_frame = None

    for frame_id, signs in _recorded_observations("05_cluttered_left_bend")[offset::2]:
        directive = rules.update(
            signs,
            timestamp_s=frame_id * 0.1,
            ego_speed_mps=5.5,
            safety_level=SafetyLevel.CLEAR,
            perception_fresh=True,
            perception_frame_id=frame_id,
            camera=CAMERA,
        )
        if directive.phase == StopPhase.APPROACH:
            first_stop_frame = frame_id
            break

    assert first_stop_frame is not None
    assert first_stop_frame <= 66


def test_lead_vehicle_fragment_cannot_activate_rule_before_real_stop_sign() -> None:
    """Recording 04 must not spend its STOP cycle on the lead vehicle's red patch."""
    rules = StopSignRuleState()
    first_stop_frame = None

    for frame_id, signs in _recorded_observations("04_lead_vehicle_approach_stop"):
        directive = rules.update(
            signs,
            timestamp_s=frame_id * 0.1,
            ego_speed_mps=5.5,
            safety_level=SafetyLevel.CLEAR,
            perception_fresh=True,
            perception_frame_id=frame_id,
            camera=CAMERA,
        )
        if directive.phase == StopPhase.APPROACH:
            first_stop_frame = frame_id
            break

    assert first_stop_frame is not None
    assert first_stop_frame >= 131


@pytest.mark.parametrize(("step", "offset"), [(1, 0), (2, 0), (2, 1)])
def test_opposite_side_recording_never_confirms_stop(step: int, offset: int) -> None:
    """Non-target red objects in recording 06 must not form a STOP-sign track."""
    rules = StopSignRuleState()

    for frame_id, signs in _recorded_observations("06_right_bend")[offset::step]:
        directive = rules.update(
            signs,
            timestamp_s=frame_id * 0.1,
            ego_speed_mps=5.5,
            safety_level=SafetyLevel.CLEAR,
            perception_fresh=True,
            perception_frame_id=frame_id,
            camera=CAMERA,
        )
        assert directive.must_stop is False

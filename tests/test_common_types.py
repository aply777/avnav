"""The shared data structures must be constructible and honest about invalidity."""

from __future__ import annotations

import math

import numpy as np
import pytest

from avnav.core.common import (
    EgoMotion,
    LaneResult,
    ObjectClass,
    SafetyLevel,
    SafetyState,
    SensorFrame,
    TrackedObject,
    VehicleGeometry,
    ZebraCrossing,
)

CAMERA_HEIGHT_M = 0.40 + 1.45 - 0.05 - 0.02
"""Nominal height of the camera above the road surface, in metres.

Derived from the chain rather than guessed, because an earlier version used 1.3 and
called it a measured value when it was neither: it was 27 per cent low, which would
have biased every metric lane offset computed from it.

    BmwX5 sits at z = 0.40 in the world
    its sensorsSlotTop is a Pose at z = 1.45 on the car
    the camera inside that slot is at z = -0.05
    the road surface is at z = 0.02

This is the nominal figure with the suspension uncompressed. It should be confirmed
against the running simulator before anyone reports a lane offset to two decimal places.
"""

SENSOR_SLOT_TOP_X_M = 1.0
"""Distance of BmwX5's sensorsSlotTop ahead of the car origin, from the R2025a PROTO.

The PROTO's origin is the rear-axle centre: AckermannVehicle places the rear wheels at
x = 0 and the front wheels at x = wheelbase (2.995 m for the BmwX5).
"""


def test_sensor_frame_allows_a_missing_depth_channel() -> None:
    """Depth is optional, so the monocular fallback path is representable."""
    frame = SensorFrame(frame_id=0, timestamp=0.0, rgb=np.zeros((4, 4, 3), np.uint8), speed=0.0)
    assert frame.depth is None


def test_lane_result_defaults_to_invalid() -> None:
    """An unpopulated lane result must not read as a confident zero offset."""
    lane = LaneResult(lateral_offset=0.0, heading_error=0.0)
    assert lane.valid is False
    assert lane.confidence == 0.0


def test_tracked_object_distance_defaults_to_unknown() -> None:
    """Distance is None until measured, never a plausible-looking guess."""
    obj = TrackedObject(track_id=1, cls=ObjectClass.VEHICLE, bbox=(0.0, 0.0, 10.0, 10.0), score=0.9)
    assert obj.distance_m is None
    assert obj.ttc_s is None
    assert obj.closing_speed_mps is None
    assert obj.time_since_update == 0


def test_safety_state_defaults_to_clear() -> None:
    """The default safety state is permissive, so a trigger must be set explicitly."""
    assert SafetyState().level is SafetyLevel.CLEAR


def test_camera_intrinsics_requires_every_field() -> None:
    """The calibration cannot be part-filled, because a metric result needs all of it."""
    import pytest

    from avnav.core.common import CameraIntrinsics

    with pytest.raises(TypeError):
        CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=160.0)  # type: ignore[call-arg]


def test_a_camera_on_the_road_surface_is_rejected() -> None:
    """A ground plane is undefined from zero height, so it fails at construction.

    Left as a default this would have surfaced much later, as lane offsets that look
    wrong rather than as an error where the mistake was made.
    """
    import pytest

    from avnav.core.common import CameraIntrinsics

    with pytest.raises(ValueError, match="height_m must be positive"):
        CameraIntrinsics(
            fx=500.0,
            fy=500.0,
            cx=320.0,
            cy=160.0,
            height_m=0.0,
            pitch_rad=0.0,
            forward_offset_m=0.0,
        )


def test_non_positive_focal_lengths_are_rejected() -> None:
    """A zero or negative focal length is not a camera."""
    import pytest

    from avnav.core.common import CameraIntrinsics

    with pytest.raises(ValueError, match="focal lengths must be positive"):
        CameraIntrinsics(
            fx=0.0, fy=500.0, cx=320.0, cy=160.0, height_m=1.3, pitch_rad=0.0, forward_offset_m=0.0
        )


def test_a_non_finite_camera_forward_offset_is_rejected() -> None:
    """Lane points shifted by NaN would vanish from the lane map without an error."""
    from avnav.core.common import CameraIntrinsics

    with pytest.raises(ValueError, match="forward_offset_m must be finite"):
        CameraIntrinsics(
            fx=500.0,
            fy=500.0,
            cx=320.0,
            cy=160.0,
            height_m=1.3,
            pitch_rad=0.0,
            forward_offset_m=float("nan"),
        )


def test_a_calibration_derived_from_the_world_is_accepted() -> None:
    """The calibration our own world implies must pass.

    The focal length is derived from the world file rather than written down. An
    earlier version of this test hard-coded fx=549 and described it as the value the
    world produces, which it was not: it was invented, and 6 per cent away from the
    truth. Deriving it means the test follows the world if the camera is ever changed
    again, instead of quietly asserting a stale number.

    Webots states that fieldOfView is horizontal and that pixels are square, so
    fx = fy = (width / 2) / tan(fieldOfView / 2).
    """
    import math
    import re
    from pathlib import Path

    from avnav.core.common import CameraIntrinsics

    world = (Path(__file__).resolve().parent.parent / "worlds" / "avnav_baseline.wbt").read_text(
        encoding="utf-8"
    )
    block = world[world.index("Camera {") :]
    fov = float(re.search(r"fieldOfView ([\d.]+)", block).group(1))
    width = int(re.search(r"width (\d+)", block).group(1))
    height = int(re.search(r"height (\d+)", block).group(1))
    camera_local_x = float(re.search(r"translation ([-\d.]+)", block).group(1))

    focal = (width / 2) / math.tan(fov / 2)
    camera = CameraIntrinsics(
        fx=focal,
        fy=focal,
        cx=width / 2,
        cy=height / 2,
        height_m=CAMERA_HEIGHT_M,
        pitch_rad=0.0,
        forward_offset_m=SENSOR_SLOT_TOP_X_M + camera_local_x,
    )

    assert camera.fx == pytest.approx(585.8, abs=0.5)
    assert camera.cx == width / 2
    assert camera.forward_offset_m == pytest.approx(1.72)


def test_sensor_frame_motion_inputs_default_to_unknown() -> None:
    """Steering, yaw rate and geometry are None until measured, never a plausible zero."""
    frame = SensorFrame(frame_id=0, timestamp=0.0, rgb=np.zeros((4, 4, 3), np.uint8), speed=0.0)
    assert frame.steering_rad is None
    assert frame.yaw_rate_rps is None
    assert frame.vehicle is None


@pytest.mark.parametrize("wheelbase", [0.0, -2.995, float("nan"), float("inf")])
def test_vehicle_geometry_rejects_an_impossible_wheelbase(wheelbase: float) -> None:
    """A bicycle model divides by the wheelbase, so it must be finite and positive."""
    with pytest.raises(ValueError, match="wheelbase_m must be finite and positive"):
        VehicleGeometry(wheelbase_m=wheelbase)


def test_driving_straight_moves_a_fixed_point_back() -> None:
    """After 2 m forward, a point 10 m ahead is 8 m ahead and keeps its lateral offset."""
    motion = EgoMotion(t_from_s=0.0, t_to_s=0.2, dx_m=2.0, dy_m=0.0, dpsi_rad=0.0, valid=True)
    assert motion.transform_point(10.0, 1.0) == pytest.approx((8.0, 1.0))


def test_turning_left_moves_a_fixed_point_to_the_right() -> None:
    """A positive (left) heading change puts a point that was dead ahead on the right."""
    motion = EgoMotion(
        t_from_s=0.0, t_to_s=1.0, dx_m=0.0, dy_m=0.0, dpsi_rad=math.pi / 2, valid=True
    )
    forward, left = motion.transform_point(10.0, 0.0)
    assert forward == pytest.approx(0.0, abs=1e-9)
    assert left == pytest.approx(-10.0)


def test_transform_matches_a_world_fixed_point_seen_from_two_poses() -> None:
    """The convention agrees with plain world geometry, for any pose pair.

    An estimator fills ``dx_m, dy_m`` with the second pose's position expressed in the
    first pose's frame and ``dpsi_rad`` with the heading difference; a world point seen
    from both poses must then transform from one view to the other.
    """

    def in_frame(world, pose):
        x, y, yaw = pose
        dx, dy = world[0] - x, world[1] - y
        return (math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy)

    before = (3.0, -1.75, 0.2)
    after = (5.4, -1.1, 0.45)
    landmark = (14.0, 2.5)
    dx, dy = in_frame(after[:2], before)
    motion = EgoMotion(
        t_from_s=0.0, t_to_s=0.4, dx_m=dx, dy_m=dy, dpsi_rad=after[2] - before[2], valid=True
    )

    assert motion.transform_point(*in_frame(landmark, before)) == pytest.approx(
        in_frame(landmark, after)
    )


def test_camera_points_must_be_moved_into_the_vehicle_frame_first() -> None:
    """Skipping the camera's forward offset is wrong by the lever arm on a heading change.

    The vehicle turns in place about its origin (the rear-axle centre). A lane point
    10 m ahead of the camera is shifted into the vehicle frame, transported, and shifted
    back; transporting the camera-relative coordinates directly lands elsewhere.
    """
    camera_forward_m = 1.72
    motion = EgoMotion(t_from_s=0.0, t_to_s=0.1, dx_m=0.0, dy_m=0.0, dpsi_rad=0.1, valid=True)

    forward, left = motion.transform_point(10.0 + camera_forward_m, 0.0)
    correct = (forward - camera_forward_m, left)
    naive = motion.transform_point(10.0, 0.0)

    assert correct[1] == pytest.approx(-(10.0 + camera_forward_m) * math.sin(0.1))
    assert abs(correct[1] - naive[1]) == pytest.approx(camera_forward_m * math.sin(0.1))


def test_unavailable_motion_is_nan_rather_than_a_standstill() -> None:
    """A consumer that ignores ``valid`` meets NaN, not a convincing zero displacement."""
    motion = EgoMotion.unavailable(t_from_s=1.0, t_to_s=1.1, reason="gps_innovation_alarm")

    assert motion.valid is False
    assert motion.reason == "gps_innovation_alarm"
    assert all(math.isnan(value) for value in motion.transform_point(10.0, 0.0))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dx_m": 0.0, "dy_m": 0.0, "dpsi_rad": 0.0, "valid": False, "reason": "x"}, "NaN"),
        (
            {"dx_m": math.nan, "dy_m": math.nan, "dpsi_rad": math.nan, "valid": False},
            "say why",
        ),
        ({"dx_m": math.nan, "dy_m": 0.0, "dpsi_rad": 0.0, "valid": True}, "finite"),
        ({"dx_m": 0.0, "dy_m": 0.0, "dpsi_rad": 4.0, "valid": True}, r"\[-pi, pi\]"),
    ],
)
def test_inconsistent_motion_is_rejected(kwargs: dict, message: str) -> None:
    """Valid motion is finite and wrapped; invalid motion is NaN and explains itself."""
    with pytest.raises(ValueError, match=message):
        EgoMotion(t_from_s=0.0, t_to_s=0.1, **kwargs)


def test_motion_cannot_run_backwards_in_time() -> None:
    """An interval that ends before it starts is a caller error, not a negative motion."""
    with pytest.raises(ValueError, match="precedes"):
        EgoMotion(t_from_s=1.0, t_to_s=0.9, dx_m=0.0, dy_m=0.0, dpsi_rad=0.0, valid=True)


def _crossing(**overrides: object) -> ZebraCrossing:
    fields = dict(
        near_m=12.0,
        far_m=20.0,
        near_seen=True,
        far_seen=True,
        measured=True,
        age_s=0.0,
        on_route=False,
    )
    fields.update(overrides)
    return ZebraCrossing(**fields)


def test_a_zebra_crossing_is_a_frozen_rear_axle_interval() -> None:
    """The rule reads the crossing; nothing downstream may move it in place."""
    crossing = _crossing()
    assert crossing.far_m - crossing.near_m == pytest.approx(8.0)
    with pytest.raises(AttributeError):
        crossing.near_m = 3.0  # type: ignore[misc]


def test_a_crossing_the_axle_has_passed_keeps_a_negative_near_edge() -> None:
    """On the crossing, the near edge is behind the rear axle and the far edge ahead."""
    crossing = _crossing(near_m=-1.5, far_m=6.5, measured=False, age_s=0.4)
    assert crossing.near_m < 0.0 < crossing.far_m


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"far_m": 11.0}, "less than near_m"),
        ({"near_m": math.nan}, "finite"),
        ({"far_m": math.inf}, "finite"),
        ({"age_s": -0.1}, "negative"),
    ],
)
def test_inconsistent_zebra_crossing_is_rejected(overrides: dict, message: str) -> None:
    """A crossing whose edges are swapped or not numbers is a bug, not a measurement."""
    with pytest.raises(ValueError, match=message):
        _crossing(**overrides)

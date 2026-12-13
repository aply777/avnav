"""Ego-motion from the car's internal sensors at the control rate. Workstream E.

The prediction half of Week 7's *predict + correct*: internal sensors tell how the car
moved since the previous tick. No GPS, no simulator pose. Correction against an external
reference (noisy GPS, as a monitor) is a later step.

Two estimators share the :class:`avnav.core.pipeline.EgoMotionSource` contract:

* :class:`GyroOdometryEgoMotion`, Week 7's "IMU + wheel odometry": distance from the
  wheel speed, heading change from the gyro. The one to use.
* :class:`BicycleEgoMotion`, which has no gyro and infers the heading change from the
  steering angle with Week 8's kinematic bicycle model. It is the fallback for any tick
  without a yaw rate, and the baseline the gyro is measured against.

Measured in Webots on one drive of alternating 0.25 rad turns at 5 m/s, as the worst
error at the end of any of 35 5 s windows (``tools/validate_ego_motion.py --drive
scripted``), against the evaluation-only GPS position and InertialUnit yaw:

========================================  ========  =========
Estimator                                 Position  Heading
========================================  ========  =========
Bicycle model                             0.49 m    0.034 rad
Wheel speed + gyro, assumed gyro noise    0.10 m    0.008 rad
Same, with 3x the offset and noise        0.20 m    0.017 rad
Same, without learning the offset         0.66 m    0.056 rad
Same, with a perfect gyro                 0.09 m    0.004 rad
========================================  ========  =========

The heading is scored against the true yaw, not the GPS course: through these turns the
direction of travel and the yaw differed by up to 0.02 rad, more than the gyro's error.

The bicycle model assumes the tyres do not slip; in steady turns the car turned about
2 % less than the model said. A gyro measures the turn itself, whatever the tyres did.
Both estimators read :attr:`~avnav.core.common.SensorFrame.speed` as the rear-axle
centre's speed. Measured at the front axle instead, it reads 3 % high in these turns and
doubles the bicycle model's heading error.

**Flat roads.** Both estimators move the car in the road's plane: the wheels measure
distance along the road surface, and a gyro on the body's vertical axis measures
rotation about the road's normal. On a grade of angle ``theta`` both differ from the
horizontal motion by a factor of about ``cos(theta)``, 0.5 % on a 10 % grade, below the
errors above. Gravity does not act on a gyro, so a standstill on a slope still teaches
the offset correctly. The project's worlds are flat.

The bicycle model works about the rear-axle centre, which is the vehicle frame's origin
(see :mod:`avnav.core.common.types`)::

    yaw rate = v * tan(delta) / L

Holding ``v`` and ``delta`` from the start of a tick, the rear axle follows a circular
arc of curvature ``tan(delta) / L``. :class:`BicycleEgoMotion` returns that arc exactly
rather than the lecture's first-order Euler step ``(v * dt, 0, yaw rate * dt)``. The two
agree to first order, and the exact arc stays exact when many ticks are composed. The
inputs held over a tick are the ones read at its start: that is what was acting on the
car during the interval.
"""

from __future__ import annotations

import math

from avnav.core.common import EgoMotion, SensorFrame


class GyroOdometryEgoMotion:
    """Estimate the vehicle's motion from wheel speed and the gyro's yaw rate.

    Implements :class:`avnav.core.pipeline.EgoMotionSource`, so it plugs into the live
    runner with ``--ego-motion avnav.core.localisation.ego_motion:GyroOdometryEgoMotion``.

    Each tick moves the rear axle along an arc: the distance is the mean of the two
    speed readings times the interval, the heading change the mean of the two yaw-rate
    readings, less the gyro's offset, times the interval. Both are measurements of
    continuous signals, so the trapezoidal rule integrates them to second order.

    **Gyro offset.** A gyro reads a small rate even when the car is not turning, and
    integrating that rate turns the estimated heading steadily. A car whose wheels are
    stopped cannot be turning, so every reading taken at a standstill is offset alone:
    the estimator averages those readings into :attr:`gyro_bias_rps` and subtracts it
    (a zero-velocity update), and reports no heading change for a stopped tick.

    **Without a yaw rate** on both of a tick's frames, the tick falls back to the
    bicycle model, and :attr:`last_source` says so.

    Args:
        max_gap_s: Longest interval treated as one tick; over a longer gap the motion
            is reported as unavailable rather than guessed.
        standstill_speed_mps: Below this wheel speed on both frames the car is taken to
            be stopped. At full lock, 0.01 m/s turns the BmwX5 by under 0.002 rad/s,
            well below the offsets being learned. Zero turns offset learning off.
        bias_window_s: The offset is the mean of every stopped reading until there are
            this many seconds of them, then a moving average over that long, so a
            slowly wandering offset is followed.

    Raises:
        ValueError: If a parameter is not finite, ``max_gap_s`` or ``bias_window_s``
            is not positive, or ``standstill_speed_mps`` is negative.
    """

    def __init__(
        self,
        *,
        max_gap_s: float = 0.1,
        standstill_speed_mps: float = 0.01,
        bias_window_s: float = 10.0,
    ) -> None:
        if not math.isfinite(standstill_speed_mps) or standstill_speed_mps < 0.0:
            raise ValueError(
                f"standstill_speed_mps must be finite and non-negative, got {standstill_speed_mps}"
            )
        if not math.isfinite(bias_window_s) or bias_window_s <= 0.0:
            raise ValueError(f"bias_window_s must be finite and positive, got {bias_window_s}")
        self._bicycle = BicycleEgoMotion(max_gap_s=max_gap_s)
        self.max_gap_s = max_gap_s
        self.standstill_speed_mps = standstill_speed_mps
        self.bias_window_s = bias_window_s
        self._previous: SensorFrame | None = None
        self.gyro_bias_rps = 0.0
        """The learned gyro offset, rad/s; zero until the car has stood still."""
        self._stopped_s = 0.0
        self.last_source: str | None = None
        """What the last motion came from: ``"gyro"``, ``"stopped"``, ``"bicycle"``, or
        ``None`` on the first call and for a zero-length interval."""
        self.last_yaw_rate_residual_rps = math.nan
        """Gyro yaw rate less the bicycle model's on the last tick, rad/s, or NaN.

        A health signal for logs: a few per cent of the yaw rate in a turn is the
        tyres' slip, much more is a fault in one of the two sources.
        """

    def reset(self) -> None:
        """Forget the previous tick and the learned offset, for a new run."""
        self._bicycle.reset()
        self._previous = None
        self._forget_bias()

    def _forget_bias(self) -> None:
        self.gyro_bias_rps = 0.0
        self._stopped_s = 0.0

    def update(self, frame: SensorFrame) -> EgoMotion | None:
        """Return the motion since the previous call.

        Args:
            frame: The current tick's sensor frame. Its speed and ``yaw_rate_rps`` are
                read, and for the fallback its ``steering_rad`` and ``vehicle``.

        Returns:
            ``None`` on the first call. Otherwise the motion of the vehicle origin from
            the previous frame's time to this one, or
            :meth:`~avnav.core.common.EgoMotion.unavailable` with a reason when it
            cannot be estimated honestly.
        """
        model = self._bicycle.update(frame)  # Every tick, so its own history stays in step.
        previous, self._previous = self._previous, frame
        self.last_source = None
        self.last_yaw_rate_residual_rps = math.nan
        if previous is None:
            return None
        t_from, t_to = previous.timestamp, frame.timestamp
        if t_to < t_from:
            # A restarted clock (a Webots world reset) starts a new run, as reset() does;
            # the bicycle model has already started its own.
            self._forget_bias()
            return None
        dt = t_to - t_from
        if dt > self.max_gap_s:
            return EgoMotion.unavailable(t_from, t_to, "gap_too_long")
        if dt == 0.0:
            # A repeated timestamp (a duplicated or cached frame): no time passed, so the
            # car did not move. Rates cannot be formed, and nothing is learned from it.
            return EgoMotion(t_from, t_to, 0.0, 0.0, 0.0, valid=True)
        if not (_usable(previous.yaw_rate_rps) and _usable(frame.yaw_rate_rps)):
            self.last_source = "bicycle"
            return model
        if not (math.isfinite(previous.speed) and math.isfinite(frame.speed)):
            return EgoMotion.unavailable(t_from, t_to, "speed_unknown")

        yaw_rate = 0.5 * (previous.yaw_rate_rps + frame.yaw_rate_rps)
        distance = 0.5 * (previous.speed + frame.speed) * dt
        if max(abs(previous.speed), abs(frame.speed)) < self.standstill_speed_mps:
            self._learn_bias(yaw_rate, dt)
            self.last_source = "stopped"
            return EgoMotion(t_from, t_to, distance, 0.0, 0.0, valid=True)

        dpsi = (yaw_rate - self.gyro_bias_rps) * dt
        if abs(dpsi) > math.pi:
            return EgoMotion.unavailable(t_from, t_to, "yaw_rate_out_of_range")
        self.last_source = "gyro"
        if model is not None and model.valid:
            self.last_yaw_rate_residual_rps = (dpsi - model.dpsi_rad) / dt
        dx, dy = _arc(distance, dpsi)
        return EgoMotion(t_from, t_to, dx, dy, dpsi, valid=True)

    def _learn_bias(self, yaw_rate: float, dt: float) -> None:
        """Fold one stopped reading into the offset: a mean, then a moving average."""
        self._stopped_s += dt
        weight = dt / min(self._stopped_s, self.bias_window_s)
        self.gyro_bias_rps += weight * (yaw_rate - self.gyro_bias_rps)


def _usable(reading: float | None) -> bool:
    return reading is not None and math.isfinite(reading)


class BicycleEgoMotion:
    """Estimate the vehicle's motion between consecutive control ticks.

    Implements :class:`avnav.core.pipeline.EgoMotionSource`, so it plugs into the live
    runner with ``--ego-motion avnav.core.localisation.ego_motion:BicycleEgoMotion``.

    Args:
        max_gap_s: Longest interval treated as one tick. Over a longer gap (a dropped
            step, a paused controller) holding the inputs constant is not defensible,
            so the motion is reported as unavailable rather than guessed.

    Raises:
        ValueError: If ``max_gap_s`` is not finite and positive.
    """

    def __init__(self, *, max_gap_s: float = 0.1) -> None:
        if not math.isfinite(max_gap_s) or max_gap_s <= 0.0:
            raise ValueError(f"max_gap_s must be finite and positive, got {max_gap_s}")
        self.max_gap_s = max_gap_s
        self._previous: SensorFrame | None = None

    def reset(self) -> None:
        """Forget the previous tick, for a new run or a simulation reset."""
        self._previous = None

    def update(self, frame: SensorFrame) -> EgoMotion | None:
        """Return the motion since the previous call.

        Args:
            frame: The current tick's sensor frame. Its speed, ``steering_rad`` and
                ``vehicle`` are read and held until the next call.

        Returns:
            ``None`` on the first call. Otherwise the motion of the vehicle origin from
            the previous frame's time to this one, or
            :meth:`~avnav.core.common.EgoMotion.unavailable` with a reason when it
            cannot be estimated honestly.
        """
        previous, self._previous = self._previous, frame
        if previous is None:
            return None
        t_from, t_to = previous.timestamp, frame.timestamp
        if t_to < t_from:
            # A restarted clock (a Webots world reset): this is the first tick of a new
            # run, exactly as after reset().
            return None
        dt = t_to - t_from
        if dt > self.max_gap_s:
            return EgoMotion.unavailable(t_from, t_to, "gap_too_long")
        if previous.steering_rad is None or not math.isfinite(previous.steering_rad):
            return EgoMotion.unavailable(t_from, t_to, "steering_unknown")
        if previous.vehicle is None:
            return EgoMotion.unavailable(t_from, t_to, "wheelbase_unknown")
        if not math.isfinite(previous.speed):
            return EgoMotion.unavailable(t_from, t_to, "speed_unknown")
        if abs(previous.steering_rad) >= math.pi / 2:
            return EgoMotion.unavailable(t_from, t_to, "steering_out_of_range")

        dx, dy, dpsi = arc_step(
            previous.speed, previous.steering_rad, previous.vehicle.wheelbase_m, dt
        )
        return EgoMotion(t_from, t_to, dx, dy, dpsi, valid=True)


def arc_step(
    speed_mps: float, steering_rad: float, wheelbase_m: float, dt_s: float
) -> tuple[float, float, float]:
    """Move the rear axle along the bicycle model's arc for one interval.

    Args:
        speed_mps: Speed along the heading, held for the interval; negative reverses.
        steering_rad: Front-wheel angle, positive to the left, held for the interval.
        wheelbase_m: Distance from the rear axle to the front axle.
        dt_s: Length of the interval.

    Returns:
        ``(dx, dy, dpsi)``: where the rear axle ends up in the frame it started in
        (ISO 8855, x forward, y left) and the heading change, positive to the left.
    """
    distance = speed_mps * dt_s
    dpsi = distance * math.tan(steering_rad) / wheelbase_m
    return (*_arc(distance, dpsi), dpsi)


def _arc(distance_m: float, dpsi_rad: float) -> tuple[float, float]:
    """End point ``(dx, dy)`` of an arc of this length that turns by ``dpsi_rad``."""
    if abs(dpsi_rad) < 1e-9:
        # Straight line: the arc's limit, and avoids dividing by a vanishing angle.
        return distance_m, 0.0
    radius = distance_m / dpsi_rad  # Signed: positive turns left.
    return radius * math.sin(dpsi_rad), radius * (1.0 - math.cos(dpsi_rad))

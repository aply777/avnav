"""A satellite receiver's errors, added to the exact Webots GPS for the core. Workstream E.

Every avnav world mounts ``GPS {}`` with its default fields, which in Webots means no
noise: read as it is, the ego GPS is simulator ground truth, and it stays an evaluation
log (:meth:`~avnav.adapters.webots_adapter.WebotsAdapter.ground_truth_position`). A car
does carry a receiver, though, and Week 7 teaches using one: odometry predicts the
motion at 100 Hz and drifts without bound, and a fix at 1 to 10 Hz corrects it (slides
13, 17 and 18; Lab 8 Optional B). So, as for the gyro, the adapter makes the reading a
real sensor's before the core sees it, and what the core gets is a
:class:`~avnav.core.common.types.GpsFix`. It is for where the car is on the map (#62),
never for steering.

**The model,** per axis, for each fix: the exact position plus a bias plus white noise.

- The white noise is drawn afresh for every fix, ``white_std_m`` (1.5 m).
- The bias wanders, as multipath and atmospheric delay do over tens of seconds: a
  first-order Gauss-Markov process with a stationary 1-sigma of ``bias_std_m`` (2.0 m) and
  a correlation time of ``bias_tau_s`` (60 s). Between fixes ``dt`` apart it moves as
  ``b <- phi * b + sqrt(1 - phi**2) * bias_std_m * n`` with ``phi = exp(-dt / bias_tau_s)``
  and ``n`` standard normal, so its spread stays ``bias_std_m``. It starts from that
  spread too.
- Together that is :attr:`NoisyGpsReceiver.std_m`, 2.5 m per axis, which every fix
  states. That is a consumer receiver's metre-level error, without RTK corrections.
- A fix comes every ``1 / rate_hz`` seconds of simulation time (5 Hz), on a fixed
  schedule from the first one. There is no heading.
- ``outages`` are windows of simulation time with no fixes, like a tunnel, to show a
  filter coasting on odometry.

Seeded, with a generator of its own, so a run repeats exactly and the gyro's noise is
the same with or without a receiver.

**For a filter fusing these fixes** (Weiyi, #67): ``std_m`` is each fix's error on its
own. Successive fixes share most of the bias, so at 5 Hz they are far from independent,
and a filter that treats them as independent measurements grows overconfident. Either
carry the bias in the state, as a Gauss-Markov term with this ``bias_std_m`` and
``bias_tau_s``, and take only the white part as the measurement noise; or use fixes
seconds apart, with their whole ``std_m``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from avnav.core.common import GpsFix

GPS_RATE_HZ = 5.0
"""Fixes per second of simulation time: within Week 7's 1 to 10 Hz."""

GPS_WHITE_STD_M = 1.5
"""Per-fix white noise, 1-sigma per axis, metres."""

GPS_BIAS_STD_M = 2.0
"""Stationary 1-sigma of the wandering bias, per axis, metres."""

GPS_BIAS_TAU_S = 60.0
"""Correlation time of the bias, seconds."""

_SCHEDULE_SLACK_S = 1e-6
"""How early a tick may come and still take a due fix, against clock rounding."""


class NoisyGpsReceiver:
    """Turns the exact position into the fixes a real receiver would report.

    Args:
        rate_hz: Fixes per second of simulation time.
        white_std_m: Per-fix white noise, 1-sigma per axis.
        bias_std_m: Stationary 1-sigma of the wandering bias, per axis.
        bias_tau_s: Correlation time of the bias.
        outages: ``(start_s, end_s)`` windows of simulation time with no fixes.
        seed: Seeds the receiver's own noise; ``None`` draws one.

    Raises:
        ValueError: For a rate outside (0, 100] Hz, a noise that is negative or not
            finite, both noises zero, a correlation time that is not positive, or an
            outage that ends before it starts.
    """

    def __init__(
        self,
        *,
        rate_hz: float = GPS_RATE_HZ,
        white_std_m: float = GPS_WHITE_STD_M,
        bias_std_m: float = GPS_BIAS_STD_M,
        bias_tau_s: float = GPS_BIAS_TAU_S,
        outages: Sequence[tuple[float, float]] = (),
        seed: int | None = 0,
    ) -> None:
        if not (math.isfinite(rate_hz) and 0.0 < rate_hz <= 100.0):
            raise ValueError(f"rate_hz must be in (0, 100], got {rate_hz}")
        for name, value in (("white_std_m", white_std_m), ("bias_std_m", bias_std_m)):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")
        if white_std_m == 0.0 and bias_std_m == 0.0:
            raise ValueError("a receiver with no noise is ground truth; give it some")
        if not (math.isfinite(bias_tau_s) and bias_tau_s > 0.0):
            raise ValueError(f"bias_tau_s must be finite and positive, got {bias_tau_s}")
        for start, end in outages:
            if not (math.isfinite(start) and math.isfinite(end) and start <= end):
                raise ValueError(f"an outage must run forwards, got ({start}, {end})")
        self.rate_hz = rate_hz
        self.white_std_m = white_std_m
        self.bias_std_m = bias_std_m
        self.bias_tau_s = bias_tau_s
        self.outages = tuple(outages)
        self._rng = np.random.default_rng(seed)
        self._bias: np.ndarray | None = None
        self._bias_s = 0.0  # When the bias was last moved on.
        self._next_fix_s: float | None = None

    @property
    def std_m(self) -> float:
        """The 1-sigma error per axis that each fix states: bias and white noise together."""
        return math.hypot(self.white_std_m, self.bias_std_m)

    def fix(self, timestamp: float, x_m: float, y_m: float) -> GpsFix | None:
        """The fix for this tick, from the exact position, or ``None`` when none is due.

        ``None`` too during an outage, or when the exact position is not finite, as
        before the first GPS reading.
        """
        if not (math.isfinite(timestamp) and math.isfinite(x_m) and math.isfinite(y_m)):
            return None
        if self._next_fix_s is not None and timestamp < self._next_fix_s - _SCHEDULE_SLACK_S:
            return None
        period = 1.0 / self.rate_hz
        if self._next_fix_s is None:
            self._next_fix_s = timestamp
        while self._next_fix_s <= timestamp + _SCHEDULE_SLACK_S:
            self._next_fix_s += period
        if any(start <= timestamp <= end for start, end in self.outages):
            return None
        bias = self._move_bias(timestamp)
        white = self._rng.normal(0.0, self.white_std_m, size=2)
        return GpsFix(
            x_m=x_m + float(bias[0] + white[0]),
            y_m=y_m + float(bias[1] + white[1]),
            timestamp=timestamp,
            std_m=self.std_m,
        )

    def _move_bias(self, timestamp: float) -> np.ndarray:
        """Move the bias on to ``timestamp`` and return it."""
        if self._bias is None:
            self._bias = self._rng.normal(0.0, self.bias_std_m, size=2)
        else:
            phi = math.exp(-max(timestamp - self._bias_s, 0.0) / self.bias_tau_s)
            step = self._rng.normal(0.0, self.bias_std_m, size=2)
            self._bias = phi * self._bias + math.sqrt(1.0 - phi * phi) * step
        self._bias_s = timestamp
        return self._bias

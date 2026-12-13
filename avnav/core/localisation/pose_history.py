"""The vehicle's recent path, kept so motion between any two recent times can be asked for.

An :class:`~avnav.core.pipeline.EgoMotionSource` answers one question: how did the car
move since the previous tick. Some consumers need the motion between two older times. A
lane result computed on a background thread from a frame captured 0.2 s ago has to be
moved to where the car is now, and a consumer that skips ticks wants the motion since it
last looked. :class:`PoseHistory` composes each tick's motion into poses in one odometry
frame, keeps the last few seconds of them, and answers :meth:`PoseHistory.motion_between`
any two of their times. Workstream E.

The odometry frame is arbitrary and drifts (Week 7: dead reckoning accumulates error), so
only differences between poses are given out, never the poses themselves. Over the few
seconds kept here that drift is small; see ``tools/validate_ego_motion.py``.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from avnav.core.common import EgoMotion

TIME_TOLERANCE_S = 1e-6
"""Two timestamps this close are the same tick: frame times are compared, not computed."""


@dataclass(frozen=True)
class _Pose:
    t: float
    x: float
    y: float
    psi: float  # Unwrapped, so composing many ticks never jumps by 2 pi.
    chain: int  # Poses are comparable only within one unbroken chain of valid motion.


class PoseHistory:
    """Recent vehicle poses, composed from consecutive ego-motion.

    Feed it every tick's motion with :meth:`add`, in time order. Only an unbroken chain
    of valid motions is composed: an invalid motion, or one that does not start where the
    previous one ended, starts a new chain, and a question across the break is answered
    as unavailable, because the car moved by an unknown amount in between.

    Args:
        horizon_s: How many seconds of poses to keep.

    Raises:
        ValueError: If ``horizon_s`` is not finite and positive.
    """

    def __init__(self, *, horizon_s: float = 3.0) -> None:
        if not math.isfinite(horizon_s) or horizon_s <= 0.0:
            raise ValueError(f"horizon_s must be finite and positive, got {horizon_s}")
        self.horizon_s = horizon_s
        self._poses: deque[_Pose] = deque()
        self._chain = 0

    def reset(self) -> None:
        """Forget every pose, for a new run."""
        self._poses.clear()

    def add(self, motion: EgoMotion | None) -> None:
        """Append the pose at the end of one tick's motion.

        Args:
            motion: The motion an ego-motion source returned for this tick. ``None``
                (the source's first tick) adds nothing.
        """
        if motion is None:
            return
        last = self._poses[-1] if self._poses else None
        if last is not None and motion.t_from_s < last.t - TIME_TOLERANCE_S:
            self.reset()  # The clock went back: a new run.
            last = None
        if not motion.valid:
            self._start_chain(motion.t_to_s)
        else:
            if last is None or abs(motion.t_from_s - last.t) > TIME_TOLERANCE_S:
                last = self._start_chain(motion.t_from_s)
            cosine, sine = math.cos(last.psi), math.sin(last.psi)
            self._poses.append(
                _Pose(
                    t=motion.t_to_s,
                    x=last.x + cosine * motion.dx_m - sine * motion.dy_m,
                    y=last.y + sine * motion.dx_m + cosine * motion.dy_m,
                    psi=last.psi + motion.dpsi_rad,
                    chain=last.chain,
                )
            )
        while self._poses[0].t < self._poses[-1].t - self.horizon_s - TIME_TOLERANCE_S:
            self._poses.popleft()

    def motion_between(self, t_from_s: float, t_to_s: float) -> EgoMotion:
        """Return how the vehicle moved between two kept times.

        Args:
            t_from_s: An earlier tick's time, in seconds.
            t_to_s: A later (or the same) tick's time, in seconds.

        Returns:
            The motion of the vehicle frame from ``t_from_s`` to ``t_to_s``, as the
            ego-motion source would have reported it over that interval. Unavailable
            with reason ``"outside_history"`` when either time is not a kept tick, or
            ``"broken_history"`` when the motion between them is not known throughout.

        Raises:
            ValueError: If ``t_to_s`` precedes ``t_from_s``.
        """
        start, end = self._find(t_from_s), self._find(t_to_s)
        if start is None or end is None:
            return EgoMotion.unavailable(t_from_s, t_to_s, "outside_history")
        if start.chain != end.chain:
            return EgoMotion.unavailable(t_from_s, t_to_s, "broken_history")
        cosine, sine = math.cos(start.psi), math.sin(start.psi)
        dx, dy = end.x - start.x, end.y - start.y
        return EgoMotion(
            t_from_s,
            t_to_s,
            cosine * dx + sine * dy,
            -sine * dx + cosine * dy,
            _wrap(end.psi - start.psi),
            valid=True,
        )

    def _start_chain(self, t: float) -> _Pose:
        self._chain += 1
        pose = _Pose(t=t, x=0.0, y=0.0, psi=0.0, chain=self._chain)
        self._poses.append(pose)
        return pose

    def _find(self, t: float) -> _Pose | None:
        # The newest pose at a time wins: a chain restarted at t replaces the one before.
        for pose in reversed(self._poses):
            if abs(pose.t - t) <= TIME_TOLERANCE_S:
                return pose
        return None


def _wrap(angle: float) -> float:
    """Wrap an angle into ``[-pi, pi]``."""
    return math.atan2(math.sin(angle), math.cos(angle))

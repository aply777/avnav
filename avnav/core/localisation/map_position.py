"""Position along a planned road-map route without simulator ground truth (#62, N4).

The route planner says which chains the car will drive, and the ego-motion estimator
says how far the rear axle moved.  :class:`MapPositionTracker` combines those permitted
run-time inputs to report the current chain and distance along it.  A completed crossing
snaps the estimate to the start of the next planned chain; while a crossing is active,
its motion is not charged to either road chain.

This is Week 7's prediction step: internal wheel odometry is integrated at the control
rate.  It deliberately does not read the noise-free Webots pose, road recognition
objects, or lane geometry.  A coarse noisy-GPS correction (Week 7 slide 18; Lab 8
Optional B) can be added without changing the odometry-and-crossing contract; Issue #62
explicitly accepts this simpler form as N4's minimum.

The map is also monitored rather than trusted blindly.  If the car travels farther than
a planned chain's length plus a configured base margin and a conservative curve
allowance, :attr:`MapPosition.mismatch` latches true.  Before the final chain this means
the navigator missed the expected crossing; on the final chain it means the car has
travelled beyond the planned map route.  The allowance matters because map lengths
follow the road centre while the car follows an offset lane, whose arc is longer or
shorter through a bend.  The pipeline can then stop the car instead of continuing beyond
an unrecognised, wrongly mapped or finished route.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from avnav.core.common import EgoMotion
from avnav.core.navigation.route_planner import Leg, Place, RoadMap, RoutePlan


@dataclass(frozen=True)
class MapPosition:
    """The estimated place on the planned route, for telemetry and safety monitoring."""

    chain: str
    distance_m: float
    expected_intersection: str | None
    completed_crossings: int
    valid: bool
    mismatch: bool = False
    reason: str | None = None


class MapPositionTracker:
    """Integrate ego-motion along the chains of one :class:`RoutePlan`.

    Args:
        road_map: The topology and chain lengths loaded by the route planner.
        start: The start road and the node the car drives towards.  With no absolute
            position sensor, the estimate begins at that road's start along the driven
            direction.  A completed crossing anchors which planned chain comes next and
            resets its odometric distance when the navigator hands over; that handover
            can be inside the next mapped chain, so it is not an exact distance anchor.
        plan: The A* plan whose chains and intersections the navigator follows.
        mismatch_margin_m: Extra travel allowed beyond each planned chain before the map
            is declared inconsistent.  This covers the unknown initial offset within the
            start road, navigator handover inside later chains and ordinary odometry
            error.
        max_road_centre_offset_m: Conservative bound on the driven lane's distance from
            the road centre used by the map.  Each road's circular-arc angle is recovered
            from its mapped length and end-point chord, and this offset times the chain's
            accumulated absolute angle is added to the mismatch margin.  The 10 m default
            covers the city lane centre's measured offset of about 8.1 m.

    ``mismatch`` is latched until :meth:`reset`; a later crossing must not silently make
    a map inconsistency safe.  Invalid ego-motion makes the position invalid until a
    completed crossing anchors it again, but does not by itself claim the map is wrong.
    """

    def __init__(
        self,
        road_map: RoadMap,
        start: Place,
        plan: RoutePlan,
        *,
        mismatch_margin_m: float = 15.0,
        max_road_centre_offset_m: float = 10.0,
    ) -> None:
        if not math.isfinite(mismatch_margin_m) or mismatch_margin_m < 0.0:
            raise ValueError("mismatch_margin_m must be finite and non-negative")
        if not math.isfinite(max_road_centre_offset_m) or max_road_centre_offset_m < 0.0:
            raise ValueError("max_road_centre_offset_m must be finite and non-negative")
        self.road_map = road_map
        self.start = start
        self.plan = plan
        self.mismatch_margin_m = mismatch_margin_m
        self.max_road_centre_offset_m = max_road_centre_offset_m
        self._legs, self._start_distance_m = _route_legs(road_map, start, plan)
        self._mismatch_limits_m = tuple(
            leg.chain.length_m
            + mismatch_margin_m
            + max_road_centre_offset_m * _chain_turn_radians(leg)
            for leg in self._legs
        )
        self.reset()

    def reset(self) -> None:
        """Return to the plan's start, as on a new run or a backwards Webots clock."""
        self._leg_index = 0
        self._distance_m = self._start_distance_m
        self._motion_healthy = True
        self._mismatch = False

    @property
    def position(self) -> MapPosition:
        """The current immutable estimate."""
        expected = (
            self.plan.intersections[self._leg_index]
            if self._leg_index < len(self.plan.intersections)
            else None
        )
        reason = "map_mismatch" if self._mismatch else None
        if not self._motion_healthy and reason is None:
            reason = "ego_motion_unavailable"
        return MapPosition(
            chain=self._legs[self._leg_index].chain.id,
            distance_m=self._distance_m,
            expected_intersection=expected,
            completed_crossings=self._leg_index,
            valid=self._motion_healthy and not self._mismatch,
            mismatch=self._mismatch,
            reason=reason,
        )

    def update(
        self,
        motion: EgoMotion | None,
        *,
        crossing_active: bool = False,
        crossing_completed: bool = False,
    ) -> MapPosition:
        """Advance one control tick and return the new estimate.

        ``crossing_completed`` takes precedence over ``motion`` because that tick's
        displacement belongs to the intersection path, not the road chain being left.
        A completion earlier than the mapped chain length is accepted and anchors the
        next chain at zero.  An extra completion after the final planned intersection,
        or travel beyond the final chain's mismatch limit, is a route/map mismatch.
        """
        if not isinstance(crossing_active, bool) or not isinstance(crossing_completed, bool):
            raise TypeError("crossing flags must be bool")
        if crossing_active and crossing_completed:
            raise ValueError("a crossing cannot be active and completed on the same tick")
        if self._mismatch:
            return self.position
        if crossing_completed:
            if self._leg_index >= len(self.plan.intersections):
                self._mismatch = True
                return self.position
            self._leg_index += 1
            self._distance_m = 0.0
            self._motion_healthy = True
            return self.position
        if crossing_active:
            return self.position
        if motion is None:
            return self.position
        if not motion.valid:
            self._motion_healthy = False
            return self.position
        if self._motion_healthy:
            self._distance_m = max(0.0, self._distance_m + _signed_distance(motion))
        if self._distance_m > self._mismatch_limits_m[self._leg_index]:
            self._mismatch = True
        return self.position


def _route_legs(road_map: RoadMap, start: Place, plan: RoutePlan) -> tuple[tuple[Leg, ...], float]:
    """Orient the plan's chains and return the distance to the start road's beginning."""
    if not plan.chains:
        raise ValueError("a map-position plan needs at least one chain")
    if len(plan.chains) != len(plan.intersections) + 1:
        raise ValueError("a route plan needs one more chain than crossed intersections")
    first, start_index = road_map.leg(start)
    if first.chain.id != plan.chains[0]:
        raise ValueError("the route plan's first chain does not contain the start place")
    legs = [first]
    for node, chain_id in zip(plan.intersections, plan.chains[1:], strict=True):
        previous = legs[-1]
        if previous.to[0] != node:
            raise ValueError(f"route reaches {previous.to[0]}, not planned intersection {node}")
        try:
            chain = road_map.chains[chain_id]
        except KeyError as error:
            raise ValueError(f"route plan names unknown chain {chain_id}") from error
        if chain.start[0] == node:
            legs.append(Leg(chain, forwards=True))
        elif chain.end[0] == node:
            legs.append(Leg(chain, forwards=False))
        else:
            raise ValueError(f"chain {chain_id} does not leave intersection {node}")
    start_distance_m = sum(first.lengths_m[:start_index])
    return tuple(legs), start_distance_m


def _signed_distance(motion: EgoMotion) -> float:
    """Arc distance travelled, positive forwards and negative in reverse."""
    chord = math.hypot(motion.dx_m, motion.dy_m)
    if chord == 0.0:
        return 0.0
    angle = abs(motion.dpsi_rad)
    if angle < 1e-9:
        distance = chord
    else:
        half_sine = math.sin(angle / 2.0)
        distance = chord if abs(half_sine) < 1e-12 else chord * angle / (2.0 * half_sine)
    return math.copysign(distance, motion.dx_m)


def _chain_turn_radians(leg: Leg) -> float:
    """Conservative accumulated bend angle from each mapped road's arc and chord.

    ``build_road_map.py`` represents each road as a straight or circular segment.  For a
    circular arc of length ``s``, chord ``c`` and angle ``a``,
    ``c / s = 2 sin(a / 2) / a``.  That ratio decreases monotonically from one to zero
    over zero to a full turn, so bisection recovers ``a`` without simulator geometry.
    Direction does not matter because the lane-length uncertainty uses absolute angle.
    """
    total = 0.0
    for length_m, start, end in zip(leg.lengths_m, leg.points[:-1], leg.points[1:], strict=True):
        if not math.isfinite(length_m) or length_m <= 0.0:
            raise ValueError("map-position road lengths must be finite and positive")
        ratio = min(1.0, math.dist(start, end) / length_m)
        if ratio >= 1.0 - 1e-6:
            continue
        low, high = 0.0, 2.0 * math.pi
        for _ in range(60):
            angle = (low + high) / 2.0
            chord_ratio = 2.0 * math.sin(angle / 2.0) / angle
            if chord_ratio > ratio:
                low = angle
            else:
                high = angle
        total += (low + high) / 2.0
    return total

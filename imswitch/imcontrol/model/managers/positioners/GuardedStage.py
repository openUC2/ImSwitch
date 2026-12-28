"""Stage side of the lens protection (model/objective_guard.py).

``GuardedStageMixin`` lets a stage manager ask, before anything moves, whether the way there
brings a lens too close to the sample or its holder. The ObjectiveController attaches the
guard; without one, or with it switched off, no move is refused here.

What is checked is the way, not only the target: XY and Z of one command run at the same time
at their own speeds, so the lens may be anywhere in the box between start and target.
Retracting Z on its own is always allowed.

Commands come from many threads. What keeps them safe together:

* ``_guardMutex`` is held from the check of a motion until the board has taken it, so that the
  next one is checked against it. A Stop does not wait for it.
* ``_ways``: where an axis may be until its motion is over, which is anywhere between where it
  was and where it goes. An axis that moves without one is driven with the gamepad.
* What waits for its turn does not start any more once its axes were stopped (``guardAsk``).

All coordinates are device frame (µm), like the travel limits.
"""
import math
import threading
from typing import Any, Dict, List, NamedTuple, Optional

from imswitch.imcontrol.model.objective_guard import Limit, ObjectiveGuard
from .PositionerManager import StageLimitError

GUARD_REASON = "objectiveGuard"
GUARD_AXES = ("X", "Y", "Z", "A")
TURRET_FINE_UM = 1000.0     # A moves this close to a slot only centre its lens in the beam
JOG_REACH_UM = 200000.0     # how far an axis may get that has no target
ARRIVED_UM = 5.0            # an axis this close to its target has got there
NOT_HOMED = ("Z was not homed since the motor board started, so the distance to the sample is not known. "
             "Home Z first.")


class _Way(NamedTuple):
    """Where an axis may be until its motion is over."""
    lo: float
    hi: float
    asked: Dict[str, object]        # guardAsk() of the motion
    goal: Optional[float] = None    # where it ends, None: not known (a jog, homing, a scan)
    motion: Any = None              # uc2rest.motor.Move, None: the board has not said that it has it

    @property
    def over(self) -> bool:
        return self.motion is not None and self.motion.end is not None


class GuardedStageMixin:
    supportsObjectiveGuard = True
    objectiveGuard: Optional[ObjectiveGuard] = None
    turretPositions = None      # [A of slot 0, A of slot 1] (user µm), None: no turret motor

    def __new__(cls, *args, **kwargs):      # not __init__: the managers' constructors move already
        self = super().__new__(cls)
        self._guardMutex = threading.RLock()
        self._ways: Dict[str, _Way] = {}        # changed only under the mutex
        self._stops: Dict[str, object] = {}     # {axis: another object after every Stop}
        return self

    def attachObjectiveGuard(self, guard, turretPositions=None):
        """Protect this stage with ``guard``; ``turretPositions``: the slots' A (user µm)."""
        self.objectiveGuard = guard
        self.turretPositions = list(turretPositions) if turretPositions else None

    # ------------------------------------------- what a stage with a board has to say

    def _guardLook(self):
        """Ask the board where the axes are now, the gamepad may have moved them. StageLimitError
        when it does not know: then nothing moves."""

    def _isMoving(self, axis) -> bool:
        return False

    def _zLost(self) -> bool:
        """Z was not homed since its motor board started: its position means nothing."""
        return False

    def _homeSide(self, axis) -> int:
        """The side on which ``axis`` homes, -1 or 1; it is at 0 there. 0: nobody knows."""
        return 0

    def _device(self, axis) -> float:
        """Where ``axis`` was reported last."""
        return float(self._position.get(axis, 0)) + self._guardOffset(axis)

    # ------------------------------------------------------------------ state

    def _guardOffset(self, axis) -> float:
        return float((getattr(self, "stageOffsetPositions", None) or {}).get(axis, 0) or 0)

    def guardState(self) -> Optional[ObjectiveGuard]:
        """The guard with this stage's Z direction, offset and travel, or None."""
        guard = self.objectiveGuard
        if guard is None:
            return None
        travel = [getattr(self, name, {}).get(ax) for name in ("minPos", "maxPos") for ax in ("X", "Y")]
        known = all(v is not None and math.isfinite(v) for v in travel)
        guard.setFrame(self.zTowardSign, self._guardOffset("Z"), tuple(travel) if known else None)
        return guard

    def _activeGuard(self) -> Optional[ObjectiveGuard]:
        guard = self.objectiveGuard
        return self.guardState() if guard is not None and guard.active else None

    @property
    def _guardAxes(self) -> List[str]:
        """The axes that matter for the lenses."""
        return [ax for ax in GUARD_AXES if ax in self._position and (ax != "A" or self.turretPositions)]

    def _byHand(self, axis) -> bool:
        """The gamepad drives ``axis``."""
        way = self._ways.get(axis)
        return (way is None or way.over) and self._isMoving(axis)

    def _guardRange(self, axis):
        """(lo, hi): where ``axis`` may be right now."""
        way = self._ways.get(axis)
        if way is not None and not way.over:
            return way.lo, way.hi
        here = self._device(axis)
        if not self._byHand(axis):
            return here, here
        towards = here + self.zTowardSign * JOG_REACH_UM
        if axis == "Z":         # back from the sample it only gets safer
            return min(here, towards), max(here, towards)
        return here - JOG_REACH_UM, here + JOG_REACH_UM

    def guardRect(self, targets=None):
        """(x0, y0, x1, y1) the stage covers on the way to ``targets`` {axis: µm or (lo, hi)}."""
        (x0, x1), (y0, y1) = (self._reach(ax, targets or {}) for ax in ("X", "Y"))
        return x0, y0, x1, y1

    def _reach(self, axis, targets, at=None):
        lo, hi = (at[axis], at[axis]) if at and axis in at else self._guardRange(axis)
        target = targets.get(axis)
        if target is None:
            return lo, hi
        ends = target if isinstance(target, tuple) else (target,)
        return min(lo, *ends), max(hi, *ends)

    @property
    def parkedDistance(self) -> float:
        """How far the second lens stands beside the beam (µm)."""
        turret = self.turretPositions
        return abs(float(turret[1]) - float(turret[0])) if turret and len(turret) > 1 else 0.0

    def guardSlot(self) -> Optional[int]:
        """The slot in the beam: what the objective controller says, as long as the turret
        stands there; None while it turns or was moved by hand."""
        guard = self.objectiveGuard
        slot = guard.slot if guard is not None else None
        if slot is None or not self.turretPositions:
            return slot
        return slot if self._turretAt(slot) else None

    def _turretAt(self, slot) -> bool:
        here = float(self.turretPositions[slot]) + self._guardOffset("A")
        return all(abs(end - here) <= TURRET_FINE_UM * 1.5 for end in self._guardRange("A"))

    def _turretBetween(self) -> bool:
        """The turret turns, or was stopped where no lens is in its place."""
        return bool(self.turretPositions) and not any(map(self._turretAt, range(len(self.turretPositions))))

    def guardLimit(self, targets=None) -> Optional[Limit]:
        """The Z that may not be passed here (or on the way to ``targets``), None: no limit."""
        guard = self.guardState()
        if guard is None:
            return None
        rect = self.guardRect(targets)
        if self._turretBetween():
            return guard.clearZ(rect, self.parkedDistance)
        return guard.limit(rect, self.guardSlot(), self.parkedDistance)

    def guardClearZ(self) -> Optional[Limit]:
        """The Z below which the turret may turn and XY may go anywhere, as far as the axis
        reaches back."""
        guard = self.guardState()
        return None if guard is None else guard.clearZ(self.guardRect(), self.parkedDistance)

    # ----------------------------------------------------------------- checks

    def guardReplacesCeiling(self) -> bool:
        return self.objectiveGuard is not None and self.objectiveGuard.active

    def checkGuard(self, targets):
        """Raise StageLimitError (and tell the UI) when the way to ``targets``
        {axis: device µm or (lo, hi)} brings a lens too close to the sample or its holder."""
        guard = self._activeGuard()
        if guard is None:
            return
        with self._guardMutex:
            self._guardLook()
            message = self._guardRefusal(guard, targets)
        if message:
            raise self._limitBlocked(message, reason=GUARD_REASON, axis="Z")

    def guardLegs(self, targets) -> List[Dict[str, float]]:
        """The order to go to ``targets`` in: one move, or, where only that is safe, the lens
        back first and then XY (or XY first and then the lens up). StageLimitError when no
        order is safe."""
        guard = self._activeGuard()
        if guard is None:
            return [targets]
        with self._guardMutex:
            self._guardLook()
            message = self._guardRefusal(guard, targets)
            if not message:
                return [targets]
            if "Z" in targets and len(targets) > 1:
                z = {"Z": targets["Z"]}
                rest = {ax: v for ax, v in targets.items() if ax != "Z"}
                away = guard.sign * (targets["Z"] - self._guardRange("Z")[0]) <= 0
                for first, second in ((z, rest), (rest, z)) if away else ((rest, z), (z, rest)):
                    if not self._guardRefusal(guard, first) and not self._guardRefusal(guard, second, at=first):
                        return [first, second]
        raise self._limitBlocked(message, reason=GUARD_REASON, axis="Z")

    def guardAsk(self) -> Dict[str, object]:
        """Something is to be moved. From now on a Stop calls it off."""
        return dict(self._stops)

    def guardCalledOff(self, asked, axes=GUARD_AXES) -> bool:
        """One of ``axes`` was stopped since ``asked`` (guardAsk)."""
        return any(self._stops.get(ax) is not asked.get(ax) for ax in axes)

    def _guardRefusal(self, guard, targets, at=None) -> str:
        """Why ``targets`` must not be driven to, "" = fine. ``at``: start there instead of
        at the present position."""
        zNear, zFar = self._zEnds(guard, at)
        target = targets.get("Z")
        ends = () if target is None else target if isinstance(target, tuple) else (target,)
        towards = any(guard.sign * (v - zFar) > 0.5 for v in ends)
        turns = self._turns(targets.get("A"))
        area = (self._reach("X", targets, at), self._reach("Y", targets, at))
        sweeps = any(hi - lo > 0.5 for ax, (lo, hi) in zip("XY", area) if targets.get(ax) is not None)
        if not (towards or turns or sweeps):
            return ""
        if (towards or turns or guard.config["holder"]["enabled"]) and self._zLost():
            return NOT_HOMED
        closest = max((zNear, *(ends if towards else ())), key=lambda z: guard.sign * z)
        rect = (area[0][0], area[1][0], area[0][1], area[1][1])
        if turns or self._turretBetween():
            bound, why = guard.clearZ(rect, self.parkedDistance), "turret" if turns else "between"
        else:
            bound = guard.limit(rect, self.guardSlot(), self.parkedDistance)
            why = bound.why if bound else ""
        if guard.passes(closest, bound):
            return ""
        driven = [ax for ax in self._guardAxes if self._byHand(ax)]
        if driven:
            return (f"Move refused: {'/'.join(driven)} is driven with the gamepad, wait until it stands. "
                    "Lens protection, Objective page.")
        return self._guardMessage(guard, bound, why, closest, towards)

    def _zEnds(self, guard, at=None):
        """(nearest to the sample, farthest from it) Z may be at now."""
        if at and "Z" in at:
            return at["Z"], at["Z"]
        lo, hi = self._guardRange("Z")
        return (hi, lo) if guard.sign > 0 else (lo, hi)

    def _turns(self, target) -> bool:
        """An A target that swaps the lenses, not one that centres the lens in the beam."""
        if target is None or not self.turretPositions:
            return False
        slot = self.guardSlot()
        if slot is None:
            return True
        return abs(target - float(self.turretPositions[slot]) - self._guardOffset("A")) > TURRET_FINE_UM

    def _guardMessage(self, guard, bound, why, z, towards) -> str:
        offset = self._guardOffset("Z")
        lens = next((ln.name for ln in guard.lenses if ln.slot == bound.slot), "") or f"slot {bound.slot + 1}"
        user, limit = z - offset, bound.z - offset
        if why == "turret":
            return (f"The objective can only be changed with the lens retracted to Z {limit:.0f} µm "
                    f"(now {user:.0f} µm). Lens protection, Objective page.")
        what = {"holder": f"the {lens} would reach under the sample holder",
                "between": "no objective stands in its place (choose one first), so the lenses have to stay low"
                }.get(why, f"the {lens} would come too close to the sample")
        now = f"at Z {user:.0f} µm" if towards else f"at the present Z ({user:.0f} µm)"
        return (f"Move refused: {what} {now}, the limit here is Z {limit:.0f} µm. "
                + ("" if towards else "Retract Z first. ") + "Lens protection, Objective page.")

    # ------------------------------------------------------------ jogs, homing

    def guardJogEnd(self, axis, direction) -> Optional[float]:
        """Where a jog of ``axis`` has to end because of a lens (device µm); None: nowhere.
        StageLimitError when it must not start."""
        guard = self._activeGuard()
        if guard is None or axis not in GUARD_AXES:
            return None
        with self._guardMutex:
            self._guardLook()
            here = self._device(axis) + math.copysign(2.0, direction)       # a jog that cannot go this far is refused
            message = self._guardRefusal(guard, {axis: here})
            if message:
                raise self._limitBlocked(message, reason=GUARD_REASON, axis="Z")
            if axis == "Z":
                if guard.sign * direction < 0:
                    return None
                bound = self.guardLimit()
                return None if bound is None else bound.z
            if axis == "A":
                if not self._guardRefusal(guard, {"A": here + math.copysign(JOG_REACH_UM, direction)}):
                    return None
                return (float(self.turretPositions[self.guardSlot()]) + self._guardOffset("A")
                        + math.copysign(TURRET_FINE_UM, direction))
            travel = (self.maxPos if direction > 0 else self.minPos).get(axis, math.inf)
            end = travel if math.isfinite(travel) else here + math.copysign(JOG_REACH_UM, direction)
            if not self._guardRefusal(guard, {axis: end}):
                return None
            # as far as it is allowed to go already by a jog that runs, or farther
            good, bad = max(here, *self._guardRange(axis), key=lambda v: v * direction), end
            while abs(bad - good) > ARRIVED_UM:
                middle = (good + bad) / 2
                if self._guardRefusal(guard, {axis: middle}):
                    bad = middle
                else:
                    good = middle
            return good

    def checkGuardSweep(self, axis, direction=None):
        """Before ``axis`` runs to its end switch (homing, travel probe): X, Y and the turret
        need the lens retracted, Z must not home towards the sample."""
        guard = self._activeGuard()
        if guard is None or axis not in GUARD_AXES:
            return
        if axis == "Z":
            if direction is not None and guard.sign * direction > 0 and guard.clearZ() is not None:
                raise self._limitBlocked(
                    "Homing Z refused: on this stand it drives the lens towards the sample. Take the "
                    "sample out and switch the lens protection off (Objective page) first.",
                    reason=GUARD_REASON, axis="Z")
            return
        if axis == "A" and not self.turretPositions:
            return
        with self._guardMutex:
            self._guardLook()
            bound = guard.clearZ(self.guardRect(), self.parkedDistance)
            near = self._zEnds(guard)[0]
            if bound is not None and self._zLost():
                message = f"Homing {axis} refused: the height of the lens is not known. Home Z first."
            elif guard.passes(near, bound):
                return
            else:
                offset = self._guardOffset("Z")
                message = (f"Homing {axis} refused: the lens stands at Z {near - offset:.0f} µm and has to be "
                           f"retracted to {bound.z - offset:.0f} µm first. Home Z, or use Home all.")
        raise self._limitBlocked(message, reason=GUARD_REASON, axis="Z")

    def guardCapZ(self, z: float) -> float:
        """``z`` (device µm), but no closer to the sample than the clear height."""
        guard = self._activeGuard()
        bound = guard.clearZ(self.guardRect(), self.parkedDistance) if guard is not None else None
        return z if bound is None or guard.passes(z, bound) else bound.z

    def guardRetract(self, speed=None) -> bool:
        """Bring the lens back to where the turret may turn; never moves it closer. Blocking.
        Returns whether Z moved. StageLimitError while the height of the lens is not known, and
        when it did not get there."""
        guard = self._activeGuard()
        if guard is None:
            return False
        with self._guardMutex:
            self._guardLook()
        bound = guard.clearZ(self.guardRect(), self.parkedDistance)
        if bound is None:
            return False
        if self._zLost():
            raise self._limitBlocked(NOT_HOMED, reason=GUARD_REASON, axis="Z")
        target = bound.z
        lo, hi = self.minPos.get("Z", -math.inf), self.maxPos.get("Z", math.inf)
        if self.limitEnabled.get("Z"):
            target = min(max(target, lo), hi)
        if self._homeSide("Z") * guard.sign < 0:        # Z ends at its home, 0
            target = guard.sign * max(0.0, guard.sign * target)
        if guard.sign * (self._zEnds(guard)[0] - target) <= 0.5:
            return False
        kwargs = {} if speed is None else {"speed": speed}
        self.move(value=target - self._guardOffset("Z"), axis="Z", is_absolute=True, is_blocking=True, **kwargs)
        if guard.sign * (self._zEnds(guard)[0] - target) > ARRIVED_UM:
            raise self._limitBlocked("The lens was stopped on its way back from the sample. Nothing else was moved. "
                                     "Lens protection, Objective page.", reason=GUARD_REASON, axis="Z")
        return True

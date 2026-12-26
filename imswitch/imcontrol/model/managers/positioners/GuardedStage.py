"""Stage side of the lens protection (model/objective_guard.py).

``GuardedStageMixin`` lets a stage manager ask, before anything moves, whether the way there
brings a lens too close to the sample or its holder. The ObjectiveController attaches the
guard; without one, or with it switched off, nothing here changes a move.

What is checked is the way, not only the target: XY and Z of one command run at the same time
at their own speeds, so the lens may be anywhere in the box between start and target. A move
that is not waited for leaves its axis somewhere on that way (``_spans``) until the board says
it stands. Retracting Z on its own is always allowed.

All coordinates are device frame (µm), like the travel limits.
"""
import math
import threading
import time
from typing import Dict, List, NamedTuple, Optional

from imswitch.imcontrol.model.objective_guard import Limit, ObjectiveGuard

GUARD_REASON = "objectiveGuard"
TURRET_FINE_UM = 1000.0     # A moves this close to a slot only centre its lens in the beam
JOG_REACH_UM = 200000.0     # a jog's end where the travel is open
AT_REST_S = 0.5             # a command older than this has started to move the axis
NOT_HOMED = ("Z was not homed since the motor board started, so the distance to the sample is not known. "
             "Home Z first.")


class _Span(NamedTuple):
    lo: float
    hi: float
    target: float
    since: float


class GuardedStageMixin:
    supportsObjectiveGuard = True
    objectiveGuard: Optional[ObjectiveGuard] = None
    turretPositions = None      # [A of slot 0, A of slot 1] (user µm), None: no turret motor
    boardLimits = None          # BoardLimits: the protection on the motor boards themselves

    def attachObjectiveGuard(self, guard, turretPositions=None):
        """Protect this stage with ``guard``; ``turretPositions``: the slots' A (user µm)."""
        self.turretPositions = list(turretPositions) if turretPositions else None
        self.objectiveGuard = guard

    def protectOnBoard(self):
        """The link that gives the motor boards the limits too, None: there is none."""
        return None

    # ------------------------------------------------------------------ state

    @property
    def _guardMutex(self):
        # created on first use: the managers' constructors move before any mixin could run
        return self.__dict__.setdefault("_guardMutexObject", threading.RLock())

    @property
    def _spans(self) -> Dict[str, _Span]:
        return self.__dict__.setdefault("_guardSpans", {})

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

    def _guardRange(self, axis):
        """(lo, hi): where ``axis`` may be right now."""
        here = float(self._position.get(axis, 0)) + self._guardOffset(axis)
        span = self._spans.get(axis)
        return (min(here, span.lo), max(here, span.hi)) if span else (here, here)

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
        here = float(self.turretPositions[slot]) + self._guardOffset("A")
        lo, hi = self._guardRange("A")
        return slot if abs(lo - here) <= TURRET_FINE_UM * 1.5 and abs(hi - here) <= TURRET_FINE_UM * 1.5 else None

    def guardLimit(self, targets=None) -> Optional[Limit]:
        """The Z that may not be passed here (or on the way to ``targets``), None: no limit."""
        guard = self.guardState()
        if guard is None:
            return None
        rect = self.guardRect(targets)
        if self.turretPositions and "A" in self._spans and self.guardSlot() is None:
            return guard.clearZ(rect)       # the turret is turning
        return guard.limit(rect, self.guardSlot(), self.parkedDistance)

    def guardClearZ(self) -> Optional[Limit]:
        """The Z below which the turret may turn and XY may go anywhere, as far as the axis
        reaches back."""
        guard = self.guardState()
        return None if guard is None else guard.clearZ(self.guardRect())

    # ----------------------------------------------------------------- checks

    def guardReplacesCeiling(self) -> bool:
        return self._activeGuard() is not None

    def checkGuard(self, targets):
        """Raise StageLimitError (and tell the UI) when the way to ``targets``
        {axis: device µm or (lo, hi)} brings a lens too close to the sample or its holder."""
        guard = self._activeGuard()
        if guard is None:
            return
        with self._guardMutex:
            message = self._guardRefusal(guard, targets)
            if message and self._spans:     # the axes may have arrived meanwhile
                self._guardSettle()
                message = self._guardRefusal(guard, targets)
        if message:
            raise self._limitBlocked(message, reason=GUARD_REASON, axis="Z")

    def guardLegs(self, targets) -> List[Dict[str, float]]:
        """The order to go to ``targets`` in: one move, or, where only that is safe, the lens
        back first and then XY (or XY first and then the lens up). StageLimitError when no
        order is safe."""
        guard = self._activeGuard()
        if guard is None or "Z" not in targets or len(targets) == 1:
            self.checkGuard(targets)
            return [targets]
        with self._guardMutex:
            if self._guardRefusal(guard, targets) and self._spans:
                self._guardSettle()
            message = self._guardRefusal(guard, targets)
            if not message:
                return [targets]
            z = {"Z": targets["Z"]}
            rest = {ax: v for ax, v in targets.items() if ax != "Z"}
            away = guard.sign * (targets["Z"] - self._guardRange("Z")[0]) <= 0
            for first, second in ((z, rest), (rest, z)) if away else ((rest, z), (z, rest)):
                refusal = self._guardRefusal(guard, first)
                if not refusal:
                    refusal = self._guardRefusal(guard, second, at=first)
                if not refusal:
                    return [first, second]
        raise self._limitBlocked(message, reason=GUARD_REASON, axis="Z")

    def _guardRefusal(self, guard, targets, at=None) -> str:
        """Why ``targets`` must not be driven to, "" = fine. ``at``: start there instead of
        at the present position."""
        zNear, zFar = self._zEnds(guard, at)
        target = targets.get("Z")
        ends = () if target is None else target if isinstance(target, tuple) else (target,)
        towards = any(guard.sign * (v - zFar) > 0.5 for v in ends)
        turns = self._turns(targets.get("A"))
        sweeps = any(self._reach(ax, targets, at) != self._reach(ax, {}, at)
                     for ax in ("X", "Y") if targets.get(ax) is not None)
        if not (towards or turns or sweeps):
            return ""
        if (towards or turns or guard.config["holder"]["enabled"]) and self._zLost():
            return NOT_HOMED
        closest = max((zNear, *(ends if towards else ())), key=lambda z: guard.sign * z)
        area = (self._reach("X", targets, at), self._reach("Y", targets, at))
        rect = (area[0][0], area[1][0], area[0][1], area[1][1])
        if turns or (self.turretPositions and "A" in self._spans and self.guardSlot() is None):
            bound, why = guard.clearZ(rect), "turret"
        else:
            bound = guard.limit(rect, self.guardSlot(), self.parkedDistance)
            why = bound.why if bound else ""
        if guard.passes(closest, bound):
            return ""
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
        what = (f"the {lens} would reach under the sample holder" if why == "holder"
                else f"the {lens} would come too close to the sample")
        now = f"at Z {user:.0f} µm" if towards else f"at the present Z ({user:.0f} µm)"
        return (f"Move refused: {what} {now}, the limit here is Z {limit:.0f} µm. "
                + ("" if towards else "Retract Z first. ") + "Lens protection, Objective page.")

    def _zLost(self) -> bool:
        """The board says Z was not homed since it started: its position means nothing."""
        motor = getattr(self, "_motor", None)
        ids = getattr(self, "axisIds", None) or {}
        if getattr(motor, "homed", None) is None or motor.homed.get(ids.get("Z")) is not False:
            return False
        ask = getattr(self, "isAxisHomed", None)        # the flag is from the last reply
        return ask is not None and ask("Z") is False

    # ------------------------------------------------------- moves under way

    def _guardBegin(self, targets):
        """Remember that the axes are on their way to ``targets`` (device µm or (lo, hi));
        returns the token for _guardArrived."""
        now = time.monotonic()
        if self.objectiveGuard is None:
            return now
        with self._guardMutex:
            for ax in ("X", "Y", "Z", "A"):
                if targets.get(ax) is not None:
                    lo, hi = self._reach(ax, targets)
                    target = targets[ax]
                    self._spans[ax] = _Span(lo, hi, target[1] if isinstance(target, tuple) else target, now)
        if self.boardLimits is not None:
            self.boardLimits.prepare()
        return now

    def _guardArrived(self, targets, token):
        """A move that was waited for is over."""
        with self._guardMutex:
            for ax in targets:
                span = self._spans.get(ax)
                if span is not None and span.since == token:
                    del self._spans[ax]
        if self.boardLimits is not None:
            self.boardLimits.update()

    def _guardRead(self) -> Dict[str, float]:
        """Fresh device positions; an axis the board did not report is left out."""
        read = getattr(self, "_readDevicePositions", None)
        if read is None:
            return {ax: float(v) + self._guardOffset(ax) for ax, v in (self.getPosition() or {}).items()}
        positions = read()
        found = {ax: float(positions[self.axisIds[ax]]) for ax in self._axes}
        return {ax: v for ax, v in found.items() if math.isfinite(v)}

    def _guardSettle(self):
        """Forget the ways of the axes that stand still by now."""
        try:
            first = self._guardRead()
            time.sleep(0.05)
            second = self._guardRead()
        except Exception:
            return
        now = time.monotonic()
        for ax, span in list(self._spans.items()):
            if ax not in first or ax not in second or abs(first[ax] - second[ax]) > 1.0:
                continue
            if abs(second[ax] - span.target) <= 2.0 or now - span.since > AT_REST_S:
                del self._spans[ax]
                self._position[ax] = second[ax] - self._guardOffset(ax)

    # ------------------------------------------------------------ jogs, homing

    def guardJogEnd(self, axis, direction) -> Optional[float]:
        """Where a jog of ``axis`` has to end because of a lens (device µm); None: nowhere.
        StageLimitError when it must not start."""
        guard = self._activeGuard()
        if guard is None or axis not in ("X", "Y", "Z", "A"):
            return None
        step = math.copysign(2.0, direction)        # a jog that cannot go this far is refused
        with self._guardMutex:
            here = self._guardRange(axis)[1 if direction > 0 else 0]
            if self._spans and self._guardRefusal(guard, {axis: here + step}):
                self._guardSettle()
                here = self._guardRange(axis)[1 if direction > 0 else 0]
            self.checkGuard({axis: here + step})
            if axis == "Z":
                if guard.sign * direction < 0:
                    return None
                bound = self.guardLimit()
                return None if bound is None else bound.z
            if axis == "A":
                if not self.turretPositions or not self._guardRefusal(guard, {"A": here + math.copysign(JOG_REACH_UM, direction)}):
                    return None
                return (float(self.turretPositions[self.guardSlot()]) + self._guardOffset("A")
                        + math.copysign(TURRET_FINE_UM, direction))
            travel = (self.maxPos if direction > 0 else self.minPos).get(axis, math.inf)
            end = travel if math.isfinite(travel) else here + math.copysign(JOG_REACH_UM, direction)
            if not self._guardRefusal(guard, {axis: end}):
                return None
            good, bad = here + step, end
            while abs(bad - good) > 5.0:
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
        if guard is None or axis not in ("X", "Y", "Z", "A"):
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
            if self._spans:
                self._guardSettle()
            bound = guard.clearZ(self.guardRect())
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
        bound = guard.clearZ(self.guardRect()) if guard is not None else None
        return z if bound is None or guard.passes(z, bound) else bound.z

    def guardRetract(self, speed=None) -> bool:
        """Bring the lens back to where the turret may turn; never moves it closer. Blocking.
        Returns whether Z moved. StageLimitError while the height of the lens is not known."""
        guard = self._activeGuard()
        bound = guard.clearZ(self.guardRect()) if guard is not None else None
        if bound is None:
            return False
        if self._zLost():
            raise self._limitBlocked(NOT_HOMED, reason=GUARD_REASON, axis="Z")
        near = self._zEnds(guard)[0]
        target = bound.z
        lo, hi = self.minPos.get("Z", -math.inf), self.maxPos.get("Z", math.inf)
        if self.limitEnabled.get("Z"):
            target = min(max(target, lo), hi)
        home = (getattr(self, "homeParams", None) or {}).get("Z") or {}
        if home and home.get("direction", 0) * guard.sign < 0:      # Z ends at its home, 0
            target = guard.sign * max(0.0, guard.sign * target)
        if guard.sign * (near - target) <= 0.5:
            return False
        kwargs = {} if speed is None else {"speed": speed}
        self.move(value=target - self._guardOffset("Z"), axis="Z", is_absolute=True, is_blocking=True, **kwargs)
        return True

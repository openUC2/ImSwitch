"""The stage side of the limits (model/stage_limits.py): nothing moves before they were asked.

``GuardedStageMixin`` gives a stage manager its ``limits``: the travel ranges, the lenses, which the
ObjectiveController hands it, the sample in place and its holder. Before a move the manager asks
whether the way there is allowed.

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
from dataclasses import replace
from typing import Any, Dict, List, NamedTuple, Optional

from imswitch.imcontrol.model.stage_limits import Above, Bound, Limits, Refusal, SampleInHolder, SampleInPlace

GUARD_REASON = "objectiveGuard"
GUARD_AXES = ("X", "Y", "Z", "A")
JOG_REACH_UM = 200000.0     # how far an axis may get that has no target
ARRIVED_UM = 5.0            # an axis this close to its target has got there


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
    asksLimits = True
    # set by the ObjectiveController
    objectives = None                   # the setup's ObjectiveInfo: the lenses, None: nothing is known about them
    inBeam: Optional[int] = None        # no motor turns the turret: the slot whose lens was put in place by hand
    holder: Above = Above()             # what holds the sample

    def __new__(cls, *args, **kwargs):      # not __init__: the managers' constructors move already
        self = super().__new__(cls)
        self.sample = SampleInPlace()
        self._guardMutex = threading.RLock()
        self._ways: Dict[str, _Way] = {}        # changed only under the mutex
        self._stops: Dict[str, object] = {}     # {axis: another object after every Stop}
        return self

    # ------------------------------------------- what a stage with a board has to say

    def _guardLook(self):
        """Ask the board where the axes are now, the gamepad may have moved them. StageLimitError
        when it does not know: then nothing moves."""

    def _isMoving(self, axis) -> bool:
        return False

    def _lost(self, axis) -> bool:
        """``axis`` was not homed since its motor board started: its position means nothing."""
        return False

    def _zEnd(self) -> Optional[float]:
        """Where Z homes (device µm), if that is away from the sample: it cannot go farther back. None:
        nobody knows."""
        return None

    def _device(self, axis) -> float:
        """Where ``axis`` was reported last."""
        return float(self._position.get(axis, 0)) + self._guardOffset(axis)

    # ------------------------------------------------------------------ state

    @property
    def limits(self) -> Limits:
        """Where this stand may go now, each value read from the one place where it is kept."""
        info, towards = self.objectives, self.zTowardSign if self.zTowardSampleKnown else 0
        # focus and turret position are user positions; an offset of Z or A is not used on any stand so far
        z, a = self._guardOffset("Z"), self._guardOffset("A")
        lenses = [replace(lens, turretA=lens.turretA + a, focusZ=None if lens.focusZ is None else lens.focusZ + z)
                  for lens in (info.slots if info else ()) if lens.configured]
        limits = Limits({ax: (self.minPos[ax], self.maxPos[ax]) for ax, on in self.limitEnabled.items() if on}, towards,
                        lenses, SampleInHolder(self.sample.plane(lenses, towards), self.holder), inBeam=self.inBeam,
                        homed=not self._lost("Z"), zEnd=self._zEnd())
        if info:
            limits.protect, limits.retractUm = info.protect, info.retractUm
            limits.glassUm = info.glassUm if self.sample.glassUm is None else self.sample.glassUm
        return limits

    def _guardOffset(self, axis) -> float:
        return float((getattr(self, "stageOffsetPositions", None) or {}).get(axis, 0) or 0)

    def _byHand(self, axis) -> bool:
        """The gamepad drives ``axis``."""
        way = self._ways.get(axis)
        return (way is None or way.over) and self._isMoving(axis)

    def _guardRange(self, axis):
        """(lo, hi): where ``axis`` may be right now."""
        way = self._ways.get(axis)
        if way is not None and not way.over:
            return way.lo, way.hi
        here, travel = self._device(axis), self.limits.travel.get(axis, (-math.inf, math.inf))
        lost = axis in ("X", "Y") and self._lost(axis)      # it may be anywhere
        if lost and all(map(math.isfinite, travel)):
            return travel
        if not lost and not self._byHand(axis):
            return here, here
        towards = here + self.zTowardSign * JOG_REACH_UM
        if axis == "Z":         # back from the sample it only gets safer
            return min(here, towards), max(here, towards)
        return here - JOG_REACH_UM, here + JOG_REACH_UM

    def guardWhere(self, targets=None, at=None) -> dict:
        """{axis: (lo, hi)}: where the axes may be on the way to ``targets`` {axis: µm or (lo, hi)}. ``at``
        {axis: µm}: they start there instead of where they are now. Without A when nobody knows where the
        turret stands: it was not homed."""
        return {ax: self._reach(ax, targets or {}, at) for ax in GUARD_AXES
                if ax in self._position and not (ax == "A" and self._lost("A"))}

    def _reach(self, axis, targets, at=None):
        lo, hi = (at[axis], at[axis]) if at and axis in at else self._guardRange(axis)
        target = targets.get(axis)
        if target is None:
            return lo, hi
        ends = target if isinstance(target, tuple) else (target,)
        return min(lo, *ends), max(hi, *ends)

    def zLimit(self, targets=None) -> Optional[Bound]:
        """The Z that may not be passed towards the sample here (or on the way to ``targets``); None:
        there is no limit, or the lens protection is off."""
        limits = self.limits
        return limits.limitAt(self.guardWhere(targets)) if limits.protects else None

    def retractZ(self) -> Optional[Bound]:
        """The Z at which, and behind which, the turret may turn and XY may go anywhere; None like zLimit."""
        limits, where = self.limits, self.guardWhere()
        return limits.retractZ((where["X"][0], where["Y"][0], where["X"][1], where["Y"][1])) if limits.protects else None

    def guardSlot(self) -> Optional[int]:
        """The slot of the lens in the beam; None: the turret stands between two, or nobody knows."""
        return self.limits.slotAt(self.guardWhere().get("A"))

    # ----------------------------------------------------------------- checks

    def checkMove(self, targets, travel=True):
        """Raise StageLimitError (and tell the UI) when the way to ``targets`` {axis: device µm or
        (lo, hi)} leaves a travel range, or brings a lens too close to the sample or its holder. Not
        ``travel``: only the lenses count."""
        with self._guardMutex:
            refusal = self._ask(targets, travel)[2]
        if refusal:
            raise self._refuse(refusal)

    def guardLegs(self, targets, travel=True) -> List[Dict[str, float]]:
        """The order to go to ``targets`` in: one move, or, where only that is safe, the lens
        back first and then XY (or XY first and then the lens up). StageLimitError when no
        order is safe."""
        with self._guardMutex:
            limits, where, refusal = self._ask(targets, travel)
            if refusal is None:
                return [targets]
            if refusal.why != "travel" and "Z" in targets and len(targets) > 1:
                z = {"Z": targets["Z"]}
                rest = {ax: v for ax, v in targets.items() if ax != "Z"}
                away = limits.towards * (targets["Z"] - where["Z"][0]) <= 0
                for first, second in ((z, rest), (rest, z)) if away else ((rest, z), (z, rest)):
                    if not limits.refusal(where, first) and not limits.refusal(self.guardWhere(at=first), second):
                        return [first, second]
        raise self._refuse(refusal)

    def _ask(self, targets, travel=True):
        """(limits, where the axes are now, Refusal or None): what the limits say to ``targets``."""
        if self.limits.protects and any(ax in GUARD_AXES for ax in targets):
            self._guardLook()
        limits, where = self.limits, self.guardWhere()
        return limits, where, limits.refusal(where, targets, travel)

    def _refuse(self, refusal):
        """Tells the UI why something does not move, and returns the error to raise."""
        why = f"Move refused: {refusal.text(self._guardOffset(refusal.axis))}."
        if refusal.why == "travel":
            return self._limitBlocked(why, axis=refusal.axis)
        axes = [ax for ax in GUARD_AXES if ax in self._position]
        driven, lost = [ax for ax in axes if self._byHand(ax)], [ax for ax in axes if ax in "XY" and self._lost(ax)]
        if driven and refusal.why != "notHomed":
            why = f"Move refused: {'/'.join(driven)} is driven with the gamepad, wait until it stands."
        elif lost and refusal.why in ("sample", "holder") and (len(self.sample.points) > 2 or self.holder.rim(None)):
            why += f" It counts for the whole stage until {' and '.join(lost)} {'is' if len(lost) == 1 else 'are'} homed."
        elif refusal.present and refusal.why in ("sample", "holder"):
            why += " Retract Z first."
        elif refusal.why in ("sample", "holder"):
            where, limits = self.guardWhere(), self.limits
            nearer = -limits.above.lowest((where["X"][0], where["Y"][0], where["X"][1], where["Y"][1]))
            if nearer > 0 and not any(p.sure for p in self.sample.points):
                why += (f" An autofocus found the sample {nearer:.0f} µm nearer than the stored focus: if that was "
                        "wrong, tell the Objective page that another sample is in.")
        return self._limitBlocked(why + " Lens protection, Objective page.", reason=GUARD_REASON, axis="Z")

    def guardAsk(self) -> Dict[str, object]:
        """Something is to be moved. From now on a Stop calls it off."""
        return dict(self._stops)

    def guardCalledOff(self, asked, axes=GUARD_AXES) -> bool:
        """One of ``axes`` was stopped since ``asked`` (guardAsk)."""
        return any(self._stops.get(ax) is not asked.get(ax) for ax in axes)

    # ------------------------------------------------------------ jogs, homing

    def guardJogEnd(self, axis, direction) -> float:
        """Where a jog of ``axis`` has to end (device µm): at the end of its travel, or where a lens has
        to stop. ±inf: nowhere. StageLimitError when it must not start."""
        way = math.copysign(1.0, direction)
        with self._guardMutex:
            limits, where, _ = self._ask({axis: self._device(axis)}, travel=False)
            here, end = self._device(axis), limits.travel.get(axis, (-math.inf, math.inf))[0 if way < 0 else 1]
            if (end - here) * way <= 0:
                raise self._limitBlocked(f"{self.name}: {axis} is at the end of its travel, "
                                         f"{end - self._guardOffset(axis):.0f} µm. Jog refused.", axis=axis)
            first = here + 2.0 * way        # a jog that cannot go this far is refused
            refusal = limits.refusal(where, {axis: first}, travel=False)
            if refusal:
                raise self._refuse(refusal)
            bad = end if math.isfinite(end) else here + way * JOG_REACH_UM
            if not limits.refusal(where, {axis: bad}, travel=False):
                return end
            # as far as it is allowed to go already by a jog that runs, or farther
            good = max(first, *where.get(axis, ()), key=lambda v: v * way)
            while abs(bad - good) > 1.0:
                middle = (good + bad) / 2
                if limits.refusal(where, {axis: middle}, travel=False):
                    bad = middle
                else:
                    good = middle
            return good

    def checkGuardSweep(self, axis, direction=None):
        """Before ``axis`` runs to its end switch (homing, travel probe): X, Y and the turret
        need the lens retracted, Z must not home towards the sample."""
        limits = self.limits
        if not limits.protects or axis not in GUARD_AXES or axis == "A" and self.inBeam is not None:
            return
        if axis == "Z":
            if direction is not None and limits.towards * direction > 0:
                raise self._limitBlocked(
                    "Homing Z refused: on this stand it drives the lens towards the sample. Take the "
                    "sample out and switch the lens protection off (Objective page) first.",
                    reason=GUARD_REASON, axis="Z")
            return
        with self._guardMutex:
            self._guardLook()
            back, near = self.retractZ().z, max(self._guardRange("Z"), key=lambda z: limits.towards * z)
        if self._lost("Z"):
            message = f"Homing {axis} refused: the height of the lens is not known. Home Z first."
        elif limits.towards * (near - back) <= 0.5:
            return
        else:
            offset = self._guardOffset("Z")
            message = (f"Homing {axis} refused: the lens stands at Z {near - offset:.0f} µm and has to be "
                       f"retracted to {back - offset:.0f} µm first. Home Z, or use Home all.")
        raise self._limitBlocked(message, reason=GUARD_REASON, axis="Z")

    def guardCapZ(self, z: float) -> float:
        """``z`` (device µm), but no closer to the sample than the retract height."""
        back = self.retractZ()
        return z if back is None else min(z, back.z, key=lambda v: self.zTowardSign * v)

    def guardRetract(self, speed=None) -> bool:
        """Bring the lens back to where the turret may turn; never moves it closer. Blocking.
        Returns whether Z moved. StageLimitError while the height of the lens is not known, and
        when it did not get there."""
        if not self.limits.protects:
            return False
        with self._guardMutex:
            self._guardLook()
            back, sign = self.retractZ().z, self.zTowardSign
            if self._lost("Z"):
                raise self._refuse(Refusal("Z", 0.0, 0.0, "notHomed"))
            if sign * (max(self._guardRange("Z"), key=lambda z: sign * z) - back) <= 0.5:
                return False
        kwargs = {} if speed is None else {"speed": speed}
        self.move(value=back - self._guardOffset("Z"), axis="Z", is_absolute=True, is_blocking=True, **kwargs)
        if sign * (max(self._guardRange("Z"), key=lambda z: sign * z) - back) > ARRIVED_UM:
            raise self._limitBlocked("The lens was stopped on its way back from the sample. Nothing else was moved. "
                                     "Lens protection, Objective page.", reason=GUARD_REASON, axis="Z")
        return True

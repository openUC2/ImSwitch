"""Stage side of the lens protection (model/objective_guard.py).

``GuardedStageMixin`` lets a stage manager ask, before anything moves, whether the way there
brings a lens too close to the sample or its holder. The ObjectiveController attaches the
guard; without one, or with it switched off, nothing here changes a move.

What is checked is the way, not only the target: XY and Z of one command run at the same time
at their own speeds, so the lens may be anywhere in the box between start and target. A move
that is not waited for, or that ended before its target (Stop, an end switch, a stall), leaves
its axis somewhere on that way. Retracting Z on its own is always allowed.

Commands come from many threads. What keeps them safe together are the books: the position of
an axis, the way it may still be on, and the area of a scan the board runs on its own
(``_position``, ``_spans``, ``_scans``).

* An axis is always inside its ``_guardRange``. Its way is forgotten only when the board says
  that it stands, and no command can still be on its way to the motor (``_guardSettle``). That a
  move was sent or answered is not enough: the board itself has to report its end. While the
  protection is off nobody makes sure of that, so when it begins to act an axis may be anywhere
  until the board says where it stands (``_guardSwitched``).
* A way is written down together with its check, and that is made sure of again when the move
  starts (``_guardBegin``): nothing starts that the checks of the others did not know of.
* A check may have to wait for the board. What was stopped meanwhile does not start any more,
  nor does a jog that was let go or replaced by a newer one (``guardAsk``, ``guardAskJog``).

All coordinates are device frame (µm), like the travel limits.
"""
import contextlib
import math
import threading
import time
from typing import Dict, List, NamedTuple, Optional

from imswitch.imcontrol.model.objective_guard import Limit, ObjectiveGuard
from .PositionerManager import StageLimitError

GUARD_REASON = "objectiveGuard"
GUARD_AXES = ("X", "Y", "Z", "A")
TURRET_FINE_UM = 1000.0     # A moves this close to a slot only centre its lens in the beam
JOG_REACH_UM = 200000.0     # a jog's end where the travel is open
IN_TRANSIT_S = 0.25         # after this time a command has reached the motor
AT_REST_S = 1.0             # an axis that has not moved at all for so long does not go on by itself
SCAN_ENDS_S = 10.0          # a scan that was told to end says so within this time
ARRIVED_UM = 5.0            # an axis this close to its target has got there
NOT_HOMED = ("Z was not homed since the motor board started, so the distance to the sample is not known. "
             "Home Z first.")


class _Move:
    """A move, from the moment it is asked for until it is over."""

    def __init__(self, stops):
        self.stops = dict(stops)    # how often each axis had been stopped by then
        self.calledOff = False      # a jog: it was let go, or a newer one came
        self.sure = True            # False: another command may have changed it on the way to the motor,
                                    # or an axis was reported elsewhere: the board is asked where it ended


class _Span(NamedTuple):
    lo: float
    hi: float
    target: Optional[float]         # None: it ends anywhere on the way (it was stopped)
    since: float                    # time.monotonic() of the last command; inf: allowed, but not started yet
    move: Optional[_Move] = None    # whose way this is; None: nobody's any more


class _Scan(NamedTuple):
    """The board goes through ``area`` on its own: neither a pause nor a Stop nor another move
    ends that, only its message."""
    area: Dict[str, tuple]          # {axis: (lo, hi)}
    until: float                    # time.monotonic() when it is over at the latest


class GuardedStageMixin:
    supportsObjectiveGuard = True
    objectiveGuard: Optional[ObjectiveGuard] = None
    turretPositions = None      # [A of slot 0, A of slot 1] (user µm), None: no turret motor
    boardLimits = None          # BoardLimits: the protection on the motor boards themselves

    def __new__(cls, *args, **kwargs):      # not __init__: the managers' constructors move already
        self = super().__new__(cls)
        self._guardMutex = threading.RLock()    # one decision at a time; may be held while the board is asked
        self._guardBooks = threading.RLock()    # for the books: held for a moment only, never while waiting
        self._scanMutex = threading.Lock()      # one start of a scan at a time
        self._spans: Dict[str, _Span] = {}
        self._scans: List[_Scan] = []           # in the order they were started
        self._stops: Dict[str, int] = {}        # {axis: how often it was stopped}
        self._jogs: Dict[str, _Move] = {}       # {axis: its last jog command; "scan": the last scan}
        self._lastSent: Dict[tuple, float] = {}     # {(axis, relative): when its last command was sent}, if not known to be over
        self._guardActs = False                 # the protection was on when it was last looked at
        return self

    def attachObjectiveGuard(self, guard, turretPositions=None):
        """Protect this stage with ``guard``; ``turretPositions``: the slots' A (user µm)."""
        self.turretPositions = list(turretPositions) if turretPositions else None
        self.objectiveGuard, self._guardActs = guard, False

    def protectOnBoard(self):
        """The link that gives the motor boards the limits too, None: there is none."""
        return None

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
        active = guard is not None and guard.active
        if active != self._guardActs:
            self._guardSwitched(active)
        return self.guardState() if active else None

    def _guardSwitched(self, active):
        """The protection acts from now on, or no longer. Where the axes were taken to be until
        now is not sure: a move may have ended early, or the first answer of the board got lost."""
        with self._guardBooks:
            if active and not self._guardActs:
                for ax in self._guarded(self._position):
                    if ax == "A" and not self.turretPositions:
                        continue
                    (lo, hi), span = self._guardRange(ax), self._spans.get(ax) or _Span(0, 0, None, -math.inf)
                    self._spans[ax] = _Span(lo - JOG_REACH_UM, hi + JOG_REACH_UM, span.target,
                                            min(span.since, time.monotonic()), span.move and _Move(self._stops))
            self._guardActs = active

    def guardStart(self):
        """After the protection may have been switched on: ask the board where the axes stand now,
        not only when the first move would be refused."""
        with self._guardMutex:
            if not self._guardActs and self._activeGuard() is not None:
                self._guardSettle()

    def _guardRange(self, axis):
        """(lo, hi): where ``axis`` may be right now."""
        with self._guardBooks:
            here = float(self._position.get(axis, 0)) + self._guardOffset(axis)
            ways = [(here, here), self._spans.get(axis), *(scan.area.get(axis) for scan in self._scans)]
        return min(way[0] for way in ways if way), max(way[1] for way in ways if way)

    @property
    def _unsettled(self) -> bool:
        """An axis may be somewhere else than where it was last seen."""
        return bool(self._spans or self._scans)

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
        return self._activeGuard() is not None

    def checkGuard(self, targets):
        """Raise StageLimitError (and tell the UI) when the way to ``targets``
        {axis: device µm or (lo, hi)} brings a lens too close to the sample or its holder."""
        guard = self._activeGuard()
        if guard is None:
            return
        with self._guardMutex:
            message = self._guardRefusal(guard, targets)
            if message and self._unsettled:     # the axes may have arrived meanwhile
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
            if self._guardRefusal(guard, targets) and self._unsettled:
                self._guardSettle()
            message = self._guardRefusal(guard, targets)
            if not message:
                return [targets]
            if any(isinstance(v, tuple) for v in targets.values()):     # it is not known from where
                raise self._limitBlocked(message, reason=GUARD_REASON, axis="Z")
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

    def guardAsk(self) -> _Move:
        """Something is to be moved. From now on a Stop calls it off."""
        with self._guardBooks:
            return _Move(self._stops)

    def guardAskJog(self, axes) -> Dict[str, _Move]:
        """A new jog command for ``axes``, or the end of one: an older one that still waits for
        its check will not start any more."""
        with self._guardBooks:
            for ax in axes:
                if ax in self._jogs:
                    self._jogs[ax].calledOff = True
                self._jogs[ax] = self.guardAsk()
            return {ax: self._jogs[ax] for ax in axes}

    def guardCalledOff(self, move, axes=GUARD_AXES) -> bool:
        """``move`` may not start any more: it is a jog that was let go or replaced, or, with the
        protection on, one of ``axes`` was stopped since it was asked for."""
        return move.calledOff or self.guardReplacesCeiling() and any(
            self._stops.get(ax, 0) != move.stops.get(ax, 0) for ax in axes)

    def guardTake(self, targets, move, relative=False) -> List[Dict[str, float]]:
        """guardLegs, and from this moment on the whole way counts for the moves of others, until
        its legs start (_guardBegin) or are given up (_guardGiveUp)."""
        with self._guardMutex:
            legs = self.guardLegs(targets)
            self._guardClaim(targets, move, relative)
        return legs

    def guardSweep(self, axis, way, move, direction=None, relative=False):
        """checkGuardSweep, and ``way`` {axis: µm or (lo, hi)} counts from this moment on."""
        with self._guardMutex:
            self.checkGuardSweep(axis, direction)
            self._guardClaim(way, move, relative)

    def guardEnds(self, steps) -> Dict[str, object]:
        """Where a relative move {axis: µm} may end (device µm): the board counts from where the
        axis is when the command arrives, so one that is still on its way has (lo, hi)."""
        def ends():
            ranges = {ax: self._guardRange(ax) for ax, v in steps.items() if v}
            return {ax: lo + steps[ax] if lo == hi else (lo + steps[ax], hi + steps[ax])
                    for ax, (lo, hi) in ranges.items()}
        return self._guardFromHere(ends)

    def guardArea(self, lines) -> Dict[str, tuple]:
        """Where a scan may go (device µm). ``lines``: {axis: (its start, how far it goes below
        that, how far above)}; a start of None: where the axis is when the command arrives."""
        def area():
            starts = {ax: self._guardRange(ax) if line[0] is None else (line[0], line[0]) for ax, line in lines.items()}
            return {ax: (starts[ax][0] - below, starts[ax][1] + above) for ax, (_, below, above) in lines.items()}
        return self._guardFromHere(area)

    def _guardFromHere(self, ways):
        """``ways()``, which counts from where the axes are. Where that would be refused because
        some are still on their way, the board is asked first."""
        with self._guardMutex:
            guard, found = self._activeGuard(), ways()
            if guard is not None and self._unsettled and self._guardRefusal(guard, found):
                self._guardSettle()
                found = ways()
            return found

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

    def _zLost(self) -> bool:
        """The board says Z was not homed since it started: its position means nothing."""
        motor = getattr(self, "_motor", None)
        ids = getattr(self, "axisIds", None) or {}
        if getattr(motor, "homed", None) is None or motor.homed.get(ids.get("Z")) is not False:
            return False
        ask = getattr(self, "isAxisHomed", None)        # the flag is from the last reply
        return ask is not None and ask("Z") is False

    # ------------------------------------------------------- moves under way

    @staticmethod
    def _guarded(targets) -> List[str]:
        return [ax for ax in GUARD_AXES if targets.get(ax) is not None]

    def _guardWay(self, targets, move, sent=True):
        """Write down that the axes are on their way to ``targets`` (device µm or (lo, hi)), or,
        not ``sent``, soon will be."""
        if self.objectiveGuard is None:
            return
        since = time.monotonic() if sent else math.inf
        with self._guardBooks:
            for ax in self._guarded(targets):
                (lo, hi), end = self._reach(ax, targets), targets[ax]
                self._spans[ax] = _Span(lo, hi, end[1] if isinstance(end, tuple) else end, since, move)

    def _guardClaim(self, targets, move, relative=False):
        """_guardWay for a move that was just allowed and has not started. A relative command
        counts from where it finds the axis: one that was sent before has to get there first."""
        axes = self._guarded(targets)
        if self.guardReplacesCeiling():
            if not relative:
                sent = max((self._lastSent.get((ax, True), -math.inf) for ax in axes), default=-math.inf)
                time.sleep(max(0.0, sent + IN_TRANSIT_S - time.monotonic()))
            self._guardForget([ax for ax in axes if relative or not self._guardIsAt(ax, targets[ax])])
        self._guardWay(targets, move, sent=False)

    def _guardIsAt(self, axis, target) -> bool:
        """``axis`` is known to stand at ``target`` (device µm) already."""
        return axis not in self._spans and not isinstance(target, tuple) and all(
            abs(end - target) < 1 for end in self._guardRange(axis))

    def _guardForget(self, axes):
        """The driver must not take the axes for being where they were sent until the board says so."""

    def _guardOwns(self, targets, move) -> bool:
        """The way is in the books as ``move`` wrote it down: since then nobody stopped the axes
        or sent them elsewhere."""
        with self._guardBooks:
            return all(ax in self._spans and self._spans[ax].move is move for ax in self._guarded(targets))

    def _guardStillOn(self, move, way):
        if self.guardCalledOff(move, way):
            raise StageLimitError(f"{'/'.join(way)} not moved: stopped before the move began.", GUARD_REASON)

    def _guardAgain(self, way, move, fromHere):
        """``way``, checked and written down (again) where it is not in the books."""
        with self._guardMutex:
            self._guardStillOn(move, way)
            if not self._guardOwns(way, move):
                if fromHere is not None:
                    way = fromHere()
                self.checkGuard(way)
                self._guardClaim(way, move, relative=fromHere is not None)
            return way

    def _guardBegin(self, way, move, fromHere=None, scanFor=0.0) -> Dict[str, object]:
        """``move`` starts now. ``way``: {axis: device µm or (lo, hi)}, allowed before (guardTake,
        guardSweep) or not; where a stop or another command has touched it since, it is checked
        again. ``fromHere``: a function that works out ``way`` where that counts from the present
        position; it may then be another one: returns it. ``scanFor``: it is a scan the board runs
        on its own, for so long at most (s). StageLimitError when it must not start."""
        if self.objectiveGuard is None:
            return way
        try:
            if self.boardLimits is not None:
                way = self._guardAgain(way, move, fromHere)
                self.boardLimits.prepare()      # the motor boards let the axes go there; may take a while
            with self._guardMutex:
                way = self._guardAgain(way, move, fromHere)
                axes, now = self._guarded(way), time.monotonic()
                with self._guardBooks:
                    self._guardStillOn(move, way)
                    move.sure = all(now - t > IN_TRANSIT_S for (ax, _), t in self._lastSent.items() if ax in axes)
                    self._lastSent.update({(ax, fromHere is not None): now for ax in axes})
                    if scanFor:
                        self._scans.append(_Scan({ax: self._reach(ax, way) for ax in axes}, now + scanFor))
                    self._guardWay(way, move)
                return way
        except Exception:
            self._guardGiveUp(move)
            raise

    def _guardStoppedWhileSent(self, way) -> bool:
        """The axes of a move that was just sent were stopped after it began: the Stop may have
        got to the board first."""
        with self._guardBooks:
            return any(ax in self._spans and self._spans[ax].move is None for ax in self._guarded(way))

    def _guardArrived(self, targets, move) -> bool:
        """A move that was waited for is over: the axes stand at ``targets``, up to a step, as the
        board has reported. False: not sure, an axis was stopped or sent elsewhere meanwhile."""
        if self.objectiveGuard is None:
            return True
        active = self.guardReplacesCeiling()    # with the protection off the board's reports do that
        with self._guardBooks:
            here = {ax: v + self._guardOffset(ax) for ax, v in self._position.items()}
            if not move.sure or not self._guardOwns(targets, move) or active and any(
                    self._guardAlike(ax, here) for ax in self._guarded(targets)):
                return False
            for ax, v in targets.items() if active else ():     # what the board reported stays: small steps are rounded
                if ax not in GUARD_AXES or abs(here.get(ax, math.inf) - v) > self._slack(ax):
                    self._position[ax] = v - self._guardOffset(ax)
            for ax in self._guarded(targets):
                del self._spans[ax]
                self._lastSent.pop((ax, True), None)
                self._lastSent.pop((ax, False), None)
        if self.boardLimits is not None:
            self.boardLimits.update()
        return True

    def _guardOver(self, which):
        """The ways that ``which(axis, span)`` picks are over: the axes stand anywhere on them."""
        with self._guardBooks:
            for ax, span in list(self._spans.items()):
                if which(ax, span):
                    self._spans[ax] = span._replace(target=None, since=time.monotonic(), move=None)

    def _guardStopped(self, axes) -> bool:
        """The axes are being stopped, and what was asked for before is called off. Not under the
        mutex: nothing may delay a stop. True: a move began a moment ago, the Stop may overtake it."""
        now = time.monotonic()
        with self._guardBooks:
            for ax in axes:
                self._stops[ax] = self._stops.get(ax, 0) + 1
            justBegun = any(ax in axes and span.move is not None and 0 <= now - span.since < IN_TRANSIT_S
                            for ax, span in self._spans.items())
            self._guardOver(lambda ax, span: ax in axes)
        return justBegun

    def _guardGiveUp(self, move):
        """What has not started yet of ``move`` will not."""
        self._guardOver(lambda ax, span: span.move is move and span.since == math.inf)

    @contextlib.contextmanager
    def guardScanTurn(self):
        """Around the start of a scan; gives what _guardBegin needs. The board runs one scan at a
        time, and the start of another one changes the steps of that one: with the protection on
        it waits until that has ended."""
        asked = self.guardAskJog(["scan"])["scan"]
        with self._scanMutex:
            while self._scans and self.guardReplacesCeiling() and not self.guardCalledOff(asked, ("X", "Y")):
                time.sleep(0.02)
                self._guardScanOver()       # the message may have got lost
            yield asked
            if asked.calledOff and self.guardReplacesCeiling():     # that stop may have got to the board first
                self.stop_stage_scanning()

    def _guardStopScans(self):
        """The scans are told to end, and one that still waits for its turn will not start. Until
        the board says that they did, they count."""
        latest = time.monotonic() + SCAN_ENDS_S
        with self._guardBooks:
            self.guardAskJog(["scan"])
            self._scans[:] = [scan._replace(until=min(scan.until, latest)) for scan in self._scans]

    def _guardScanOver(self, message=None):
        """The board says that a scan has ended (uc2rest callback): the first one that was
        started. Without a message: those that must be over by now. Their axes stand anywhere."""
        now = time.monotonic()
        with self._guardBooks:
            over = self._scans[:1] if message is not None else [scan for scan in self._scans if scan.until < now]
            for scan in over:
                self._spans.update({ax: _Span(*self._guardRange(ax), None, now) for ax in scan.area})
                self._scans.remove(scan)

    def _guardCounts(self, targets):
        """A move that is not waited for was sent to ``targets`` (user µm): until the board
        reports, that counts as the position. Not where it was seen standing meanwhile."""
        active = self.guardReplacesCeiling()
        with self._guardBooks:
            self._position.update({ax: v for ax, v in targets.items()
                                   if not active or ax in self._spans or ax not in GUARD_AXES})

    def _guardStandsAt(self, targets) -> bool:
        """The board itself says that the axes stand at ``targets`` (device µm)."""
        agree = 0
        for _ in range(4):      # an answer may get lost, or be another axis' position
            read = self._guardRead()
            agree += all(ax in read and abs(read[ax] - v) <= self._slack(ax) for ax, v in targets.items())
            if agree == 2:
                return True
        return False

    def _slack(self, axis) -> float:
        """How far from its target (µm) an axis may stand after a move that went well."""
        return ARRIVED_UM

    def _guardReported(self, axis, value):
        """The board reports ``axis`` at ``value`` (device µm). One that stood still elsewhere was
        moved with the gamepad, or the board took one axis for another: until it is asked it may
        be at either place. Called from the serial thread, which must not wait for the mutex."""
        with self._guardBooks:
            here = float(self._position.get(axis, value - self._guardOffset(axis))) + self._guardOffset(axis)
            span = self._spans.get(axis)
            if span is not None and span.move is not None and abs(value - span.target) > self._slack(axis):
                span.move.sure = False
            elif span is None and self.objectiveGuard is not None and axis in GUARD_AXES and abs(value - here) > ARRIVED_UM:
                self._spans[axis] = _Span(min(here, value), max(here, value), None, -math.inf)
            self._position[axis] = value - self._guardOffset(axis)

    def _guardRead(self) -> Dict[str, float]:
        """Fresh device positions; an axis the board did not report is left out."""
        read = getattr(self, "_readDevicePositions", None)
        try:
            if read is None:
                return {ax: float(v) + self._guardOffset(ax) for ax, v in (self.getPosition() or {}).items()}
            positions = read()
        except Exception:
            return {}
        found = {ax: float(positions[self.axisIds[ax]]) for ax in self._axes}
        return {ax: v for ax, v in found.items() if math.isfinite(v)}

    def _guardSettle(self):
        """Forget the ways of the axes that stand still by now. The board is asked when all
        commands have reached it: twice, and four times where that leaves a doubt."""
        self._guardScanOver()       # of those whose message got lost
        with self._guardBooks:
            spans = dict(self._spans)
        now = time.monotonic()
        last = max((span.since for span in spans.values() if span.since <= now), default=-math.inf)
        time.sleep(max(0.0, last + IN_TRANSIT_S - now))
        asked, reads, pause = time.monotonic(), [], 0.05
        while pause and len(reads) < 4:
            if reads:
                time.sleep(pause)
            self._guardForget(spans)
            reads.append(self._guardRead())
            if len(reads) > 1:
                pause = max((self._guardDoubt(ax, span, reads) for ax, span in spans.items()), default=0)
        with self._guardBooks:
            for ax, span in spans.items():
                seen = [read.get(ax) for read in reads]
                if self._spans.get(ax) is not span or None in seen:
                    continue        # stopped or sent elsewhere meanwhile, or no answer
                if asked - span.since >= IN_TRANSIT_S and \
                        max(seen) - min(seen) <= (1.0 if self._guardEnded(span, seen[-1]) else 0.0):
                    self._position[ax] = seen[-1] - self._guardOffset(ax)
                    del self._spans[ax]

    @staticmethod
    def _guardEnded(span, value) -> bool:
        """An axis at ``value`` will not go on: it was stopped, or is at its target."""
        return span.target is None or abs(value - span.target) <= 2.0

    def _guardDoubt(self, axis, span, reads) -> float:
        """After how long (s) to ask the board once more about an axis that seems to stand, 0:
        there is no doubt. Elsewhere than at its target it may just be slow. Where it was not
        sent, or at the same position as another axis, it may be the other one's."""
        first, value = (read.get(axis) for read in reads[:2])
        if first is None or value is None or abs(value - first) > 1.0:
            return 0
        if not self._guardEnded(span, value):
            return AT_REST_S / 2 if value == first else 0
        there = span.lo - ARRIVED_UM <= value <= span.hi + ARRIVED_UM
        return 0 if there and not self._guardAlike(axis, reads[1]) else 0.05

    def _guardAlike(self, axis, positions) -> bool:
        """In ``positions`` {axis: µm} another axis is at the same step count: the board may have
        taken one for the other (FRAME, 2026-12-17: 3 % of the answers)."""
        sizes = getattr(self, "stepSizes", None) or {}
        steps = {ax: abs(v / (sizes.get(ax) or 1.0)) for ax, v in positions.items()}
        return any(ax != axis and abs(v - steps[axis]) <= 2.0 for ax, v in steps.items())

    # ------------------------------------------------------------ jogs, homing

    def guardJogEnd(self, axis, direction) -> Optional[float]:
        """Where a jog of ``axis`` has to end because of a lens (device µm); None: nowhere.
        StageLimitError when it must not start."""
        guard = self._activeGuard()
        if guard is None or axis not in GUARD_AXES:
            return None
        step = math.copysign(2.0, direction)        # a jog that cannot go this far is refused
        ahead = 1 if direction > 0 else 0
        with self._guardMutex:
            lo, hi = self._guardRange(axis)
            here = (lo, hi)[ahead]
            if lo != hi and self._guardRefusal(guard, {axis: here + step}):
                span = self._spans.get(axis)
                if span is not None and span.move is not None:      # it is on its way to there: this jog
                    here = (lo, hi)[1 - ahead]                      # may only be another speed for it
                else:       # it was stopped somewhere on the way there
                    here = sorted((lo, self._guardRead().get(axis, here), hi))[1]
            self.checkGuard({axis: here + step})
            here = max(here + step, self._guardRange(axis)[ahead], key=lambda v: v * direction)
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
            good, bad = here, end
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
            if self._unsettled:
                self._guardSettle()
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
        if guard is not None and self._unsettled:
            with self._guardMutex:
                self._guardSettle()
        bound = guard.clearZ(self.guardRect(), self.parkedDistance) if guard is not None else None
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
        if not self._guardStandsAt({"Z": target}):
            raise self._limitBlocked("The lens was stopped on its way back from the sample. Nothing else was moved. "
                                     "Lens protection, Objective page.", reason=GUARD_REASON, axis="Z")
        return True

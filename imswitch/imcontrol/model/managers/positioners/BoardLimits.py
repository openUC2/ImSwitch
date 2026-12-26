"""The lens protection on the motor boards (docs/OBJECTIVE_GUARD.md).

The gamepad talks to the motor boards directly, past ImSwitch and its checks. Firmware with
soft limits (uc2-esp32 motor/SoftLimit.h) keeps every axis inside a range the host sets.

The ranges of the axes are independent of each other, so what is sent is a box in which every
combination of X, Y, Z and A is safe: either

* working: X and Y where the lens in the beam may go up to its limit (the holder's window), Z
  up to the lowest limit in there, A at the slot in the beam, or
* retracted: Z below the clear height, X, Y and A free. That is how the gamepad leaves the
  window: back off, go to its edge, and the box opens.

ImSwitch checks its own moves exactly, and they may lead out of the box. ``prepare`` widens the
box to the way of such a move just before it; a thread puts the normal one back when the stage
stands. What narrows the box is always sent before what widens it.
"""
import math
import threading
import time
from typing import Callable, Dict, Optional, Set, Tuple

OPEN = (-math.inf, math.inf)
AXES = ("X", "Y", "Z", "A")
OPEN_STEPS = 2 ** 30
REACH_UM = 300000.0         # further than any stage goes: the side is open
EDGE_UM = 1000.0            # retracted and this close to the edge of the window: let it out
DROP = 0.25                 # share of a lens' range a wider XY area may cost (tilted sample)
CHECK_S = 5.0               # one axis' range is read back this often: a restarted board has none
ASK_AGAIN_S = 60.0          # a board without soft limits is asked again (it may have been flashed)
REST_S = 1.0                # the position has not changed for this long: the move is over

Box = Dict[str, Tuple[float, float]]


class BoardLimits:

    def __init__(self, stage, logger):
        self._stage, self._logger = stage, logger
        self._lock = threading.RLock()
        self._starting = threading.Lock()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._closed = False
        self._sent: Dict[str, Tuple[int, int]] = {}     # what the boards hold (steps); no entry: open
        self._lacking: Set[str] = set()                 # axes whose board has no soft limits
        self._askAt: Optional[float] = None             # when to ask all boards; None: never asked
        self.onChange: Optional[Callable[[], None]] = None      # the state is another one
        self._told = None
        self._checkNext = 0
        self._checkedAt = 0.0
        self._restSince = (None, 0.0)

    # ------------------------------------------------------------------ public

    @property
    def wanted(self) -> bool:
        guard = self._stage.objectiveGuard
        return bool(guard is not None and guard.active and guard.config.get("firmwareLimits"))

    def state(self) -> dict:
        """{supported: whether the board of Z knows soft limits (None: not asked yet), active:
        it holds a range, lacking: the other axes whose boards do not know them}."""
        if self._askAt is None:         # somebody wants to know: ask (again)
            self.update()
        return self._state()

    def _state(self) -> dict:
        if self._askAt is None:
            return {"supported": None, "active": False, "lacking": []}
        return {"supported": "Z" not in self._lacking, "active": "Z" in self._sent,
                "lacking": sorted(self._lacking - {"Z"})}

    def update(self):
        """Something changed: look at the box soon (does not wait, any thread)."""
        if self._closed:
            return
        self._wake.set()
        with self._starting:
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="BoardLimits", daemon=True)
                self._thread.start()

    def prepare(self):
        """The stage is about to make a move ImSwitch has checked (its way is in the stage's
        spans): make sure the boards let it pass."""
        if not self._sent:
            return
        with self._lock:
            if not self.wanted:         # switched off just now
                self._send({})
                return
            way = {ax: self._stage._guardRange(ax) for ax in self._axes()}
            if all(self._inside(self._steps(ax, r), self._sent.get(ax)) for ax, r in way.items()):
                return
            self._send(way)

    def forget(self, axis=None):
        """The position counter of an axis was set anew: its range has to be sent again."""
        with self._lock:
            for ax in [axis] if axis else list(self._sent):
                self._sent.pop(ax, None)
        self.update()

    def close(self):
        """ImSwitch ends: nobody could move the limits any more, so they go."""
        self._closed = True
        self._wake.set()
        with self._lock:
            if self._sent:
                self._send({})

    # ------------------------------------------------------------------ thread

    def _run(self):
        while not self._closed:
            self._wake.wait(timeout=2.0 if self.wanted else None)
            self._wake.clear()
            if self._closed:
                return
            try:
                self.refresh()
            except Exception as e:
                self._logger.warning(f"Limits on the motor boards not updated: {e}")
            state = self._state()
            if state != self._told and self.onChange is not None:
                self._told = state
                self.onChange()
            time.sleep(0.1)

    def refresh(self):
        """Bring the boards to the box that fits now, unless a move is under way."""
        with self._lock:
            if self._askAt is None or (self._lacking and time.monotonic() > self._askAt):
                if not self._takeStock():
                    return
            if not self.wanted or "Z" in self._lacking:
                if self._sent:
                    self._send({})
                return
            if self._moving():
                return
            self._verify()
            self._look()
            if not all(self._zeroKnown(ax) for ax in self._axes()):
                self._stage.isAxisHomed("Z")        # asks the board, for all axes
            box = self.box()
            if any(self._steps(ax, box.get(ax, OPEN)) != self._sent.get(ax) for ax in self._axes()) \
                    and self._standsStill():
                self._send(self.box(), careful=True)

    def _takeStock(self) -> bool:
        """Ask every board what it holds: whether it knows ranges at all, and those of an
        ImSwitch that ended without taking them back. False: no answer."""
        axes = self._allAxes()
        held = self._read(axes)
        if held is None:
            return False
        lacking = {ax for ax in axes if ax not in held}
        if self._askAt is None or lacking != self._lacking:
            self._logger.info("Soft limits on the motor boards: " + ("yes" if not lacking else
                              f"not for {', '.join(sorted(lacking))}"))
        self._lacking, self._askAt = lacking, time.monotonic() + ASK_AGAIN_S
        self._sent = {ax: r for ax, r in held.items() if r is not None}
        return True

    def _standsStill(self, box: Optional[Box] = None) -> bool:
        """Asks the board: no axis moves, and all are inside ``box``."""
        first = self._look()
        time.sleep(0.05)
        second = self._look()
        if not all(ax in first and ax in second for ax in self._axes()):
            return False
        return all(abs(first[ax] - second[ax]) <= 1.0 for ax in self._axes()) and all(
            r[0] - 5.0 <= second[ax] <= r[1] + 5.0 for ax, r in (box or {}).items() if ax in second and ax != "Z")

    def _look(self) -> Dict[str, float]:
        """Fresh device positions, which the stage takes over: the gamepad moves without
        telling ImSwitch."""
        stage = self._stage
        before = dict(stage._position)
        found = stage._guardRead()
        with stage._guardMutex, stage._guardBooks:
            if not stage._unsettled and stage._position == before:      # no move of ImSwitch since
                for ax, v in found.items():
                    stage._guardReported(ax, v)
        return found

    def _moving(self) -> bool:
        """An axis is on its way. A move nobody waits for ends when the position stands."""
        stage = self._stage
        if not stage._unsettled:
            return False
        position = tuple(stage._position.get(ax, 0) for ax in AXES)
        if position != self._restSince[0]:
            self._restSince = (position, time.monotonic())
            return True
        if time.monotonic() - self._restSince[1] < REST_S:
            return True
        with stage._guardMutex:
            stage._guardSettle()
        return stage._unsettled

    def _verify(self):
        """Read one axis' range back now and then: a board that restarted has lost it."""
        if not self._sent or time.monotonic() - self._checkedAt < CHECK_S:
            return
        self._checkedAt = time.monotonic()
        axes = sorted(self._sent)
        self._checkNext = (self._checkNext + 1) % len(axes)
        ax = axes[self._checkNext]
        held = self._read([ax])
        if held is not None and held.get(ax) != self._sent[ax]:
            self._logger.warning(f"The motor board of {ax} has lost its range (did it restart?)")
            self._stage.isAxisHomed(ax)     # refreshes the homed flags
            if held.get(ax) is None:
                del self._sent[ax]
            else:
                self._sent[ax] = held[ax]

    # --------------------------------------------------------------------- box

    def _axes(self):
        """The axes a range can be given for."""
        return [ax for ax in self._allAxes() if ax not in self._lacking]

    def _allAxes(self):
        """The axes with a motor of their own."""
        stage = self._stage
        found = [ax for ax in AXES if ax in stage.axisIds and ax in stage._axes]
        if getattr(stage, "isCoreXY", False):
            found = [ax for ax in found if ax not in ("X", "Y")]
        if getattr(stage, "isDualAxis", False):
            found = [ax for ax in found if ax != "A"]
        return found

    def _travel(self, axis) -> Tuple[float, float]:
        stage = self._stage
        if not stage.limitEnabled.get(axis):
            return OPEN
        lo, hi = float(stage.minPos.get(axis, -math.inf)), float(stage.maxPos.get(axis, math.inf))
        return (lo, hi) if lo < hi else OPEN

    def _zeroKnown(self, axis) -> bool:
        """False: the board says the axis was not homed since it started; its counter says
        nothing."""
        return getattr(self._stage._motor, "homed", {}).get(self._stage.axisIds[axis]) is not False

    def box(self) -> Box:
        """{axis: (lo, hi)} device µm in which every combination is safe for the lenses."""
        stage = self._stage
        guard = stage._activeGuard()
        if guard is None:
            return {}
        with stage._guardMutex:
            here = {ax: stage._guardRange(ax)[0] for ax in AXES}
            slot = stage.guardSlot()
            clear = guard.clearZ(stage.guardRect(), stage.parkedDistance)
            free = {ax: self._travel(ax) for ax in AXES}

            def upTo(z):
                lo, hi = free["Z"]
                return (lo, min(hi, z)) if guard.sign > 0 else (max(lo, z), hi)

            if clear is None:       # no lens is limited
                return free
            if not self._zeroKnown("Z"):
                return {**free, "Z": upTo(here["Z"]), "X": (here["X"],) * 2, "Y": (here["Y"],) * 2,
                        "A": (here["A"],) * 2}
            retracted = {**free, "Z": upTo(clear.z)}
            back = guard.passes(here["Z"], clear)
            bound = None if slot is None else guard.limitAt(here["X"], here["Y"], slot, stage.parkedDistance)
            if slot is None or bound is None or guard.passes(bound.z, clear):
                box = retracted
            else:
                area, narrow = self._workArea(guard, here, slot, bound)
                bound = guard.limit((area[0][0], area[1][0], area[0][1], area[1][1]), slot, stage.parkedDistance)
                box = {"X": area[0], "Y": area[1], "Z": upTo(bound.z), "A": free["A"]}
                if stage.turretPositions:
                    from .GuardedStage import TURRET_FINE_UM
                    centre = float(stage.turretPositions[slot]) + stage._guardOffset("A")
                    box["A"] = (centre - TURRET_FINE_UM, centre + TURRET_FINE_UM)
                if back and narrow:
                    box = retracted
            nearest = here["Z"]
            end = box["Z"][1] if guard.sign > 0 else box["Z"][0]
            if guard.sign * (nearest - end) > 0.5:      # too close already: only back
                box = {**box, "X": (here["X"],) * 2, "Y": (here["Y"],) * 2, "A": (here["A"],) * 2}
            return {ax: r if self._zeroKnown(ax) or r[0] == r[1] else OPEN for ax, r in box.items()}

    def _workArea(self, guard, here, slot, bound):
        """((x0, x1), (y0, y1)) around ``here`` in which the lens may go (nearly) as far as
        here, and whether the stage stands at an edge of it that is not the travel's."""
        stage = self._stage
        lens = next((ln for ln in guard.lenses if ln.slot == bound.slot), None)
        lowest = guard.sign * bound.z - max(5.0, DROP * (guard.allowed(lens) if lens else 0.0))
        rect = [here["X"], here["Y"], here["X"], here["Y"]]
        narrow = False
        for index, axis, direction in ((0, "X", -1), (2, "X", 1), (1, "Y", -1), (3, "Y", 1)):
            end = self._travel(axis)[0 if direction < 0 else 1]
            far = abs(end - here[axis]) if math.isfinite(end) else REACH_UM

            def fine(distance):
                trial = list(rect)
                trial[index] = here[axis] + direction * distance
                found = guard.limit(tuple(trial), slot, stage.parkedDistance)
                return found is None or guard.sign * found.z >= lowest

            if (end - here[axis]) * direction <= 0:     # outside its travel already
                continue
            if fine(far):
                reach = far
            else:
                good, bad = 0.0, far
                while bad - good > 20.0:
                    middle = (good + bad) / 2
                    good, bad = (middle, bad) if fine(middle) else (good, middle)
                reach = good
                narrow = narrow or reach < EDGE_UM
            rect[index] = here[axis] + direction * reach

        def side(value, axis):
            return value if abs(value - here[axis]) < REACH_UM - 1 else math.copysign(math.inf, value - here[axis])

        return ((side(rect[0], "X"), side(rect[2], "X")), (side(rect[1], "Y"), side(rect[3], "Y"))), narrow

    # ------------------------------------------------------------------- board

    def _steps(self, axis, limits) -> Optional[Tuple[int, int]]:
        """Device µm -> motor steps, a step wider for the rounding of moves that end exactly
        on a limit; None: open on both sides."""
        if limits == OPEN:
            return None
        motor, sid = self._stage._motor, self._stage.axisIds[axis]
        scale = float(motor.direction[sid]) / float(motor.stepSize[sid])
        lo, hi = sorted(v * scale for v in limits)
        return (max(-OPEN_STEPS, math.floor(lo) - 1) if math.isfinite(lo) else -OPEN_STEPS,
                min(OPEN_STEPS, math.ceil(hi) + 1) if math.isfinite(hi) else OPEN_STEPS)

    @staticmethod
    def _inside(inner, outer) -> bool:
        if outer is None:
            return True
        return inner is not None and outer[0] <= inner[0] and inner[1] <= outer[1]

    def _send(self, box: Box, careful=False):
        """Give the boards ``box``: first everything that narrows, then what widens.
        ``careful``: only widen once the stage is seen inside the narrowed ranges."""
        first, then = [], []
        for ax in self._axes():
            new, old = self._steps(ax, box.get(ax, OPEN)), self._sent.get(ax)
            if new == old:
                continue
            if self._inside(new, old):
                first.append((ax, new))
                continue
            if new is not None and old is not None:
                both = (max(new[0], old[0]), min(new[1], old[1]))
                if both != old and both[0] <= both[1]:
                    first.append((ax, both))
            then.append((ax, new))
        if careful and first and then:
            self._transmit(first)
            if self._standsStill(box):
                self._transmit(then)
        else:
            self._transmit(first + then)

    def _transmit(self, ranges):
        """Send [(axis, (min, max) or None)] in this order and note what the boards then hold."""
        entries = [{"stepperid": self._stage.axisIds[ax], "isen": 0} if r is None else
                   {"stepperid": self._stage.axisIds[ax], "min": r[0], "max": r[1], "isen": 1}
                   for ax, r in ranges]
        if not entries:
            return
        held = self._post("/motor_act", {"softlimits": {"steppers": entries}})
        if held is None:
            self._logger.warning("The motor boards did not confirm their limits")
            return
        for ax, wanted in dict(ranges).items():
            if ax not in held:          # not reached, or another board since
                self._logger.warning(f"The motor board of {ax} did not take its range")
                self._lacking.add(ax)
                self._askAt = time.monotonic() + CHECK_S
            elif held[ax] != wanted:
                self._logger.warning(f"The motor board of {ax} holds {held[ax]} instead of {wanted}")
            if held.get(ax) is None:
                self._sent.pop(ax, None)
            else:
                self._sent[ax] = held[ax]

    def _read(self, axes) -> Optional[Dict[str, Optional[Tuple[int, int]]]]:
        return self._post("/motor_get", {"softlimits": {"steppers": [
            {"stepperid": self._stage.axisIds[ax]} for ax in axes]}})

    def _post(self, path, payload) -> Optional[Dict[str, Optional[Tuple[int, int]]]]:
        """The ranges in the answer as {axis: (min, max) or None (off)}; an axis whose board
        does not know them is missing. None: no answer."""
        def accept(reply):
            return isinstance(reply, dict) and any(k in reply for k in ("softlimits", "motor", "return"))

        parent = self._stage._motor._parent
        payload = {"task": path, **payload}
        try:
            try:
                reply = parent.post_json(path, payload, getReturn=True, nResponses=1, timeout=2, accept=accept)
            except TypeError:       # an older uc2rest without the accept argument
                reply = parent.post_json(path, payload, getReturn=True, nResponses=1, timeout=2)
        except Exception as e:
            self._logger.debug(f"{path} softlimits: {e}")
            return None
        frames = [f for f in (reply if isinstance(reply, list) else [reply]) if accept(f)]
        for frame in frames:
            if isinstance(frame.get("softlimits"), dict):
                names = {sid: ax for ax, sid in self._stage.axisIds.items()}
                return {names[s["stepperid"]]: (int(s["min"]), int(s["max"])) if s.get("isen") else None
                        for s in frame["softlimits"].get("steppers", [])
                        if s.get("stepperid") in names and "isen" in s}
        return {} if frames else None

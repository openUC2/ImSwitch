"""Probe a mechanical boundary with the collision sensor (crash-detector wizard).

With a protective cap on the objective, one axis steps slowly towards a
boundary (the slide or stage plate in Z, the side of the stage in X/Y) while
the collision sensor of the GPIO board is read after every step:

1. rest: the sensor is read for ``idleS`` while nothing moves. Its rest level
   is the median, its noise 1.4826 x the median absolute deviation.
2. approach: step by ``stepUm`` towards the boundary, settle, read. Contact is
   a deviation of more than ``contact_level`` = max(CONTACT_SIGMA x noise,
   CONTACT_MIN_COUNTS) counts on two steps in a row, or a trip of the board's
   own detector. No contact within ``maxTravelUm``: the probe ends there.
3. push: from contact on, up to ``pushUm`` further (stops early once the
   deviation passes PUSH_STOP_COUNTS), to measure how strongly the sensor
   answers a push. The slope comes from every sample past the first contact.
4. retract: always back to the start position, also after an error or stop.

The result is the contact position and the sensor's response. The threshold
it recommends for the board (the AUTO cap, the MANUAL band) is half the
deviation reached ``pushUm`` past contact, i.e. a trip about halfway into
that push, but at least THRESHOLD_NOISE x noise and THRESHOLD_MIN counts.

The armed auto-stop of ImSwitch stays as it is: if the board trips first, bus
power is cut and the probe reports that instead of retracting.

No ImSwitch imports: the hardware is passed in as callables.
"""
from __future__ import annotations

import statistics
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

CONTACT_SIGMA = 5.0         # contact: deviation > 5 x rest noise ...
CONTACT_MIN_COUNTS = 15     # ... and > 15 counts
CONTACT_STEPS = 2           # ... on this many steps in a row
PUSH_STOP_COUNTS = 800      # end the push early beyond this deviation (counts)
THRESHOLD_NOISE = 8.0       # recommended threshold >= 8 x noise ...
THRESHOLD_MIN = 30          # ... and >= the firmware's AUTO floor (counts)
THRESHOLD_MAX = 2000
IDLE_READ_PERIOD_S = 0.1


@dataclass
class ProbeParams:
    axis: str = "Z"
    direction: int = 1           # +1 / -1: the side the boundary is on
    stepUm: float = 5.0
    maxTravelUm: float = 500.0
    pushUm: float = 10.0         # travel past contact that measures the response
    settleS: float = 0.15        # wait after each step before reading
    idleS: float = 5.0           # rest-level measurement before moving
    readsPerStep: int = 3

    def checked(self) -> "ProbeParams":
        if self.axis not in ("X", "Y", "Z", "A"):
            raise ValueError(f"axis must be X, Y, Z or A, not {self.axis!r}")
        if self.direction not in (1, -1):
            raise ValueError("direction must be +1 or -1")
        if not 0.1 <= self.stepUm <= 50:
            raise ValueError("stepUm must be 0.1-50 µm: the probe has to stop within one step")
        if not self.stepUm <= self.maxTravelUm <= 20000:
            raise ValueError("maxTravelUm must be between stepUm and 20000 µm")
        if not 0 <= self.pushUm <= 50:
            raise ValueError("pushUm must be 0-50 µm")
        self.readsPerStep = max(1, min(int(self.readsPerStep), 10))
        self.idleS = max(1.0, min(float(self.idleS), 60.0))
        self.settleS = max(0.0, min(float(self.settleS), 5.0))
        return self


@dataclass
class ProbeSample:
    travelUm: float
    value: float
    deviation: float
    trip: bool


@dataclass
class ProbeResult:
    status: str = "idle"         # idle | rest | approach | push | retract | contact
                                 # | no_contact | stopped | tripped | error
    message: str = ""
    params: Dict = field(default_factory=dict)
    startPosition: Optional[float] = None
    rest: Optional[float] = None
    noise: Optional[float] = None
    contactLevel: Optional[float] = None
    contactTravelUm: Optional[float] = None
    contactPosition: Optional[float] = None
    deviationAtContact: Optional[float] = None
    pushedUm: Optional[float] = None
    deviationAfterPush: Optional[float] = None
    countsPerUm: Optional[float] = None
    recommendedThreshold: Optional[int] = None
    retracted: bool = False
    samples: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


def rest_statistics(values: List[float]):
    """(rest level, noise) of the sensor at rest: median and 1.4826 x MAD."""
    if not values:
        raise ValueError("no sensor readings")
    rest = statistics.median(values)
    mad = statistics.median(abs(v - rest) for v in values)
    return float(rest), max(1.4826 * mad, 1.0)


def contact_level(noise: float) -> float:
    return max(CONTACT_SIGMA * noise, CONTACT_MIN_COUNTS)


def recommend_threshold(noise: float, deviation_after_push: Optional[float]) -> int:
    """Board threshold: trip about halfway into the measured push, never in the noise."""
    floor = max(THRESHOLD_NOISE * noise, THRESHOLD_MIN)
    if deviation_after_push is None:
        return int(round(floor))
    return int(round(min(max(deviation_after_push / 2.0, floor), THRESHOLD_MAX)))


class CollisionProbe:
    """Runs one probe. ``read()`` returns the board's status dict ("filtered",
    "trip"); ``move_rel(axis, um)`` moves blocking; ``position(axis)`` reads
    the user-frame position. ``stop`` is set from outside to end the probe."""

    def __init__(self, read: Callable[[], dict], move_rel: Callable[[str, float], None],
                 position: Callable[[str], float], stop: Optional[threading.Event] = None,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self._read, self._move_rel, self._position = read, move_rel, position
        self.stop = stop or threading.Event()
        self._sleep, self._clock = sleep, clock
        self.result = ProbeResult()

    # ── helpers ────────────────────────────────────────────────────────
    def _value(self, n: int):
        """Mean filtered value of n reads and whether the board reports a trip."""
        values, trip = [], False
        for _ in range(n):
            status = self._read() or {}
            if "filtered" not in status:
                raise RuntimeError("the collision sensor does not answer (no 'filtered' value)")
            values.append(float(status["filtered"]))
            trip = trip or bool(status.get("trip"))
        return sum(values) / len(values), trip

    def _step(self, axis: str, um: float, travelled: float, rest: float, reads: int,
              settle: float) -> ProbeSample:
        self._move_rel(axis, um)
        if settle:
            self._sleep(settle)
        value, trip = self._value(reads)
        sample = ProbeSample(round(travelled, 3), round(value, 1),
                             round(abs(value - rest), 1), trip)
        self.result.samples.append(asdict(sample))
        return sample

    # ── the probe ──────────────────────────────────────────────────────
    def run(self, params: ProbeParams) -> ProbeResult:
        p = params.checked()
        r = self.result = ProbeResult(status="rest", params=asdict(p))
        step = p.direction * p.stepUm
        travelled = 0.0
        try:
            r.startPosition = float(self._position(p.axis))
            values, t_end = [], self._clock() + p.idleS
            while self._clock() < t_end and not self.stop.is_set():
                values.append(self._value(1)[0])
                self._sleep(IDLE_READ_PERIOD_S)
            r.rest, r.noise = rest_statistics(values)
            r.contactLevel = contact_level(r.noise)

            r.status = "approach"
            above = 0
            while travelled + p.stepUm <= p.maxTravelUm + 1e-9 and not self.stop.is_set():
                travelled += p.stepUm
                s = self._step(p.axis, step, travelled, r.rest, p.readsPerStep, p.settleS)
                above = above + 1 if s.deviation > r.contactLevel else 0
                if s.trip or above >= CONTACT_STEPS:
                    first = travelled - (0 if s.trip else (CONTACT_STEPS - 1) * p.stepUm)
                    r.contactTravelUm = round(first, 3)
                    r.contactPosition = round(r.startPosition + p.direction * first, 3)
                    r.deviationAtContact = s.deviation
                    break
            if self.stop.is_set():
                r.status, r.message = "stopped", "stopped before contact"
                return r
            if r.contactTravelUm is None:
                r.status = "no_contact"
                r.message = f"no contact within {p.maxTravelUm:g} µm"
                r.recommendedThreshold = recommend_threshold(r.noise, None)
                return r

            r.status = "push"
            pushed, dev = 0.0, r.deviationAtContact
            while pushed + 1e-9 < p.pushUm and not self.stop.is_set() and dev < PUSH_STOP_COUNTS:
                d = min(p.stepUm, p.pushUm - pushed)
                pushed += d
                travelled += d
                dev = self._step(p.axis, p.direction * d, travelled, r.rest, p.readsPerStep,
                                 p.settleS).deviation
            r.pushedUm = round(pushed, 3)
            r.deviationAfterPush = dev
            r.countsPerUm = self._slope(r.contactTravelUm)
            r.recommendedThreshold = recommend_threshold(r.noise, dev if pushed > 0 else None)
            r.status, r.message = "contact", (
                f"contact after {r.contactTravelUm:g} µm at {p.axis} = {r.contactPosition:g} µm")
            return r
        except Exception as e:     # noqa: BLE001 - reported, then retracted below
            r.status, r.message = "error", str(e)
            return r
        finally:
            self._retract(p, travelled)

    def _slope(self, contact_travel: float) -> Optional[float]:
        """Deviation per µm over the samples from the first contact on."""
        pts = [(s["travelUm"], s["deviation"]) for s in self.result.samples
               if s["travelUm"] >= contact_travel - 1e-9]
        if len(pts) < 2 or pts[-1][0] <= pts[0][0]:
            return None
        return round((pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0]), 2)

    def _retract(self, p: ProbeParams, travelled: float):
        status = self.result.status
        if travelled <= 0:
            self.result.retracted = True
            return
        tripped = any(s["trip"] for s in self.result.samples)
        self.result.status = "retract"
        try:
            self._move_rel(p.axis, -p.direction * travelled)
            self.result.retracted = True
        except Exception as e:     # noqa: BLE001
            note = "the board tripped (bus power cut?)" if tripped else str(e)
            self.result.message = (self.result.message + "; " if self.result.message else "") + \
                f"could not move back {travelled:g} µm: {note}"
        self.result.status = "tripped" if tripped and not self.result.retracted else status

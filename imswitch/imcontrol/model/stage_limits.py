"""Every limit of the stand in one place: how far the stage may go, and which lens says so.

The rules (docs/LIMITS_AND_OBJECTIVE_MODEL.md has the reasons and worked examples):

1. Every axis stays inside its travel range.
2. There is one Z limit. Each lens on the turret may pass its focus, towards the sample, by half its
   working distance. Where its front is under the sample holder it stays below that instead. The
   limit is the lowest of these over all lenses: the lens that would touch first sets it, whether it
   is in the beam or beside it. Going back is always allowed.
3. The turret turns only with Z at the retract height or further back.

All lengths in µm, device frame (counted from the home switches). Nothing here talks to hardware:
the stage asks before every move (managers/positioners/GuardedStage.py).
"""
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from dataclasses_json import config

GLASS_N = 1.52
COVERSLIP_UM = 170.0        # the working distance of a corrected lens is given behind it
UNKNOWN_LENS_UM = 300.0     # past the focus for a lens whose working distance is not known
RIM_CLEARANCE_UM = 300.0    # kept from the holder's underside
RETRACT_UM = 2000.0         # lens fronts this far below the sample before the turret turns
SLOT_UM = 1000.0            # the turret this close to a slot's position: that lens is in the beam
MAX_TILT = 0.05             # a steeper plane (3°) is a wrong point, not a tilted slide
MIN_BASELINE_UM = 1500.0    # points closer together than this say nothing about a tilt
SAME_PLACE_UM = 1000.0      # a second focus point this close to another one replaces it
OTHER_SAMPLE_UM = 200.0     # an autofocus result this far off the surface found before: another sample is in
FOUND_POINTS = 100          # that many autofocus results are kept

Span = Tuple[float, float]                  # (lo, hi): where an axis may be; lo == hi when it stands
Rect = Tuple[float, float, float, float]    # x0, y0, x1, y1
INF = math.inf


@dataclass
class Objective:
    """One turret slot: everything ImSwitch knows about the lens in it. The setup keeps these as
    objective.slots; the slot is the place in that list."""
    slot: int = field(default=0, metadata=config(exclude=lambda _: True))
    name: str = ""
    magnification: float = 0.0
    NA: float = 0.0
    immersion: str = ""                         # as an OME name; "": guessed from the NA
    turretA: float = 0.0                        # A with this lens in the beam
    focusZ: Optional[float] = None              # Z in focus on the reference sample, None: never stored
    xyOffset: List[float] = field(default_factory=lambda: [0.0, 0.0])   # parcentricity against slot 0
    workingDistanceMm: Optional[float] = None   # None: not known
    noseDiameterMm: Optional[float] = None      # of the lens front; None: not known, NOSE_MM counts
    exposureMs: Optional[float] = None          # camera settings this lens was last used with
    gain: Optional[float] = None
    cameras: Dict[str, Any] = field(default_factory=dict)
    """ {detector: 2x3 affine from pixels to stage µm} as measured by a calibration, or only the pixel
    size (µm) while nothing was measured: then rotation and flip are not known. """
    calibrated: Dict[str, str] = field(default_factory=dict)    # {detector: when that was measured, ISO}

    @property
    def configured(self) -> bool:
        """There is a lens in this slot."""
        return bool(self.name) and (self.magnification or 0) > 0

    @property
    def called(self) -> str:
        """Its name in a message about its limit, with what would move that limit further."""
        return self.name if self.workingDistanceMm else f"{self.name} (working distance not set)"

    def pixelSizeUm(self, detector: str) -> Optional[float]:
        a = self.cameras.get(detector)
        if not isinstance(a, list):
            return a
        return (math.hypot(a[0][0], a[1][0]) + math.hypot(a[0][1], a[1][1])) / 2

    def withPixelSize(self, detector: str, um: float) -> dict:
        """The changes for a pixel size that was typed in; rotation and flip stay as measured."""
        a = self.cameras.get(detector)
        if isinstance(a, list):
            f = um / self.pixelSizeUm(detector)
            um = [[row[0] * f, row[1] * f, row[2]] for row in a]
        return {"cameras": {**self.cameras, detector: um},
                "calibrated": {k: v for k, v in self.calibrated.items() if k != detector}}

    def missing(self) -> List[str]:
        """What a calibration still has to find before this lens is fully known."""
        measured = any(isinstance(a, list) for a in self.cameras.values()) or None
        return [name for name, value in (("focusZ", self.focusZ), ("workingDistanceMm", self.workingDistanceMm),
                                         ("cameras", measured)) if value is None]


NOSE_MM = 22.0      # diameter taken for a lens front that is not known


class Above:
    """What is above the lenses, against the reference sample the foci were stored on.

    The one interface between the limits and everything that knows about the sample and its holder:
    the stored foci alone (this class: flat, open), a plane through focus points, the holder's window
    or 3D model; later a volume measured by a sensor.
    """

    def lowest(self, rect: Rect) -> float:
        """How much higher than the reference the sample lies over ``rect``, at its lowest there."""
        return 0.0

    def rim(self, rect: Optional[Rect]) -> float:
        """How far the holder hangs below the sample over ``rect`` (0: open); None: anywhere."""
        return 0.0


@dataclass
class SampleInHolder(Above):
    """The sample from one source, its holder from another."""
    sample: Above = field(default_factory=Above)
    holder: Above = field(default_factory=Above)

    def lowest(self, rect):
        return self.sample.lowest(rect)

    def rim(self, rect):
        return self.holder.rim(rect)


@dataclass
class Plane(Above):
    """A tilted sample: rise = a x + b y + c, never above the highest point that was measured."""
    a: float = 0.0
    b: float = 0.0
    c: float = 0.0
    highest: float = 0.0
    kind: str = "none"      # what is known: "none", "offset" or "plane"
    warning: str = ""       # why three points or more gave no plane: "pointsTooClose", "tooSteep"

    def at(self, x: float, y: float) -> float:
        return min(self.a * x + self.b * y + self.c, self.highest)

    def lowest(self, rect):
        return min(self.at(x, y) for x in (rect[0], rect[2]) for y in (rect[1], rect[3]))


@dataclass
class Window(Above):
    """A holder that is open where the optical axis is in one of ``openings`` (x0, y0, x1, y1 as
    stage positions) and hangs ``depthUm`` below the sample everywhere else."""
    openings: List[Rect] = field(default_factory=list)
    depthUm: float = 0.0

    def rim(self, rect):
        inside = rect is not None and any(o[0] <= rect[0] and o[1] <= rect[1] and rect[2] <= o[2] and rect[3] <= o[3]
                                          for o in self.openings)
        return 0.0 if inside else self.depthUm


class Bound(NamedTuple):
    z: float            # may not be passed towards the sample
    lens: Objective     # the lens that sets it: the one that would touch first
    why: str            # "sample", "holder" or "turret"


class Refusal(NamedTuple):
    """Why a move must not start. Positions in the device frame, like everything here."""
    axis: str                       # whose limit it is
    at: float                       # how far that axis would get, or where it is
    limit: float                    # where it has to stay
    why: str                        # "travel", "sample", "holder", "turret" (it would turn), "between" (it stands
                                    # there), "notHomed" (Z: nobody knows where it is)
    lens: Optional[Objective] = None
    present: bool = False           # it is the present Z that keeps X, Y or the turret from moving

    def text(self, offset: float = 0.0) -> str:
        """In words. ``offset``: what the user's positions differ by (device - user)."""
        at, limit = f"{self.at - offset:.0f} µm", f"{self.limit - offset:.0f} µm"
        now = f" (Z is at {at})" if self.present else ""
        if self.why == "travel":
            return f"{self.axis} {at} is past the end of its travel at {limit}"
        if self.why == "notHomed":
            return ("Z was not homed since its motor board started, so the distance to the sample is not known. "
                    "Home Z first")
        if self.why == "turret":
            return f"the objective can only be changed with Z at {limit} or further back{now}"
        if self.why == "between":
            return f"no objective stands in the beam, so Z has to stay at {limit} or further back{now}: choose one first"
        what = "reach under the sample holder" if self.why == "holder" else "come too close to the sample"
        return f"the {self.lens.called} would {what}: the limit {'there' if self.present else 'here'} is Z {limit}{now}"


@dataclass
class Limits:
    """Where the stage may go. One object per stand, held by its stage and asked before every move."""
    travel: Dict[str, Span] = field(default_factory=dict)   # {axis: (min, max)}; an axis left out is open
    towards: int = 0                            # +1 / -1: the Z direction that leads to the sample; 0: not known
    lenses: List[Objective] = field(default_factory=list)
    above: Above = field(default_factory=Above)
    glassUm: Optional[float] = None             # glass between lens and sample; None: not known
    retractUm: float = RETRACT_UM
    protect: bool = True                        # False: only the travel ranges count
    inBeam: Optional[int] = None                # no motor turns the turret: the lens put in place by hand, alone
    homed: bool = True                          # False: Z counts from anywhere, nobody knows how close the lenses are
    zEnd: Optional[float] = None                # Z goes no further back than this (its home switch), None: not known

    @property
    def protects(self) -> bool:
        """There is a Z limit, and moves are checked against it."""
        return self.protect and bool(self._counting())

    @property
    def besideUm(self) -> float:
        """How far the lens that is not in use stands beside the beam."""
        a = [lens.turretA for lens in self.lenses]
        return max(a) - min(a) if len(a) > 1 and self.inBeam is None else 0.0

    def slotAt(self, a: Optional[Span]) -> Optional[int]:
        """The lens in the beam with the turret somewhere in ``a``; None: between two slots."""
        if self.inBeam is not None or a is None:
            return self.inBeam
        for lens in self.lenses:
            if all(abs(end - lens.turretA) <= SLOT_UM for end in a):
                return lens.slot
        return None

    def gapUm(self, lens: Objective, rise: float) -> float:
        """Air between the front lens and the sample (or its glass) when in focus, 0 when the working
        distance is not known. With the glass not known the whole rise counts as glass: its near face
        may not have moved at all."""
        lost = max(0.0, rise) if self.glassUm is None else max(0.0, self.glassUm - COVERSLIP_UM) / GLASS_N
        return max(0.0, (lens.workingDistanceMm or 0.0) * 1000.0 - lost)

    def _counting(self) -> List[Objective]:
        """The lenses that set limits: those with a stored focus that are on the stand."""
        return [lens for lens in self.lenses if self.towards and lens.focusZ is not None
                and self.inBeam in (None, lens.slot)]

    def _places(self, lens: Objective, slot: Optional[int]) -> Tuple[float, ...]:
        """Where in X the lens may stand against the beam: in it, or on either side of it."""
        d = self.besideUm
        if not d or lens.slot == slot:
            return (0.0,)
        return (-d, d) if slot is not None else (0.0, -d, d)

    def zLimit(self, rect: Rect, slot: Optional[int]) -> Optional[Bound]:
        """The one Z limit over ``rect``: set by the lens that would touch first, wherever it stands.

        Every lens may pass its focus by half its working distance, and stays below the holder where
        its front is under it. ``slot``: the lens in the beam, None: not known. None: no focus is
        stored yet, or the direction to the sample is not known.
        """
        t, best = self.towards, None
        for lens in self._counting():
            for shift in self._places(lens, slot):
                area = (rect[0] + shift, rect[1], rect[2] + shift, rect[3])
                lo = self.above.lowest(area)
                gap = self.gapUm(lens, lo)
                if lens.workingDistanceMm:
                    s, why = t * lens.focusZ + lo + gap / 2, "sample"
                else:                       # a fixed range, which does not grow with a higher sample
                    s, why = t * lens.focusZ + min(0.0, lo) + UNKNOWN_LENS_UM, "sample"
                r = (lens.noseDiameterMm or NOSE_MM) * 500.0
                rim = self.above.rim((area[0] - r, area[1] - r, area[2] + r, area[3] + r))
                under = t * lens.focusZ + lo + gap - rim - RIM_CLEARANCE_UM
                if rim > 0 and under < s:
                    s, why = under, "holder"
                if best is None or s < best[0]:
                    best = (s, lens, why)
        return None if best is None else Bound(t * best[0], best[1], best[2])

    def retractZ(self, rect: Rect) -> Optional[Bound]:
        """At this Z and behind it the turret may turn and X and Y may go anywhere."""
        t, d, best = self.towards, self.besideUm, None
        x, y = self.travel.get("X", (-INF, INF)), self.travel.get("Y", (-INF, INF))
        known = all(map(math.isfinite, (*x, *y)))
        area = (x[0] - d, y[0], x[1] + d, y[1]) if known else (rect[0] - d, rect[1], rect[2] + d, rect[3])
        deep = self.above.rim(None)
        for lens in self._counting():
            lo = self.above.lowest(area)
            gap = self.gapUm(lens, lo)
            keep = max(self.retractUm, deep + RIM_CLEARANCE_UM if deep else 0.0, gap / 2)
            s = t * lens.focusZ + lo + gap - keep
            if best is None or s < best[0]:
                best = (s, lens)
        if best is None:
            return None
        z = best[0] if self.zEnd is None else max(best[0], t * self.zEnd)
        lo, hi = self.travel.get("Z", (-INF, INF))
        return Bound(min(max(t * z, lo), hi), best[1], "turret")        # as far back as the axis goes

    def _between(self, where: Dict[str, Span]) -> bool:
        """No lens stands in the beam: the turret turns, or was stopped on its way."""
        return self.inBeam is None and "A" in where and self.slotAt(where["A"]) is None

    def limitAt(self, where: Dict[str, Span]) -> Optional[Bound]:
        """The Z that may not be passed while the axes are anywhere in ``where``: the limit over that
        area, or the retract height while no lens stands in the beam. Without A in ``where`` the place
        of the turret is not known, and every lens may be in the beam."""
        x, y = where.get("X", (0.0, 0.0)), where.get("Y", (0.0, 0.0))
        rect = (x[0], y[0], x[1], y[1])
        return self.retractZ(rect) if self._between(where) else self.zLimit(rect, self.slotAt(where.get("A")))

    def unreachable(self, rect: Rect = (0.0, 0.0, 0.0, 0.0)) -> List[Objective]:
        """Lenses that cannot be brought into focus because another one would touch first."""
        return [lens for lens in self._counting() if self.above.lowest(rect) + self.towards * lens.focusZ
                - self.towards * self.zLimit(rect, lens.slot).z > 0.5]

    def refusal(self, where: Dict[str, Span], target: Dict[str, object], travel: bool = True) -> Optional[Refusal]:
        """Why a move from ``where`` to ``target`` must not start; None: it may.

        ``where``: {axis: (lo, hi)}; an axis that is still moving has lo < hi. ``target``: {axis: µm},
        or (lo, hi) for an axis that goes through all of it (a scan). Checked is the way, not only the
        target. Retracting Z is always allowed. Not ``travel``: a place outside the travel ranges is
        meant (the loading position), only the lenses count.
        """
        ends = {ax: v if isinstance(v, tuple) else (v, v) for ax, v in target.items()}
        for ax, span in ends.items() if travel else ():
            lo, hi = self.travel.get(ax, (-INF, INF))
            for v in span:
                if not lo - 0.5 <= v <= hi + 0.5:       # the end itself may arrive rounded
                    return Refusal(ax, v, lo if v < lo else hi, "travel")
        if not (self.protects and "Z" in where):
            return None
        t = self.towards
        after = {ax: (min(lo, *ends.get(ax, (lo,))), max(hi, *ends.get(ax, (hi,)))) for ax, (lo, hi) in where.items()}
        if "A" in ends:
            after.setdefault("A", (-INF, INF))      # it turns from a place that is not known
        present, nearest = max(t * z for z in where["Z"]), max(t * z for z in after["Z"])
        between = self._between(after)
        approaches = nearest > present
        sweeps = any(ax in ends and after[ax][1] - after[ax][0] > 0.5 for ax in "XY" if ax in after)
        turns = between and any(ax in ends for ax in "XYA")
        if not (approaches or sweeps or turns):
            return None
        if not self.homed and (approaches or turns or self.above.rim(None)):
            return Refusal("Z", t * nearest, 0.0, "notHomed", present=not approaches)
        bound = self.limitAt(after)
        if bound is None or nearest <= t * bound.z + 0.5:       # nearest: the Z closest to the sample on the way
            return None
        why = bound.why if not between else "turret" if "A" in ends else "between"
        return Refusal("Z", t * nearest, bound.z, why, bound.lens, present=not approaches)

    def map(self, area: Rect, nx: int, ny: int, slot: Optional[int]) -> dict:
        """The allowed volume seen from above: nx x ny limits over ``area`` as {x, y, z: [[row per y]]}."""
        xs, ys = (np.linspace(area[i], area[i + 2], max(2, int(n))).tolist() for i, n in ((0, nx), (1, ny)))
        rows = [[None if (b := self.zLimit((x, y, x, y), slot)) is None else b.z for x in xs] for y in ys]
        return {"x": xs, "y": ys, "z": rows}


def fit_plane(points: Sequence[Tuple[float, float, float]]) -> Tuple[float, float, float]:
    """(a, b, c) of the least-squares plane z = a x + b y + c through ``points`` (x, y, z)."""
    pts = np.asarray(points, dtype=float)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    (a, b, c), *_ = np.linalg.lstsq(np.column_stack([pts[:, 0] - cx, pts[:, 1] - cy, np.ones(len(pts))]),
                                    pts[:, 2], rcond=None)
    return float(a), float(b), float(c - a * cx - b * cy)


def plane_through(points: Sequence[Tuple[float, float, float]], sure: bool = True) -> Plane:
    """The height of the sample from the points (x, y, rise) at which it was in focus, for the limits.

    One wrong point must not lift the limit: three or more well-spread points give a plane, which is
    lowered until no point lies on the lens' side of it and nowhere above the highest of them. Fewer
    points, or a plane too steep to be a slide, give the offset of the point nearest to the lens;
    unless one of them is ``sure`` (the operator said so, not an autofocus), that can only lower the limit.
    """
    pts = np.array(points, dtype=float).reshape(-1, 3)
    if not len(pts):
        return Plane()
    nearest, highest = float(pts[:, 2].min()), float(pts[:, 2].max())
    offset = Plane(c=nearest, highest=nearest, kind="offset") if sure or nearest < 0 else Plane()
    if len(pts) < 3:
        return offset
    xy = pts[:, :2]
    if np.linalg.svd(xy - xy.mean(axis=0), compute_uv=False)[-1] / math.sqrt(len(pts)) < MIN_BASELINE_UM / 2:
        offset.warning = "pointsTooClose"
        return offset
    a, b, c = fit_plane(pts)
    if math.hypot(a, b) > MAX_TILT:
        offset.warning = "tooSteep"
        return offset
    c += min(0.0, float((pts[:, 2] - xy @ (a, b) - c).min()))
    return Plane(a, b, c, highest, "plane")


class FocusPoint(NamedTuple):
    """A place where the sample was in focus with the lens in ``slot`` (device µm)."""
    x: float
    y: float
    z: float
    slot: int
    sure: bool = True       # the operator said so; False: an autofocus found it


def _heights(points: Sequence[FocusPoint], lenses: Sequence[Objective], towards: int) -> List[Tuple[float, float, float]]:
    """(x, y, height against the reference sample) of the points taken with a lens whose focus is stored."""
    focus = {lens.slot: lens.focusZ for lens in lenses if lens.focusZ is not None}
    return [(p.x, p.y, towards * (p.z - focus[p.slot])) for p in points if p.slot in focus]


def _fits(x: float, y: float, height: float, before: Sequence[Tuple[float, float, float]]) -> bool:
    """The height lies on the surface through the points ``before``. While these give no plane, the
    sample may be tilted between them and here."""
    plane = plane_through(before)
    if plane.kind == "plane":
        return abs(plane.a * x + plane.b * y + plane.c - height) <= OTHER_SAMPLE_UM
    away, near = min((math.hypot(p[0] - x, p[1] - y), p[2]) for p in before)
    return abs(near - height) <= OTHER_SAMPLE_UM + MAX_TILT * away


def _elsewhere(points: Sequence[FocusPoint], place: FocusPoint) -> List[FocusPoint]:
    return [p for p in points if max(abs(p.x - place.x), abs(p.y - place.y)) > SAME_PLACE_UM]


class SampleInPlace:
    """The sample on the stage: where it was in focus, and the glass it is seen through. Only known while
    ImSwitch runs: after a restart nobody can say whether it is still the same one."""

    def __init__(self):
        self.points: List[FocusPoint] = []
        self.glassUm: Optional[float] = None    # None: not known, the setup's counts

    def add(self, point: FocusPoint, lenses: Sequence[Objective] = (), towards: int = 1):
        """A later point replaces the ones at the same place, one of an autofocus none of the operator's.
        An autofocus result that does not fit to the ones before: another sample is in, or something
        else was in focus then. Only the new one counts."""
        sure, found = [p for p in self.points if p.sure], [p for p in self.points if not p.sure]
        new, before = _heights([point], lenses, towards), _heights(found, lenses, towards)
        if point.sure:
            sure = _elsewhere(sure, point)
        elif new and before and not _fits(*new[0], before):
            found = []
        self.points = [*sure, *_elsewhere(found, point)[-FOUND_POINTS:], point]

    def forget(self) -> bool:
        """Another sample is in, or may be. Returns whether anything was known about this one."""
        known = bool(self.points) or self.glassUm is not None
        self.points, self.glassUm = [], None
        return known

    def plane(self, lenses: Sequence[Objective], towards: int, told: bool = False) -> Plane:
        """Its height against the reference sample that the foci of ``lenses`` were stored on.
        ``told``: only as the operator said, not as autofocus found it."""
        sure = _heights([p for p in self.points if p.sure], lenses, towards)
        found = [] if told else _heights([p for p in self.points if not p.sure], lenses, towards)
        return plane_through(sure + found, bool(sure))


# What the lens picker offers: typical values, not checked against data sheets. The nose is the
# widest part of the lens within about 3 mm of its front, estimated. Check both on the lens.
LENS_LIBRARY = [
    dict(id="plan-4x-010", name="Plan 4x/0.10", magnification=4, NA=0.10, workingDistanceMm=17.3, noseDiameterMm=16, immersion="Air"),
    dict(id="plan-10x-025", name="Plan 10x/0.25", magnification=10, NA=0.25, workingDistanceMm=5.5, noseDiameterMm=16, immersion="Air"),
    dict(id="fluor-10x-030", name="Plan Fluor 10x/0.30", magnification=10, NA=0.30, workingDistanceMm=7.6, noseDiameterMm=18, immersion="Air"),
    dict(id="plan-20x-040", name="Plan 20x/0.40", magnification=20, NA=0.40, workingDistanceMm=3.0, noseDiameterMm=16, immersion="Air"),
    dict(id="plan-40x-065", name="Plan 40x/0.65", magnification=40, NA=0.65, workingDistanceMm=0.65, noseDiameterMm=12, immersion="Air"),
    dict(id="nikon-pa-4x-020", name="Nikon Plan Apo λ 4x/0.20", magnification=4, NA=0.20, workingDistanceMm=20.0, noseDiameterMm=26, immersion="Air"),
    dict(id="nikon-pa-10x-045", name="Nikon Plan Apo λ 10x/0.45", magnification=10, NA=0.45, workingDistanceMm=4.0, noseDiameterMm=22, immersion="Air"),
    dict(id="nikon-pa-20x-075", name="Nikon Plan Apo λ 20x/0.75", magnification=20, NA=0.75, workingDistanceMm=1.0, noseDiameterMm=22, immersion="Air"),
    dict(id="nikon-pa-40x-095", name="Nikon Plan Apo λ 40x/0.95", magnification=40, NA=0.95, workingDistanceMm=0.16, noseDiameterMm=14, immersion="Air"),
    dict(id="olympus-xapo-10x-040", name="Olympus UPLXAPO 10x/0.40", magnification=10, NA=0.40, workingDistanceMm=3.1, noseDiameterMm=20, immersion="Air"),
    dict(id="olympus-xapo-20x-080", name="Olympus UPLXAPO 20x/0.80", magnification=20, NA=0.80, workingDistanceMm=0.6, noseDiameterMm=18, immersion="Air"),
    dict(id="olympus-ld-20x-045", name="Olympus LUCPLFLN 20x/0.45", magnification=20, NA=0.45, workingDistanceMm=6.6, noseDiameterMm=22, immersion="Air"),
    dict(id="olympus-xapo-40x-095", name="Olympus UPLXAPO 40x/0.95", magnification=40, NA=0.95, workingDistanceMm=0.18, noseDiameterMm=14, immersion="Air"),
    dict(id="olympus-xapo-60x-142", name="Olympus UPLXAPO 60x/1.42 Oil", magnification=60, NA=1.42, workingDistanceMm=0.15, noseDiameterMm=10, immersion="Oil"),
]


def depth_of_field_um(na: float) -> Optional[float]:
    """Diffraction depth of field at 550 nm in air: what "in focus" means for a lens."""
    na = _number(na)
    return 0.55 / (na * na) if na and na > 0 else None


def suggest_lens(magnification, na) -> Optional[dict]:
    """The library lens a slot most likely holds: the same magnification and NA (±0.03), else
    None. Where two match, the one with the shorter working distance (the safer guess)."""
    magnification, na = _number(magnification), _number(na)
    if not magnification or not na:
        return None
    hits = [lens for lens in LENS_LIBRARY
            if abs(lens["magnification"] - magnification) < 0.5 and abs(lens["NA"] - na) <= 0.03]
    return min(hits, key=lambda lens: lens["workingDistanceMm"], default=None)


def _number(value) -> Optional[float]:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


class HolderMap(Above):
    """Underside of a sample holder as a height map: ``depth[iy, ix]`` µm below the sample's
    lower face (0: open or higher), on a grid with ``step`` µm, lower-left corner at (x0, y0),
    device frame. Outside the map the deepest value counts."""

    def __init__(self, x0: float, y0: float, step: float, depth):
        self.x0, self.y0, self.step = float(x0), float(y0), float(step)
        self.depth = np.maximum(np.asarray(depth, dtype=float), 0.0)
        if self.depth.ndim != 2 or not self.depth.size or self.step <= 0:
            raise ValueError("a height map needs a 2D grid and a step > 0")
        self.max = float(self.depth.max())

    def rim(self, area) -> float:
        if area is None:
            return self.max
        ny, nx = self.depth.shape
        i0 = math.floor((area[0] - self.x0) / self.step)
        i1 = math.floor((area[2] - self.x0) / self.step)
        j0 = math.floor((area[1] - self.y0) / self.step)
        j1 = math.floor((area[3] - self.y0) / self.step)
        if i0 < 0 or j0 < 0 or i1 >= nx or j1 >= ny:
            return self.max
        return float(self.depth[j0:j1 + 1, i0:i1 + 1].max())

    def save(self, path):
        np.savez_compressed(path, x0=self.x0, y0=self.y0, step=self.step, depth=self.depth)

    @classmethod
    def load(cls, path) -> "HolderMap":
        with np.load(path, allow_pickle=False) as data:
            return cls(float(data["x0"]), float(data["y0"]), float(data["step"]), data["depth"])

    @classmethod
    def fromStl(cls, data: bytes, centre, rimDepthUm: float, stepMm: float = 1.0,
                mirrorX: bool = False, mirrorY: bool = False, flipZ: bool = False) -> "HolderMap":
        """The underside of a 3D model (STL in mm, lens side down, or ``flipZ``).

        ``centre``: the stage position (device µm) at which the optical axis passes the middle
        of the model; ``rimDepthUm``: how far its lowest point reaches below the sample's
        lower face; ``mirrorX/Y``: the model's axis runs against the stage's.
        """
        triangles = read_stl(data)
        if flipZ:
            triangles[..., 2] *= -1
        low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
        size = high - low
        if not 5 <= max(size[0], size[1]) <= 1000:
            raise ValueError(f"the model is {size[0]:.1f} x {size[1]:.1f} mm: is it in mm?")
        middle = (low + high) / 2
        for axis, mirror in ((0, mirrorX), (1, mirrorY)):
            triangles[..., axis] = (triangles[..., axis] - middle[axis]) * (-1 if mirror else 1)
        x0, y0 = -size[0] / 2, -size[1] / 2
        nx, ny = (max(1, int(math.ceil(size[i] / stepMm))) for i in (0, 1))
        under = _lowest_surface(triangles, x0, y0, stepMm, nx, ny)
        seat = low[2] + rimDepthUm / 1000.0
        depth = np.where(np.isfinite(under), np.maximum(seat - under, 0.0), 0.0) * 1000.0
        return cls(centre[0] + x0 * 1000, centre[1] + y0 * 1000, stepMm * 1000, depth)


def read_stl(data: bytes) -> np.ndarray:
    """Triangles (n, 3, 3) of a binary or ASCII STL file."""
    if len(data) >= 84:
        count = int.from_bytes(data[80:84], "little")
        if count and len(data) == 84 + 50 * count:
            record = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            return np.frombuffer(data, record, count, 84)["v"].astype(float)
    if data[:5].lower() == b"solid":
        numbers = [line.split()[1:4] for line in data.decode("ascii", "ignore").splitlines()
                   if line.strip().startswith("vertex")]
        if numbers and len(numbers) % 3 == 0:
            return np.array(numbers, dtype=float).reshape(-1, 3, 3)
    raise ValueError("not an STL file")


def _lowest_surface(triangles, x0, y0, step, nx, ny) -> np.ndarray:
    """Per grid cell the lowest z of the triangles over it, NaN where there is none. A cell
    counts as covered when the triangle reaches into its bounding range, with the lowest z the
    triangle has there: thin walls are kept and edges come out one cell wide, on the safe side."""
    under = np.full((ny, nx), np.inf)
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    i0 = np.clip(np.floor((lo[:, 0] - x0) / step).astype(int), 0, nx - 1)
    i1 = np.clip(np.floor((hi[:, 0] - x0) / step).astype(int), 0, nx - 1)
    j0 = np.clip(np.floor((lo[:, 1] - y0) / step).astype(int), 0, ny - 1)
    j1 = np.clip(np.floor((hi[:, 1] - y0) / step).astype(int), 0, ny - 1)
    small = (i1 - i0 <= 1) & (j1 - j0 <= 1)
    for di in (0, 1):               # most triangles of a model are smaller than two cells
        for dj in (0, 1):
            np.minimum.at(under, (np.minimum(j0 + dj, j1)[small], np.minimum(i0 + di, i1)[small]),
                          lo[small, 2])
    reach = step * 0.75             # a cell's half diagonal, a little rounded up
    for k in np.nonzero(~small)[0]:
        a, b, c = triangles[k]
        xs = x0 + (np.arange(i0[k], i1[k] + 1) + 0.5) * step
        ys = y0 + (np.arange(j0[k], j1[k] + 1) + 0.5) * step
        gx, gy = np.meshgrid(xs, ys)
        area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        window = under[j0[k]:j1[k] + 1, i0[k]:i1[k] + 1]
        if abs(area) < 1e-9:        # upright wall: everything along its bounding range
            near = np.ones_like(gx, dtype=bool)
            for p, q in ((a, b), (b, c), (c, a)):
                length = math.hypot(q[0] - p[0], q[1] - p[1])
                if length > step:
                    near &= np.abs((q[0] - p[0]) * (gy - p[1]) - (q[1] - p[1]) * (gx - p[0])) / length <= reach
            window[near] = np.minimum(window[near], lo[k, 2])
            continue
        turn = 1.0 if area > 0 else -1.0
        inside = np.ones_like(gx, dtype=bool)
        for p, q in ((a, b), (b, c), (c, a)):
            length = math.hypot(q[0] - p[0], q[1] - p[1])
            if length:
                inside &= turn * ((q[0] - p[0]) * (gy - p[1]) - (q[1] - p[1]) * (gx - p[0])) / length >= -reach
        normal = np.cross(b - a, c - a)
        z = a[2] - (normal[0] * (gx - a[0]) + normal[1] * (gy - a[1])) / normal[2]
        z = np.clip(z - reach * math.hypot(normal[0], normal[1]) / abs(normal[2]), lo[k, 2], hi[k, 2])
        window[inside] = np.minimum(window[inside], z[inside])
    under[~np.isfinite(under)] = np.nan
    return under

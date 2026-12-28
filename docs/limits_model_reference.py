"""Reference model of docs/LIMITS_AND_OBJECTIVE_MODEL.md: every limit of the stand in one place.

The rules as decided on 2026-12-28. Not used by ImSwitch yet: when it is taken over it becomes
imswitch/imcontrol/model/stage_limits.py and replaces model/objective_guard.py, and demo() becomes
its unit test.

All lengths in µm, device frame (counted from the home switches). Nothing here talks to hardware.
Run it with ``python docs/limits_model_reference.py``: the checks at the end are the examples of
the document.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Tuple

GLASS_N = 1.52
COVERSLIP_UM = 170.0        # the working distance of a corrected lens is given behind it
UNKNOWN_LENS_UM = 300.0     # past the focus for a lens whose working distance is not known
RIM_CLEARANCE_UM = 300.0    # kept from the holder's underside
RETRACT_UM = 2000.0         # lens fronts this far below the sample before the turret turns
SLOT_UM = 1000.0            # the turret this close to a slot's position: that lens is in the beam

Span = Tuple[float, float]              # (lo, hi): where an axis may be right now; lo == hi when it stands
Rect = Tuple[float, float, float, float]    # x0, y0, x1, y1


@dataclass
class Objective:
    """One turret slot: everything ImSwitch knows about the lens in it."""
    slot: int
    name: str = ""
    magnification: float = 0.0
    NA: float = 0.0
    immersion: str = "Air"
    turretA: float = 0.0                        # A with this lens in the beam
    focusZ: Optional[float] = None              # Z in focus on the reference sample
    xyOffset: Tuple[float, float] = (0.0, 0.0)  # parcentricity against slot 0
    workingDistanceMm: Optional[float] = None
    noseDiameterMm: float = 20.0
    exposureMs: Optional[float] = None          # camera settings kept per lens
    gain: Optional[float] = None
    cameras: Dict[str, list] = field(default_factory=dict)  # detector -> 2x3 affine, pixel -> stage µm

    def pixelSizeUm(self, detector: str) -> Optional[float]:
        a = self.cameras.get(detector)
        if a is None:
            return None
        return (math.hypot(a[0][0], a[1][0]) + math.hypot(a[0][1], a[1][1])) / 2

    def missing(self) -> List[str]:
        """What a calibration still has to find before this lens is fully known."""
        return [name for name, value in (("focusZ", self.focusZ), ("workingDistanceMm", self.workingDistanceMm),
                                         ("cameras", self.cameras)) if not value]


class Above:
    """What is above the lenses, against the reference sample the foci were stored on.

    The one interface between the limits and everything that knows about the sample and its holder:
    today the stored foci (this class: flat, open), a plane or focus map through measured points,
    the holder's window or 3D model; later a volume measured by a sensor.
    """

    def lowest(self, rect: Rect) -> float:
        """How much higher than the reference the sample lies over ``rect``, at its lowest there."""
        return 0.0

    def rim(self, rect: Optional[Rect]) -> float:
        """How far the holder hangs below the sample over ``rect`` (0: open); None: anywhere."""
        return 0.0


@dataclass
class Plane(Above):
    """A tilted sample: rise = a x + b y + c, never above the highest point that was measured."""
    a: float
    b: float
    c: float
    highest: float

    def lowest(self, rect):
        return min(min(self.a * x + self.b * y + self.c, self.highest)
                   for x in (rect[0], rect[2]) for y in (rect[1], rect[3]))


class Bound(NamedTuple):
    z: float            # may not be passed towards the sample
    lens: Objective     # the lens that sets it: the one that would touch first
    why: str            # "sample", "holder" or "turret"


@dataclass
class Limits:
    """Where the stage may go. One object per stand, asked before every move."""
    travel: Dict[str, Span]                     # {axis: (min, max)}; an axis left out is open
    towards: int                                # +1 / -1: the Z direction that leads to the sample
    lenses: List[Objective]
    above: Above = field(default_factory=Above)
    glassUm: Optional[float] = None             # glass between lens and sample; None: not known
    retractUm: float = RETRACT_UM

    @property
    def besideUm(self) -> float:
        """How far the lens that is not in use stands beside the beam."""
        a = [lens.turretA for lens in self.lenses]
        return max(a) - min(a) if len(a) > 1 else 0.0

    def slotAt(self, a: Span) -> Optional[int]:
        """The lens in the beam with the turret somewhere in ``a``; None: between two slots."""
        for lens in self.lenses:
            if all(abs(end - lens.turretA) <= SLOT_UM for end in a):
                return lens.slot
        return None

    def gapUm(self, lens: Objective, rise: float) -> float:
        """Air between the front lens and the sample (or its glass) when in focus. With the glass
        not known the whole rise counts as glass: its near face may not have moved at all."""
        lost = max(0.0, rise) if self.glassUm is None else max(0.0, self.glassUm - COVERSLIP_UM) / GLASS_N
        return max(0.0, lens.workingDistanceMm * 1000.0 - lost)

    def _places(self, lens: Objective, slot: Optional[int]) -> Tuple[float, ...]:
        """Where in X the lens may stand against the beam: in it, or on either side of it."""
        d = self.besideUm
        if not d or lens.slot == slot:
            return (0.0,)
        return (-d, d) if slot is not None else (0.0, -d, d)

    def zLimit(self, rect: Rect, slot: Optional[int]) -> Optional[Bound]:
        """The one Z limit over ``rect``: set by the lens that would touch first, wherever it stands.

        Every lens may pass its focus by half its working distance, and stays below the holder
        where its front is under it. ``slot``: the lens in the beam, None: not known.
        """
        t, best = self.towards, None
        for lens in self.lenses:
            if lens.focusZ is None:
                continue
            for shift in self._places(lens, slot):
                area = (rect[0] + shift, rect[1], rect[2] + shift, rect[3])
                if not lens.workingDistanceMm:      # the old focus ceiling, and no higher sample
                    s, why = t * lens.focusZ + UNKNOWN_LENS_UM, "sample"
                else:
                    lo = self.above.lowest(area)
                    gap = self.gapUm(lens, lo)
                    s, why = t * lens.focusZ + lo + gap / 2, "sample"
                    r = lens.noseDiameterMm * 500.0
                    rim = self.above.rim((area[0] - r, area[1] - r, area[2] + r, area[3] + r))
                    if rim > 0 and t * lens.focusZ + lo + gap - rim - RIM_CLEARANCE_UM < s:
                        s, why = t * lens.focusZ + lo + gap - rim - RIM_CLEARANCE_UM, "holder"
                if best is None or s < best[0]:
                    best = (s, lens, why)
        return None if best is None else Bound(t * best[0], best[1], best[2])

    def retractZ(self, rect: Rect) -> Optional[Bound]:
        """At this Z and behind it the turret may turn and X and Y may go anywhere."""
        t, d, best = self.towards, self.besideUm, None
        x, y = self.travel.get("X"), self.travel.get("Y")
        area = (x[0] - d, y[0], x[1] + d, y[1]) if x and y else (rect[0] - d, rect[1], rect[2] + d, rect[3])
        deep = self.above.rim(None)
        for lens in self.lenses:
            if lens.focusZ is None:
                continue
            lo = self.above.lowest(area)
            gap = self.gapUm(lens, lo) if lens.workingDistanceMm else 0.0
            keep = max(self.retractUm, deep + RIM_CLEARANCE_UM if deep else 0.0, gap / 2)
            s = t * lens.focusZ + lo + gap - keep
            if best is None or s < best[0]:
                best = (s, lens, "turret")
        if best is None:
            return None
        lo, hi = self.travel.get("Z", (-math.inf, math.inf))
        return Bound(min(max(t * best[0], lo), hi), best[1], best[2])    # as far back as the axis goes

    def unreachable(self) -> List[Objective]:
        """Lenses that cannot be brought into focus because another one would touch first."""
        return [lens for lens in self.lenses if lens.focusZ is not None
                and (bound := self.zLimit((0.0, 0.0, 0.0, 0.0), lens.slot)) is not None
                and self.towards * (lens.focusZ - bound.z) > 0.5]

    def refusal(self, where: Dict[str, Span], target: Dict[str, float]) -> str:
        """Why a move from ``where`` to ``target`` must not start; "" = it may.

        ``where``: {axis: (lo, hi)} for X, Y, Z, A; an axis that is still moving has lo < hi.
        Checked is the way, not only the target. Retracting Z is always allowed.
        """
        for ax, v in target.items():
            lo, hi = self.travel.get(ax, (-math.inf, math.inf))
            if not lo <= v <= hi:
                return f"{ax} {v:.0f} µm is outside its travel ({lo:.0f} to {hi:.0f} µm)"
        t = self.towards
        after = {ax: (min(lo, target.get(ax, lo)), max(hi, target.get(ax, hi))) for ax, (lo, hi) in where.items()}
        rect = (after["X"][0], after["Y"][0], after["X"][1], after["Y"][1])
        slot = self.slotAt(after["A"])          # None while the turret is, or will be, between slots
        approaches = "Z" in target and t * target["Z"] > max(t * z for z in where["Z"])
        sweeps = any(ax in target and after[ax][1] - after[ax][0] > 0.5 for ax in "XY")
        turns = slot is None and any(ax in target for ax in "XYA")
        if not (approaches or sweeps or turns):
            return ""
        bound = self.retractZ(rect) if slot is None else self.zLimit(rect, slot)
        nearest = max(t * z for z in after["Z"])        # the Z closest to the sample on the way
        if bound is None or nearest <= t * bound.z + 0.5:
            return ""
        if bound.why == "turret":
            return f"the objective can only be changed with Z at {bound.z:.0f} µm or further back"
        what = "would reach under the sample holder" if bound.why == "holder" else "would come too close to the sample"
        return f"the {bound.lens.name} {what}: the limit here is Z {bound.z:.0f} µm"


def demo():
    """A FRAME with a 4x/0.20 (20 mm) and a 20x/0.75 (1 mm), +Z towards the sample."""
    x4 = Objective(0, "4x", 4, 0.20, turretA=0, focusZ=5000, workingDistanceMm=20.0, noseDiameterMm=26,
                   cameras={"cam": [[0.86, 0.0, 0.0], [0.0, -0.86, 0.0]]})
    x20 = Objective(1, "20x", 20, 0.75, turretA=38000, focusZ=5600, workingDistanceMm=1.0, noseDiameterMm=22)
    stand = Limits(travel={"X": (0, 120000), "Y": (0, 80000), "Z": (0, 12000)}, towards=1, lenses=[x4, x20])
    spot = (60000, 40000, 60000, 40000)
    here = {"X": (60000, 60000), "Y": (40000, 40000), "Z": (5000, 5000), "A": (0, 0)}

    # one limit, whichever lens is in the beam: the 20x would touch first
    for slot in (0, 1, None):
        bound = stand.zLimit(spot, slot)
        assert bound.z == 5600 + 500 and bound.lens is x20 and bound.why == "sample"
    assert stand.refusal(here, {"Z": 6100}) == "" and "20x would come too close" in stand.refusal(here, {"Z": 6101})
    assert stand.unreachable() == []
    # a pair that cannot work together: at the 10x's focus the 40x beside it would touch
    x40 = Objective(0, "40x", 40, 0.95, turretA=0, focusZ=5600, workingDistanceMm=0.18)
    x10 = Objective(1, "10x", 10, 0.45, turretA=38000, focusZ=5800, workingDistanceMm=4.0)
    assert Limits({}, 1, [x40, x10]).unreachable() == [x10]

    # a sample that lies 400 µm higher: the glass may be that much thicker, so half of it is given
    stand.above = Plane(0.0, 0.0, 400.0, 400.0)
    assert stand.zLimit(spot, 1).z == 5600 + 400 + 300
    # with the glass known (a 1 mm slide) the gap is known too
    stand.above, stand.glassUm = Above(), 1000.0
    assert round(stand.zLimit(spot, 1).z) == round(5600 + (1000 - 830 / 1.52) / 2)
    stand.glassUm = None
    # a tilted slide, 10 µm per mm along X: the 20x beside the beam is limited where it stands
    stand.above = Plane(0.01, 0.0, -600.0, 400.0)
    assert stand.zLimit(spot, 1).z == 6100                      # in the beam, where the slide is level with the reference
    assert stand.zLimit(spot, 0).z == 5600 - 380 + 500          # 38 mm to the side it lies 380 µm lower
    stand.above = Above()

    # the turret turns only with the lens back: 2 mm below where the 20x would touch
    assert stand.retractZ(spot).z == 5600 + 1000 - 2000
    assert "objective can only be changed" in stand.refusal(here, {"A": 38000})
    back = dict(here, Z=(4600, 4600))
    assert stand.refusal(back, {"A": 38000}) == ""
    turning = dict(back, A=(0, 38000))                          # between the slots Z stays back
    assert stand.refusal(turning, {"Z": 5000}) and stand.refusal(turning, {"Z": 1000}) == ""
    # an axis that is still on its way counts with every place it may be at
    assert stand.refusal(dict(here, Z=(5000, 6100)), {"X": 61000}) == ""
    assert stand.refusal(dict(here, Z=(5000, 6200)), {"X": 61000})      # it may be past the limit already
    assert "outside its travel" in stand.refusal(here, {"X": 120001})

    class Window(Above):        # a holder with one opening, 2.8 mm deep around it
        def rim(self, rect):
            inside = rect is not None and 20000 <= rect[0] and rect[2] <= 100000 and 10000 <= rect[1] and rect[3] <= 70000
            return 0.0 if inside else 2800.0
    stand.above = Window()
    assert stand.zLimit(spot, 1).z == 6100                      # the 4x beside the beam is under the frame, far below it
    edge = stand.zLimit((95000, 40000, 95000, 40000), 1)        # the 20x's front reaches under the frame
    assert edge.z == 5600 + 1000 - 2800 - 300 and edge.why == "holder"
    assert stand.retractZ(spot).z == 5600 + 1000 - 3100
    stand.above = Above()

    # a lens whose working distance is not known keeps the 300 µm of the old focus ceiling
    assert Limits({}, 1, [Objective(0, "?", focusZ=5000)]).zLimit(spot, 0).z == 5300
    assert Objective(0, "?", focusZ=5000).missing() == ["workingDistanceMm", "cameras"]
    assert round(x4.pixelSizeUm("cam"), 2) == 0.86
    print("stage limits model: all checks pass")


if __name__ == "__main__":
    demo()

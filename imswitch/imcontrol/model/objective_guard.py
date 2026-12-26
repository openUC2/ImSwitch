"""Lens protection: how far each objective may go towards the sample.

A 20x/0.75 has 1 mm of working distance, a 4x has 17 mm. One Z limit for the whole stand
cannot fit both, and it does not follow a slide that lies higher. This module turns what is
known about the lenses and the sample into one number: the Z the stage may reach at an XY
position. The stage manager asks for it before every move (PositionerManager.checkGuard).

Geometry (numbers in µm unless the name says mm)

* ``s = sign * z`` with ``sign`` the Z direction towards the sample, so "closer" is always
  "larger" here. Z values in and out are device frame.
* ``focus[k]``: Z at which lens k is in focus on the reference sample (the stored foci).
* ``rise(x, y)``: how much closer to the lens-side limit the sample in place now lies than
  the reference (positive: the lens must go further). Measured by focusing on it, best with
  the low magnification; one or two points give an offset, three or more a plane.
* ``gap[k]``: air between front lens and sample when lens k is in focus: its working
  distance, less for a sample seen through a slide. With the glass thickness unknown the
  whole rise counts as glass: the near face may not have moved at all.
* ``contact[k] = focus + rise + gap``: where the lens touches.
* A lens may pass its focus by ``allowed``: half the gap ("auto"), a value set by the user
  ("custom"), or it is not limited ("off").
* The sample holder hangs lower than the sample (``rimDepth``) outside its openings. The
  front of a lens is a circle of ``noseDiameter``; where it overlaps the holder the lens
  must stay below the rim.
* On a slider the second lens stands beside the one in use, under the same sample. It is
  part of the limit too (``parkedLens``): a 4x with 17 mm to spare would otherwise lift the
  20x beside it into the slide.

Nothing here talks to hardware.
"""
import math
import threading
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

MODES = ("auto", "custom", "off")
GLASS_N = 1.52
COVERSLIP_UM = 170.0        # the working distance of a corrected lens is given behind it
MIN_GAP_UM = 100.0          # a custom range never comes closer than this to the glass
AUTO_FRACTION = 0.5         # "auto": the share of the gap a lens may use up past its focus
RIM_CLEARANCE_UM = 300.0    # distance kept from the holder's underside
MAX_TILT = 0.05             # a steeper plane (3°) is a wrong point, not a tilted slide
MIN_BASELINE_UM = 1500.0    # points closer together than this say nothing about a tilt
TURRET_CLEARANCE_UM = 2000.0

HOLDER_DEFAULTS = {
    "enabled": False,
    # openings [x0, y0, x1, y1]: stage positions (device frame) at which the optical axis
    # passes the edges of a through-window
    "openings": [],
    "rimDepthUm": 2800.0,   # how far the holder reaches below the sample's lower face
    "windowMm": [148.0, 65.0],
}
GUARD_DEFAULTS = {
    "enabled": False,
    "parkedLens": True,
    "turretClearanceUm": TURRET_CLEARANCE_UM,
    "glassUm": None,        # glass between lens and sample; None: not known
    "surface": [],          # [{"x", "y": device µm, "dz": in-focus Z minus the stored focus, "slot"}]
    "holder": HOLDER_DEFAULTS,
    "firmwareLimits": False,
}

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


@dataclass
class Lens:
    """One turret slot as the guard sees it. Lengths in µm, ``focus`` in the user frame."""
    slot: int
    name: str = ""
    focus: Optional[float] = None
    workingDistance: Optional[float] = None
    noseDiameter: float = 20000.0
    mode: str = "auto"
    margin: Optional[float] = None

    @property
    def limited(self) -> bool:
        return self.mode != "off"

    def missing(self) -> List[str]:
        """What still has to be set before this lens can be protected."""
        if not self.limited:
            return []
        missing = []
        if not self.focus:      # 0 is "never stored" everywhere in ImSwitch
            missing.append("focus")
        if not self.workingDistance or self.workingDistance <= 0:
            missing.append("workingDistance")
        if self.mode == "custom" and self.margin is None:
            missing.append("margin")
        return missing


@dataclass
class Limit:
    """A bound: ``z`` (device µm) may not be passed towards the sample. ``why``: "focus" (the
    allowed range past the focus) or "holder"; ``slot``: the lens it protects."""
    z: float
    slot: int
    why: str


class ObjectiveGuard:
    """The protection of one stand. Setters may be called from any thread."""

    def __init__(self, config: Optional[dict] = None, lenses: Sequence[Lens] = (), sign: int = 1,
                 zOffset: float = 0.0):
        self._lock = threading.RLock()
        self.sign = 1 if sign >= 0 else -1
        self.zOffset = float(zOffset)       # device = user + offset
        self.lenses = list(lenses)
        self.slotSource = lambda: None      # returns the lens in the beam, None: not known
        self.suspended = ""                 # why it is out of action for now, e.g. a calibration
        self.travel = None                  # (x0, y0, x1, y1) device µm, None: open
        self.map = None                     # HolderMap from a 3D model, replaces the openings
        self.configure(config or {})

    # ----------------------------------------------------------- configuration

    def configure(self, config: dict):
        """Take over a guard block of the setup; missing keys get their defaults."""
        merged = {**GUARD_DEFAULTS, **{k: v for k, v in (config or {}).items() if k in GUARD_DEFAULTS}}
        merged["holder"] = {**HOLDER_DEFAULTS, **(config or {}).get("holder", {})}
        merged["surface"] = [dict(p) for p in merged["surface"] or []]
        with self._lock:
            self.config = merged
            self._plane = fit_surface(merged["surface"], self.sign)

    def toConfig(self) -> dict:
        with self._lock:
            return {**self.config, "surface": [dict(p) for p in self.config["surface"]],
                    "holder": dict(self.config["holder"])}

    def setFrame(self, sign: int, zOffset: float, travel=None):
        """The stage's Z direction towards the sample, its Z offset (device = user + offset)
        and its XY travel (x0, y0, x1, y1)."""
        sign = 1 if sign >= 0 else -1
        with self._lock:
            if sign != self.sign:
                self.sign = sign
                self._plane = fit_surface(self.config["surface"], sign)
            self.zOffset, self.travel = float(zOffset), travel

    @property
    def slot(self) -> Optional[int]:
        return self.slotSource()

    @property
    def enabled(self) -> bool:
        return bool(self.config["enabled"])

    @property
    def active(self) -> bool:
        """Moves are checked now: switched on and not suspended."""
        return self.enabled and not self.suspended

    @property
    def surface(self) -> dict:
        """The sample's position against the stored foci: {rise (µm at the origin), tiltX,
        tiltY (µm/mm), points, kind: "none" | "offset" | "plane", warning}."""
        a, b, c, kind, warning = self._plane[:5]
        return {"rise": c, "tiltX": a * 1000, "tiltY": b * 1000, "kind": kind,
                "points": len(self.config["surface"]), "warning": warning}

    def missing(self) -> List[dict]:
        """[{slot, name, what: [..]}] of the lenses that cannot be protected yet."""
        return [{"slot": lens.slot, "name": lens.name, "what": what}
                for lens in self.lenses if (what := lens.missing())]

    # ---------------------------------------------------------------- geometry

    def rise(self, x: float, y: float) -> float:
        """How much further than on the reference sample a lens goes to be in focus (µm); beyond
        the points measured never more than at the highest of them."""
        a, b, c, _, _, highest = self._plane
        return min(a * x + b * y + c, highest)

    def _riseRange(self, rect) -> Tuple[float, float]:
        x0, y0, x1, y1 = rect
        corners = [self.rise(x, y) for x in (x0, x1) for y in (y0, y1)]
        return min(corners), max(corners)

    def gap(self, lens: Lens, rise: float = 0.0) -> float:
        """Air between the front lens and the sample (or its slide) when in focus."""
        glass = self.config["glassUm"]
        if glass is None:
            lost = max(0.0, rise)
        else:
            lost = max(0.0, float(glass) - COVERSLIP_UM) / GLASS_N
        return max(0.0, float(lens.workingDistance or 0.0) - lost)

    def allowed(self, lens: Lens, rise: float = 0.0) -> float:
        """How far ``lens`` may go past its focus (µm)."""
        gap = self.gap(lens, rise)
        if lens.mode == "custom" and lens.margin is not None:
            return max(0.0, min(float(lens.margin), gap - MIN_GAP_UM))
        return AUTO_FRACTION * gap

    def focusS(self, lens: Lens) -> float:
        return self.sign * (float(lens.focus or 0.0) + self.zOffset)

    def rimDepth(self, lens: Lens, rect, shiftX: float = 0.0) -> float:
        """How far the holder reaches below the sample over ``rect`` widened by the lens' nose
        (0: the lens stays in an opening)."""
        holder = self.config["holder"]
        if not holder["enabled"]:
            return 0.0
        r = lens.noseDiameter / 2
        area = (rect[0] - r + shiftX, rect[1] - r, rect[2] + r + shiftX, rect[3] + r)
        if self.map is not None:
            return self.map.deepest(area)
        if any(o[0] <= area[0] and o[1] <= area[1] and area[2] <= o[2] and area[3] <= o[3]
               for o in holder["openings"]):
            return 0.0
        return float(holder["rimDepthUm"])

    def _lensLimit(self, lens: Lens, rect, shifts=(0.0,)) -> Limit:
        """The bound one lens sets over ``rect``: its lowest over the area. ``shifts``: where
        the lens may stand beside the beam (X, µm); beside it, it must only not touch, a range
        the user set for working with it does not count."""
        # a tilted slide is as high as it is where this lens stands
        lo, _ = self._riseRange((rect[0] + min(shifts), rect[1], rect[2] + max(shifts), rect[3]))
        focus = self.focusS(lens)
        inBeam = 0.0 in shifts
        # focus + rise + allowed(rise) grows with the rise, so its minimum is at the lowest one
        past = self.allowed(lens, lo) if inBeam else AUTO_FRACTION * self.gap(lens, lo)
        best, why = focus + lo + past, "focus"
        rim = max(self.rimDepth(lens, rect, s) for s in shifts)
        if rim > 0:
            under = focus + lo + self.gap(lens, lo) - rim - RIM_CLEARANCE_UM
            if under < best:
                best, why = under, "holder"
        return Limit(z=self.sign * best, slot=lens.slot, why=why)

    def _lensesAt(self, slot, parkedDistance: float) -> List[Tuple[Lens, tuple]]:
        """(lens, where it may stand beside the beam) of the lenses that count while ``slot``
        is in the beam (None: not known)."""
        beside = (-parkedDistance, parkedDistance) if parkedDistance else (0.0,)
        found = []
        for lens in self.lenses:
            if not lens.limited:
                continue
            if slot is None:
                found.append((lens, (0.0,) + beside))
            elif lens.slot == slot:
                found.append((lens, (0.0,)))
            elif self.config["parkedLens"] and parkedDistance:
                found.append((lens, beside))
        return found

    def limit(self, rect, slot="current", parkedDistance: float = 0.0) -> Optional[Limit]:
        """The Z no move inside ``rect`` = (x0, y0, x1, y1) (device µm) may pass, or None.

        ``slot``: the lens in the beam, by default the one the guard knows; with none known
        every lens counts. ``parkedDistance``: how far the other lens stands beside the beam
        (its side is not known, so the holder has to be open on both); 0: there is none.
        """
        slot = self.slot if slot == "current" else slot
        bounds = [self._lensLimit(lens, rect, shifts)
                  for lens, shifts in self._lensesAt(slot, parkedDistance)]
        return min(bounds, key=lambda b: self.sign * b.z, default=None)

    def limitAt(self, x, y, slot="current", parkedDistance: float = 0.0) -> Optional[Limit]:
        return self.limit((x, y, x, y), slot, parkedDistance)

    def clearZ(self, rect=None, parkedDistance: float = 0.0) -> Optional[Limit]:
        """The Z at which every lens can be turned in and moved anywhere: the turret clearance
        below the sample, and below the holder's rim. ``rect``: where the stage is (used with
        an open travel range); ``parkedDistance``: how far a lens may stand beside the beam."""
        x0, y0, x1, y1 = self.travel or rect or (0.0, 0.0, 0.0, 0.0)
        area = (x0 - parkedDistance, y0, x1 + parkedDistance, y1)
        holder = self.config["holder"]
        depth = 0.0
        if holder["enabled"]:
            depth = self.map.deepest(None) if self.map is not None else float(holder["rimDepthUm"])
            depth += RIM_CLEARANCE_UM
        bounds = []
        for lens in self.lenses:
            if not lens.limited:
                continue
            lo, _ = self._riseRange(area)
            gap = self.gap(lens, lo)
            keep = max(float(self.config["turretClearanceUm"]), depth, (1 - AUTO_FRACTION) * gap)
            bounds.append(Limit(z=self.sign * (self.focusS(lens) + lo + gap - keep), slot=lens.slot,
                                why="holder" if depth >= keep else "focus"))
        return min(bounds, key=lambda b: self.sign * b.z, default=None)

    def passes(self, z: float, bound: Optional[Limit], tolerance: float = 0.5) -> bool:
        """``z`` (device µm) does not pass ``bound``."""
        return bound is None or self.sign * (z - bound.z) <= tolerance

    @property
    def flat(self) -> bool:
        """The limit is the same everywhere in XY: no tilt and no holder."""
        return self._plane[3] != "plane" and not self.config["holder"]["enabled"]

    def limitMap(self, rect, nx: int = 60, ny: int = 40, slot="current", parkedDistance: float = 0.0):
        """The allowed volume seen from above: nx × ny limits (device Z) over ``rect``, as
        {x: [..], y: [..], z: [[row per y]]}."""
        xs = np.linspace(rect[0], rect[2], max(2, int(nx)))
        ys = np.linspace(rect[1], rect[3], max(2, int(ny)))
        rows = []
        for y in ys:
            bounds = [self.limitAt(x, y, slot, parkedDistance) for x in xs]
            rows.append([None if b is None else round(b.z, 1) for b in bounds])
        return {"x": [round(float(v), 1) for v in xs], "y": [round(float(v), 1) for v in ys], "z": rows}


def fit_surface(points: Sequence[dict], sign: int = 1):
    """(a, b, c, kind, warning, highest): rise(x, y) = a x + b y + c, at most ``highest``, in the
    "towards the sample is positive" sense. Three or more well-spread points give a plane, fewer
    (or a plane that is too steep to be a slide) the offset of the point nearest to the lens. A
    plane is lowered until no measured point lies on the lens' side of it."""
    pts = [(float(p["x"]), float(p["y"]), sign * float(p["dz"])) for p in points or []]
    if not pts:
        return 0.0, 0.0, 0.0, "none", "", 0.0
    nearest, highest = min(p[2] for p in pts), max(p[2] for p in pts)
    if len(pts) < 3:
        return 0.0, 0.0, nearest, "offset", "", nearest
    xyz = np.array(pts)
    centre = xyz[:, :2].mean(axis=0)
    spread = np.linalg.svd(xyz[:, :2] - centre, compute_uv=False) / math.sqrt(len(pts))
    if spread[-1] < MIN_BASELINE_UM / 2:
        return 0.0, 0.0, nearest, "offset", "pointsTooClose", nearest
    matrix = np.column_stack([xyz[:, :2] - centre, np.ones(len(pts))])
    (a, b, c), *_ = np.linalg.lstsq(matrix, xyz[:, 2], rcond=None)
    if math.hypot(a, b) > MAX_TILT:
        return 0.0, 0.0, nearest, "offset", "tooSteep", nearest
    c = c - a * centre[0] - b * centre[1]
    residual = xyz[:, 2] - (a * xyz[:, 0] + b * xyz[:, 1] + c)
    c += min(0.0, float(residual.min()))
    return float(a), float(b), float(c), "plane", "", highest


class HolderMap:
    """Underside of a sample holder as a height map: ``depth[iy, ix]`` µm below the sample's
    lower face (0: open or higher), on a grid with ``step`` µm, lower-left corner at (x0, y0),
    device frame. Outside the map the deepest value counts."""

    def __init__(self, x0: float, y0: float, step: float, depth):
        self.x0, self.y0, self.step = float(x0), float(y0), float(step)
        self.depth = np.maximum(np.asarray(depth, dtype=float), 0.0)
        if self.depth.ndim != 2 or not self.depth.size or self.step <= 0:
            raise ValueError("a height map needs a 2D grid and a step > 0")
        self.max = float(self.depth.max())

    def deepest(self, area) -> float:
        """The deepest point of the holder over ``area`` (x0, y0, x1, y1); None: anywhere."""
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

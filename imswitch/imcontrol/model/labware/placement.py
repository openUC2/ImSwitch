"""Where a plate lies on the stage: labware wells -> stage µm.

Labware definitions are Opentrons JSON (``loader.py``): µm, x along the columns, y towards
row A, origin at the plate's front-left corner. ImSwitch's stage frame and plate map run y
the other way, like an image (``frame_calibration_tools``): a plate whose A1 notch is at the
stage origin has its columns along +X and its rows along +Y. A placement puts a plate on the
stage as

    stage = a1 + R(angle) @ (x - x_A1, y_A1 - y)

``a1`` is the stage position of the first well's centre, ``angle`` the plate's rotation in
the stage frame. 0: A1 at the stage-origin corner. 180: the plate turned round, as on a FRAME
whose stage origin is at the front right while the plate lies A1 back left as seen from the
front (the plate map is turned by 180 degrees there, `map rotation`).

A placement is measured by centring the stage over wells (or over three points of one well's
rim, ``circle_through``). One well gives the position, with the map rotation as the angle;
two or more also measure the angle (rigid fit, no scale: the stage is calibrated in µm).
Pure functions, no ImSwitch imports.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Dict, Optional, Tuple

Point = Tuple[float, float]

# A second well further than this from where the plate's own spacing puts it was most likely
# named wrong (e.g. A24 centred, B24 typed).
SPACING_TOLERANCE = 0.05


@dataclass
class PlatePlacement:
    """A plate type on this stage (stage µm, degrees)."""

    a1: Point
    angle_deg: float = 0.0
    calibrated: bool = False
    method: str = "default"          # default | wells | rim
    wells: Dict[str, Point] = field(default_factory=dict)   # measured well centres
    residual_um: Optional[float] = None    # RMS miss of the measured wells (2+ wells)
    spacing_scale: Optional[float] = None  # measured / nominal well distance (2+ wells)
    timestamp: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["a1"] = [float(self.a1[0]), float(self.a1[1])]
        d["wells"] = {k: [float(v[0]), float(v[1])] for k, v in self.wells.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PlatePlacement":
        return cls(
            a1=(float(d["a1"][0]), float(d["a1"][1])),
            angle_deg=float(d.get("angle_deg", 0.0)),
            calibrated=bool(d.get("calibrated", True)),
            method=str(d.get("method", "wells")),
            wells={k: (float(v[0]), float(v[1])) for k, v in (d.get("wells") or {}).items()},
            residual_um=d.get("residual_um"),
            spacing_scale=d.get("spacing_scale"),
            timestamp=str(d.get("timestamp", "")),
        )


def first_well(lab) -> str:
    """Name of the plate's first well (A1 on SBS plates)."""
    name = f"{lab.rows[0]}{lab.columns[0]}"
    return name if name in lab.wells else lab.well_names_flat[0]


def _rotate(v: Point, angle_deg: float) -> Point:
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


def _normalize(angle_deg: float) -> float:
    a = (angle_deg + 180.0) % 360.0 - 180.0
    return 180.0 if abs(a + 180.0) < 1e-9 else a


def plate_vector(lab, well_id: str) -> Point:
    """Offset of a well from A1 in the plate's image-like frame (columns +x, rows +y), µm."""
    a = lab.wells[first_well(lab)]
    w = lab.wells[well_id]
    return (w.x - a.x, a.y - w.y)


def default_placement(lab, map_rotation_deg: float = 0.0) -> PlatePlacement:
    """The plate in its own footprint at the stage origin ([0, W] x [0, H] µm), turned by the
    map rotation about the footprint's centre: where the plate map draws it."""
    a = lab.wells[first_well(lab)]
    w, h = lab.dimensions.x, lab.dimensions.y
    c = (w / 2.0, h / 2.0)
    r = _rotate((a.x - c[0], (h - a.y) - c[1]), map_rotation_deg)
    return PlatePlacement(a1=(c[0] + r[0], c[1] + r[1]), angle_deg=_normalize(map_rotation_deg))


def to_stage(lab, placement: PlatePlacement, well_id: str) -> Point:
    """Stage µm of a well's centre."""
    r = _rotate(plate_vector(lab, well_id), placement.angle_deg)
    return (placement.a1[0] + r[0], placement.a1[1] + r[1])


def stage_wells(lab, placement: PlatePlacement) -> Dict[str, Point]:
    """Stage µm of every well's centre."""
    return {wid: to_stage(lab, placement, wid) for wid in lab.well_names_flat}


def circle_through(p1: Point, p2: Point, p3: Point) -> Tuple[Point, float]:
    """Centre and radius of the circle through three points of a well's rim."""
    (ax, ay), (bx, by), (cx, cy) = p1, p2, p3
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    span = max(math.dist(p1, p2), math.dist(p2, p3), math.dist(p1, p3))
    if span <= 0 or abs(d) < 1e-6 * span * span:
        raise ValueError("The three rim points lie on a line: pick them further apart on the rim")
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return (ux, uy), math.dist((ux, uy), p1)


def fit_placement(lab, measured: Dict[str, Point], map_rotation_deg: float = 0.0,
                  method: str = "wells") -> PlatePlacement:
    """Placement from well centres measured on the stage (stage µm).

    One well: its position, the angle from the map rotation. Two or more: the rigid
    transform (rotation + translation) that fits them best. Raises ValueError for unknown
    wells, wells on top of each other, or a spacing that does not fit the plate.
    """
    ids = list(measured)
    unknown = [w for w in ids if w not in lab.wells]
    if not ids or unknown:
        raise ValueError(f"Unknown wells for {lab.load_name}: {unknown or 'none given'}")
    q = [plate_vector(lab, w) for w in ids]
    p = [(float(measured[w][0]), float(measured[w][1])) for w in ids]
    n = len(ids)
    qm = (sum(v[0] for v in q) / n, sum(v[1] for v in q) / n)
    pm = (sum(v[0] for v in p) / n, sum(v[1] for v in p) / n)
    scale = None
    if n == 1:
        angle = map_rotation_deg
    else:
        qc = [(v[0] - qm[0], v[1] - qm[1]) for v in q]
        pc = [(v[0] - pm[0], v[1] - pm[1]) for v in p]
        nominal = sum(x * x + y * y for x, y in qc)
        if nominal < 1.0:
            raise ValueError("Measure two different wells (the same well twice gives no angle)")
        dot = sum(a[0] * b[0] + a[1] * b[1] for a, b in zip(qc, pc))
        cross = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(qc, pc))
        angle = math.degrees(math.atan2(cross, dot))
        scale = math.sqrt(sum(x * x + y * y for x, y in pc) / nominal)
        if abs(scale - 1.0) > SPACING_TOLERANCE:
            raise ValueError(
                f"The measured wells are {scale:.2f}x as far apart as on a {lab.display_name}: "
                f"check the well names ({', '.join(ids)})")
    rq = _rotate(qm, angle)
    a1 = (pm[0] - rq[0], pm[1] - rq[1])
    placement = PlatePlacement(a1=a1, angle_deg=_normalize(angle), calibrated=True,
                               method=method, wells={w: p[i] for i, w in enumerate(ids)},
                               spacing_scale=scale,
                               timestamp=datetime.now().isoformat(timespec="seconds"))
    if n > 1:
        miss = [math.dist(to_stage(lab, placement, w), p[i]) for i, w in enumerate(ids)]
        placement.residual_um = math.sqrt(sum(m * m for m in miss) / n)
    return placement


def field_grid(centre: Point, nx: int, ny: int, step_x: float, step_y: float) -> list:
    """``nx`` x ``ny`` fields centred on a point (a well's centre), row by row, as
    [(x, y, iX, iY)]: 1 x 1 is the centre itself."""
    nx, ny = max(1, int(nx)), max(1, int(ny))
    return [(centre[0] + (ix - (nx - 1) / 2.0) * step_x,
             centre[1] + (iy - (ny - 1) / 2.0) * step_y, ix, iy)
            for iy in range(ny) for ix in range(nx)]


__all__ = [
    "PlatePlacement",
    "first_well",
    "plate_vector",
    "default_placement",
    "to_stage",
    "stage_wells",
    "circle_through",
    "fit_placement",
    "field_grid",
]

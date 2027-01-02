"""Slide scanner: the sections found on the slides -> one run of the experiment engine.

Pure: no hardware, no ImSwitch imports. ``SlideScannerController`` fills in the
instrument (field of the scanning objective, lights, the Z to start from, the
measured seconds per field), checks the result against the ``Experiment``
model, and the frontend posts it to ``ExperimentController.
startWellplateExperiment`` unchanged: saving, focus map, shading correction and
stitching are the WellPlate app's. Tested in ``_test/unit/test_slide_scan.py``.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

# The 4-slide holder (Heidstar HDS-SH-80120-IS4) in stage µm: slides along Y,
# 30 mm apart. The same slots as the WellPlate layout "Heidstar 4x Histosample"
# (frontend axon/WellSelectorUtils.js) and the FRAME calibration's slide insert.
TRAY_NAME = "Heidstar 4x Histosample"
SLOTS = [{"slot": k + 1, "x": 18400.0 + 30000.0 * k, "y": 40600.0,
          "width": 27000.0, "height": 74000.0} for k in range(4)]

SECONDS_PER_FIELD = 0.6        # FRAME, 20x, 2026-11-28; a finished run's own number replaces it
SECONDS_PER_FOCUS_POINT = 8.0  # 20x, ±60 µm in 6 µm steps
SECONDS_SHADING = 15.0         # 9 fields on blank glass plus a dark frame

# A slide's own focus further than this from the current Z is not used: slides of one holder
# differ by a few 100 µm; more means that Z was homed or reset since it was measured.
FOCUS_LIMIT_UM = 1000.0


class ScanProfile(BaseModel):
    """How the slides are scanned: what the six rows of the app's "How to scan" set."""
    objectiveSlot: int = Field(..., description="Turret slot that scans (0-based, moveToObjective)")
    light: str = Field("", description="Light source; empty: the light as set by hand")
    intensity: float = 0.0
    exposureMs: Optional[float] = Field(None, description="None: the objective's own exposure")
    gain: Optional[float] = None
    focus: Literal["map", "none"] = "map"
    focusRangeUm: float = Field(0.0, description="± µm around the start Z; 0: from the objective")
    overlap: float = Field(0.1, ge=0.0, lt=0.9)
    shading: bool = True
    stitchedTiff: bool = True
    pyramid: bool = True
    strobed: bool = Field(False, description="The stage does not stop, a flash of the light takes each "
                          "picture (the strobe settings of the stage map)")


class Section(BaseModel):
    """One region of tissue = one image (detectTissue's region, or an area drawn by hand)."""
    id: str
    name: str = ""
    tiles: List[Dict[str, float]] = Field(default_factory=list, description="[{x, y, iX, iY}]; "
                                          "empty: tiled from bounds")
    bounds: Optional[Dict[str, float]] = None
    focusPoints: List[Dict[str, float]] = Field(default_factory=list)
    areaMm2: float = 0.0


class SlideFocus(BaseModel):
    """The Z in focus on a slide, as SlideScannerController.focusSlide measured it."""
    z: float
    objectiveSlot: int = Field(..., description="The objective it was measured with")


class SlideToScan(BaseModel):
    slot: int
    name: str = ""
    sections: List[Section] = Field(default_factory=list)
    blank: Optional[Dict[str, float]] = Field(None, description="Clear glass {x, y} for shading")
    focus: Optional[SlideFocus] = Field(None, description="Where focus starts on this slide; "
                                        "None: at the current Z")


class PlanRequest(BaseModel):
    slides: List[SlideToScan]
    profile: ScanProfile


@dataclass
class Instrument:
    fov: Tuple[float, float]           # µm, of the objective that scans
    pixel_um: float
    magnification: float
    z: float                           # where focus searches start (the current Z, moved to
                                       # the scanning objective's focus as the turret does)
    sources: List[str]                 # light names, in the experiment's channel order
    rgb: bool = False
    seconds_per_field: float = SECONDS_PER_FIELD
    slot: int = 0                      # of the objective that scans
    focus_z: Dict[int, float] = field(default_factory=dict)   # each slot's stored focus (µm):
                                       # a turret move adds their difference to Z


def scan_pace(timings: Dict[str, Any]) -> Optional[Dict[str, Optional[float]]]:
    """What a finished run took per field and per image, from its ``step_timings.json``.

    ``moveS``: seconds to get to a field; ``imageS``: seconds per image, its exposure
    (``exposureMs``, None in older runs) and everything between the steps included. Left out:
    what is not part of every field (focus, the final writing, waiting for a time point).
    None: the run has no steps, as in performance mode.
    """
    parts, total = timings.get("categories") or {}, timings.get("summary") or {}
    spent = {name: float(part.get("sum_s") or 0.0) for name, part in parts.items()}
    images, moves = int(total.get("frames") or 0), int(parts.get("Move XY", {}).get("n") or 0)
    if not images or not moves:
        return None
    rest = float(total.get("wall_s") or 0.0) - sum(
        spent.get(name, 0.0) for name in ("Move XY", "Autofocus", "Save", "Wait"))
    return {"images": images, "moveS": spent["Move XY"] / moves, "imageS": max(0.0, rest) / images,
            "exposureMs": total.get("exposure_ms")}


def focus_search(magnification: float, range_um: float = 0.0) -> Tuple[float, float]:
    """(± range, step) in µm of one focus point: 20x ±60 in 6 µm steps, 4x ±150 in 15. At 10x
    and more the plan adds a fine second sweep (autoFocusTwoStage)."""
    high = magnification >= 10
    rng = range_um if range_um > 0 else (60.0 if high else 150.0)
    return rng, max(1.0, rng / 10.0)


def focus_shift(focus_z: Dict[int, float], was: Optional[int], now: int) -> float:
    """What Z moves by when the turret goes from slot ``was`` to ``now`` (µm): the difference of
    their stored foci, as ObjectiveController.moveToObjective."""
    return focus_z[now] - focus_z[was] if was in focus_z and now in focus_z else 0.0


def start_z(slide: SlideToScan, inst: Instrument) -> float:
    """Where focus starts on ``slide`` (µm): its own focus, moved by the difference of the two
    objectives' stored foci when another one measured it; else the current Z."""
    if slide.focus is None:
        return inst.z
    z = slide.focus.z + focus_shift(inst.focus_z, slide.focus.objectiveSlot, inst.slot)
    if abs(z - inst.z) > FOCUS_LIMIT_UM:
        raise ValueError(f"The focus kept for slot {slide.slot} (Z {z:.0f} µm) is far from the "
                         f"current Z ({inst.z:.0f} µm). Focus that slide again.")
    return z


def grid_tiles(bounds: Dict[str, float], fov: Tuple[float, float],
               overlap: float) -> List[Dict[str, float]]:
    """Serpentine fields centred on ``bounds``, ``overlap`` of a field apart."""
    sx, sy = fov[0] * (1 - overlap), fov[1] * (1 - overlap)
    w, h = bounds["maxX"] - bounds["minX"], bounds["maxY"] - bounds["minY"]
    nx = max(1, int(np.ceil(max(0.0, w - fov[0]) / sx - 1e-9)) + 1)
    ny = max(1, int(np.ceil(max(0.0, h - fov[1]) / sy - 1e-9)) + 1)
    x0 = (bounds["minX"] + bounds["maxX"]) / 2 - (nx - 1) * sx / 2
    y0 = (bounds["minY"] + bounds["maxY"]) / 2 - (ny - 1) * sy / 2
    tiles = []
    for j in range(ny):
        for i in (range(nx) if j % 2 == 0 else range(nx - 1, -1, -1)):
            tiles.append({"x": x0 + i * sx, "y": y0 + j * sy, "iX": i, "iY": j})
    return tiles


def focus_grid(bounds: Dict[str, float]) -> List[Dict[str, float]]:
    """Focus points of an area nobody looked for tissue in: one about every 4 mm, at most
    3 x 5, in the middle of equal parts. A slide rises or falls by up to 10 µm per mm."""
    w, h = bounds["maxX"] - bounds["minX"], bounds["maxY"] - bounds["minY"]
    nx, ny = min(3, 1 + int(w // 4000)), min(5, 1 + int(h // 4000))
    return [{"x": bounds["minX"] + w * (i + 0.5) / nx, "y": bounds["minY"] + h * (j + 0.5) / ny}
            for j in range(ny) for i in range(nx)]


def _bounds(tiles, fov) -> Dict[str, float]:
    xs, ys = [t["x"] for t in tiles], [t["y"] for t in tiles]
    return {"minX": min(xs) - fov[0] / 2, "maxX": max(xs) + fov[0] / 2,
            "minY": min(ys) - fov[1] / 2, "maxY": max(ys) + fov[1] / 2}


def section_names(slide: SlideToScan) -> List[str]:
    """"K-0412 HE A", "K-0412 HE B" (one section: just the slide's name)."""
    base = slide.name.strip() or f"Slide {slide.slot}"
    if len(slide.sections) == 1:
        return [base]
    return [f"{base} {chr(65 + i) if i < 26 else i + 1}" for i in range(len(slide.sections))]


def build_plan(request: PlanRequest, inst: Instrument, stamp: str) -> Dict:
    """``{"experiment": {...}, "slides": [...], "total": {...}}`` for ``request``.

    ``experiment`` is the body of ``startWellplateExperiment`` (an ``Experiment``).

    ``stamp`` makes the area ids of this run new: the focus map reuses a fitted
    map whose id it already knows, which would put an earlier tray's focus on
    this one.
    """
    p = request.profile
    af_range, af_step = focus_search(inst.magnification, p.focusRangeUm)
    channels = 3 if inst.rgb else 1
    bytes_per_px = channels * (1 if inst.rgb else 2) * (2 if p.stitchedTiff else 1)
    areas, grid_points, slides_out, start = [], [], [], {}
    for slide in request.slides:
        out = {"slot": slide.slot, "name": slide.name, "sections": []}
        z = start_z(slide, inst)
        for section, name in zip(slide.sections, section_names(slide)):
            tiles = section.tiles or (grid_tiles(section.bounds, inst.fov, p.overlap)
                                      if section.bounds else [])
            if not tiles:
                continue
            bounds = _bounds(tiles, inst.fov)
            area_id = f"s{slide.slot}-{section.id}-{stamp}"
            points = section.focusPoints or focus_grid(bounds)
            if p.focus == "map":
                grid_points += [{"x": pt["x"], "y": pt["y"], "group_id": area_id} for pt in points]
            if slide.focus is not None:
                start[area_id] = z
            areas.append({
                "areaId": area_id, "areaName": name, "areaType": "free_scan",
                "centerPosition": {"x": (bounds["minX"] + bounds["maxX"]) / 2,
                                   "y": (bounds["minY"] + bounds["maxY"]) / 2, "z": z},
                "bounds": {**bounds, "width": bounds["maxX"] - bounds["minX"],
                           "height": bounds["maxY"] - bounds["minY"]},
                "scanPattern": "snake",
                "positions": [{"index": i, "x": t["x"], "y": t["y"], "iX": int(t.get("iX", 0)),
                               "iY": int(t.get("iY", 0))} for i, t in enumerate(tiles)],
            })
            n_points = len(points) if p.focus == "map" else 0
            pixels = ((bounds["maxX"] - bounds["minX"]) / inst.pixel_um
                      * (bounds["maxY"] - bounds["minY"]) / inst.pixel_um)
            out["sections"].append({
                "id": section.id, "areaId": area_id, "name": name, "fields": len(tiles),
                "focusPoints": n_points, "areaMm2": section.areaMm2,
                "seconds": len(tiles) * inst.seconds_per_field + n_points * SECONDS_PER_FOCUS_POINT,
                "bytes": int(pixels * bytes_per_px),
            })
        for key in ("fields", "seconds", "bytes"):
            out[key] = sum(s[key] for s in out["sections"])
        slides_out.append(out)
    if not areas:
        raise ValueError("Nothing to scan: no section on the chosen slides.")

    blank = next((s.blank for s in request.slides if s.blank), None)
    shading = p.shading
    lights = list(inst.sources)
    pv = {
        # every light listed, the chosen one lit: none lit = the light as set by hand
        "illumination": lights,
        "illuIntensities": [int(round(p.intensity)) if s == p.light else 0 for s in lights],
        "exposureTimes": [p.exposureMs if s == p.light else None for s in lights],
        "gains": [p.gain if s == p.light else None for s in lights],
        "timeLapsePeriod": 0.0, "numberOfImages": 1,
        "autoFocus": False, "autoFocusMin": -af_range, "autoFocusMax": af_range,
        "autoFocusStepSize": af_step, "autoFocusRange": af_range, "autoFocusResolution": af_step,
        # 20x/0.75: depth of field ~1 µm, the 6 µm coarse step alone misses the peak; a
        # second sweep ±6 µm in 0.6 µm steps around it finds it (AutofocusController)
        "autoFocusTwoStage": inst.magnification >= 10,
        "zStack": False, "zStackMin": 0.0, "zStackMax": 0.0,
        "speed": 0.0,                       # the instrument's tested scan speed
        "performanceMode": p.strobed, "performanceStrobe": p.strobed,
        "ome_write_zarr": True, "ome_write_stitched_tiff": p.stitchedTiff,
        "ome_pyramid": p.pyramid, "flatField": shading,
        "flatFieldX": blank["x"] if (shading and blank) else None,
        "flatFieldY": blank["y"] if (shading and blank) else None,
    }
    focus_map = None
    if p.focus == "map":
        focus_map = {"enabled": True, "fit_by_region": True, "method": "spline",
                     "apply_during_scan": True, "grid_points": grid_points,
                     "start_z": start or None}
    experiment = {"name": "slidescan", "parameterValue": pv, "scanAreas": areas,
                  "focusMap": focus_map}
    total = {key: sum(s[key] for s in slides_out) for key in ("fields", "seconds", "bytes")}
    total["seconds"] += SECONDS_SHADING if shading and blank else 0.0
    total["sections"] = len(areas)
    return {"experiment": experiment, "slides": slides_out, "total": total,
            "focusSearchUm": {"range": af_range, "step": af_step}}

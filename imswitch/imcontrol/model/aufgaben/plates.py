"""Where the wells of a useq plate plan lie on an ImSwitch stage.

useq runs a plate's rows towards -Y (a stage whose Y points away from row B). ImSwitch's
stage frame runs Y like an image, as the plate map does: at rotation 0 the columns run
along +X and the rows along +Y, the frame of the plate placement (``labware/placement.py``).
A useq plan read with its own convention lands mirrored on such a stage - every well but
A1 in the wrong place - and no rotation undoes a mirror. So a job places wells here:

- ``stage`` (default): where the microscope's plate placement puts each well (measured
  with Place plate on the plate map or SiLA SetPlateOrigin, else where the plate map draws
  the plate), for a plate type the microscope knows;
- ``plan``, or a plate the microscope does not know: from the plan's ``a1_center_xy`` and
  ``rotation`` (degrees), in the stage frame.

Pure functions, no ImSwitch imports.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import useq

# plate name -> {well name: (x, y)} in stage µm, or None when the plate type is unknown
StageWells = Callable[[str], Optional[Dict[str, Tuple[float, float]]]]
PLACEMENTS = ("stage", "plan")


def plan_well_xy(plan: useq.WellPlatePlan, row: int, col: int) -> Tuple[float, float]:
    """Stage µm of a well's centre from the plan's A1 and rotation, rows along +Y."""
    sx, sy = plan.plate.well_spacing   # mm
    lx, ly = col * sx * 1000.0, row * sy * 1000.0
    a = math.radians(plan.rotation or 0.0)
    c, s = math.cos(a), math.sin(a)
    x0, y0 = plan.a1_center_xy
    return (x0 + c * lx - s * ly, y0 + s * lx + c * ly)


def well_centres(plan: useq.WellPlatePlan, placement: str = "stage",
                 stage_wells: Optional[StageWells] = None) -> Tuple[List[dict], str]:
    """The plan's selected wells in plan order as ``{name, x, y, row, col}`` (stage µm), and
    where they came from: ``"stage"`` (the microscope's placement) or ``"plan"``."""
    known = None
    if placement == "stage" and stage_wells is not None and plan.plate.name:
        known = stage_wells(str(plan.plate.name))
    wells = []
    for name, (row, col) in zip(plan.selected_well_names, plan.selected_well_indices):
        name, row, col = str(name), int(row), int(col)
        xy = known.get(name) if known else None
        x, y = xy if xy is not None else plan_well_xy(plan, row, col)
        wells.append({"name": name, "x": float(x), "y": float(y), "row": row, "col": col})
    return wells, "stage" if known else "plan"


def image_position_shifts(plan: useq.WellPlatePlan,
                          stage_wells: Optional[StageWells] = None) -> List[Tuple[float, float]]:
    """For each of ``plan.image_positions`` (useq's order: per selected well, every point of
    ``well_points_plan``), the (dx, dy) that moves useq's position onto the well's centre on
    this stage. The points inside a well keep their offsets from its centre."""
    useq_centres = plan.selected_well_positions
    wells, _ = well_centres(plan, "stage", stage_wells)
    per_well = len(plan.image_positions) // max(1, len(wells))
    shifts = []
    for well, centre in zip(wells, useq_centres):
        shifts += [(well["x"] - centre.x, well["y"] - centre.y)] * per_well
    return shifts

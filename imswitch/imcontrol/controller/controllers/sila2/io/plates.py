"""Labware and plate placements through ExperimentController, converted to the device frame.

ImSwitch stores placements (experiment.platePlacements) in the user frame, the frame of its
plate map; the conversion uses the live stage offset, so an offset change never moves a taught
plate in device coordinates incorrectly. The plate focus per objective is SiLA's own
(sila2.plateFocus, device frame).
"""
import time
from typing import Dict, List, Optional, Tuple

from . import frames
from .errors import NotAvailable, Refused


class PlatesIO:
    def __init__(self, master, stage, setup_info=None):
        self._master = master
        self._stage = stage
        self._setup = setup_info

    @property
    def _exp(self):
        exp = self._master.getController("Experiment")
        if exp is None or getattr(exp, "labware_manager", None) is None:
            raise NotAvailable("No labware definitions in this setup.")
        return exp

    def names(self) -> List[str]:
        try:
            return [s["load_name"] for s in self._exp.labware_manager.list_summaries()]
        except NotAvailable:
            return []

    def definition(self, load_name: str):
        try:
            return self._exp.labware_manager.get(load_name)
        except KeyError:
            raise NotAvailable(f"No labware {load_name!r}.") from None

    def info(self, load_name: str) -> dict:
        lab = self.definition(load_name)
        xs = sorted({w.x for w in lab.wells.values()})
        ys = sorted({w.y for w in lab.wells.values()})
        return {"LoadName": load_name[:128], "Rows": max(1, len(lab.rows)),
                "Columns": max(1, len(lab.columns)),
                "PitchX": float(xs[1] - xs[0]) if len(xs) > 1 else 0.0,
                "PitchY": float(ys[1] - ys[0]) if len(ys) > 1 else 0.0,
                "FootprintX": float(lab.dimensions.x), "FootprintY": float(lab.dimensions.y)}

    def placement(self, load_name: str, require: bool = True):
        self.definition(load_name)
        p = self._exp.platePlacement(load_name)
        if require and not p.calibrated:
            raise Refused(f"{load_name} has no taught placement; teach it with "
                          "TeachPlatePlacement.", code="PlateNotPlaced")
        return p

    def check_wells(self, load_name: str, wells) -> List[str]:
        """Well names that this labware does not have."""
        lab = self.definition(load_name)
        return [w for w in wells if w.strip().upper() not in lab.wells]

    def well_positions(self, load_name: str, wells) -> List[Tuple[str, float, float]]:
        """[(well, x, y)] device frame, in the given order."""
        placement = self.placement(load_name)
        from imswitch.imcontrol.model.labware.placement import to_stage
        lab, offset = self.definition(load_name), self._stage.offset()
        out = []
        for w in wells:
            name = w.strip().upper()
            x, y = to_stage(lab, placement, name)
            d = frames.user_to_device({"X": x, "Y": y}, offset)
            out.append((name, d["X"], d["Y"]))
        return out

    def well_half_size(self, load_name: str, well: str) -> Tuple[float, float]:
        g = self.definition(load_name).wells[well.strip().upper()].geometry
        if g.shape == "circle":
            return float(g.radius), float(g.radius)
        return float(g.width) / 2.0, float(g.height) / 2.0

    def offset_to_device(self, load_name: str, offset_xy) -> Tuple[float, float]:
        """A point given from the A1 centre in the UniteLabs labware frame -> device µm."""
        p = self.placement(load_name)
        return frames.plate_offset_to_device(offset_xy, p.a1, p.angle_deg, self._stage.offset())

    def inside_footprint(self, load_name: str, offset_xy) -> bool:
        lab = self.definition(load_name)
        a1 = lab.wells[_first(lab)]
        x, y = a1.x + offset_xy[0], a1.y + offset_xy[1]   # labware frame, origin front-left
        return 0 <= x <= lab.dimensions.x and 0 <= y <= lab.dimensions.y

    def teach(self, load_name: str, points: Dict[str, Tuple[float, float]]):
        """Fit the placement from well centres measured in the device frame."""
        offset = self._stage.offset()
        user = {w.strip().upper(): (x - offset["X"], y - offset["Y"])
                for w, (x, y) in points.items()}
        try:
            return self._exp.measurePlatePlacement(load_name, user)
        except ValueError as e:
            raise Refused(str(e), code="PlacementOutOfTolerance") from None

    def reset(self, load_name: str) -> None:
        self._exp.resetPlatePlacement(load_name)
        self.plate_focus().pop(load_name, None)
        self._save("the plate focus")

    def plate_focus(self) -> Dict[str, Dict[str, float]]:
        info = getattr(self._setup, "sila2", None)
        if info is None:
            return {}
        if info.plateFocus is None:
            info.plateFocus = {}
        return info.plateFocus

    def teach_focus(self, load_name: str, slot: int, z_device: float) -> None:
        self.plate_focus().setdefault(load_name, {})[str(slot)] = float(z_device)
        self.plate_focus()[load_name]["_taughtAt"] = time.time()
        self._save("the plate focus")

    def _save(self, what: str) -> None:
        if self._setup is None:
            return
        try:
            from imswitch.imcontrol.model import configfiletools
            options, _ = configfiletools.loadOptions()
            configfiletools.saveSetupInfo(options, self._setup)
        except Exception:
            pass

    def summary(self, load_name: str) -> Optional[dict]:
        """PlatePlacement (device frame) of a taught placement; None when not taught."""
        p = self.placement(load_name, require=False)
        if not p.calibrated:
            return None
        a1 = frames.user_to_device({"X": p.a1[0], "Y": p.a1[1]}, self._stage.offset())
        focus = self.plate_focus().get(load_name, {})
        angle = float(p.angle_deg)
        angle = 180.0 if angle <= -180.0 else angle
        return {"Labware": load_name[:128], "FirstWellX": a1["X"], "FirstWellY": a1["Y"],
                "Angle": angle, "Residual": float(p.residual_um or 0.0),
                "SpacingScale": float(p.spacing_scale or 1.0) or 1.0,
                "Focus": [{"Slot": int(k), "Z": float(v)} for k, v in focus.items()
                          if k.isdigit()],
                "TaughtAt": _parse_time(p.timestamp) or focus.get("_taughtAt") or time.time()}


def _first(lab) -> str:
    from imswitch.imcontrol.model.labware.placement import first_well
    return first_well(lab)


def _parse_time(text: str) -> Optional[float]:
    from datetime import datetime
    try:
        return datetime.fromisoformat(text).timestamp() if text else None
    except ValueError:
        return None

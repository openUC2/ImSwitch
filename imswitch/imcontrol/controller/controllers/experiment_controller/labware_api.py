"""Labware and well-selection endpoints.

Mixed into ExperimentController; the methods keep their state on ``self``.
Where a plate type lies on this stage (its placement: first well's stage position and the
plate's angle, model/labware/placement.py) is kept in the setup's experiment block and
shared by the plate map, well lists and the SiLA server.
"""
import math

from fastapi import HTTPException
from typing import List, Dict


from imswitch.imcommon.model import APIExport
from imswitch.imcontrol.model import configfiletools
from imswitch.imcontrol.model.labware.placement import (
    PlatePlacement,
    circle_through,
    default_placement,
    first_well,
    fit_placement,
    stage_wells,
)
from .models import PlatePlacementRequest


class LabwareMixin:
    """Labware and well-selection endpoints."""

    @staticmethod
    def _labware_to_layout_dict(lab, offset_x: float = 0.0, offset_y: float = 0.0) -> dict:
        """Convert a ``LabwareDefinition`` to the canvas-style wellplate
        layout dict used by the overview-camera registration code. µm
        everywhere."""
        spacing_x = 0.0
        spacing_y = 0.0
        if len(lab.columns) >= 2:
            r = lab.rows[0]
            w_a = lab.wells.get(f"{r}{lab.columns[0]}")
            w_b = lab.wells.get(f"{r}{lab.columns[1]}")
            if w_a and w_b:
                spacing_x = abs(w_b.x - w_a.x)
        if len(lab.rows) >= 2:
            c = lab.columns[0]
            w_a = lab.wells.get(f"{lab.rows[0]}{c}")
            w_b = lab.wells.get(f"{lab.rows[1]}{c}")
            if w_a and w_b:
                spacing_y = abs(w_b.y - w_a.y)

        wells_out = []
        for wid in lab.well_names_flat:
            w = lab.wells[wid]
            entry = {
                "id": wid,
                "name": wid,
                "x": w.x + offset_x,
                "y": w.y + offset_y,
                "shape": w.geometry.shape,
                "row": lab.rows.index(w.row),
                "col": lab.columns.index(w.column),
            }
            if w.geometry.shape == "circle":
                entry["radius"] = w.geometry.radius
            else:
                entry["width"] = w.geometry.width
                entry["height"] = w.geometry.height
            wells_out.append(entry)
        return {
            "name": lab.display_name,
            "description": ", ".join(lab.tags) if lab.tags else "",
            "rows": len(lab.rows),
            "cols": len(lab.columns),
            "well_spacing_x": spacing_x,
            "well_spacing_y": spacing_y,
            "offset_x": offset_x,
            "offset_y": offset_y,
            "wells": wells_out,
            "unit": "um",
            "width": lab.dimensions.x,
            "height": lab.dimensions.y,
            "labwareLoadName": lab.load_name,
        }

    # ------------------------------------------------------------------
    # New Opentrons-style endpoints
    # ------------------------------------------------------------------
    @APIExport(requestType="GET")
    def getLabwareList(self) -> List[dict]:
        """List summaries of all loaded labware definitions (µm dimensions)."""
        if not self.labware_manager:
            return []
        return self.labware_manager.list_summaries()

    @APIExport(requestType="GET")
    def getLabwareDefinition(
        self,
        load_name: str,
        offset_x_um: float = 0.0,
        offset_y_um: float = 0.0,
    ) -> dict:
        """Return a full ``LabwareDefinition`` (µm). Optional offsets shift
        every well's x/y to map plate -> stage coordinates."""
        if not self.labware_manager:
            raise HTTPException(status_code=503, detail="LabwareManager unavailable")
        try:
            lab = self.labware_manager.get_with_offset(load_name, offset_x_um, offset_y_um)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return lab.model_dump()

    @APIExport(requestType="POST")
    def selectWellsByPattern(self, request: dict) -> dict:
        """Resolve a ``WellSelectionPattern`` against a labware. Pure function;
        does not mutate experiment state.

        Request shape:
            {
              "load_name": "corning_96_wellplate_360ul_flat",
              "pattern": {"ranges": ["A1:H12"], "rows": ["A"], ...},
              "offset_x_um": 0.0,
              "offset_y_um": 0.0
            }
        """
        if not self.labware_manager:
            raise HTTPException(status_code=503, detail="LabwareManager unavailable")
        from imswitch.imcontrol.model.labware import (
            WellSelectionPattern, resolve_pattern,
        )
        load_name = request.get("load_name")
        pattern_raw = request.get("pattern") or {}
        offset_x = float(request.get("offset_x_um") or 0.0)
        offset_y = float(request.get("offset_y_um") or 0.0)
        try:
            lab = self.labware_manager.get(load_name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        try:
            pattern = WellSelectionPattern.model_validate(pattern_raw)
            wells = resolve_pattern(lab, pattern)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        resolved = []
        for w in wells:
            entry = {
                "well_id": w.id,
                "row": w.row,
                "column": w.column,
                "x_um": w.x + offset_x,
                "y_um": w.y + offset_y,
                "z_um": w.z,
                "shape": w.geometry.shape,
            }
            if w.geometry.shape == "circle":
                entry["radius_um"] = w.geometry.radius
            else:
                entry["width_um"] = w.geometry.width
                entry["height_um"] = w.geometry.height
            resolved.append(entry)
        return {"load_name": load_name, "count": len(resolved), "wells": resolved}

    @APIExport(requestType="POST")
    def applyWellSelectionToExperiment(self, request: dict) -> dict:
        """Resolve a pattern and return ``Point`` dicts ready for the
        experiment's pointList.

        Request shape:
            {
              "load_name": "...",
              "pattern": {...},
              "offset_x_um": 0,
              "offset_y_um": 0,
              "condition_labels": {"A1": "Donor1+DMSO", ...},
              "point_name_template": "{well_id}"
            }
        """
        if not self.labware_manager:
            raise HTTPException(status_code=503, detail="LabwareManager unavailable")
        from imswitch.imcontrol.model.labware import (
            WellSelectionPattern, resolve_pattern,
        )
        load_name = request.get("load_name")
        pattern_raw = request.get("pattern") or {}
        offset_x = float(request.get("offset_x_um") or 0.0)
        offset_y = float(request.get("offset_y_um") or 0.0)
        condition_labels: Dict[str, str] = dict(request.get("condition_labels") or {})
        template: str = request.get("point_name_template") or "{well_id}"
        try:
            lab = self.labware_manager.get(load_name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        try:
            pattern = WellSelectionPattern.model_validate(pattern_raw)
            wells = resolve_pattern(lab, pattern)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        points: List[dict] = []
        for w in wells:
            label = condition_labels.get(w.id)
            try:
                name = template.format(
                    well_id=w.id, row=w.row, column=w.column, label=label or ""
                )
            except (KeyError, IndexError):
                name = w.id
            points.append({
                "name": name,
                "x": w.x + offset_x,
                "y": w.y + offset_y,
                "z": w.z if w.z != 0 else None,
                "iX": 0,
                "iY": 0,
                "neighborPointList": [],
                "wellId": w.id,
                "wellRow": w.row,
                "wellColumn": w.column,
                "labwareLoadName": load_name,
                "conditionLabel": label,
                "areaType": "well",
            })
        return {"load_name": load_name, "count": len(points), "points": points}

    # ------------------------------------------------------------------
    # Plate placement: where a plate type lies on this stage
    # ------------------------------------------------------------------
    def _experimentSetup(self):
        info = getattr(self._setupInfo, "experiment", None)
        if info is None:
            from imswitch.imcontrol.model.SetupInfo import ExperimentInfo
            info = ExperimentInfo()
            self._setupInfo.experiment = info
        if getattr(info, "platePlacements", None) is None:
            info.platePlacements = {}
        return info

    def _saveSetupFile(self, what: str) -> None:
        try:
            options = configfiletools.loadOptions()[0]
            configfiletools.saveSetupInfo(options, self._setupInfo)
        except Exception as exc:
            self._logger.warning(f"Could not save {what} in the setup file: {exc}")

    def _plateDefinition(self, load_name: str):
        if not self.labware_manager:
            raise HTTPException(status_code=503, detail="LabwareManager unavailable")
        try:
            return self.labware_manager.get(load_name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"No labware {load_name!r}") from exc

    def plateMapRotation(self) -> float:
        """Degrees the plate map is turned by (0 or 180), setup experiment.plateMapRotationDeg."""
        return float(getattr(self._experimentSetup(), "plateMapRotationDeg", 0.0) or 0.0)

    def platePlacement(self, load_name: str) -> PlatePlacement:
        """The measured placement of a plate type, else where the plate map draws it."""
        lab = self._plateDefinition(load_name)
        stored = self._experimentSetup().platePlacements.get(load_name)
        if stored:
            return PlatePlacement.from_dict(stored)
        return self._silaPlateOrigin(lab) or default_placement(lab, self.plateMapRotation())

    def _silaPlateOrigin(self, lab):
        """A plate origin taught over SiLA before placements existed ([dx, dy], stage = well
        + (dx, dy)). The well it was taught at is not recorded: read as the first well."""
        origins = getattr(getattr(self._setupInfo, "sila2", None), "plateOrigins", None) or {}
        if lab.load_name not in origins:
            return None
        a = lab.wells[first_well(lab)]
        dx, dy = origins[lab.load_name]
        return PlatePlacement(a1=(a.x + dx, a.y + dy), angle_deg=self.plateMapRotation(),
                              calibrated=True, method="sila-origin")

    def calibratedPlates(self) -> List[str]:
        """Load names of the plate types with a measured placement (or an old SiLA origin)."""
        origins = getattr(getattr(self._setupInfo, "sila2", None), "plateOrigins", None) or {}
        return sorted(set(self._experimentSetup().platePlacements) | set(origins))

    def measurePlatePlacement(self, load_name: str, wells: dict, rim_well: str = None,
                              rim_points=None) -> PlatePlacement:
        """Fit and keep a plate type's placement from well centres measured on the stage
        (stage µm), or from three points on one well's rim. One well keeps the angle measured
        before (else the plate map's). Raises ValueError for wells that do not fit."""
        lab = self._plateDefinition(load_name)
        measured = {str(k).strip().upper(): (float(v[0]), float(v[1]))
                    for k, v in (wells or {}).items()}
        method = "wells"
        if rim_points:
            if len(rim_points) != 3 or not rim_well:
                raise ValueError("Give three points on the rim of one named well")
            (cx, cy), _ = circle_through(*[(float(p[0]), float(p[1])) for p in rim_points])
            measured[rim_well.strip().upper()] = (cx, cy)
            method = "rim"
        previous = self.platePlacement(load_name)
        angle = previous.angle_deg if previous.calibrated else self.plateMapRotation()
        placement = fit_placement(lab, measured, angle, method)
        self._experimentSetup().platePlacements[load_name] = placement.to_dict()
        self._saveSetupFile(f"the placement of {load_name}")
        return placement

    def plateWellPositions(self, load_name: str, wells="all") -> List[tuple]:
        """[(well, x, y)] in stage µm for typed wells ("A1, B2:D5, C, 12, all"), row by row."""
        from imswitch.imcontrol.model.labware import pattern_from_text, resolve_pattern
        lab = self._plateDefinition(load_name)
        chosen = resolve_pattern(lab, pattern_from_text(wells))
        centres = stage_wells(lab, self.platePlacement(load_name))
        return [(w.id, *centres[w.id]) for w in chosen]

    @APIExport()
    def getPlateMapRotation(self) -> dict:
        """How the plate map shows the stage: {"degrees": 0 or 180}."""
        return {"degrees": self.plateMapRotation()}

    @APIExport()
    def setPlateMapRotation(self, degrees: float = 0.0) -> dict:
        """Turn the plate map: 0 = stage origin at the top left (X right, Y down), 180 = at
        the bottom right (a FRAME seen from the front). Saved in the setup; a plate measured
        at one well from now on lies this way. Moves nothing."""
        deg = float(degrees) % 360.0
        if deg not in (0.0, 180.0):
            raise HTTPException(status_code=422, detail="The plate map turns by 0 or 180 degrees")
        self._experimentSetup().plateMapRotationDeg = deg
        self._saveSetupFile("the plate map rotation")
        return {"degrees": deg}

    @APIExport()
    def getPlateLayout(self, load_name: str) -> dict:
        """A plate type's wells in stage µm, where its placement puts them (measured with
        setPlatePlacement, else the plate in its footprint at the stage origin, turned with
        the plate map), as the plate map's layouts: name, width, height (µm) and wells."""
        lab = self._plateDefinition(load_name)
        placement = self.platePlacement(load_name)
        centres = stage_wells(lab, placement)
        across = 45.0 < abs(placement.angle_deg) % 180.0 < 135.0   # rectangles turned on end
        wells = []
        for wid in lab.well_names_flat:
            w = lab.wells[wid]
            x, y = centres[wid]
            entry = {"id": wid, "name": wid, "x": x, "y": y, "shape": w.geometry.shape,
                     "row": lab.rows.index(w.row), "col": lab.columns.index(w.column)}
            if w.geometry.shape == "circle":
                entry["radius"] = w.geometry.radius
            else:
                size = (w.geometry.width, w.geometry.height)
                entry["width"], entry["height"] = size[::-1] if across else size
            wells.append(entry)
        return {"name": lab.display_name, "labwareLoadName": lab.load_name, "unit": "um",
                "width": lab.dimensions.x, "height": lab.dimensions.y,
                "firstWell": first_well(lab), "mapRotationDeg": self.plateMapRotation(),
                "placement": placement.to_dict(), "wells": wells}

    @APIExport()
    def getPlatePlacement(self, load_name: str) -> dict:
        """Where a plate type lies: stage µm of its first well (a1), the plate's angle in
        degrees and whether that was measured (calibrated) or is the default."""
        lab = self._plateDefinition(load_name)
        return {"firstWell": first_well(lab), **self.platePlacement(load_name).to_dict()}

    @APIExport(requestType="POST")
    def setPlatePlacement(self, request: PlatePlacementRequest) -> dict:
        """Place a plate type from wells the stage was centred over (stage µm), or from three
        points on one well's rim. One well gives the position (the angle stays as measured
        before, else the plate map's); two or more far apart, e.g. A1 and the last well, also
        the angle. Saved in the setup (experiment.platePlacements). Moves nothing."""
        rim = None
        try:
            if request.rim_points:
                pts = [(float(p[0]), float(p[1])) for p in request.rim_points[:3]]
                rim = 2.0 * circle_through(*pts)[1] if len(pts) == 3 else None
            placement = self.measurePlatePlacement(request.load_name, request.wells,
                                                   request.rim_well, request.rim_points)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        lab = self._plateDefinition(request.load_name)
        out = {"firstWell": first_well(lab), **placement.to_dict()}
        if rim is not None and math.isfinite(rim):
            out["rimDiameterUm"] = rim
        return out

    @APIExport()
    def resetPlatePlacement(self, load_name: str) -> dict:
        """Forget a plate type's measured placement: back to the default."""
        self._plateDefinition(load_name)
        self._experimentSetup().platePlacements.pop(load_name, None)
        self._saveSetupFile(f"the placement of {load_name}")
        return self.getPlatePlacement(load_name)

    @APIExport()
    def getPlateWells(self, load_name: str, wells: str = "all") -> dict:
        """Stage µm of typed wells ("A1, B2:D5, C, 12, all"), where the plate's placement
        puts them, row by row."""
        try:
            found = self.plateWellPositions(load_name, wells)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"load_name": load_name, "count": len(found),
                "wells": [{"id": w, "x": x, "y": y} for w, x, y in found]}

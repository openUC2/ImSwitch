"""ObjectiveController endpoints for the lens protection (docs/LIMITS_AND_OBJECTIVE_MODEL.md).

The stage asks its ``limits`` before every move (positioners/GuardedStage.py). Here it gets what
they are made of, the lenses, the sample in place and its holder, and the lens is retracted for an
objective change. Coordinates in and out of the endpoints are user frame, like everywhere in the
interface; the limits count in the device frame.
"""
import base64
import os
from dataclasses import replace
from typing import List, Optional

from fastapi import HTTPException
from pydantic import BaseModel, Field

from imswitch.imcommon.framework import Signal
from imswitch.imcommon.model import APIExport, dirtools
from imswitch.imcontrol.model import lens_tags
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError
from imswitch.imcontrol.model.stage_limits import (LENS_LIBRARY, NOSE_MM, Above, FocusPoint, HolderMap, Window,
                                                   depth_of_field_um, suggest_lens)

MAX_SURFACE_UM = 4000.0         # further from the stored focus it is not the same setup
FOCUS_STEP_UM = 100.0           # so far a stored focus goes in one step (stepStoredFocus)
HOLDER_DEFAULTS = {
    "enabled": False,
    # openings [x0, y0, x1, y1]: stage positions (device frame) at which the optical axis
    # passes the edges of a through-window
    "openings": [],
    "rimDepthUm": 2800.0,       # how far the holder reaches below the sample's lower face
    "windowMm": [148.0, 65.0],
}


class HolderSettings(BaseModel):
    enabled: Optional[bool] = None
    openings: Optional[List[List[float]]] = Field(
        default=None, description="Through-windows [x0, y0, x1, y1] as stage positions (user µm)")
    rimDepthUm: Optional[float] = Field(default=None, ge=0, le=50000)
    windowMm: Optional[List[float]] = Field(default=None, min_length=2, max_length=2)


class ObjectiveGuardSettings(BaseModel):
    """What to change; fields left out stay as they are."""
    turretClearanceUm: Optional[float] = Field(default=None, ge=0, le=20000)
    zTowardSample: Optional[str] = Field(default=None, pattern="^(positive|negative)$")
    holder: Optional[HolderSettings] = None


class SurfacePointRequest(BaseModel):
    glassUm: Optional[float] = Field(
        default=None, ge=0, le=5000,
        description="Glass between lens and sample: 0-170 (sample or cover slip faces the lens), "
                    "1000 (seen through a slide); None: not known, the careful assumption")


class HolderModelRequest(BaseModel):
    stlBase64: str = Field(description="STL file (mm), base64")
    rimDepthUm: float = Field(ge=0, le=50000, description="Lowest point below the sample's lower face")
    mirrorX: bool = False
    mirrorY: bool = False
    flipZ: bool = False
    stepMm: float = Field(default=1.0, ge=0.25, le=5)


class ObjectiveGuardApiMixin:

    sigObjectiveGuardChanged = Signal(dict)     # getObjectiveGuard()

    _guardStage = None                          # the stage whose Z focuses, None: it does not check its moves
    _switchAsked = None                         # when the objective change under way was asked for (guardAsk)

    # ------------------------------------------------------------------ set up

    def _initObjectiveGuard(self):
        """Hand the stage its lenses: from now on it asks before every move whether one comes too close."""
        stage = self._guardStage = self._findGuardStage()
        if stage is not None:
            stage.holder = self._holderAbove()
            stage.inBeam = None if self._hasMotor else 0
            stage.objectives = self._configManager.info
        problem = self._guardProblem()
        if not self._configManager.info.protect:
            self._logger.warning("Lens protection is off: nothing keeps the objectives away from the sample")
        elif problem:
            self._logger.warning(f"Lens protection: {problem['message']}")

    def _findGuardStage(self):
        """The stage whose Z focuses: the turret's, else the first with a Z axis."""
        stages = self._master.positionersManager
        names = [n for n in stages.getAllDeviceNames() if "Z" in stages[n].axes]
        names.sort(key=lambda n: n != "ESP32Stage")
        stage = self._positioner if self._positioner is not None and "Z" in self._positioner.axes else (
            stages[names[0]] if names else None)
        return stage if getattr(stage, "asksLimits", False) else None

    def _guardOn(self) -> bool:
        return self._guardStage is not None and self._guardStage.limits.protects

    def _guardProblem(self) -> Optional[dict]:
        """What keeps the protection from working, or from knowing the holder, as {code, message}, or None."""
        stage = self._guardStage
        if stage is None:
            return {"code": "stage", "message": "The stage driver of this setup does not check moves for "
                                                "the lens protection."}
        if not stage.zTowardSampleKnown:
            return {"code": "direction", "message": "Which Z direction leads towards the sample is not set."}
        without = [lens.name for lens in self._lenses if lens.configured and lens.focusZ is None]
        if without:
            return {"code": "focus", "message": f"No focus is stored for {' and '.join(without)}: nothing keeps "
                                                f"{'it' if len(without) == 1 else 'them'} away from the sample."}
        holder = self._holder()
        if holder["enabled"] and not holder["openings"] and not holder.get("model"):
            return {"code": "holder", "message": "The window of the sample holder is not set."}
        limits = stage.limits
        for lens in limits.unreachable():
            first = limits.zLimit((0.0, 0.0, 0.0, 0.0), lens.slot).lens
            return {"code": "pair", "message": f"The {lens.name} cannot be brought into focus: the {first.called} "
                                               "would touch the sample first."}
        return None

    def _guardChanged(self, save=True):
        """After a change of the settings: store them, tell everyone."""
        if save:
            self._configManager.save()
        try:
            self.sigObjectiveGuardChanged.emit(self.getObjectiveGuard())
        except Exception as e:
            self._logger.debug(f"Lens protection state not sent: {e}")

    # --------------------------------------------------------------- the sample

    def forgetSample(self):
        """The sample is out (transport position) or another one is in (FRAME calibration): what
        was measured on it no longer holds."""
        experiment = self._master.getController("Experiment")
        if experiment is not None:
            experiment.focus_map_manager.clear_measured()
        if self._guardStage is not None and self._guardStage.sample.forget():
            self._guardChanged(save=False)

    def sampleInFocus(self, z=None, at=None, sure=False) -> str:
        """The sample is in focus at ``z`` (µm, None: where Z is) at the place ``at`` ((x, y), None: here)
        with the lens in the beam: the limits follow its surface. ``sure``: the operator says so, not an
        autofocus. Returns why it cannot be used, "" when it was."""
        stage = self._guardStage
        if stage is None:
            return "This setup has no stage the lens protection can work with."
        stage.getPosition()         # asks the board
        limits, slot = stage.limits, stage.guardSlot()
        if slot is None:
            return "Which objective is in the beam is not known: switch to one first."
        if not limits.homed:
            return "Z was not homed since the motor board started: home it first."
        focus = next((lens.focusZ for lens in limits.lenses if lens.slot == slot), None)
        if focus is None:
            return f"No focus is stored for {self._lenses[slot].name}."
        x, y, here = (stage.getDevicePositionAxis(ax) for ax in ("X", "Y", "Z"))
        ox, oy, oz = self._guardOffsets()
        x, y = (x, y) if at is None else (at[0] + ox, at[1] + oy)
        z = here if z is None else z + oz
        if abs(z - focus) > MAX_SURFACE_UM:
            return (f"This is {abs(z - focus) / 1000:.1f} mm from the stored focus of {self._lenses[slot].name}: "
                    "store its focus again instead.")
        stage.sample.add(FocusPoint(x, y, z, slot, sure), limits.lenses, limits.towards)
        self._logger.info(f"The sample is in focus at X {x:.0f}, Y {y:.0f}, Z {z:.0f} µm: {z - focus:+.0f} µm from the "
                          f"stored focus (slot {slot})")
        self._guardChanged(save=False)
        return ""

    def _storeFocus(self, slot: int, z: float):
        """Keeps ``z`` (user µm) as the focus of ``slot``. Measured on the sample in place, whose height
        is known, the other lens' focus moves along: both are then stored for this sample. A value
        typed in says nothing about the sample: what was measured on it is forgotten."""
        stage, shift, here = self._guardStage, 0.0, False
        if stage is not None and any(p.sure for p in stage.sample.points):
            here = slot == stage.guardSlot() and abs(float(stage.getPosition()["Z"]) - z) <= 2.0
            if here:
                limits, at = stage.limits, (stage.getDevicePositionAxis(ax) for ax in ("X", "Y"))
                shift = limits.towards * stage.sample.plane(limits.lenses, limits.towards, told=True).at(*at)
        self._configManager.update(slot, focusZ=z)
        other = self._lenses[1 - slot]
        if shift and other.configured and other.focusZ is not None:
            self._configManager.update(other.slot, focusZ=other.focusZ + shift)
            self._logger.info(f"Stored focus of slot {other.slot} moved along by {shift:+.0f} µm: the sample "
                              "in place lies there against the one it was measured on")
        if stage is not None and not here:
            stage.sample.forget()
        self._guardChanged(save=False)

    # ------------------------------------------------------------ objective switch

    def _retractForSwitch(self) -> Optional[float]:
        """With the protection on: the lens back to where the turret may turn. Returns the Z it
        came from (user µm), None: protection off. StageLimitError when it cannot go there."""
        stage = self._guardStage
        self._switchAsked = None if stage is None else stage.guardAsk()
        if not self._guardOn():
            return None
        z = float(stage.getPosition()["Z"])
        if stage.guardRetract():
            self._logger.info(f"Lens retracted from Z {z:.0f} µm for the objective change")
        return z

    def _switchGoesOn(self):
        """A Stop ends the whole objective change, not only the step it is at: StageLimitError when
        there was one."""
        if self._switchAsked is not None and self._guardStage.guardCalledOff(self._switchAsked, ("Z", "A")):
            raise StageLimitError("it was stopped", "stopped")

    def _moveTurretGuarded(self, slot: int, z: float, zDelta: float) -> bool:
        """The turret to ``slot`` with the lens retracted, then Z back up to where it was plus
        ``zDelta`` (µm) if that is allowed there; else the lens stays back and
        ``_lastFocusError`` says why."""
        stage, moved, self._lastFocusError = self._guardStage, False, None
        try:
            self._switchGoesOn()
            if not self._hasMotor:      # it was put in place by hand
                stage.inBeam = slot
            moved = self._moveMotorToSlot(slot) or not self._hasMotor
            self._switchGoesOn()
            stage.move(value=z + (zDelta if moved else 0), axis="Z", is_absolute=True, is_blocking=True)
        except Exception as e:
            self._lastFocusError = f"The lens stays retracted: {e}"
            self._logger.warning(self._lastFocusError)
        return moved

    def _checkProtectionValues(self, workingDistance, noseDiameter):
        """Refuse (422) what cannot be meant."""
        if workingDistance is not None and not 0 < workingDistance <= 100:
            raise HTTPException(422, "The working distance is given in mm, above 0 and up to 100.")
        if noseDiameter is not None and not 1 <= noseDiameter <= 100:
            raise HTTPException(422, "The diameter of the lens front is given in mm, 1 to 100.")

    def _prepareTurretHoming(self):
        """The turret passes under the sample while it homes: with the protection on the lens
        goes back first. A Z whose height is not known (the board restarted) is homed for that,
        where homing leads away from the sample. StageLimitError when it cannot be made safe."""
        if not self._guardOn() or not self._hasMotor:
            return
        stage = self._guardStage
        asked = stage.guardAsk()
        stage.getPosition()         # asks the board
        limits = stage.limits
        if not limits.homed and limits.zEnd is not None:
            self._logger.info("Homing Z before the turret: the height of the lens is not known")
            stage.home_z(isBlocking=True)
        stage.guardRetract()
        if stage.guardCalledOff(asked, ("Z", "A")):
            raise StageLimitError("it was stopped", "stopped")

    # ---------------------------------------------------------------- endpoints

    def _guardOffsets(self):
        stage = self._guardStage
        return tuple(float(stage.getStageOffsetAxis(ax)) if stage is not None else 0.0 for ax in ("X", "Y", "Z"))

    def _needGuard(self):
        if self._guardStage is None:
            raise HTTPException(409, "This setup has no stage the lens protection can work with.")

    @APIExport(runOnUIThread=False)
    def getObjectiveLibrary(self) -> list:
        """Lenses to pick from (imswitch/_data/objectives.json): name, magnification, NA, workingDistanceMm,
        noseDiameterMm, immersion, and tag, the number on its stickers. Typical catalogue values: check
        them on the lens."""
        return [dict(lens, depthOfFieldUm=round(depth_of_field_um(lens["NA"]), 2)) for lens in LENS_LIBRARY]

    @APIExport(runOnUIThread=False, requestType="POST")
    def readLensTags(self) -> list:
        """The stickers on the lenses that the observation camera sees now: [{"tag": its number, "slot": where that
        lens is, "lens": its record of getObjectiveLibrary}]. slot is None while the turret's position or the place
        of the optical axis in the picture is not known, lens is None for a number that is not in the list. Moves
        nothing, switches no light and stores nothing: setObjectiveParameters does. 409 without that camera."""
        scanner = self._master.getController("SlideScanner")
        if scanner is None:
            raise HTTPException(409, "This setup has no slide scanner, which has the observation camera.")
        picture, axis = scanner.lookAtLenses()
        apart = abs(self._lenses[0].turretA - self._lenses[1].turretA) / 1000
        lenses, here = {lens["tag"]: lens for lens in self.getObjectiveLibrary()}, self._currentObjective
        seen = []
        for number, inBeam in lens_tags.in_beam(lens_tags.read_tags(picture), axis, apart).items():
            known = inBeam is not None and here is not None and apart
            seen.append({"tag": number, "slot": (here if inBeam else 1 - here) if known else None,
                         "lens": lenses.get(number)})
        self._logger.info(f"Lens stickers seen (number, slot): {[(tag['tag'], tag['slot']) for tag in seen]}")
        return seen

    @APIExport(runOnUIThread=False)
    def getObjectiveGuard(self) -> dict:
        """State of the lens protection: whether it is on and works, what is missing, per lens
        its focus, working distance and allowed range, the Z limit at the present position
        (user frame µm), which lens sets it and how far it is away, the sample and the holder."""
        stage, info, holder = self._guardStage, self._configManager.info, self._holder()
        state = {"supported": stage is not None, "enabled": info.protect, "active": False, "problem": self._guardProblem(),
                 "hasTurret": bool(self._hasMotor), "turretClearanceUm": info.retractUm, "zTowardSample": None,
                 "zHomed": None, "slot": None, "position": {}, "limit": None, "clearZ": None, "lenses": []}
        if stage is None:
            return state
        limits, where = stage.limits, stage.guardWhere()
        ox, oy, oz = self._guardOffsets()
        x, y = (float(stage.position.get(ax, 0)) + o for ax, o in (("X", ox), ("Y", oy)))
        z, t, here, sample = float(stage.position.get("Z", 0)), limits.towards, (x, y, x, y), limits.above.sample
        rise = sample.at(x, y)
        for lens in limits.lenses:
            alone = replace(limits, lenses=[lens]).zLimit(here, lens.slot)
            focusHere = lens.focusZ + t * rise if alone else None
            state["lenses"].append({
                "slot": lens.slot, "name": lens.name, "magnification": lens.magnification, "NA": lens.NA,
                "workingDistance": lens.workingDistanceMm, "noseDiameter": lens.noseDiameterMm or NOSE_MM,
                "focus": None if lens.focusZ is None else lens.focusZ - oz,
                "focusHere": None if focusHere is None else focusHere - oz,
                "gap": limits.gapUm(lens, rise) if lens.workingDistanceMm else None,
                "allowed": t * (alone.z - focusHere) if alone else None,
                "limit": alone.z - oz if alone else None,
                "depthOfField": depth_of_field_um(lens.NA),
                "missing": [name for name, value in (("focus", lens.focusZ), ("workingDistance", lens.workingDistanceMm))
                            if value is None],
                "suggestion": None if lens.workingDistanceMm else suggest_lens(lens.magnification, lens.NA),
            })
        bound = limits.limitAt(where)       # shown while the protection is off too
        if bound is not None:
            state["limit"] = {"z": bound.z - oz, "distance": t * (bound.z - oz - z), "slot": bound.lens.slot,
                              "name": bound.lens.name, "why": bound.why}
            state["clearZ"] = limits.retractZ(here).z - oz
        known = {"X", "Y"} <= set(limits.travel)
        return {
            **state, "active": limits.protects, "zHomed": limits.homed, "slot": stage.guardSlot(),
            "zTowardSample": {1: "positive", -1: "negative"}.get(t),
            "position": {"x": x - ox, "y": y - oy, "z": z},
            # the limit is the same everywhere in XY: no tilt and no holder
            "flat": sample.kind != "plane" and not limits.above.rim(None),
            "surface": {"kind": sample.kind, "warning": sample.warning, "tiltX": sample.a * 1000, "tiltY": sample.b * 1000,
                        "here": t * rise, "glassUm": limits.glassUm,
                        "points": [{"x": p.x - ox, "y": p.y - oy, "z": p.z - oz, "slot": p.slot}
                                   for p in stage.sample.points if p.sure],
                        "found": sum(not p.sure for p in stage.sample.points)},      # by autofocus
            "holder": {**holder, "hasModel": isinstance(stage.holder, HolderMap),
                       "openings": [[o[0] - ox, o[1] - oy, o[2] - ox, o[3] - oy] for o in holder["openings"]]},
            "travel": [limits.travel["X"][0] - ox, limits.travel["Y"][0] - oy,
                       limits.travel["X"][1] - ox, limits.travel["Y"][1] - oy] if known else None,
            "parkedDistance": limits.besideUm,
        }

    @APIExport(runOnUIThread=False, requestType="POST")
    def setObjectiveGuardEnabled(self, enabled: bool) -> dict:
        """Switch the lens protection on or off (kept in the setup). Off, only the travel ranges
        count: for storing a focus after another lens was put in."""
        self._needGuard()
        self._configManager.info.protect = bool(enabled)
        self._logger.info(f"Lens protection {'on' if enabled else 'off'}")
        self._guardChanged()
        return self.getObjectiveGuard()

    @APIExport(runOnUIThread=False, requestType="POST")
    def setObjectiveGuardSettings(self, request: ObjectiveGuardSettings) -> dict:
        """Change the protection's settings for the stand: the clearance for the turret, the Z
        direction, the sample holder."""
        self._needGuard()
        if request.turretClearanceUm is not None:
            self._configManager.info.retractUm = request.turretClearanceUm
        if request.holder is not None:
            changes = request.holder.model_dump(exclude_none=True)
            if "openings" in changes:
                ox, oy, _ = self._guardOffsets()
                changes["openings"] = [self._opening(o, ox, oy) for o in changes["openings"]]
            self._setHolder(**changes)
        if request.zTowardSample is not None:
            self._guardStage.setZTowardSample(1 if request.zTowardSample == "positive" else -1)
        self._guardChanged()
        return self.getObjectiveGuard()

    # the sample holder: a window in the setup, or the height map of a 3D model in the user's files

    def _holder(self) -> dict:
        return {**HOLDER_DEFAULTS, **(self._configManager.info.holder or {})}

    def _setHolder(self, **changes):
        self._configManager.info.holder = {k: v for k, v in {**self._holder(), **changes}.items() if v is not None}
        self._guardStage.holder = self._holderAbove()

    def _holderAbove(self) -> Above:
        """The holder for the limits. While its window is not set it keeps no lens away."""
        holder = self._holder()
        if holder["enabled"] and holder.get("model"):
            try:
                return HolderMap.load(self._holderMapPath())
            except Exception as e:
                self._logger.warning(f"The holder's height map could not be read, the window counts: {e}")
        if holder["enabled"] and holder["openings"]:
            return Window([tuple(o) for o in holder["openings"]], float(holder["rimDepthUm"]))
        return Above()

    @staticmethod
    def _opening(o, ox, oy):
        if len(o) != 4:
            raise HTTPException(422, "an opening is [x0, y0, x1, y1]")
        x0, x1, y0, y1 = min(o[0], o[2]) + ox, max(o[0], o[2]) + ox, min(o[1], o[3]) + oy, max(o[1], o[3]) + oy
        return [x0, y0, x1, y1]

    @APIExport(runOnUIThread=False, requestType="POST")
    def addObjectiveGuardPoint(self, request: SurfacePointRequest) -> dict:
        """The sample is in focus here, with the lens in the beam: the limits follow its
        surface from now on. One or two points give its height, three or more its tilt. Use the
        low magnification: it is in focus far away from the glass."""
        self._needGuard()
        why = self.sampleInFocus(sure=True)
        if why:
            raise HTTPException(409, why)
        self._guardStage.sample.glassUm = request.glassUm
        self._guardChanged(save=False)
        return self.getObjectiveGuard()

    @APIExport(runOnUIThread=False, requestType="POST")
    def clearObjectiveGuardSurface(self) -> dict:
        """Another sample is in place: forget the measured surface, the stored foci count."""
        self._needGuard()
        self.forgetSample()
        return self.getObjectiveGuard()

    @APIExport(runOnUIThread=False, requestType="POST")
    def teachHolderEdge(self, edge: str) -> dict:
        """The optical axis is at an edge of the holder's window now: ``edge`` xMin, xMax, yMin
        or yMax sets that side, "centre" puts a window of the set size around this place."""
        self._needGuard()
        x, y = (self._guardStage.getDevicePositionAxis(ax) for ax in ("X", "Y"))
        holder = self._holder()
        width, depth = (float(v) * 1000 for v in holder["windowMm"])
        window = list(holder["openings"][0]) if holder["openings"] else [
            x - width / 2, y - depth / 2, x + width / 2, y + depth / 2]
        if edge == "centre":
            window = [x - width / 2, y - depth / 2, x + width / 2, y + depth / 2]
        elif edge in ("xMin", "yMin", "xMax", "yMax"):
            index = ("xMin", "yMin", "xMax", "yMax").index(edge)
            window[index] = x if index % 2 == 0 else y
        else:
            raise HTTPException(422, "edge is xMin, xMax, yMin, yMax or centre")
        if window[2] - window[0] < 5000 or window[3] - window[1] < 5000:
            raise HTTPException(409, "That would leave a window of less than 5 mm: is it the right side?")
        self._setHolder(openings=[window, *holder["openings"][1:]],
                        windowMm=[round((window[2] - window[0]) / 1000, 2), round((window[3] - window[1]) / 1000, 2)])
        self._guardChanged()
        return self.getObjectiveGuard()

    @APIExport(runOnUIThread=False)
    def getObjectiveGuardMap(self, slot: Optional[int] = None, nx: int = 60, ny: int = 40) -> dict:
        """The allowed volume from above: the highest Z (user µm) over the travel range, for the
        lens in ``slot`` (default: the one in the beam), as {x, y, z[iy][ix], clearZ}."""
        self._needGuard()
        stage, limits = self._guardStage, self._guardStage.limits
        ox, oy, oz = self._guardOffsets()
        try:
            (x0, x1), (y0, y1) = limits.travel["X"], limits.travel["Y"]
        except KeyError:
            where = stage.guardWhere()
            x0, y0, x1, y1 = next(iter(self._holder()["openings"]), (where["X"][0], where["Y"][0], where["X"][1], where["Y"][1]))
            x0, y0, x1, y1 = x0 - 15000, y0 - 15000, x1 + 15000, y1 + 15000
        area, slot = (x0, y0, x1, y1), stage.guardSlot() if slot is None else slot
        clear = limits.retractZ(area)
        if clear is None:       # no lens that is known
            return {"x": [], "y": [], "z": []}
        found = limits.map(area, min(nx, 120), min(ny, 120), slot)
        return {"x": [round(v - ox, 1) for v in found["x"]], "y": [round(v - oy, 1) for v in found["y"]],
                "z": [[None if v is None else round(v - oz, 1) for v in row] for row in found["z"]],
                "slot": slot, "clearZ": clear.z - oz}

    @APIExport(runOnUIThread=False, requestType="POST")
    def setHolderModel(self, request: HolderModelRequest) -> dict:
        """Take the holder's underside from a 3D model (STL in mm) instead of a rectangular
        window. Drive the optical axis to the middle of the holder first: that is where the
        model is put."""
        self._needGuard()
        centre = [self._guardStage.getDevicePositionAxis(ax) for ax in ("X", "Y")]
        try:
            data = base64.b64decode(request.stlBase64.split(",")[-1], validate=True)
            holderMap = HolderMap.fromStl(data, centre, request.rimDepthUm, request.stepMm, request.mirrorX,
                                          request.mirrorY, request.flipZ)
        except ValueError as e:
            raise HTTPException(422, f"The model could not be used: {e}")
        os.makedirs(os.path.dirname(self._holderMapPath()), exist_ok=True)
        holderMap.save(self._holderMapPath())
        self._setHolder(rimDepthUm=request.rimDepthUm, model=True)
        self._guardChanged()
        return self.getObjectiveGuard()

    @APIExport(runOnUIThread=False, requestType="POST")
    def clearHolderModel(self) -> dict:
        """Back to the rectangular window."""
        self._needGuard()
        self._setHolder(model=None)
        if os.path.exists(self._holderMapPath()):
            os.remove(self._holderMapPath())
        self._guardChanged()
        return self.getObjectiveGuard()

    def _holderMapPath(self) -> str:
        return os.path.join(dirtools.UserFileDirs.Root, "objective_guard", "holder.npz")

    @APIExport(runOnUIThread=False, requestType="POST")
    def retractObjective(self) -> dict:
        """Bring the lens back to where the turret may turn and XY may go anywhere (moves Z away
        from the sample only)."""
        self._needGuard()
        if not self._guardOn():
            raise HTTPException(409, "The lens protection is off: it knows no safe height.")
        try:
            moved = self._guardStage.guardRetract()
        except StageLimitError as e:
            raise HTTPException(409, {"reason": e.reason, "message": str(e)})
        return {"moved": moved, "z": float(self._guardStage.getPosition()["Z"])}

    @APIExport(runOnUIThread=False, requestType="POST")
    def stepStoredFocus(self, distance: float) -> dict:
        """Moves the lens in the beam and its stored focus by the same ``distance`` (µm, up to 100 either
        way), and the Z limit goes along: so a lens that the limit stops before the picture is sharp gets
        on, step by step with the live picture in view, while the protection stays on. Refused (409) away
        from the stored focus, and where another lens or the holder would come too close."""
        self._needGuard()
        if not 0 < abs(distance) <= FOCUS_STEP_UM:
            raise HTTPException(422, f"A step is up to {FOCUS_STEP_UM:.0f} µm.")
        stage = self._guardStage
        z, slot = float(stage.getPosition()["Z"]), stage.guardSlot()        # asks the board
        focus = None if slot is None else self._lenses[slot].focusZ
        problem = ("Which objective is in the beam is not known: switch to one first." if slot is None else
                   "Z was not homed since the motor board started: home it first." if not stage.limits.homed else
                   f"No focus is stored for {self._lenses[slot].name}: focus with it and store it." if focus is None
                   else "")
        if not problem:
            here = next(lens["focusHere"] for lens in self.getObjectiveGuard()["lenses"] if lens["slot"] == slot)
            before = stage.limits.towards * (here - z)
            if before > FOCUS_STEP_UM:
                problem = f"Z is {before:.0f} µm before the stored focus: go to Z {here:.1f} µm first."
        if problem:
            raise HTTPException(409, problem)
        self._configManager.update(slot, focusZ=focus + distance)
        try:
            end = stage.move(value=distance, axis="Z", is_absolute=False, is_blocking=True)
        except StageLimitError as e:
            self._configManager.update(slot, focusZ=focus)
            raise HTTPException(409, {"reason": e.reason, "message": str(e)})
        self._guardChanged(save=False)
        return {"z": float(stage.getPosition()["Z"]), "focus": focus + distance, "end": end}


__all__ = ["ObjectiveGuardApiMixin"]

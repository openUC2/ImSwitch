"""ObjectiveController endpoints for the lens protection (docs/OBJECTIVE_GUARD.md).

The controller keeps one ``ObjectiveGuard`` (model/objective_guard.py) in step with the
objective settings and hands it to the stage, which asks it before every move
(positioners/GuardedStage.py). Coordinates in and out of the endpoints are user frame, like
everywhere in the interface; the guard itself counts in the device frame.

The sample in place (its surface and the glass in front of it) is only kept while ImSwitch
runs: after a restart nobody knows whether it is still the same one.
"""
import base64
import os
from typing import List, Optional

from fastapi import HTTPException
from pydantic import BaseModel, Field

from imswitch.imcommon.framework import Signal
from imswitch.imcommon.model import APIExport, dirtools
from imswitch.imcontrol.model import configfiletools
from imswitch.imcontrol.model.managers.positioners.GuardedStage import GUARD_REASON
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError
from imswitch.imcontrol.model.objective_guard import (GUARD_DEFAULTS, LENS_LIBRARY, MODES, HolderMap,
                                                      Lens, ObjectiveGuard, depth_of_field_um,
                                                      suggest_lens)

DEFAULT_NOSE_MM = 22.0
SAME_PLACE_UM = 1000.0          # a second surface point this close replaces the first
MAX_SURFACE_UM = 4000.0         # further from the stored focus it is not the same setup
SAMPLE_KEYS = ("surface", "glassUm")    # belong to the sample in place: not in the setup file


class HolderSettings(BaseModel):
    enabled: Optional[bool] = None
    openings: Optional[List[List[float]]] = Field(
        default=None, description="Through-windows [x0, y0, x1, y1] as stage positions (user µm)")
    rimDepthUm: Optional[float] = Field(default=None, ge=0, le=50000)
    windowMm: Optional[List[float]] = Field(default=None, min_length=2, max_length=2)


class ObjectiveGuardSettings(BaseModel):
    """What to change; fields left out stay as they are."""
    parkedLens: Optional[bool] = Field(default=None, description="The lens beside the beam counts too")
    turretClearanceUm: Optional[float] = Field(default=None, ge=0, le=20000)
    zTowardSample: Optional[str] = Field(default=None, pattern="^(positive|negative)$")
    firmwareLimits: Optional[bool] = None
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

    _guard: Optional[ObjectiveGuard] = None
    _guardStage = None
    _arrivingSlot: Optional[int] = None         # the turret stands there, Z is still on its way
    _guardLink = None                           # BoardLimits: the same on the motor boards
    _switchAsked = None                         # when the objective change under way was asked for (guardAsk)

    # ------------------------------------------------------------------ set up

    def _initObjectiveGuard(self):
        """Create the guard from the setup and give it to the stage."""
        self._guardStage = self._findGuardStage()
        self._guard = ObjectiveGuard({k: v for k, v in self._configManager.guardConfig.items()
                                      if k not in SAMPLE_KEYS})
        self._guard.slotSource = self._guardedSlot
        self._loadHolderMap()
        self._refreshGuard()
        if self._guardStage is not None:
            self._guardStage.attachObjectiveGuard(self._guard, self._turretSlots())
            self._guardLink = self._guardStage.protectOnBoard()
            if self._guardLink is not None:
                self._guardLink.onChange = self._emitGuard
                self._guardLink.update()
        if self._guard.enabled:
            problem = self._guardProblem()
            if problem:
                self._guard.suspended = problem["message"]
                self._logger.warning(f"Lens protection is on but cannot work: {problem['message']}")
            else:
                self._logger.info("Lens protection is on")
                self._guardStage.guardStart()

    def _findGuardStage(self):
        """The stage whose Z focuses: the turret's, else the first with a Z axis."""
        stages = self._master.positionersManager
        names = [n for n in stages.getAllDeviceNames() if "Z" in stages[n].axes]
        names.sort(key=lambda n: n != "ESP32Stage")
        stage = self._positioner if self._positioner is not None and "Z" in self._positioner.axes else (
            stages[names[0]] if names else None)
        return stage if getattr(stage, "supportsObjectiveGuard", False) else None

    def _turretSlots(self):
        return list(self._objectivePositions[:2]) if self._hasMotor else None

    def _guardedSlot(self) -> Optional[int]:
        if self._arrivingSlot is not None:
            return self._arrivingSlot
        return None if self._slotAssumed else self._currentObjective

    def _refreshGuard(self):
        """Take over the present objective settings."""
        if self._guard is None:
            return
        lenses = []
        for slot in (0, 1):
            if not self._isSlotConfigured[slot]:
                continue
            p = self._configManager.getProtection(slot)
            wd = p["workingDistance"]
            lenses.append(Lens(
                slot=slot, name=self._objectiveNames[slot],
                focus=self._zPositions[slot] if slot < len(self._zPositions) else None,
                workingDistance=None if wd is None else float(wd) * 1000,
                noseDiameter=float(p["noseDiameter"] or DEFAULT_NOSE_MM) * 1000,
                mode=p["limitMode"] if p["limitMode"] in MODES else "auto", margin=p["limitMargin"]))
        self._guard.lenses = lenses
        if self._guardStage is not None:
            self._guardStage.turretPositions = self._turretSlots()

    def _guardOn(self) -> bool:
        return self._guard is not None and self._guard.active and self._guardStage is not None

    def _guardProblem(self) -> Optional[dict]:
        """Why the protection cannot work, as {code, message}, or None."""
        stage, guard = self._guardStage, self._guard
        if stage is None:
            return {"code": "stage", "message": "The stage driver of this setup does not check moves for "
                                                "the lens protection."}
        if not stage.zTowardSampleKnown:
            return {"code": "direction", "message": "Which Z direction leads towards the sample is not set."}
        missing = guard.missing()
        if missing:
            return {"code": "lenses", "message": "Not set: " + "; ".join(
                f"{m['name'] or m['slot'] + 1}: {', '.join(m['what'])}" for m in missing)}
        if not any(lens.limited for lens in guard.lenses):
            return {"code": "noLens", "message": "No objective is protected."}
        holder = guard.config["holder"]
        if holder["enabled"] and not holder["openings"] and guard.map is None:
            return {"code": "holder", "message": "The window of the sample holder is not set."}
        return None

    def _guardChanged(self, save=True):
        """After a change of the settings: check them, store them, tell everyone."""
        if self._guard is None:
            return
        problem = self._guardProblem() if self._guard.enabled else None
        self._guard.suspended = problem["message"] if problem else ""
        if self._guardStage is not None:
            self._guardStage.guardStart()
        if save:
            config = {k: v for k, v in self._guard.toConfig().items() if k not in SAMPLE_KEYS}
            self._configManager.setGuardConfig(config)
        self._pushGuardLimits()
        self._emitGuard()

    def _emitGuard(self):
        try:
            self.sigObjectiveGuardChanged.emit(self.getObjectiveGuard())
        except Exception as e:
            self._logger.debug(f"Lens protection state not sent: {e}")

    def _pushGuardLimits(self):
        if self._guardLink is not None:
            self._guardLink.update()

    # --------------------------------------------------------------- the sample

    def forgetSample(self):
        """The sample is out (transport position) or another one is in (FRAME calibration): what
        was measured on it no longer holds."""
        if self._guard is not None and self._guard.surface["kind"] != "none":
            self._clearSurface()
            self._guardChanged(save=False)

    def _clearSurface(self):
        if self._guard is None:
            return
        config = self._guard.toConfig()
        if config["surface"] or config["glassUm"] is not None:
            self._guard.configure({**config, "surface": [], "glassUm": None})

    def _focusStored(self, slot: int, z: float):
        """A stored focus was changed to ``z``. Measured on the sample in place, whose surface
        is known, the other lens' focus moves along: both are then stored for this sample.
        A value typed in says nothing about the sample: its surface is forgotten."""
        if self._guard is None:
            return
        surface = self._guard.surface
        if surface["kind"] != "none":
            shift = 0.0
            stage = self._guardStage
            position = stage.getPosition() if stage is not None else {}
            if slot == self._guardedSlot() and abs(float(position.get("Z", z + 1e6)) - z) <= 2.0:
                x, y = (float(position.get(ax, 0)) + stage.getStageOffsetAxis(ax) for ax in ("X", "Y"))
                shift = self._guard.sign * self._guard.rise(x, y)
            if shift:
                config = self._guard.toConfig()
                points = [{**p, "dz": p["dz"] - shift} for p in config["surface"]]
                self._guard.configure({**config, "surface": points})
                other = 1 - slot
                if self._isSlotConfigured[other] and self._zPositions[other]:
                    self._zPositions[other] += shift
                    self._configManager.setObjectiveParameters(slot=other, zPosition=self._zPositions[other],
                                                               emitSignal=False)
                    self._logger.info(f"Stored focus of slot {other} moved along by {shift:+.0f} µm: the sample "
                                      "in place lies there against the one it was measured on")
            else:
                self._clearSurface()
        self._refreshGuard()
        self._guardChanged(save=False)

    # ------------------------------------------------------------ objective switch

    def _retractForSwitch(self) -> Optional[float]:
        """With the protection on: the lens back to where the turret may turn. Returns the Z it
        came from (user µm), None: protection off. StageLimitError when it cannot go there."""
        stage = self._guardStage
        self._switchAsked = stage.guardAsk() if self._guardOn() else None
        if self._switchAsked is None:
            return None
        z = float(stage.getPosition()["Z"])
        if stage.guardRetract():
            self._logger.info(f"Lens retracted from Z {z:.0f} µm for the objective change")
        return z

    def _switchGoesOn(self):
        """With the protection on a Stop ends the whole objective change, not only the step it is
        at: StageLimitError when there was one."""
        if self._switchAsked is not None and self._guardStage.guardCalledOff(self._switchAsked, ("Z", "A")):
            raise StageLimitError("it was stopped", GUARD_REASON)

    def _moveTurretGuarded(self, slot: int, z: float, zDelta: float) -> bool:
        """The turret to ``slot`` with the lens retracted, then Z back up to where it was plus
        ``zDelta`` (µm) if that is allowed there; else the lens stays back and
        ``_lastFocusError`` says why."""
        stage, moved, self._lastFocusError = self._guardStage, False, None
        try:
            self._switchGoesOn()
            moved = self._moveMotorToSlot(slot) or not self._hasMotor
            self._arrivingSlot = slot if moved else None
            if moved and stage.guardSlot() != slot:
                moved = False
                raise RuntimeError("the turret was stopped on its way")
            self._switchGoesOn()
            stage.move(value=z + (zDelta if moved else 0), axis="Z", is_absolute=True, is_blocking=True)
        except Exception as e:
            self._lastFocusError = f"The lens stays retracted: {e}"
            self._logger.warning(self._lastFocusError)
        finally:
            self._arrivingSlot = None
        return moved

    def _checkProtectionValues(self, slot, workingDistance, noseDiameter, limitMode, limitMargin):
        """Refuse (422) what cannot be meant."""
        if workingDistance is not None and not 0 < workingDistance <= 100:
            raise HTTPException(422, "The working distance is given in mm, above 0 and up to 100.")
        if noseDiameter is not None and not 1 <= noseDiameter <= 100:
            raise HTTPException(422, "The diameter of the lens front is given in mm, 1 to 100.")
        if limitMode is not None and limitMode not in MODES:
            raise HTTPException(422, f"limitMode is one of {', '.join(MODES)}")
        if limitMargin is not None and limitMargin < 0:
            raise HTTPException(422, "The allowed range past the focus cannot be negative.")
        wd = workingDistance or self._configManager.getProtection(slot)["workingDistance"]
        if limitMargin is not None and wd and limitMargin >= wd * 1000:
            raise HTTPException(422, f"{limitMargin:.0f} µm past the focus is more than the working "
                                     f"distance ({wd} mm): the lens would touch the sample.")

    def _prepareTurretHoming(self):
        """The turret passes under the sample while it homes: with the protection on the lens
        goes back first. A Z whose height is not known (the board restarted) is homed for that,
        where homing leads away from the sample. StageLimitError when it cannot be made safe."""
        if not self._guardOn() or not self._hasMotor:
            return
        stage = self._guardStage
        asked = stage.guardAsk()
        home = (getattr(stage, "homeParams", None) or {}).get("Z") or {}
        if getattr(stage, "isAxisHomed", lambda axis: None)("Z") is False and home.get("enabled") \
                and home.get("direction", 0) * stage.zTowardSign < 0:
            self._logger.info("Homing Z before the turret: the height of the lens is not known")
            stage.home_z(isBlocking=True)
        stage.guardRetract()
        if stage.guardCalledOff(asked, ("Z", "A")):
            raise StageLimitError("it was stopped", GUARD_REASON)

    # ---------------------------------------------------------------- endpoints

    def _guardOffsets(self):
        stage = self._guardStage
        return tuple(float(stage.getStageOffsetAxis(ax)) if stage is not None else 0.0 for ax in ("X", "Y", "Z"))

    def _needGuard(self):
        if self._guard is None or self._guardStage is None:
            raise HTTPException(409, "This setup has no stage the lens protection can work with.")

    @APIExport(runOnUIThread=False)
    def getObjectiveLibrary(self) -> list:
        """Lenses to pick from: name, magnification, NA, workingDistanceMm, noseDiameterMm,
        immersion. Typical catalogue values: check them on the lens."""
        return [dict(lens, depthOfFieldUm=round(depth_of_field_um(lens["NA"]), 2)) for lens in LENS_LIBRARY]

    @APIExport(runOnUIThread=False)
    def getObjectiveGuard(self) -> dict:
        """State of the lens protection: whether it is on and works, what is missing, per lens
        its focus, working distance and allowed range, the Z limit at the present position
        (user frame µm) and how far it is away, the sample surface and the holder."""
        guard, stage = self._guard, self._guardStage
        if guard is None:
            return {"supported": False, "enabled": False, "active": False}
        ox, oy, oz = self._guardOffsets()
        if stage is not None:
            stage.guardState()
        config = guard.toConfig()
        problem = self._guardProblem()
        position = dict(stage.position) if stage is not None else {}
        x, y = float(position.get("X", 0)) + ox, float(position.get("Y", 0)) + oy
        rise = guard.rise(x, y)
        names = {lens.slot: lens.name for lens in guard.lenses}

        lenses = []
        for lens in guard.lenses:
            ready = lens.limited and not lens.missing()
            stored = self._configManager.getObjectiveParameters(lens.slot)
            alone = guard._lensLimit(lens, (x, y, x, y)) if ready else None
            lenses.append({
                "slot": lens.slot, "name": lens.name, "magnification": stored["magnification"], "NA": stored["NA"],
                "workingDistance": stored["workingDistance"], "noseDiameter": stored["noseDiameter"] or DEFAULT_NOSE_MM,
                "mode": lens.mode, "margin": lens.margin, "focus": lens.focus or None,
                "focusHere": guard.sign * (guard.focusS(lens) + rise) - oz if lens.focus else None,
                "gap": guard.gap(lens, rise) if lens.workingDistance else None,
                "allowed": guard.allowed(lens, rise) if ready else None,
                "limit": alone.z - oz if alone else None,
                "depthOfField": depth_of_field_um(stored["NA"]),
                "missing": lens.missing(),
                "suggestion": suggest_lens(stored["magnification"], stored["NA"]) if not lens.workingDistance else None,
            })

        limit = clear = None
        z = float(position.get("Z", 0))
        if stage is not None and problem is None:
            limit, clear = stage.guardLimit(), stage.guardClearZ()
        ceiling = getattr(stage, "focusCeilingZ", None)
        return {
            "supported": stage is not None,
            "enabled": guard.enabled, "active": guard.active, "suspended": guard.suspended,
            "problem": problem,
            "zTowardSample": None if stage is None or not stage.zTowardSampleKnown
            else "positive" if stage.zTowardSign > 0 else "negative",
            "zHomed": None if stage is None else not stage._zLost(),
            "slot": stage.guardSlot() if stage is not None else None,
            "lenses": lenses,
            "position": {"x": x - ox, "y": y - oy, "z": z},
            "limit": None if limit is None else {
                "z": limit.z - oz, "distance": stage.zTowardSign * (limit.z - oz - z), "slot": limit.slot,
                "name": names.get(limit.slot, ""), "why": limit.why},
            "clearZ": None if clear is None else clear.z - oz,
            "flat": guard.flat,
            # the one Z limit for all lenses (Motor Settings): counts while the protection is off
            "focusCeiling": None if ceiling is None else ceiling - oz,
            "surface": {**guard.surface, "here": guard.sign * rise, "glassUm": config["glassUm"],
                        "points": [{"x": p["x"] - ox, "y": p["y"] - oy, "dz": p["dz"], "slot": p.get("slot")}
                                   for p in config["surface"]]},
            "holder": {**config["holder"], "hasModel": guard.map is not None,
                       "openings": [[o[0] - ox, o[1] - oy, o[2] - ox, o[3] - oy] for o in config["holder"]["openings"]]},
            "travel": None if guard.travel is None else [guard.travel[0] - ox, guard.travel[1] - oy,
                                                         guard.travel[2] - ox, guard.travel[3] - oy],
            "parkedLens": config["parkedLens"], "hasTurret": bool(self._hasMotor),
            "parkedDistance": stage.parkedDistance if stage is not None else 0.0,
            "turretClearanceUm": config["turretClearanceUm"],
            "firmware": {"wanted": config["firmwareLimits"],
                         **(self._guardLink.state() if self._guardLink is not None else {"supported": None})},
        }

    @APIExport(runOnUIThread=False, requestType="POST")
    def setObjectiveGuardEnabled(self, enabled: bool) -> dict:
        """Switch the lens protection on or off (kept in the setup). Refused (409) while
        something it needs is not set: a lens' working distance or focus, the Z direction."""
        self._needGuard()
        if enabled:
            problem = self._guardProblem()
            if problem:
                raise HTTPException(409, {"reason": problem["code"], "message": problem["message"]})
        self._guard.configure({**self._guard.toConfig(), "enabled": bool(enabled)})
        self._logger.info(f"Lens protection {'on' if enabled else 'off'}")
        self._guardChanged()
        return self.getObjectiveGuard()

    @APIExport(runOnUIThread=False, requestType="POST")
    def setObjectiveGuardSettings(self, request: ObjectiveGuardSettings) -> dict:
        """Change the protection's settings for the stand: the lens beside the beam, the
        clearance for the turret, the Z direction, the sample holder, limits on the board."""
        self._needGuard()
        config = self._guard.toConfig()
        for key in ("parkedLens", "turretClearanceUm", "firmwareLimits"):
            value = getattr(request, key)
            if value is not None:
                config[key] = value
        if request.holder is not None:
            changes = request.holder.model_dump(exclude_none=True)
            if "openings" in changes:
                ox, oy, _ = self._guardOffsets()
                changes["openings"] = [self._opening(o, ox, oy) for o in changes["openings"]]
            config["holder"].update(changes)
        if request.zTowardSample is not None:
            self._storeZDirection(request.zTowardSample)
        self._guard.configure(config)
        self._guardChanged()
        return self.getObjectiveGuard()

    @staticmethod
    def _opening(o, ox, oy):
        if len(o) != 4:
            raise HTTPException(422, "an opening is [x0, y0, x1, y1]")
        x0, x1, y0, y1 = min(o[0], o[2]) + ox, max(o[0], o[2]) + ox, min(o[1], o[3]) + oy, max(o[1], o[3]) + oy
        return [x0, y0, x1, y1]

    def _storeZDirection(self, direction: str):
        stage = self._guardStage
        stage.setFocusGuard(towardSign=1 if direction == "positive" else -1)
        info = self._setupInfo.positioners.get(stage.name)
        if info is not None:
            info.managerProperties["zTowardSample"] = direction
            options, _ = configfiletools.loadOptions()
            configfiletools.saveSetupInfo(options, self._setupInfo)

    @APIExport(runOnUIThread=False, requestType="POST")
    def addObjectiveGuardPoint(self, request: SurfacePointRequest) -> dict:
        """The sample is in focus here, with the lens in the beam: the limits follow its
        surface from now on. One or two points give its height, three or more its tilt. Use the
        low magnification: it is in focus far away from the glass."""
        self._needGuard()
        stage, slot = self._guardStage, self._guardStage.guardSlot()
        if slot is None:
            raise HTTPException(409, "Which objective is in the beam is not known: switch to one first.")
        if stage._zLost():
            raise HTTPException(409, "Z was not homed since the motor board started: home it first.")
        focus = self._zPositions[slot] if slot < len(self._zPositions) else None
        if not focus:
            raise HTTPException(409, f"No focus is stored for {self._objectiveNames[slot]}.")
        position = stage.getPosition()
        dz = float(position["Z"]) - float(focus)
        if abs(dz) > MAX_SURFACE_UM:
            raise HTTPException(409, f"This is {abs(dz) / 1000:.1f} mm from the stored focus of "
                                     f"{self._objectiveNames[slot]}: store its focus again instead.")
        ox, oy, _ = self._guardOffsets()
        x, y = float(position["X"]) + ox, float(position["Y"]) + oy
        config = self._guard.toConfig()
        points = [p for p in config["surface"] if max(abs(p["x"] - x), abs(p["y"] - y)) > SAME_PLACE_UM]
        points.append({"x": x, "y": y, "dz": dz, "slot": slot})
        self._guard.configure({**config, "surface": points, "glassUm": request.glassUm})
        self._logger.info(f"Sample surface: point {len(points)} at X {x:.0f}, Y {y:.0f} lies {dz:+.0f} µm from the "
                          f"stored focus (slot {slot}, glass {request.glassUm} µm)")
        self._guardChanged(save=False)
        return self.getObjectiveGuard()

    @APIExport(runOnUIThread=False, requestType="POST")
    def clearObjectiveGuardSurface(self) -> dict:
        """Another sample is in place: forget the measured surface, the stored foci count."""
        self._needGuard()
        self._clearSurface()
        self._guardChanged(save=False)
        return self.getObjectiveGuard()

    @APIExport(runOnUIThread=False, requestType="POST")
    def teachHolderEdge(self, edge: str) -> dict:
        """The optical axis is at an edge of the holder's window now: ``edge`` xMin, xMax, yMin
        or yMax sets that side, "centre" puts a window of the set size around this place."""
        self._needGuard()
        position = self._guardStage.getPosition()
        ox, oy, _ = self._guardOffsets()
        x, y = float(position["X"]) + ox, float(position["Y"]) + oy
        config = self._guard.toConfig()
        holder = config["holder"]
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
        holder.update(openings=[window, *holder["openings"][1:]],
                      windowMm=[round((window[2] - window[0]) / 1000, 2), round((window[3] - window[1]) / 1000, 2)])
        self._guard.configure(config)
        self._guardChanged()
        return self.getObjectiveGuard()

    @APIExport(runOnUIThread=False)
    def getObjectiveGuardMap(self, slot: Optional[int] = None, nx: int = 60, ny: int = 40) -> dict:
        """The allowed volume from above: the highest Z (user µm) over the travel range, for the
        lens in ``slot`` (default: the one in the beam), as {x, y, z[iy][ix], clearZ}."""
        self._needGuard()
        if self._guardProblem():
            return {"x": [], "y": [], "z": []}
        stage, guard = self._guardStage, self._guardStage.guardState()
        ox, oy, oz = self._guardOffsets()
        area = guard.travel
        if area is None:
            opening = next(iter(guard.config["holder"]["openings"]), None)
            x0, y0, x1, y1 = opening or stage.guardRect()
            area = (x0 - 15000, y0 - 15000, x1 + 15000, y1 + 15000)
        slot = stage.guardSlot() if slot is None else slot
        found = guard.limitMap(area, min(nx, 120), min(ny, 120), slot, stage.parkedDistance)
        clear = guard.clearZ(area, stage.parkedDistance)
        return {"x": [v - ox for v in found["x"]], "y": [v - oy for v in found["y"]],
                "z": [[None if v is None else round(v - oz, 1) for v in row] for row in found["z"]],
                "slot": slot, "clearZ": None if clear is None else clear.z - oz}

    @APIExport(runOnUIThread=False, requestType="POST")
    def setHolderModel(self, request: HolderModelRequest) -> dict:
        """Take the holder's underside from a 3D model (STL in mm) instead of a rectangular
        window. Drive the optical axis to the middle of the holder first: that is where the
        model is put."""
        self._needGuard()
        position = self._guardStage.getPosition()
        ox, oy, _ = self._guardOffsets()
        try:
            data = base64.b64decode(request.stlBase64.split(",")[-1], validate=True)
            holderMap = HolderMap.fromStl(data, (float(position["X"]) + ox, float(position["Y"]) + oy),
                                          request.rimDepthUm, request.stepMm, request.mirrorX, request.mirrorY,
                                          request.flipZ)
        except ValueError as e:
            raise HTTPException(422, f"The model could not be used: {e}")
        os.makedirs(os.path.dirname(self._holderMapPath()), exist_ok=True)
        holderMap.save(self._holderMapPath())
        self._guard.map = holderMap
        config = self._guard.toConfig()
        config["holder"].update(rimDepthUm=request.rimDepthUm, model=True)
        self._guard.configure(config)
        self._guardChanged()
        return self.getObjectiveGuard()

    @APIExport(runOnUIThread=False, requestType="POST")
    def clearHolderModel(self) -> dict:
        """Back to the rectangular window."""
        self._needGuard()
        self._guard.map = None
        config = self._guard.toConfig()
        config["holder"].pop("model", None)
        self._guard.configure(config)
        if os.path.exists(self._holderMapPath()):
            os.remove(self._holderMapPath())
        self._guardChanged()
        return self.getObjectiveGuard()

    def _holderMapPath(self) -> str:
        return os.path.join(dirtools.UserFileDirs.Root, "objective_guard", "holder.npz")

    def _loadHolderMap(self):
        if not self._guard.config["holder"].get("model"):
            return
        try:
            self._guard.map = HolderMap.load(self._holderMapPath())
        except Exception as e:
            self._logger.warning(f"The holder's height map could not be read, the window counts: {e}")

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


__all__ = ["ObjectiveGuardApiMixin", "GUARD_DEFAULTS"]

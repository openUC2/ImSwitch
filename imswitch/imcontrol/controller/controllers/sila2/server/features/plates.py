"""PlateController and TeachingService (labware of the openUC2 software, D5)."""
from ...io.errors import NotAvailable
from ..binding import FeatureImpl, command, from_epoch, prop, validator
from . import safety
from .channels import not_while_acquiring


def placement_out(summary: dict) -> dict:
    return {**summary, "TaughtAt": from_epoch(summary["TaughtAt"])}


class PlateControllerImpl(FeatureImpl):
    IDENTIFIER = "PlateController"
    LOCKED = ("MoveToWell",)

    @property
    def plates(self):
        return self.ctx.plates

    def _known(self, command, labware, wells):
        if labware not in self.plates.names():
            raise self.invalid(command, "Labware", f"No labware {labware!r}.")
        bad = self.plates.check_wells(labware, wells)
        if bad:
            raise self.invalid(command, "Wells" if command == "GetWellPositions" else "Well",
                               f"{labware} has no well {', '.join(bad)}.")

    @validator("GetWellPositions")
    def _check_get(self, p):
        self._known("GetWellPositions", p["Labware"], p["Wells"])

    @validator("MoveToWell")
    def _check_move(self, p):
        self._known("MoveToWell", p["Labware"], [p["Well"]])
        hx, hy = self.plates.well_half_size(p["Labware"], p["Well"])
        if abs(p["OffsetX"]) > hx or abs(p["OffsetY"]) > hy:
            raise self.invalid("MoveToWell", "OffsetX", "The target leaves the well.")
        safety.require_homed(self.ctx)
        safety.require_limits(self.ctx, "XY")
        (_, x, y), = self.plates.well_positions(p["Labware"], [p["Well"]])
        safety.check_xy(self.ctx, x + p["OffsetX"], y + p["OffsetY"])

    @command("GetWellPositions")
    async def get_wells(self, p):
        found = await self.io(self.plates.well_positions, p["Labware"], p["Wells"])
        return {"Positions": [{"Well": w, "X": round(x, 3), "Y": round(y, 3)}
                              for w, x, y in found]}

    @command("MoveToWell", motion=True)
    async def move_to_well(self, p, run):
        (_, x, y), = await self.io(self.plates.well_positions, p["Labware"], [p["Well"]])
        run.update(0.0)
        pos = await self.io(self.micro.stage.move_xy, x + p["OffsetX"], y + p["OffsetY"],
                            p["RetractFocus"])
        return {"Position": safety.round_position(pos)}

    @prop("Labware")
    def labware(self):
        out = []
        for name in self.plates.names():
            try:
                out.append(self.plates.info(name))
            except Exception:
                continue
        return out

    @prop("PlatePlacements", period=1.0)
    def placements(self):
        out = []
        for name in self.plates.names():
            try:
                s = self.plates.summary(name)
            except Exception:
                s = None
            if s:
                out.append(placement_out(s))
        return out


class TeachingServiceImpl(FeatureImpl):
    IDENTIFIER = "TeachingService"
    LOCKED = ("TeachLoadingPosition", "TeachPlatePlacement", "TeachPlateFocus",
              "TeachObjectiveFocus", "ResetPlatePlacement")

    @property
    def plates(self):
        return self.ctx.plates

    def _idle(self, p=None):
        not_while_acquiring(self.ctx)

    @validator("TeachLoadingPosition")
    def _check_loading(self, p):
        safety.require_homed(self.ctx)
        self._idle()

    @validator("TeachObjectiveFocus")
    def _check_objective(self, p):
        self._idle()

    @validator("ResetPlatePlacement")
    def _check_reset(self, p):
        self._idle()

    @validator("TeachPlatePlacement")
    def _check_points(self, p):
        bad = self.plates.check_wells(p["Labware"], [pt["Well"] for pt in p["Points"]])
        if bad:
            raise self.invalid("TeachPlatePlacement", "Points", f"Unknown wells {bad}.")
        self._idle()

    @validator("TeachPlateFocus")
    def _check_focus(self, p):
        self._idle()
        self.plates.placement(p["Labware"])
        if self.micro.objective.current() is None:
            raise NotAvailable("No objective in the beam.")

    @command("TeachLoadingPosition")
    async def teach_loading(self, p):
        positioner = self.ctx.master.getController("Positioner")
        await self.io(positioner.setSampleLoadingPosition, useCurrent=True)
        return {"LoadingPosition": safety.round_position(
            await self.io(self.micro.stage.loading_position))}

    @command("TeachPlatePlacement")
    async def teach_placement(self, p):
        points = {pt["Well"]: (pt["X"], pt["Y"]) for pt in p["Points"]}
        await self.io(self.plates.teach, p["Labware"], points)
        return {"Placement": placement_out(await self.io(self.plates.summary, p["Labware"]))}

    @command("TeachPlateFocus")
    async def teach_plate_focus(self, p):
        z = (await self.io(self.micro.stage.position))["Z"]
        slot = self.micro.objective.current() + 1
        await self.io(self.plates.teach_focus, p["Labware"], slot, z)
        return {"Placement": placement_out(await self.io(self.plates.summary, p["Labware"]))}

    @command("TeachObjectiveFocus")
    async def teach_objective_focus(self, p):
        uid = (self.ctx.handover.labware or {}).get("LabwareUniqueId", "")
        z = await self.io(self.micro.objective.teach_focus, uid)
        return {"Z": round(float(z), 3)}

    @command("ResetPlatePlacement")
    async def reset(self, p):
        await self.io(self.plates.reset, p["Labware"])
        return {}

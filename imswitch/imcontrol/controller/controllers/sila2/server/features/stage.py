"""StageController: device frame, startup travel bounds, Z safety, one Position publisher.

Every move is observable with the motion reservation (review M5: moves were unobservable and
could run in parallel); Stop is unobservable, idempotent and never refused.
"""
from ...io.errors import Busy, NotAvailable
from ..binding import FeatureImpl, command, prop, validator
from . import safety

MOVES = ("MoveTo", "MoveBy", "MoveFocusTo", "MoveFocusBy", "RetractFocus", "Home")


class StageControllerImpl(FeatureImpl):
    IDENTIFIER = "StageController"
    LOCKED = MOVES

    # -- validators ---------------------------------------------------------------------------
    @validator("MoveTo")
    def _check_move_to(self, p):
        safety.require_homed(self.ctx)
        safety.require_limits(self.ctx, "XY")
        safety.check_xy(self.ctx, p["X"], p["Y"])

    @validator("MoveBy")
    def _check_move_by(self, p):
        safety.require_homed(self.ctx)
        safety.require_limits(self.ctx, "XY")
        pos = self.micro.stage.position()
        safety.check_xy(self.ctx, pos["X"] + p["X"], pos["Y"] + p["Y"])

    @validator("MoveFocusTo")
    def _check_focus_to(self, p):
        safety.require_homed(self.ctx)
        safety.require_limits(self.ctx, "Z")
        safety.check_z(self.ctx, p["Z"])

    @validator("MoveFocusBy")
    def _check_focus_by(self, p):
        safety.require_homed(self.ctx)
        safety.require_limits(self.ctx, "Z")
        z = self.micro.stage.position()["Z"]
        safety.check_z(self.ctx, z + p["Z"], z)

    @validator("Home")
    def _check_home(self, p):
        self._only_in_recovery()

    @validator("RetractFocus")
    def _check_retract(self, p):
        self._only_in_recovery()

    def _only_in_recovery(self):
        """During an open hand-over a robot may reach into the stage: nothing moves. During
        recovery, Home and RetractFocus are the way out."""
        h = self.ctx.handover
        if h.open and h.state != "recovery required":
            raise Busy(self.ctx.handover_message())

    # -- commands -----------------------------------------------------------------------------
    @command("MoveTo", motion=True)
    async def move_to(self, p, run):
        run.update(0.0)
        pos = await self.io(self.micro.stage.move_xy, p["X"], p["Y"], p["RetractFocus"])
        return {"Position": safety.round_position(pos)}

    @command("MoveBy", motion=True)
    async def move_by(self, p, run):
        pos = await self.io(self.micro.stage.position)
        if p["X"] == 0 and p["Y"] == 0:
            return {"Position": safety.round_position(pos)}
        run.update(0.0)
        pos = await self.io(self.micro.stage.move_xy, pos["X"] + p["X"], pos["Y"] + p["Y"])
        return {"Position": safety.round_position(pos)}

    @command("MoveFocusTo", motion=True)
    async def move_focus_to(self, p, run):
        run.update(0.0)
        return {"Position": safety.round_position(await self.io(self.micro.stage.move_z,
                                                                p["Z"]))}

    @command("MoveFocusBy", motion=True)
    async def move_focus_by(self, p, run):
        z = (await self.io(self.micro.stage.position))["Z"]
        run.update(0.0)
        return {"Position": safety.round_position(await self.io(self.micro.stage.move_z,
                                                                z + p["Z"]))}

    @command("RetractFocus", motion=True, check_busy=False, handover_ok=True)
    async def retract(self, p, run):
        run.update(0.0)
        return {"Position": safety.round_position(await self.io(self.micro.stage.retract))}

    @command("Home", motion=True, handover_ok=True)
    async def home(self, p, run):
        run.update(0.0)
        pos = await self.io(self.micro.stage.home, list(p["Axes"]))
        if self.ctx.handover.state == "recovery required" and {"X", "Y"} <= set(p["Axes"]):
            self.ctx.handover.set("idle")
        return {"Position": safety.round_position(pos)}

    @command("Stop")
    async def stop(self, p):
        was_moving = await self.io(self.micro.stage.stop_axes)
        return {"WasMoving": bool(was_moving)}

    # -- properties ---------------------------------------------------------------------------
    @prop("Position", period=0.1)
    def position(self):
        return safety.round_position(self.micro.stage.position())

    @prop("StageOffset", period=1.0)
    def offset(self):
        o = self.micro.stage.offset()
        return {ax: round(o[ax], 3) for ax in ("X", "Y", "Z")}

    @prop("TravelLimits", period=1.0)
    def travel_limits(self):
        limits = self.micro.stage.travel_limits()
        return [{"Axis": ax, "Minimum": lo, "Maximum": hi} for ax, (lo, hi) in limits.items()]

    @prop("ZTowardSample")
    def z_toward_sample(self):
        return self.policy.z_toward_sample

    @prop("FocusCeiling")
    def focus_ceiling(self):
        limit = self.micro.stage.z_limit()
        return [] if limit is None else [round(limit, 3)]

    @prop("FocusMargin")
    def focus_margin(self):
        return float(self.policy.focus_margin)

    @prop("ReferenceFocus", period=1.0)
    def reference_focus(self):
        ref = safety.reference_focus(self.ctx)
        return [] if ref is None else [round(ref, 3)]

    @prop("SafeFocusPosition")
    def safe_focus(self):
        try:
            return float(self.micro.stage.safe_z())
        except NotAvailable:
            return 0.0

    @prop("MaximumRelativeZ")
    def max_relative_z(self):
        return float(self.policy.max_relative_z)

    @prop("HomingState", period=0.5)
    def homing_state(self):
        stage = self.micro.stage
        if stage.homing:
            return "homing"
        if stage.homing_failed:
            return "failed"
        return "homed" if stage.is_homed() else "not homed"

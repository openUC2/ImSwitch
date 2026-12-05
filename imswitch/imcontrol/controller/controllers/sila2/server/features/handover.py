"""Plate hand-over: the standard LabwareTransferSiteController v1 (unchanged) and the
HandoverController with its state, recovery and typed last error (DP17; review M2, M3).

PrepareForInput / PrepareForOutput refuse while an acquisition or a job runs, release the
focus lock, stop live view and scans, switch all light off, move Z away from the sample, then
XY, then Z to the loading position. From then until LabwareDelivered / LabwareRemoved nothing
moves or lights up: SiLA commands get HandoverInProgress, HTTP and the UI 423.
"""
import time

from ...io import handover_state as hs
from ...io.errors import Busy, SilaIOError
from ..binding import FeatureImpl, command, from_epoch, prop, validator


def _labware_out(lab):
    if not lab:
        return []
    return [{"LabwareType": lab["LabwareType"][:256],
             "LabwareUniqueId": lab["LabwareUniqueId"][:256],
             "LoadName": list(lab.get("LoadName") or [])[:1],
             "DeliveredAt": from_epoch(lab.get("DeliveredAt") or time.time())}]


class _SequenceError(SilaIOError):
    code = "InvalidCommandSequence"

    def __init__(self, reason: str, message: str):
        super().__init__(f"{reason}: {message}")
        self.reason = reason


class LabwareTransferSiteControllerImpl(FeatureImpl):
    IDENTIFIER = "LabwareTransferSiteController"
    LOCKED = ("PrepareForInput", "PrepareForOutput", "LabwareDelivered", "LabwareRemoved")

    @property
    def _name(self) -> str:
        return getattr(self.ctx, "handover_position_name", "Stage") or "Stage"

    def _check_position(self, command, hp) -> None:
        if hp["Position"] != self._name:
            raise self.invalid(command, "HandoverPosition",
                               f"Unknown handover position {hp['Position']!r}; this microscope "
                               f"has {self._name!r}.")
        if int(hp["SubPosition"]) != 1:
            raise self.invalid(command, "HandoverPosition", "The position has one sub-position, 1.")

    def _refuse(self, step: str, reason: str, message: str):
        self.ctx.handover.fail(step, reason, message)
        return _SequenceError(reason, message)

    def _prepare_checks(self, command, step, p, need_labware):
        self._check_position(command, p["HandoverPosition"])
        if "InternalPosition" in p and int(p["InternalPosition"]) != 1:
            raise self.invalid(command, "InternalPosition", "The microscope has one position, 1.")
        h = self.ctx.handover
        if h.state != hs.IDLE:
            raise self._refuse(step, "sequence error", f"The hand-over is {h.state}.")
        if need_labware is True and not h.labware:
            raise self._refuse(step, "no labware on stage", "No labware is on the stage.")
        if need_labware is False and h.labware:
            raise self._refuse(step, "stage occupied", "Labware is still on the stage "
                                                       f"({h.labware['LabwareUniqueId']}).")
        if not self.micro.stage.loading_position_taught():
            raise self._refuse(step, "loading position not taught",
                               "Teach it with TeachingService.TeachLoadingPosition.")
        from ...io import activity
        reasons = activity.busy_codes(self.ctx.master)
        if reasons or self.ctx.motion.holder():
            msg = ", ".join(r["Message"] for r in reasons) or self.ctx.motion.holder()
            raise self._refuse(step, "instrument busy", msg)

    @validator("PrepareForInput")
    def _v_input(self, p):
        self._prepare_checks("PrepareForInput", "prepare for input", p, False)

    @validator("PrepareForOutput")
    def _v_output(self, p):
        self._prepare_checks("PrepareForOutput", "prepare for output", p, True)

    def _quiet(self) -> None:
        """Focus lock, live view and scans off, all light off (the robot reaches in)."""
        from ...io import activity
        master = self.ctx.master
        for controller, method in (("FocusLock", "unlockFocus"), ("LiveView", "stopLiveView"),
                                   ("StageMap", "stopStageMap"), ("StageMap", "stopPrescan")):
            try:
                activity._call(master, controller, method)
            except Exception:
                pass
        activity._fluidics(master, "pumpsManager", "pumps")
        activity._fluidics(master, "valvesManager", "valves")
        failed = [r for r in self.micro.light.all_off() if not r["Off"]]
        if failed:
            raise Busy(f"Light did not switch off: {failed[0]['Source']}")

    async def _prepare(self, run, step, preparing, ready, pending):
        h = self.ctx.handover
        h.set(preparing, pending=pending)
        try:
            run.update(0.1)
            await self.io(self._quiet)
            run.update(0.3)
            await self.io(self.micro.stage.move_to_loading)
        except SilaIOError as e:
            h.set(hs.RECOVERY)
            raise self._refuse(step, "motion failed", str(e)) from None
        except BaseException:
            h.set(hs.RECOVERY)
            raise
        h.set(ready)
        return {}

    @command("PrepareForInput", motion=True, handover_ok=True)
    async def prepare_for_input(self, p, run):
        load = p["LabwareType"] if p["LabwareType"] in self.ctx.plates.names() else None
        pending = {"LabwareType": p["LabwareType"], "LabwareUniqueId": p["LabwareUniqueID"],
                   "LoadName": [load] if load else []}
        return await self._prepare(run, "prepare for input", hs.PREP_IN, hs.READY_IN, pending)

    @command("PrepareForOutput", motion=True, handover_ok=True)
    async def prepare_for_output(self, p, run):
        return await self._prepare(run, "prepare for output", hs.PREP_OUT, hs.READY_OUT, None)

    @command("LabwareDelivered", handover_ok=True)
    async def delivered(self, p, run):
        self._check_position("LabwareDelivered", p["HandoverPosition"])
        h = self.ctx.handover
        if h.state != hs.READY_IN:
            raise self._refuse("labware delivered", "sequence error",
                               f"PrepareForInput did not complete (state {h.state}).")
        h.set(hs.IDLE, labware={**(h.pending or {}), "DeliveredAt": time.time()}, pending=None)
        return {}

    @command("LabwareRemoved", handover_ok=True)
    async def removed(self, p, run):
        self._check_position("LabwareRemoved", p["HandoverPosition"])
        h = self.ctx.handover
        if h.state != hs.READY_OUT:
            raise self._refuse("labware removed", "sequence error",
                               f"PrepareForOutput did not complete (state {h.state}).")
        h.set(hs.IDLE, labware=None)
        return {}

    @prop("AvailableHandoverPositions")
    def positions(self):
        return [{"Position": self._name, "SubPosition": 1}]

    @prop("NumberOfInternalPositions")
    def internal(self):
        return 1


class HandoverControllerImpl(FeatureImpl):
    IDENTIFIER = "HandoverController"
    LOCKED = ("ResetHandover",)

    @validator("ResetHandover")
    def _check(self, p):
        if self.ctx.motion.holder():
            raise Busy(f"Refused: the SiLA command {self.ctx.motion.holder()} runs.")

    @command("ResetHandover")
    async def reset(self, p):
        lab = None
        if p["PlatePresent"]:
            load = p["LabwareType"] if p["LabwareType"] in self.ctx.plates.names() else None
            lab = {"LabwareType": p["LabwareType"], "LabwareUniqueId": p["LabwareUniqueId"],
                   "LoadName": [load] if load else [], "DeliveredAt": time.time()}
        if not self.ctx.handover.compare_and_set(p["ExpectedState"], hs.RECOVERY, lab):
            raise self.error("StateChanged", f"The hand-over is {self.ctx.handover.state}, "
                                             f"not {p['ExpectedState']}.")
        return {}

    @prop("HandoverState", period=0.3)
    def state(self):
        return self.ctx.handover.state

    @prop("LabwareOnStage", period=0.5)
    def labware(self):
        return _labware_out(self.ctx.handover.labware)

    @prop("LoadingPosition", period=1.0)
    def loading(self):
        stage = self.micro.stage
        if not stage.loading_position_taught():
            return []
        return [{ax: round(v, 3) for ax, v in stage.loading_position().items()}]

    @prop("LastHandoverError", period=0.5)
    def last_error(self):
        e = self.ctx.handover.last_error
        return [] if e is None else [{**e, "OccurredAt": from_epoch(e["OccurredAt"])}]

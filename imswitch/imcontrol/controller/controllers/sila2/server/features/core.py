"""DeviceInformationProvider, InstrumentController, SimulationController, CancelController."""
import asyncio

from ...io import activity
from ..binding import FeatureImpl, command, from_epoch, prop


def _setup_name(master, setup_info) -> str:
    try:
        from imswitch.imcommon.model import dirtools  # noqa: F401
        from imswitch.imcontrol.model import configfiletools
        options, _ = configfiletools.loadOptions()
        return str(options.setupFileName or "")[:256]
    except Exception:
        return ""


class DeviceInformationProviderImpl(FeatureImpl):
    IDENTIFIER = "DeviceInformationProvider"

    @prop("ImSwitchVersion")
    def version(self):
        import imswitch
        return str(getattr(imswitch, "__version__", "unknown"))[:256]

    @prop("SetupName")
    def setup_name(self):
        return _setup_name(self.ctx.master, self.ctx.setup_info)

    @prop("MicroscopeStand")
    def stand(self):
        c = self.ctx.master.getController("UC2Config")
        try:
            name = c.getMicroscopeStandName() if c is not None else ""
            if isinstance(name, dict):
                name = name.get("name") or name.get("microscopeStand") or ""
            return str(name or "")[:256]
        except Exception:
            return ""

    @prop("FirmwareVersion")
    def firmware(self):
        c = self.ctx.master.getController("UC2Config")
        try:
            info = c.getFirmwareInfo() if c is not None else None
        except Exception:
            info = None
        if isinstance(info, dict):
            version = info.get("version") or info.get("firmwareVersion") or info.get("fw")
            return [str(version)[:256]] if version else []
        return [str(info)[:256]] if info else []


class InstrumentControllerImpl(FeatureImpl):
    IDENTIFIER = "InstrumentController"

    @command("StopAll")
    async def stop_all(self, p):
        self.ctx.stopping += 1
        try:
            report = await self.io(activity.stop_all, self.ctx.master, self._stop_sila,
                                   self.micro.stage, self.micro.light)
        finally:
            self.ctx.stopping -= 1
        return {"Report": report}

    def _stop_sila(self) -> bool:
        engine = self.ctx.engine
        ran = bool(self.ctx.motion.holder())
        if engine is not None:
            ran = engine.stop() or ran
        self.micro.stage.stop_event.set()
        return ran

    @prop("State", period=0.25)
    def state(self):
        return self.ctx.state()

    @prop("BusyReasons", period=0.5)
    def busy_reasons(self):
        return self.ctx.busy_reasons()

    @prop("ReadinessIssues", period=1.0)
    def readiness_issues(self):
        return self.ctx.readiness_issues()

    @prop("ConstraintRevision", period=0.5)
    def constraint_revision(self):
        return self.ctx.constraint_revision

    @prop("LockRemainingTime", period=1.0)
    def lock_remaining(self):
        remaining = self.ctx.lock.remaining()
        return [] if remaining is None else [round(remaining, 1)]

    @prop("SessionId")
    def session_id(self):
        return self.ctx.session_id

    @prop("LastError", period=0.5)
    def last_error(self):
        e = self.ctx.last_error
        if e is None:
            return []
        return [{**e, "OccurredAt": from_epoch(e["OccurredAt"])}]


def all_virtual(master) -> bool:
    """True when every camera, stage and light source of the setup is simulated."""
    groups = ("detectorsManager", "positionersManager", "lasersManager")
    for group in groups:
        manager = getattr(master, group, None)
        if manager is None:
            continue
        for name in manager.getAllDeviceNames():
            cls = type(manager[name]).__name__.lower()
            if "virtual" not in cls and "mock" not in cls and "simul" not in cls:
                return False
    return True


class SimulationControllerImpl(FeatureImpl):
    """Standard SimulationController v1: the mode is fixed by the loaded setup; a call for the
    current mode succeeds, a call for the other one fails and names the setup (DP1)."""
    IDENTIFIER = "SimulationController"

    def _virtual(self) -> bool:
        return all_virtual(self.ctx.master)

    @command("StartSimulationMode")
    async def start_simulation(self, p):
        if not self._virtual():
            raise self.error("StartSimulationModeFailed",
                             f"The setup {_setup_name(self.ctx.master, None)!r} drives real "
                             "hardware; load a virtual setup to simulate.")
        return {}

    @command("StartRealMode")
    async def start_real(self, p):
        if self._virtual():
            raise self.error("StartRealModeFailed",
                             f"The setup {_setup_name(self.ctx.master, None)!r} is virtual; "
                             "load the setup of the real instrument.")
        return {}

    @prop("SimulationMode")
    def simulation_mode(self):
        return self._virtual()


class CancelControllerImpl(FeatureImpl):
    """Standard CancelController v1. A cancel of an observable command runs that command's
    cleanup (axes stop, light off) before it ends; State is "stopping" meanwhile (DP8)."""
    IDENTIFIER = "CancelController"

    @command("CancelCommand")
    async def cancel(self, p):
        uuid = p["CommandExecutionUUID"]
        execution = self.feature.context.find_command_execution(uuid)
        if execution is None:
            raise self.error("InvalidCommandExecutionUUID", f"No execution {uuid}.")
        if execution.done:
            raise self.error("OperationNotSupported", "The execution has already ended.")
        execution.cancel()
        await asyncio.sleep(0)
        return {}

    @command("CancelAll")
    async def cancel_all(self, p):
        for execution in list(self.feature.context.command_executions.values()):
            if not execution.done:
                execution.cancel()
        await asyncio.sleep(0)
        return {}

"""SiLA 2 server of ImSwitch: the microscope as a device in a lab-automation workcell.

Enabled by "SiLa2" in availableWidgets plus a "sila2" block in the setup JSON. The interface
is the contract in ``sila2/fdl/`` (13 com.openuc2 features and 4 SiLA standard features,
UniteLabs hand-over 2026-12-03), served unchanged by ``sila2/server`` with ImSwitch handlers
from ``sila2/io``. ``imswitch/sila_check.py`` (``imswitch-sila-check``) exercises a running
server. While a SiLA client holds the lock or a plate hand-over is open,
``model/workcell_lock.py`` keeps the HTTP API (the UI) from moving, lighting or starting
anything (423), and busy.py refuses other starters.
"""
import threading

from ..basecontrollers import ImConWidgetController
from imswitch.imcommon.model import initLogger, APIExport, dirtools
from imswitch.imcontrol.model import workcell_lock

try:
    from .sila2.io.config import ConfigError, load_policy
    from .sila2.server.app import build_features, refresh_travel_constraints
    from .sila2.server.binaries import janitor as binary_janitor
    from .sila2.server.context import ServerContext
    HAS_CDK = True
except ImportError:
    HAS_CDK = False


def _stage(master):
    manager = getattr(master, "positionersManager", None)
    names = manager.getAllDeviceNames() if manager is not None else []
    return manager[names[0]] if names else None


def _stage_properties(stage) -> dict:
    info = getattr(stage, "_positionerInfo", None) or getattr(stage, "positionerInfo", None)
    return dict(getattr(info, "managerProperties", {}) or {})


def _virtual(stage) -> bool:
    name = type(stage).__name__.lower() if stage is not None else "virtual"
    return "virtual" in name or "mock" in name


class SiLa2Controller(ImConWidgetController):
    """Builds the SiLA 2 features from the contract and starts the server."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._logger = initLogger(self)
        self._ctx = None
        manager = getattr(self._master, "sila2Manager", None)
        if not HAS_CDK or manager is None or not manager.is_enabled():
            self._logger.info("SiLA2 disabled (unitelabs-cdk missing or sila2 not enabled).")
            return
        stage = _stage(self._master)
        try:
            policy = load_policy(manager.info, _stage_properties(stage), _virtual(stage))
        except ConfigError as e:
            manager.set_error(f"Invalid setup: {e}")
            self._logger.error(f"SiLA2 server not started: {e}")
            return
        if stage is not None and policy.guard_overridden:   # sila2 overrides the calibration;
            stage.setFocusGuard(policy.focus_ceiling_z, policy.toward_sign)  # every interface
        self._ctx = ctx = ServerContext(
            self._master, policy, self._setupInfo, config_dir=dirtools.UserFileDirs.Config,
            data_dir=dirtools.UserFileDirs.getValidatedDataPath(), logger=self._logger)
        ctx.handover_position_name = manager.info.handoverPositionName
        for feature in build_features(ctx).values():
            manager.register_feature(feature)
        manager.on_ready = self._on_ready
        manager.housekeeping = self._housekeeping
        workcell_lock.set_lock_state(self._lock_holder)
        workcell_lock.set_handover_state(self._handover_name)
        self._commChannel.sigTravelLimitsChanged.connect(self._onTravelLimitsChanged)
        manager.start_server()

    # -- server hooks ---------------------------------------------------------------------------
    def _on_ready(self, connector) -> None:
        self._ctx.sila_server = connector.sila_server

    def _housekeeping(self) -> None:
        ctx = self._ctx
        binary_janitor(getattr(ctx, "sila_server", None))
        if getattr(ctx, "prepared", None) is not None:
            ctx.prepared.janitor()
        if ctx.runs is not None:
            ctx.runs.janitor()

    def _onTravelLimitsChanged(self, change: dict) -> None:
        """A travel calibration or a new focus guard: the validators use the new values at
        once, the constraints are replaced once no SiLA command moves (DP3)."""
        if self._ctx is not None:
            self._ctx.policy.sync_guard(_stage(self._master))
            threading.Thread(target=refresh_travel_constraints, args=(self._ctx,),
                             daemon=True, name="SiLA2ConstraintRefresh").start()

    def _lock_holder(self) -> str:
        return "SiLA client lock" if self._ctx is not None and self._ctx.lock.locked else ""

    def _handover_name(self) -> str:
        return self._ctx.handover.state if self._ctx is not None and \
            self._ctx.handover.open else ""

    def closeEvent(self):
        workcell_lock.set_lock_state(None)
        workcell_lock.set_handover_state(None)
        manager = getattr(self._master, "sila2Manager", None)
        if self._ctx is not None:
            self._ctx.stop_pollers()
        if manager is not None:
            manager.shutdown()

    # -- busy.py --------------------------------------------------------------------------------
    def isWorkcellLocked(self) -> bool:
        """True while a SiLA client holds the lock (False for calls made on its behalf)."""
        return bool(workcell_lock.holder())

    def isHandoverOpen(self) -> bool:
        """True while a plate hand-over is open or needs recovery."""
        return bool(workcell_lock.handover())

    # -- HTTP -----------------------------------------------------------------------------------
    @APIExport(requestType="GET")
    def getSiLA2Status(self) -> dict:
        """SiLA 2 server state: enabled, running, last error, configuration (name, UUID, host,
        port, tls, discovery, cloud endpoint), each cloud connection ({name, target,
        connected}), whether a client holds the lock, the instrument state, the hand-over
        state and the labware on the stage, the session id and the constraint revision."""
        manager = getattr(self._master, "sila2Manager", None)
        if manager is None:
            return {"enabled": False, "running": False}
        out = {"enabled": manager.is_enabled(), "running": manager.is_running(),
               "error": manager.last_error(), "config": manager.get_config(),
               "cloud": manager.cloud_status(), "locked": bool(self._lock_holder())}
        ctx = self._ctx
        if ctx is not None:
            lab = ctx.handover.labware or {}
            out.update({"state": ctx.state(), "handover": ctx.handover.state,
                        "labwareOnStage": [lab.get("LabwareType", ""),
                                           lab.get("LabwareUniqueId", "")],
                        "sessionId": ctx.session_id,
                        "constraintRevision": ctx.constraint_revision,
                        "calibratedPlates": self._calibratedPlates()})
        return out

    def _calibratedPlates(self) -> list:
        experiment = self._master.getController("Experiment") if hasattr(
            self._master, "getController") else None
        return experiment.calibratedPlates() if experiment is not None else []

    @APIExport(requestType="POST")
    def releaseWorkcellLock(self) -> dict:
        """Free the microscope from a workcell's SiLA lock, e.g. when the workcell crashed
        while holding it. The workcell's next locked call then fails."""
        if self._ctx is None or not self._ctx.lock.locked:
            return {"released": False}
        self._ctx.lock.unlock(None)
        self._logger.warning("SiLA workcell lock released by hand.")
        return {"released": True}

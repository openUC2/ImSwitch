"""SiLA 2 server of ImSwitch: the microscope as a device in a lab-automation workcell.

On when the setup lists "SiLa2" in availableWidgets and its "sila2" block is enabled; the
SiLA settings panel (System page) switches it and edits the block (getSiLA2Settings,
setSiLA2Settings). The interface
is the contract in ``sila2/fdl/`` (13 com.openuc2 features and 4 SiLA standard features,
UniteLabs hand-over 2026-12-03), served unchanged by ``sila2/server`` with ImSwitch handlers
from ``sila2/io``. ``imswitch/sila_check.py`` (``imswitch-sila-check``) exercises a running
server. While a SiLA client holds the lock or a plate hand-over is open,
``model/workcell_lock.py`` keeps the HTTP API (the UI) from moving, lighting or starting
anything (423), and busy.py refuses other starters.
"""
import threading
import time
import uuid
from typing import Optional

from fastapi import HTTPException
from pydantic import BaseModel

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


SETTINGS_KEYS = ("serverName", "serverDescription", "serverHost", "serverPort", "serverUUID",
                 "discovery", "tls", "certificateChain", "privateKey", "cloudEndpoint",
                 "cloudPort", "handoverPositionName")


def _bad(key: str, message: str):
    return HTTPException(status_code=422, detail=f"sila2.{key}: {message}")


def _checked_settings(request, info) -> dict:
    """The request's values, checked; raises 422 naming the key."""
    values = {k: getattr(request, k) for k in SETTINGS_KEYS if getattr(request, k) is not None}
    for key in ("serverName", "serverHost", "handoverPositionName"):
        if key in values:
            values[key] = values[key].strip()
            if not values[key] or len(values[key]) > 128:
                raise _bad(key, "1 to 128 characters")
    for key in ("serverPort", "cloudPort"):
        if key in values and not 1 <= int(values[key]) <= 65535:
            raise _bad(key, f"{values[key]} is not a port (1 to 65535)")
    if "serverUUID" in values:
        values["serverUUID"] = _server_uuid(values["serverUUID"])
    if "cloudEndpoint" in values:
        values["cloudEndpoint"] = _cloud_host(values["cloudEndpoint"])
    _check_tls(values, info)
    return values


def _check_tls(values: dict, info) -> None:
    for key in ("certificateChain", "privateKey"):
        if key in values:
            values[key] = values[key].strip() or None
    tls = values.get("tls", info.tls)
    if tls and not (values.get("certificateChain", info.certificateChain)
                    and values.get("privateKey", info.privateKey)):
        raise _bad("tls", "TLS needs certificateChain and privateKey (paths or PEM text)")


def _server_uuid(text: str):
    text = text.strip()
    try:
        return str(uuid.UUID(text)) if text else None
    except ValueError:
        raise _bad("serverUUID", f"{text!r} is not a UUID") from None


def _cloud_host(text: str):
    """A UniteLabs cloud endpoint as a bare host name (gRPC takes host:port only)."""
    import urllib.parse
    text = text.strip()
    if not text:
        return None
    host = urllib.parse.urlsplit(text if "//" in text else f"//{text}").hostname or ""
    if not host or " " in text:
        raise _bad("cloudEndpoint", f"{text!r} is not a host name")
    return host


def _virtual(stage) -> bool:
    name = type(stage).__name__.lower() if stage is not None else "virtual"
    return "virtual" in name or "mock" in name


class SiLA2SettingsRequest(BaseModel):
    """The network and identity settings of the setup's sila2 block (SiLA settings panel).
    Fields left out stay as they are."""
    enabled: Optional[bool] = None
    serverName: Optional[str] = None
    serverDescription: Optional[str] = None
    serverHost: Optional[str] = None
    serverPort: Optional[int] = None
    serverUUID: Optional[str] = None          # "" = derived from host name and port
    discovery: Optional[bool] = None
    tls: Optional[bool] = None
    certificateChain: Optional[str] = None    # path or PEM text
    privateKey: Optional[str] = None          # path or PEM text; "" = none
    cloudEndpoint: Optional[str] = None       # host name; a URL is reduced to it; "" = none
    cloudPort: Optional[int] = None
    handoverPositionName: Optional[str] = None
    restart: bool = False                     # apply now (restart the SiLA server)


class SiLa2Controller(ImConWidgetController):
    """Builds the SiLA 2 features from the contract and runs the server. Loaded on every setup
    (settings and status); the server runs when the setup lists "SiLa2" in availableWidgets
    and its sila2 block is enabled."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._logger = initLogger(self)
        self._ctx = None
        self._mutex = threading.Lock()
        workcell_lock.set_lock_state(self._lock_holder)
        workcell_lock.set_handover_state(self._handover_name)
        self._commChannel.sigTravelLimitsChanged.connect(self._onTravelLimitsChanged)
        self._start()

    def _start(self) -> str:
        """Build the context and the features, start the server; "" or why it did not."""
        manager = getattr(self._master, "sila2Manager", None)
        if not HAS_CDK or manager is None:
            return "unitelabs-cdk is not installed"
        if not manager.is_enabled():
            self._logger.info("SiLA2 server off (not in availableWidgets or sila2 not enabled).")
            return "SiLA is switched off in this setup"
        stage = _stage(self._master)
        try:
            policy = load_policy(manager.info, _stage_properties(stage), _virtual(stage))
        except ConfigError as e:
            manager.set_error(f"Invalid setup: {e}")
            self._logger.error(f"SiLA2 server not started: {e}")
            return str(e)
        manager.set_error("")
        ctx = ServerContext(
            self._master, policy, self._setupInfo, config_dir=dirtools.UserFileDirs.Config,
            data_dir=dirtools.UserFileDirs.getValidatedDataPath(), logger=self._logger)
        ctx.handover_position_name = manager.info.handoverPositionName
        for feature in build_features(ctx).values():
            manager.register_feature(feature)
        manager.on_ready = self._on_ready
        manager.housekeeping = self._housekeeping
        self._ctx = ctx
        manager.start_server()
        return ""

    def _stop(self) -> None:
        manager = getattr(self._master, "sila2Manager", None)
        ctx, self._ctx = self._ctx, None
        if ctx is not None:
            ctx.stop_pollers()
            for impl in getattr(ctx, "impls", {}).values():
                if hasattr(impl, "shutdown"):
                    impl.shutdown()          # e.g. the illumination switch-off timers
        if manager is not None:
            manager.stop_server()

    # -- server hooks ---------------------------------------------------------------------------
    def _on_ready(self, connector) -> None:
        self._ctx.sila_server = connector.sila_server

    def _housekeeping(self) -> None:
        ctx = self._ctx
        if ctx is None:
            return
        binary_janitor(getattr(ctx, "sila_server", None))
        if getattr(ctx, "prepared", None) is not None:
            ctx.prepared.janitor()
        if ctx.runs is not None:
            ctx.runs.janitor()

    def _onTravelLimitsChanged(self, change: dict) -> None:
        """A travel calibration or another Z direction: the validators use the new values at
        once, the constraints are replaced once no SiLA command moves (DP3)."""
        if self._ctx is not None:
            self._ctx.policy.sync_direction(_stage(self._master))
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
        self._stop()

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
            lab, stage = ctx.handover.labware or {}, ctx.micro.stage
            limit = stage.manager.zLimit() if stage.has_stage() else None
            out.update({"state": ctx.state(), "handover": ctx.handover.state,
                        "labwareOnStage": [lab.get("LabwareType", ""),
                                           lab.get("LabwareUniqueId", "")],
                        "sessionId": ctx.session_id,
                        "constraintRevision": ctx.constraint_revision,
                        "readiness": ctx.readiness_issues(),
                        "lockRemainingS": ctx.lock.remaining(),
                        "focusGuard": {"zTowardSample": ctx.policy.z_toward_sample,
                                       "measured": ctx.policy.direction_measured,
                                       "zLimit": limit and limit.z, "lens": limit and limit.lens.name,
                                       "retracted": stage.safe_z() if limit else None},
                        "calibratedPlates": self._calibratedPlates()})
        return out

    # -- settings panel -------------------------------------------------------------------------
    @APIExport(requestType="GET")
    def getSiLA2Settings(self) -> dict:
        """The setup's SiLA settings for the settings panel: whether SiLA is on (``enabled``:
        "SiLa2" in availableWidgets and the sila2 block enabled), server name, description,
        host, port, UUID (empty: derived; ``uuid`` is the one in use), discovery, TLS
        (certificate chain path; whether a private key is set, never the key), UniteLabs cloud
        endpoint (host name) and port, hand-over position name; plus whether unitelabs-cdk is
        installed, the server runs, its last error and this computer's addresses."""
        from imswitch.imcontrol.model.SetupInfo import SiLA2Info
        manager = getattr(self._master, "sila2Manager", None)
        info = getattr(self._setupInfo, "sila2", None) or SiLA2Info(enabled=False)
        listed = "SiLa2" in (self._setupInfo.availableWidgets or [])
        try:
            from imswitch.imcontrol.model.managers.SiLa2Manager import lan_addresses, \
                stable_server_uuid
            addresses, derived = lan_addresses(), stable_server_uuid(info.serverPort)
        except Exception:
            addresses, derived = [], ""
        return {
            "enabled": bool(listed and info.enabled), "cdkInstalled": HAS_CDK,
            "running": bool(manager is not None and manager.is_running()),
            "error": manager.last_error() if manager is not None else "",
            "uuid": info.serverUUID or derived, "addresses": addresses,
            "settings": {k: getattr(info, k) for k in SETTINGS_KEYS if k != "privateKey"},
            "privateKeySet": bool(info.privateKey),
        }

    @APIExport(requestType="POST")
    def setSiLA2Settings(self, request: SiLA2SettingsRequest) -> dict:
        """Change the SiLA settings and save them in the setup file (sila2 block; ``enabled``
        also adds or removes "SiLa2" in availableWidgets). With ``restart`` the SiLA server
        restarts with them at once (refused while a workcell holds the lock, a hand-over is
        open or a SiLA command runs); otherwise they apply at the next ImSwitch start. A
        cloud endpoint given as a URL is reduced to its host name; 422 names a bad value."""
        from imswitch.imcontrol.model.SetupInfo import SiLA2Info
        info = getattr(self._setupInfo, "sila2", None) or SiLA2Info(enabled=False)
        values = _checked_settings(request, info)
        for key, value in values.items():
            setattr(info, key, value)
        self._setupInfo.sila2 = info
        widgets = list(self._setupInfo.availableWidgets or [])
        if request.enabled is not None:
            info.enabled = bool(request.enabled)
            if request.enabled and "SiLa2" not in widgets:
                widgets.append("SiLa2")
            if not request.enabled and "SiLa2" in widgets:
                widgets.remove("SiLa2")
            self._setupInfo.availableWidgets = widgets
        self._saveSetup()
        manager = getattr(self._master, "sila2Manager", None)
        if manager is not None:
            manager.set_info(info, "SiLa2" in widgets)
        out = {"restarted": False, "message": "Saved; applies at the next start of ImSwitch."}
        if request.restart:
            out = self._restart()
        return {**self.getSiLA2Settings(), **out}

    def _restart(self) -> dict:
        ctx = self._ctx
        if ctx is not None:
            reasons = []
            if ctx.lock.locked:
                reasons.append("a workcell holds the SiLA lock")
            if ctx.handover.open:
                reasons.append(f"a plate hand-over is open ({ctx.handover.state})")
            if ctx.motion.holder():
                reasons.append(f"the SiLA command {ctx.motion.holder()} runs")
            if reasons:
                return {"restarted": False, "message": "Saved, not restarted: "
                        + "; ".join(reasons) + ". It applies at the next start."}
        with self._mutex:
            self._stop()
            why = self._start()
        if why:
            return {"restarted": False, "message": f"Saved; server not running: {why}."}
        manager = getattr(self._master, "sila2Manager", None)
        deadline = time.monotonic() + 15
        while not manager.is_running() and not manager.last_error() and time.monotonic() < deadline:
            time.sleep(0.2)
        if not manager.is_running():
            return {"restarted": False, "message": "Saved; the SiLA server did not come up: "
                    + (manager.last_error() or "no answer within 15 s")}
        return {"restarted": True, "message": "Saved; the SiLA server restarted with them."}

    def _saveSetup(self) -> None:
        from imswitch.imcontrol.model import configfiletools
        options, _ = configfiletools.loadOptions()
        configfiletools.saveSetupInfo(options, self._setupInfo)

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

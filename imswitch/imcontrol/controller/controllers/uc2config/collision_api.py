"""UC2ConfigController endpoints for the collision sensor (experimental).

The sensor sits on the GPIO board (CAN node 60) and reports a collision when
the objective holder is pushed, by the slide or stage plate (Z) or the side of
the stage (X/Y). Mixed into UC2ConfigController, this file adds:

* the contact probe (model/collision_probe.py): with a protective cap on the
  objective, one axis steps slowly towards a boundary until the sensor reports
  contact, then returns; the result recommends the board's threshold and gives
  the contact position. Moves are relative and go through the stage manager,
  so the stage's travel limits apply. Start it only after asking: it drives
  the objective into contact on purpose;
* a live trace of the sensor for the Collision tab (getCollisionTrace): read at
  5 Hz only while someone asks, kept for 5 minutes;
* re-zeroing the sensor (AUTO mode starts its baseline again);
* whether the auto-stop is armed when ImSwitch starts, kept in the setup as
  uc2Config.collisionAutoStopOnStart (off by default).
"""
import collections
import threading
import time
from typing import Optional

from pydantic import BaseModel

from imswitch.imcommon.model import APIExport
from imswitch.imcontrol.controller.busy import busy_reasons
from imswitch.imcontrol.model.collision_probe import CollisionProbe, ProbeParams


class CollisionProbeRequest(BaseModel):
    axis: str = "Z"
    direction: int = 1           # +1 / -1: the side of the boundary
    stepUm: float = 5.0          # one step; the probe stops within one step of contact
    maxTravelUm: float = 500.0   # give up without contact after this
    pushUm: float = 10.0         # travel past contact that measures the response
    settleS: float = 0.15
    idleS: float = 5.0           # rest-level measurement before moving
    readsPerStep: int = 3
    positionerName: Optional[str] = None


class CollisionApiMixin:

    TRACE_PERIOD_S = 0.2      # sensor reads while the trace is watched (5 Hz)
    TRACE_IDLE_S = 10.0       # the sampler stops this long after the last request
    TRACE_FIELDS = ("filtered", "raw", "mean", "sigma", "deviation", "threshold",
                    "reference", "mode", "trip")

    def _initCollisionApi(self):
        self._collisionProbe = None
        self._collisionProbeThread = None
        self._collisionProbeLock = threading.Lock()
        self._traceSamples = collections.deque(maxlen=1500)   # 5 minutes at 5 Hz
        self._traceLock = threading.Lock()
        self._traceLatest = {}
        self._traceLastRequest = 0.0
        self._traceThread = None
        info = getattr(self._setupInfo, "uc2Config", None)
        if bool(getattr(info, "collisionAutoStopOnStart", False)):
            refusal = self._collisionArmRefusal()
            if refusal:
                self._logger.warning(f"Collision auto-stop NOT armed at startup: {refusal}")
            else:
                self._collisionArmed = True
                self._logger.info(
                    "Collision auto-stop armed at startup (uc2Config.collisionAutoStopOnStart)")
        self._armFirmwareCollisionStop(self._collisionArmed)

    def _collisionArmRefusal(self) -> str:
        """Why arming would protect nothing, else ''. The board reports a collision once, on
        the trip edge: while it already reports one (e.g. the objective was re-seated and the
        rest level moved), a new collision gives no new event and nothing would stop."""
        try:
            st = self._master.UC2ConfigManager.getGpioStatus() or {}
        except Exception:
            return ""
        if not st.get("trip"):
            return ""
        return (f"the collision sensor reports a collision now (deviation {st.get('deviation')} "
                "counts): a new one would not be reported. Check the objective, then re-zero "
                "the sensor and arm again.")

    def _armFirmwareCollisionStop(self, armed: bool):
        """The CAN master's own stop follows the auto-stop: armed, the master
        cuts bus power on a trip by itself (uc2-esp32 from 2026-11-30); older
        firmware ignores it and only ImSwitch's stop acts."""
        try:
            self._master.UC2ConfigManager.setCollisionAutoStop(bool(armed))
        except Exception as e:
            self._logger.debug(f"Firmware collision stop not set: {e}")

    def _collisionProbeActive(self) -> bool:
        thread = getattr(self, "_collisionProbeThread", None)
        return bool(thread is not None and thread.is_alive())

    def _probePositioner(self, name=None):
        manager = self._master.positionersManager
        names = manager.getAllDeviceNames()
        if not names:
            raise RuntimeError("no positioner")
        return manager[name if name in names else names[0]]

    @APIExport(requestType="POST")
    def startCollisionProbe(self, request: CollisionProbeRequest) -> dict:
        """Probe a boundary with the collision sensor (protective cap on the
        objective!). Steps ``axis`` by ``stepUm`` µm towards ``direction``
        until contact, up to ``maxTravelUm``, pushes ``pushUm`` further and
        moves back to the start. Runs in the background; poll
        getCollisionProbeStatus, end it with stopCollisionProbe. Refused while
        another job drives the microscope, a collision is latched or the
        sensor does not answer. Ask before starting it on hardware."""
        with self._collisionProbeLock:
            if self._collisionProbeThread is not None and self._collisionProbeThread.is_alive():
                return {"status": "error", "message": "a probe is already running"}
            reasons = busy_reasons(self._master, self._logger)
            if reasons:
                return {"status": "error", "message": "busy: " + ", ".join(reasons)}
            if self._collisionLatched:
                return {"status": "error",
                        "message": "a collision is latched: reset the alarm first"}
            try:
                params = ProbeParams(**request.model_dump(exclude={"positionerName"})).checked()
                stage = self._probePositioner(request.positionerName)
            except Exception as e:
                return {"status": "error", "message": str(e)}
            if "filtered" not in (self._master.UC2ConfigManager.getGpioStatus() or {}):
                return {"status": "error", "message": "the collision sensor does not answer"}

            def move_rel(axis, um):
                stage.move(value=um, axis=axis, is_absolute=False, is_blocking=True)

            probe = CollisionProbe(
                read=lambda: self._master.UC2ConfigManager.getGpioStatus() or {},
                move_rel=move_rel, position=lambda axis: float(stage.getPosition()[axis]))
            self._collisionProbe = probe

            def run():
                result = probe.run(params)
                self._logger.info(f"Collision probe: {result.status} {result.message}")
                self.sigCollisionStatusUpdate.emit(self._collisionStateDict())

            self._collisionProbeThread = threading.Thread(
                target=run, name="CollisionProbe", daemon=True)
            self._collisionProbeThread.start()
            return {"status": "started", "params": params.__dict__}

    @APIExport(runOnUIThread=False)
    def getCollisionProbeStatus(self) -> dict:
        """State of the last probe: status (rest, approach, push, retract,
        contact, no_contact, stopped, tripped, error), rest level and noise
        (counts), contactPosition (user frame µm), countsPerUm, the
        recommended threshold and every step's sample. {"status": "idle"}
        before the first probe."""
        probe = self._collisionProbe
        if probe is None:
            return {"status": "idle"}
        out = probe.result.to_dict()
        thread = self._collisionProbeThread
        out["running"] = bool(thread is not None and thread.is_alive())
        return out

    @APIExport(runOnUIThread=False)
    def stopCollisionProbe(self) -> dict:
        """End a running probe after the current step; the axis moves back."""
        probe = self._collisionProbe
        if probe is None:
            return {"status": "idle"}
        probe.stop.set()
        return {"status": "stopping"}

    def _collisionTraceLoop(self):
        manager = self._master.UC2ConfigManager
        while time.monotonic() - self._traceLastRequest < self.TRACE_IDLE_S:
            t0 = time.monotonic()
            status = manager.getGpioStatus() or {}
            if "filtered" in status:
                sample = {"t": round(time.time(), 3)}
                sample.update({k: status.get(k) for k in self.TRACE_FIELDS})
                with self._traceLock:
                    self._traceSamples.append(sample)
                    self._traceLatest = status
            time.sleep(max(0.0, self.TRACE_PERIOD_S - (time.monotonic() - t0)))
        self._traceThread = None

    @APIExport(runOnUIThread=False)
    def getCollisionTrace(self, since: float = 0.0) -> dict:
        """The collision sensor over time, for a live graph: the samples newer
        than ``since`` (the ``t`` of the last sample the caller holds, Unix s)
        and the latest status with the crash state (latched, armed,
        requiresHoming). Each sample: t, filtered, raw, mean (the AUTO
        baseline), sigma, deviation, threshold, reference, mode, trip. The
        sensor is read at 5 Hz while this is called; the reading stops 10 s
        after the last call, so an unwatched trace costs nothing."""
        self._traceLastRequest = time.monotonic()
        if self._traceThread is None or not self._traceThread.is_alive():
            self._traceThread = threading.Thread(target=self._collisionTraceLoop,
                                                 name="CollisionTrace", daemon=True)
            self._traceThread.start()
        with self._traceLock:
            samples = [x for x in self._traceSamples if x["t"] > float(since)]
            status = dict(self._traceLatest)
        status.update(latched=self._collisionLatched, armed=self._collisionArmed,
                      requiresHoming=self._collisionRequiresHoming)
        return {"samples": samples, "status": status}

    @APIExport(runOnUIThread=False)
    def rezeroCollisionSensor(self) -> dict:
        """AUTO: start the sensor's baseline again at the current level (MANUAL:
        the reference := rolling mean). For after a collision or a remount
        left the sensor at a new rest value. Do it collision-free."""
        try:
            return {"status": "ok",
                    "response": self._master.UC2ConfigManager.calibrateCollisionReference()}
        except Exception as e:
            self._logger.error(f"rezeroCollisionSensor failed: {e}")
            return {"status": "error", "message": str(e)}

    @APIExport(runOnUIThread=False)
    def getCollisionProtectionOnStart(self) -> dict:
        """Whether the auto-stop is armed when ImSwitch starts (experimental)."""
        info = getattr(self._setupInfo, "uc2Config", None)
        return {"enabled": bool(getattr(info, "collisionAutoStopOnStart", False))}

    @APIExport(runOnUIThread=False)
    def setCollisionProtectionOnStart(self, enabled: bool = False) -> dict:
        """Arm the auto-stop at every start (experimental, off by default);
        saved in the setup JSON as uc2Config.collisionAutoStopOnStart. Does
        not change the current arm state (armCollisionProtection does)."""
        import imswitch.imcontrol.model.configfiletools as configfiletools
        from imswitch.imcontrol.model.SetupInfo import UC2ConfigInfo
        try:
            if self._setupInfo.uc2Config is None:
                self._setupInfo.uc2Config = UC2ConfigInfo()
            self._setupInfo.uc2Config.collisionAutoStopOnStart = bool(enabled)
            options, _ = configfiletools.loadOptions()
            configfiletools.saveSetupInfo(options, self._setupInfo)
        except Exception as e:
            self._logger.error(f"Could not save collisionAutoStopOnStart: {e}", exc_info=True)
            return {"status": "error", "message": f"Could not save the setting: {e}"}
        return {"enabled": bool(enabled)}

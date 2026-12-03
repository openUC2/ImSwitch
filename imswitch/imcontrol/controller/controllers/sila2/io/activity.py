"""What runs on the instrument, what keeps it from being ready, and StopAll.

``busy_codes`` turns busy.py's reasons into the codes of InstrumentController.BusyReasons and
adds what busy.py does not see (autofocus, homing, objective change, SiLA motion).
``stop_all`` stops every activity of SiLA, the HTTP API and the UI (review M6: no command
stopped everything) and reports each subsystem; it never raises.
"""
from typing import Callable, Dict, List, Optional, Tuple

LABEL_CODES = (
    ("experiment", "experiment"), ("recording", "recording"), ("workflow", "workflow"),
    ("aufgaben", "job"), ("stage map", "stage map"), ("focus-lock", "focus lock"),
    ("frame calibration", "frame calibration"), ("opm", "opm"), ("slm", "slm"),
    ("deconvolution", "processing"), ("workcell", "workcell lock"),
)


def code_of(label: str) -> str:
    low = label.lower()
    return next((code for key, code in LABEL_CODES if key in low), "other")


def busy_codes(master, extra: List[Tuple[str, str]] = ()) -> List[Dict[str, str]]:
    from imswitch.imcontrol.controller.busy import busy_reasons
    out = [{"Code": code_of(r), "Message": r[:1024]}
           for r in busy_reasons(master, ignore=("SiLa2",))]
    autofocus = master.getController("Autofocus")
    try:
        if autofocus is not None and autofocus.isAutofusRunning:
            out.append({"Code": "autofocus", "Message": "an autofocus or sample search runs"})
    except Exception:
        pass
    objective = master.getController("Objective")
    try:
        if objective is not None and objective.getstatus().get("isMovingObjective"):
            out.append({"Code": "objective change", "Message": "the objective turret moves"})
    except Exception:
        pass
    out += [{"Code": code, "Message": message[:1024]} for code, message in extra]
    return out


def _call(master, controller: str, method: str, *args, **kwargs):
    c = master.getController(controller)
    if c is None or not hasattr(c, method):
        return None
    return getattr(c, method)(*args, **kwargs)


def _running(master, controller: str, predicate: Callable) -> Optional[bool]:
    c = master.getController(controller)
    if c is None:
        return None
    try:
        return bool(predicate(c))
    except Exception:
        return None


def _experiment_running(c) -> bool:
    return c.getExperimentStatus().get("status") in ("running", "paused", "stopping")


STEPS = (
    # subsystem, controller, is-running predicate, stop call
    ("experiment", "Experiment", _experiment_running, lambda m: _call(
        m, "Experiment", "forceStopExperiment")),
    ("job", "Aufgaben", lambda c: c.isAufgabenRunning(), lambda m: _call(
        m, "Aufgaben", "abortAufgabenJob", force=True)),
    ("recording", "Recording", lambda c: c.isRecording(), lambda m: _call(
        m, "Recording", "stopRecording")),
    ("autofocus", "Autofocus", lambda c: c.isAutofusRunning, lambda m: _call(
        m, "Autofocus", "stopAutofocus")),
    ("live focus monitoring", "Autofocus", lambda c: c.isLiveMonitoring, lambda m: _call(
        m, "Autofocus", "stopLiveMonitoring")),
    ("focus lock", "FocusLock", lambda c: c.isFocusLocked(), lambda m: _call(
        m, "FocusLock", "unlockFocus")),
    ("focus lock calibration", "FocusLock", lambda c: c.isCalibrationRunning(),
     lambda m: _call(m, "FocusLock", "stopFocusCalibration")),
    ("frame homing", "Positioner", lambda c: c.getFrameHomingState().get("active"),
     lambda m: _call(m, "Positioner", "cancelFrameHoming")),
    ("stage map", "StageMap", lambda c: c.getStageMapStatus().running, lambda m: _call(
        m, "StageMap", "stopStageMap")),
    ("prescan", "StageMap", lambda c: c.isStageMapBusy(), lambda m: _call(
        m, "StageMap", "stopPrescan")),
    ("fast stage scan", "Experiment", lambda c: bool(getattr(c, "fastStageScanIsRunning",
                                                             False)),
     lambda m: _call(m, "Experiment", "stopFastStageScanAcquisition")),
)


def _step(master, subsystem, controller, predicate, stop) -> Dict[str, str]:
    running = _running(master, controller, predicate)
    if running is None:
        return {"Subsystem": subsystem, "Outcome": "not running",
                "Message": "not part of this setup"}
    if not running:
        return {"Subsystem": subsystem, "Outcome": "not running", "Message": ""}
    try:
        stop(master)
        return {"Subsystem": subsystem, "Outcome": "stopped", "Message": ""}
    except Exception as e:
        return {"Subsystem": subsystem, "Outcome": "failed",
                "Message": f"{type(e).__name__}: {e}"[:1024]}


def _fluidics(master, group: str, subsystem: str) -> Dict[str, str]:
    manager = getattr(master, group, None)
    try:
        if manager is None or not manager.hasDevices():
            return {"Subsystem": subsystem, "Outcome": "not running",
                    "Message": "not part of this setup"}
        stopped = 0
        for name in manager.getAllDeviceNames():
            device = manager[name]
            for method in ("stop", "close", "off"):
                if hasattr(device, method):
                    getattr(device, method)()
                    stopped += 1
                    break
        return {"Subsystem": subsystem, "Outcome": "stopped" if stopped else "unknown",
                "Message": f"{stopped} device(s) switched off"}
    except Exception as e:
        return {"Subsystem": subsystem, "Outcome": "failed", "Message": str(e)[:1024]}


def stop_all(master, stop_sila: Callable[[], bool], stage, light) -> List[Dict[str, str]]:
    """Stop everything; a report per subsystem. ``stop_sila`` stops the SiLA commands and runs
    (True when one ran), ``stage`` and ``light`` are StageIO and LightIO."""
    report = []
    try:
        report.append({"Subsystem": "sila commands",
                       "Outcome": "stopped" if stop_sila() else "not running", "Message": ""})
    except Exception as e:
        report.append({"Subsystem": "sila commands", "Outcome": "failed", "Message": str(e)})
    for subsystem, controller, predicate, stop in STEPS:
        report.append(_step(master, subsystem, controller, predicate, stop))
    try:
        moved = stage.stop_axes() if stage.has_stage() else False
        report.append({"Subsystem": "stage axes", "Outcome": "stopped" if moved
                       else "not running", "Message": "" if moved else "axes stopped anyway"})
    except Exception as e:
        report.append({"Subsystem": "stage axes", "Outcome": "failed", "Message": str(e)[:1024]})
    report.append(_fluidics(master, "pumpsManager", "pumps"))
    report.append(_fluidics(master, "valvesManager", "valves"))
    lights = light.all_off()
    failed = [r for r in lights if not r["Off"]]
    report.append({"Subsystem": "illumination", "Outcome": "failed" if failed else "stopped",
                   "Message": "; ".join(f"{r['Source']}: {r['Message']}" for r in failed)[:1024]})
    return report


def collision_armed(master) -> Optional[bool]:
    """Whether the collision sensor is armed; None when this setup has none."""
    c = master.getController("UC2Config")
    if c is None or not hasattr(c, "getCollisionState"):
        return None
    try:
        return bool(c.getCollisionState().get("armed"))
    except Exception:
        return None


def collision_tripped(master) -> bool:
    c = master.getController("UC2Config")
    try:
        state = c.getCollisionState() if c is not None else {}
        return bool(state.get("trip") or state.get("latched"))
    except Exception:
        return False

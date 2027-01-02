"""What is driving the instrument right now.

One check for everything that must not start while something else runs: an
Aufgaben job, an experiment, a recording, a workflow, the stage map or its
prescan, a focus-lock calibration, an SLM sequence acquisition, a DMD print, Arkitekt
actions, an unattended firmware update, a deconvolution computing on the
Pi, a lab-automation workcell holding the SiLA lock. A check that fails is
logged and does not block.

``stage_busy_reasons`` / ``manual_motion_refusal``: the narrower check of what drives the
stage, which refuses manual stage moves over HTTP (409). The same check refuses homing while
it is locked (SLM/DMD active, PositionersManager.allowHoming), and keeps the gamepad off
the stage (lock_gamepad).
"""
import threading

from imswitch.imcontrol.model.managers.positioners.PositionerManager import PositionerManager

BUSY_STATES = ("running", "paused", "stopping")


def _experiment_busy(experiment) -> bool:
    return (experiment.getExperimentStatus().get("status") in BUSY_STATES
            or getattr(experiment, "_experiment_starting", False))


def _workflow_busy(workflow) -> bool:
    return workflow.workflow_manager.get_status().get("status") in BUSY_STATES


# controller name -> (reason, predicate on the controller)
CHECKS = {
    "Experiment": ("an experiment is running", _experiment_busy),
    "Recording": ("a recording is running", lambda c: c.isRecording()),
    "STORMRecon": ("a STORM acquisition is running", lambda c: c.isSTORMRunning()),
    "Workflow": ("a workflow is running", _workflow_busy),
    "Aufgaben": ("an Aufgaben job is running", lambda c: c.isAufgabenRunning()),
    "StageMap": ("the stage map or its prescan is running", lambda c: c.isStageMapBusy()),
    "SlideScanner": ("the slide scanner looks at the slides", lambda c: c.isSlideScannerBusy()),
    "FocusLock": ("a focus-lock calibration is running", lambda c: c.isCalibrationRunning()),
    "OPM": ("an OPM scan is running", lambda c: c.isOPMScanRunning()),
    "SLM": ("an SLM sequence acquisition or calibration is running", lambda c: c.isSLMBusy()),
    "DMDPrint": ("a DMD print is running", lambda c: c.isPrintRunning()),
    "FrameCalibration": ("a FRAME calibration is running", lambda c: c.isFrameCalibrationRunning()),
    # a run started during an autofocus fought it for the camera (software-trigger errors)
    "Autofocus": ("an autofocus is running", lambda c: bool(getattr(c, "isAutofusRunning", False))),
    "Processing": ("a deconvolution is computing on the Pi", lambda c: c.isProcessingBusy()),
    # WorkcellLock: a SiLA client holds the lock; Handover: a plate hand-over is open
    "SiLa2": ("a lab-automation workcell holds the microscope", lambda c: c.isWorkcellLocked()),
    "SiLa2:Handover": ("a plate hand-over is open (a robot may reach into the stage)",
                       lambda c: c.isHandoverOpen()),
}


def placeholder_cameras(master) -> list:
    """Acquisition cameras whose real camera did not open, so a simulated one stands in."""
    names = []
    try:
        manager = master.detectorsManager
        for name in manager.getAllDeviceNames():
            detector = manager[name]
            if detector.forAcquisition and detector.isPlaceholder is True:
                names.append(name)
    except Exception:   # no detectors manager (tests, partial setups): nothing to refuse
        pass
    return names


def camera_reasons(master) -> list:
    """Why frame-taking work must not start: its images would be fake test images."""
    return [f"camera {name} did not open and a simulated camera stands in (plug it in and "
            f"restart ImSwitch)" for name in placeholder_cameras(master)]


def busy_reasons(master, logger=None, ignore=(), camera=False) -> list:
    """Lower-case reasons, e.g. ["an experiment is running"]; empty when idle.

    ``ignore`` names controllers not to check (a controller asking about itself).
    ``camera=True`` (work that takes frames) also refuses a stand-in camera.
    """
    return _reasons(master, CHECKS, logger, ignore) + (camera_reasons(master) if camera else [])


def _reasons(master, checks, logger=None, ignore=()) -> list:
    get = getattr(master, "getController", lambda name: None)
    reasons = []
    for key, (label, predicate) in checks.items():
        name = key.split(":")[0]
        controller = get(name) if name not in ignore else None
        if controller is None:
            continue
        try:
            if predicate(controller):
                reasons.append(label)
        except Exception as e:
            if logger is not None:
                logger.warning(f"Busy check '{label}' failed (not blocking): {e}")
    return reasons


# -- manual stage moves ---------------------------------------------------------------------
# Runs that drive the stage themselves. While one drives it, the MANUAL_MOTION endpoints are
# refused over HTTP (UI buttons, jog pad, scripts: 409, ImSwitchServer._stage_motion_guard);
# the run's own moves call controllers and managers in-process and pass. A run that is paused
# or waits for the user (FRAME calibration "focus with the Z buttons, then Continue", an
# Aufgaben question) lets manual moves through. Stop, cancel and read endpoints are never listed.
DRIVING = ("running", "stopping")


def _job_drives(status) -> bool:
    return status.get("state") == "running" and not status.get("question")


def _frame_calibration_drives(c) -> bool:
    return c.isFrameCalibrationRunning() and c.getFrameCalibrationStatus().get("state") != "waiting"


STAGE_CHECKS = {
    "Experiment": ("an experiment drives the stage", lambda c: (
        c.getExperimentStatus().get("status") in DRIVING
        or getattr(c, "_experiment_starting", False))),
    "Workflow": ("a workflow drives the stage",
                 lambda c: c.workflow_manager.get_status().get("status") in DRIVING),
    "Aufgaben": ("an Aufgaben job drives the stage", lambda c: _job_drives(c.getAufgabenStatus())),
    "StageMap": ("a stage-map prescan drives the stage", lambda c: c.isStageMapScanning()),
    "SlideScanner": ("the slide scanner drives the stage",
                     lambda c: c.isSlideScannerBusy()),
    "FocusLock": ("a focus-lock calibration moves Z", lambda c: c.isCalibrationRunning()),
    "OPM": ("an OPM scan drives the stage", lambda c: c.isOPMScanRunning()),
    "FrameCalibration": ("a FRAME calibration drives the stage", _frame_calibration_drives),
    "Autofocus": ("an autofocus or sample search moves Z", lambda c: bool(c.isAutofusRunning)),
    "DMDPrint": ("a DMD print drives the stage", lambda c: c.isPrintDrivingStage()),
}

# controller -> HTTP endpoints that move the stage or the turret, or shift the stage frame, on
# a user's request. A jog (JOGS) that stops (is_stop, speed 0) always passes.
MANUAL_MOTION = {
    "PositionerController": {
        "movePositioner", "movePositionerXYZ", "stepPositionerUp", "stepPositionerDown",
        "movePositionerForever", "movePositionerForeverXYZA", "homeAxis", "startFrameHoming",
        "moveToSampleLoadingPosition", "moveToTransportPosition", "startZStageSync",
        "startStageScan", "setStageOffsetAxis", "resetStageOffsetAxis"},
    "StageMapController": {"gotoStagePosition"},
    "ObjectiveController": {"moveToObjective", "calibrateObjective", "retractObjective", "stepStoredFocus"},
    "ExperimentController": {"homeAllAxes"},
    "UC2ConfigController": {"moveToSampleMountingPosition"},
    "FrameCalibrationController": {"moveToFrameCalibrationLandmark"},
}
JOGS = ("movePositionerForever", "movePositionerForeverXYZA")
_SPEEDS = ("speed", "speedX", "speedY", "speedZ", "speedA")

# controller -> HTTP endpoints that home an axis: refused (409, "homingLocked") while homing is
# locked (PositionerManager.homingLock), whoever asks. In-process calls meet the managers' own
# checkHoming().
HOMING = {
    "PositionerController": {"homeAxis", "startFrameHoming", "startZStageSync"},
    "ObjectiveController": {"calibrateObjective"},
    "ExperimentController": {"homeAllAxes"},
    "AcceptanceTestController": {"homeAxisX", "homeAxisY", "homeAxisZ", "homeAxisA"},
}

_motion_guard = None    # (master, on_refusal), installed by PositionerController


def _stage_procedures(master, logger=None) -> list:
    """Frame homing and Z-stage sync of the stage managers that have them."""
    reasons = []
    try:
        managers = list(master.positionersManager)
    except Exception:   # no positioners manager (tests, partial setups)
        return reasons
    for name, manager in managers:
        for method, label in (("isFrameHomingActive", f"{name} is homing"),
                              ("isZStageSyncActive", f"{name} synchronises its Z motors")):
            try:
                if getattr(manager, method, lambda: False)():
                    reasons.append(label)
            except Exception as e:
                if logger is not None:
                    logger.warning(f"Stage check '{label}' failed (not blocking): {e}")
    return reasons


def stage_busy_reasons(master, logger=None) -> list:
    """Why manual stage moves are refused now (lower case, e.g. ["an experiment drives the
    stage"]): runs that drive the stage and stage procedures. Empty: the user may move it."""
    return _reasons(master, STAGE_CHECKS, logger) + _stage_procedures(master, logger)


def lock_gamepad(master, every=0.5) -> threading.Event:
    """The gamepad, which goes to the board and not through ImSwitch, moves nothing as long as
    manual moves are refused. Looks every ``every`` s, until the returned event is set."""
    over = threading.Event()
    stages = [stage for _, stage in master.positionersManager if hasattr(stage, "lockJoystick")]

    def follow():
        locked = None
        while True:
            busy = bool(stage_busy_reasons(master))
            if busy != locked and all([stage.lockJoystick(busy) for stage in stages]):
                locked = busy
            if over.wait(every):
                return
    if stages:
        threading.Thread(target=follow, name="GamepadLock", daemon=True).start()
    return over


def guard_manual_motion(master, on_refusal=None) -> None:
    """Install the master manual_motion_refusal checks; ``on_refusal(detail)`` is called for
    every refused request (the toast). ``master`` None removes the guard."""
    global _motion_guard
    _motion_guard = None if master is None else (master, on_refusal)


def _stops(method, query) -> bool:
    """A jog request that stops the motion (is_stop, or every given speed 0)."""
    if method not in JOGS:
        return False
    if str(query.get("is_stop", "")).lower() in ("1", "true"):
        return True
    try:
        return all(float(query[k]) == 0 for k in _SPEEDS if query.get(k) is not None)
    except ValueError:
        return False


def manual_motion_refusal(path: str, query=None):
    """The 409 detail {"reason": "busy", "message", "reasons"} for an HTTP request to ``path``
    (query: its query parameters) that moves the stage by hand while a run drives it, or
    (reason "homingLocked") that homes an axis while homing is locked; None to let it
    through."""
    if _motion_guard is None:
        return None
    parts = [p for p in path.split("/") if p]
    if "api" not in parts or len(parts) < 2:
        return None
    controller, method = parts[-2], parts[-1]
    master, on_refusal = _motion_guard
    lock = PositionerManager.homingLock
    if lock and method in HOMING.get(controller, ()):
        detail = {"reason": "homingLocked", "reasons": [lock],
                  "message": f"Homing refused: {lock}"}
    else:
        if method not in MANUAL_MOTION.get(controller, ()) or _stops(method, query or {}):
            return None
        reasons = stage_busy_reasons(master)
        if not reasons:
            return None
        detail = {"reason": "busy", "reasons": reasons,
                  "message": f"Move refused: {', '.join(reasons)}. Pause or stop it to move by "
                             "hand."}
    if on_refusal is not None:
        try:
            on_refusal(detail)
        except Exception:
            pass    # the toast is a courtesy; the refusal stands
    return detail


def stop_live_map(master, logger=None, reason: str = "") -> bool:
    """Stop the live stage map for work that takes over stage and camera.

    The live map only watches the stage and snaps where it settles, so a scan
    started while it was left on takes over instead of being refused. A
    stage-map prescan or strobe calibration is work of its own and keeps
    refusing others. True when the map was running and is now stopped.
    """
    stage_map = getattr(master, "getController", lambda name: None)("StageMap")
    if stage_map is None or not hasattr(stage_map, "yieldLiveMap"):
        return False
    try:
        return bool(stage_map.yieldLiveMap(reason))
    except Exception as e:
        if logger is not None:
            logger.warning(f"Could not stop the live stage map: {e}")
        return False

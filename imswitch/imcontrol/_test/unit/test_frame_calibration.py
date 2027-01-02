"""FrameCalibrationController end to end against a simulated FRAME: a stage with
backlash, a camera that renders the calibration plate (via, holes) through a known
rotated + mirrored camera matrix, and a plate sitting 0.2° rotated and ~1.5 mm off
in the holder. The routine must recover the camera matrix, the stage offset, the
plate rotation and the backlash."""
import math
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from imswitch.imcontrol.controller.controllers import FrameCalibrationController as fc
from imswitch.imcontrol.controller.controllers import frame_calibration_tools as fct
from imswitch.imcontrol.controller.controllers.FrameCalibrationController import FrameCalibrationController
from imswitch.imcontrol.model.managers.ObjectiveManager import ObjectiveManager
from imswitch.imcontrol.model.managers.positioners.GuardedStage import GuardedStageMixin
from imswitch.imcontrol.model.managers.positioners.PositionerManager import PositionerManager, StageLimitError
from imswitch.imcontrol.model.SetupInfo import ObjectiveInfo
from imswitch.imcontrol.model.stage_limits import Objective as Lens

PS, ROT = 0.6, math.radians(30)                                  # µm/px, camera rotation
J_TRUE = (1 / PS) * np.array([[math.cos(ROT), -math.sin(ROT)], [-math.sin(ROT), -math.cos(ROT)]])  # mirrored
THETA = math.radians(0.2)                                          # plate rotation in the holder
D0 = np.array([1200.0, -900.0])                                    # device position of the plate origin
BACKLASH = {"X": 12.0, "Y": 30.0}
Z_FOCUS = -1500.0                                                  # plate in focus (homed Z = 0)
H, W = 900, 1200
GHOST = (540.0, 150.0)                                             # image point the slides' ghost is inverted about
# second objective: magnification x1.5, optical axis 300/-200 µm off, focus 2.7 mm lower, as the FRAME's 20x:
# the first one can then look at the far side of a board while the Z limit counts for both
MAG, AXIS_OFF, DZ = [1.0, 1.5], [(0.0, 0.0), (300.0, -200.0)], [0.0, -2700.0]
GAIN_MAX = 16.0


class Stage(GuardedStageMixin):
    """z_in: the Z direction towards the sample. -1: Z homes to +Z (Pi rig); +1: Z homes to
    -Z (FRAME 10, 2026-11-12). After homing the Z end stop refuses moves beyond it."""
    name, axes, limitEnabled = "S", ["X", "Y", "Z"], {}
    zTowardSign, zTowardSampleKnown = 1, False
    setZTowardSample = PositionerManager.setZTowardSample
    stageOffsetPositions = property(lambda self: self.offset)
    _position = property(lambda self: self.getPosition())

    def _limitBlocked(self, message, reason="travelLimit", axis=None):
        return StageLimitError(message, reason)

    def __init__(self, z_in=-1, z_focus=Z_FOCUS, tilt=(0.0, 0.0)):
        self.zIn, self.zHomed, self.zFocus = z_in, False, z_focus
        self.tilt = tuple(tilt)     # focus Z per µm of device X / Y (a tilted sample plane)
        self.homeParams = {a: {"enabled": True, "steps": 0, "direction": 1} for a in self.axes}
        self.homeParams["Z"]["direction"] = -z_in
        self.cmd = {a: 5000.0 for a in self.axes}          # commanded device position (what firmware reports)
        self.cmd["Z"] = -z_in * 5000.0
        self.real = dict(self.cmd)                           # where the carriage really is
        self.offset = {a: 0.0 for a in self.axes}

    def move(self, value, axis, is_absolute=True, is_blocking=True, **_):
        x = value + self.offset[axis] if is_absolute else self.cmd[axis] + value
        self.checkMove({axis: x})
        if axis == "Z" and self.zHomed and x * self.zIn < 0:
            return "limit"                                   # into the end stop: the firmware does not move
        self.cmd[axis] = x
        b, y = BACKLASH.get(axis, 0.0), self.real[axis]
        if x - y > b / 2:
            self.real[axis] = x - b / 2
        elif y - x > b / 2:
            self.real[axis] = x + b / 2
        return "reached"

    def getPosition(self):
        return {a: self.cmd[a] - self.offset[a] for a in self.axes}

    def getStageOffsetAxis(self, axis):
        return self.offset[axis]

    def doHome(self, axis, isBlocking=False):
        self.cmd[axis] = self.real[axis] = 0.0
        self.zHomed |= axis == "Z"
        return "reached"

    def stopAll(self):
        pass


class Camera:
    """Renders the plate: the via (~100x brighter than the plate), sunburst rays around
    it, the rect hole; blurred with defocus, scaled with the exposure. The scene is rendered
    once per stage position and objective (the controller takes three frames per position,
    ~800 per run); every frame gets its own noise."""

    def __init__(self, stage, slides=False):
        self.stage, self.n, self.slides, self.slot = stage, 0, slides, 0
        # linear gain 1..16 (the Hik's 0..24 dB); the scenes are tuned for the maximum gain,
        # which the calibration sets at its start (maxGain)
        self.parameters = {"exposure": SimpleNamespace(value=40.0),
                           "gain": SimpleNamespace(value=1.0, valueMin=1.0, valueMax=GAIN_MAX)}
        self.key = self.scene = None
        self.flip = (False, False)      # (Y, X), as setFlipImage
        self.log = []          # every setParameter (name, value)
        self.bright = 1.0      # light level of the scene
        # per objective, position-independent: each pixel's stage-frame offset from the optical
        # axis, and (slides) that of its ghost, point-inverted about an off-axis image point
        yy, xx = np.mgrid[0:H, 0:W]
        c = np.array([(W - 1) / 2, (H - 1) / 2])
        px = np.stack([xx - c[0], yy - c[1]]).reshape(2, -1)
        gx = np.stack([2 * GHOST[0] - xx, 2 * GHOST[1] - yy]).reshape(2, -1)
        self.off = [-np.linalg.solve(m * J_TRUE, px) for m in MAG]
        self.ghostOff = [-np.linalg.solve(m * J_TRUE, gx) for m in MAG] if slides else None

    def setParameter(self, name, value):
        self.parameters[name].value = value
        self.log.append((name, value))

    def getLatestFrame(self, returnFrameNumber=False):
        self.n += 1
        key = (self.stage.real["X"], self.stage.real["Y"], self.stage.real["Z"], self.slot)
        if key != self.key:
            self.key, self.scene = key, self._render()
        p = self.parameters
        scale = self.bright * p["exposure"].value / 40 * p["gain"].value / GAIN_MAX / MAG[self.slot] ** 2  # light ~ 1/mag^2
        noise = np.random.default_rng(self.n).standard_normal((H, W))
        img = self.scene * scale + 8 + 3 * noise if self.slides else self.scene * scale + 20 * noise
        img = np.clip(img, 0, 4095)
        flip_y, flip_x = self.flip
        img = img[::-1 if flip_y else 1, ::-1 if flip_x else 1]
        return (img, self.n) if returnFrameNumber else img

    def _render(self):
        """The scene at the current stage position and objective, before exposure and noise."""
        d = np.array([self.stage.real["X"], self.stage.real["Y"]])
        R = np.array([[math.cos(THETA), -math.sin(THETA)], [math.sin(THETA), math.cos(THETA)]])
        # plate coordinates of every pixel: stage-frame offset from the optical axis, rotated into the plate
        m = MAG[self.slot]
        P = (R.T @ (self.off[self.slot] + (d + AXIS_OFF[self.slot] - D0)[:, None])).reshape(2, H, W)
        tx, ty = self.stage.tilt
        z_focus = self.stage.zFocus - self.stage.zIn * (tx * self.stage.real["X"] + ty * self.stage.real["Y"])
        dz = -self.stage.zIn * self.stage.real["Z"] - z_focus - DZ[self.slot]
        if self.slides:      # black PCB slides: only the pinholes (0.2/0.3/0.4 mm along +y) let light through
            img = np.zeros((H, W), np.float32)      # float32: the defocus blur is the slow part
            # as on the rig (2026-11-04): a halo reaches a frame ~1 FOV from the hole; a ~1/260 ghost of
            # the hole moves against the stage (point-inverted about an off-axis image point)
            ghost = R.T @ (self.ghostOff[self.slot] + (d + AXIS_OFF[self.slot] - D0)[:, None])
            ghost = ghost.reshape(2, H, W)
            halo = np.zeros((H, W), np.float32)
            for i, (px, py) in enumerate(fct.SLIDES["pinholes"]):
                if math.hypot(P[0, H // 2, W // 2] - px, P[1, H // 2, W // 2] - py) > 16000:
                    continue      # > 15 mm from every pixel and ghost pixel: halo < 1e-17 counts, no disc
                r = np.hypot(P[0] - px, P[1] - py)
                halo += 2000 * np.exp(-r / (0.6 * H * PS / m)).astype(np.float32)
                img[np.hypot(ghost[0] - px, ghost[1] - py) < fct.SLIDES["pinholeDiameters"][i % 3] / 2] = 30000 / 260
                img[r < fct.SLIDES["pinholeDiameters"][i % 3] / 2] = 30000
            # two rims, one board apart, the one on the lamp's side a little softer (FRAME, 2026-12-31)
            sigma = min(abs(dz), abs(dz + fct.SLIDES["boardUm"]) + 60) / 40
            if sigma > 0.3:
                img = cv2.GaussianBlur(img, (0, 0), sigma)
            return img + halo
        img = np.full((H, W), 200.0, np.float32)
        vx, vy = fct.PLATE["via"]
        r, ang = np.hypot(P[0] - vx, P[1] - vy), np.arctan2(P[1] - vy, P[0] - vx)
        img[(r > 900) & (r < 4000) & ((ang * 12 / np.pi) % 2 < 0.6)] = 900
        rx, ry = fct.PLATE["rectHole"]
        rw, rh = fct.PLATE["rectHoleSize"]
        (ox, oy), g = fct.PLATE["roundHole"], fct.PLATE["viaGrid"]
        k = [np.clip(np.round((P[i] - g["first"][i]) / g["pitch"]), 0, g["n"] - 1) for i in (0, 1)]
        grid = np.hypot(P[0] - g["first"][0] - k[0] * g["pitch"], P[1] - g["first"][1] - k[1] * g["pitch"]) < 150
        img[(r < fct.PLATE["viaDiameter"] / 2) | ((abs(P[0] - rx) < rw / 2) & (abs(P[1] - ry) < rh / 2))
            | (np.hypot(P[0] - ox, P[1] - oy) < fct.PLATE["roundHoleDiameter"] / 2) | grid] = 30000
        sigma = abs(dz) / 40
        if sigma > 0.3:
            img = cv2.GaussianBlur(img, (0, 0), sigma)
        return img


class Objective:
    """Turret stub: like ObjectiveController, a switch without skipZ moves Z by the stored
    parfocal offset and X/Y by the stored parcentricity."""

    def __init__(self, stage, cam, lenses):
        self.stage, self.cam, self.lenses, self.req = stage, cam, lenses, 0
        self.inFocus, self.turnedAt = [], []
        self._currentObjective = 0

    def moveToObjective(self, slot, skipZ=False):
        cur = self._currentObjective
        if skipZ and cur is not None and cur != slot:
            self.turnedAt.append(self.stage.getPosition()["Z"])
        if not skipZ and cur is not None and cur != slot:
            self.stage.move(self.lenses[slot].focusZ - self.lenses[cur].focusZ, "Z", is_absolute=False)
            for i, ax in enumerate("XY"):
                self.stage.move(self.lenses[slot].xyOffset[i] - self.lenses[cur].xyOffset[i], ax, is_absolute=False)
        self.cam.slot = self._currentObjective = slot
        self.changed(slot)
        self.req += 1
        return {"accepted": True, "requestId": self.req}

    def getstatus(self):
        return {"slotConfigured": [lens.configured for lens in self.lenses], "isMovingObjective": False,
                "lastCompletedObjectiveRequestId": self.req}

    def sampleInFocus(self, z, at):
        self.inFocus.append({"x": at[0], "y": at[1], "z": z})

    def saveCurrentZPosition(self, slot):
        self.lenses[slot].focusZ = self.stage.getPosition()["Z"]


class SyncStage(Stage):
    """With Z-Stage Sync: the two Z lifts re-synchronise, so the tilt along Y goes (the
    lifts stand on one line along Y; a tilt along X stays)."""
    syncs = 0

    def zStageSyncProcedure(self, steps=None, speed=None):
        self.syncs += 1
        self.polls = 0
        self.tilt = (self.tilt[0], 0.0)

    def getZStageSyncState(self):
        self.polls += 1
        return {"active": self.polls < 2, "phase": "moving_out" if self.polls < 2 else "done", "message": ""}

    def cancelZStageSync(self):
        pass


def _answer_when_asked(ctrl, answer):
    """The operator: answer the run's question once it asks."""
    def run():
        for _ in range(2000):
            if (ctrl._status or {}).get("question"):
                ctrl.answerFrameCalibrationQuestion(answer)
                return
            threading.Event().wait(0.01)
    threading.Thread(target=run, daemon=True).start()


def _run_simulated(target="plate", two_objectives=False, z_in=-1, z_focus=Z_FOCUS, tilt=(0.0, 0.0),
                   settings=None, stage_cls=Stage, answer=None, expect="finished", stored_flip=None, before=None):
    """``stored_flip``: {slot: (Y, X)}, the flips of earlier calibrations, which the pixel
    calibration puts on the camera at every objective change, as on the rig. ``before``: how much
    higher the sample lay in an earlier calibration (µm): its foci and the working distances of the
    lenses are known, and the stage's Z limit counts during the run."""
    stage = stage_cls(z_in, z_focus, tilt)
    props = {}
    stage._positionerInfo = SimpleNamespace(managerProperties=props)
    cam = Camera(stage, slides=target == "slides")
    stored = {}                                       # objective id -> setCalibrationData kwargs
    pc = SimpleNamespace(
        _defaultDetectorName=lambda: "Cam", _validateCameraIntensity=lambda n: (True, ""),
        _restoreAppliedFlip=lambda n: None, raw=False,
        setCalibrationData=lambda **kw: stored.update({kw["objectiveId"]: kw}))

    def keep_raw(name, on):
        pc.raw = on
        if on:
            cam.flip = (False, False)

    def objective_changed(slot):
        if stored_flip and not pc.raw:
            cam.flip = stored_flip[slot]
    pc.keepRaw = keep_raw

    def set_offset(knownPosition, axis, currentDevicePosition=None):
        # the controller must pass the device position it verified itself: a fresh read can
        # carry another axis's position (UC2 firmware, rig 2026-11-02)
        assert currentDevicePosition is not None and abs(currentDevicePosition - stage.cmd[axis]) < 1e-6
        stage.offset[axis] = currentDevicePosition - knownPosition

    controllers = {"PixelCalibration": pc, "Positioner": SimpleNamespace(setStageOffsetAxis=set_offset)}
    master = SimpleNamespace(
        getController=controllers.get,
        positionersManager=SimpleNamespace(getAllDeviceNames=lambda: ["S"], __getitem__=None),
        detectorsManager=SimpleNamespace(getAllDeviceNames=lambda: ["Cam"], startAcquisition=lambda: 1,
                                         stopAcquisition=lambda h: None),
        lasersManager=SimpleNamespace(getAllDeviceNames=lambda: []))
    master.positionersManager = type("PM", (), {"getAllDeviceNames": lambda s: ["S"], "__getitem__": lambda s, k: stage})()
    master.detectorsManager = type("DM", (), {"getAllDeviceNames": lambda s: ["Cam"], "__getitem__": lambda s, k: cam,
                                              "startAcquisition": lambda s: 1, "stopAcquisition": lambda s, h: None})()

    ctrl = FrameCalibrationController.__new__(FrameCalibrationController)
    ctrl._master = master
    objective = ObjectiveInfo(slots=[
        Lens(name=f"{4 * m:.0f}x", magnification=4 * m, focusZ=-z_in * dz, cameras={"Cam": PS} if m == 1 else {})
        for m, dz in list(zip(MAG, DZ))[:2 if two_objectives else 1]])
    if before is not None:
        stage.setZTowardSample(z_in)
        for lens in objective.slots:
            lens.focusZ = z_focus + z_in * before - z_in * DZ[lens.slot]
            lens.workingDistanceMm = 16.0 if lens.magnification == 4 else 1.0
    stage.objectives = objective            # as the ObjectiveController hands them over
    master.objectiveManager = ObjectiveManager(objective)
    controllers["Objective"] = Objective(stage, cam, objective.slots)
    controllers["Objective"].changed = objective_changed
    ctrl._setupInfo = SimpleNamespace(
        frameCalibration={"settings": {"settleS": 0.0, "secondObjective": two_objectives, "target": target,
                                       "manualFocusFallback": False,       # fail, don't wait for a user
                                       "askZDirection": "never",           # nobody to ask
                                       **(settings or {})}},
        objective=objective, positioners={"S": SimpleNamespace(managerProperties=props)})
    ctrl._logger = SimpleNamespace(info=print, warning=print, error=lambda *a, **k: print(*a))
    ctrl._abort, ctrl._continue, ctrl._thread, ctrl._ctx = threading.Event(), threading.Event(), None, {}
    ctrl._figures, ctrl._diskReport = [], None
    ctrl._status = ctrl._newStatus("running")
    ctrl._saveSetup = lambda: None
    ctrl._writeReport = lambda: None
    if answer is not None:
        _answer_when_asked(ctrl, answer)
    ctrl._run()
    st = ctrl._status
    assert st["state"] == expect, (st["message"], [(s["name"], s["status"], s["detail"]) for s in st["steps"]])
    ctrl.props = props
    return ctrl, stage, cam, stored


def test_frame_calibration_recovers_simulated_frame():
    ctrl, stage, cam, stored = _run_simulated()
    st = ctrl._status
    # camera matrix in PixelCalibration's convention (= -inv(J))
    A = np.array(stored["0"]["affineMatrix"])[:, :2]
    assert np.allclose(A, -np.linalg.inv(J_TRUE), rtol=0, atol=2e-3), A
    # stage offset: the via is now at its plate coordinates. Positions are commanded ones;
    # arriving from the negative side leaves the carriage b/2 behind the command.
    via_dev = D0 + np.array([[math.cos(THETA), -math.sin(THETA)], [math.sin(THETA), math.cos(THETA)]]) @ fct.PLATE["via"]
    lag = np.array([BACKLASH["X"], BACKLASH["Y"]]) / 2
    assert np.allclose(np.array([stage.offset["X"], stage.offset["Y"]]) + fct.PLATE["via"], via_dev + lag, atol=2.0)
    res = st["result"]
    assert abs(res["placement"]["rotationDeg"] - math.degrees(THETA)) < 0.03, res["placement"]
    assert abs(res["backlash"]["X"] - BACKLASH["X"]) < 1.5 and abs(res["backlash"]["Y"] - BACKLASH["Y"]) < 1.5, res["backlash"]
    assert res["verifyUm"] < 3.0
    assert abs(res["focus"]["0"]["z"] - Z_FOCUS) <= 20, res["focus"]
    assert cam.parameters["exposure"].value == 40.0          # restored after the via work
    # report: figures with expected vs measured, as JPEG, and the PDF built from them
    titles = [f["title"] for f in ctrl._figures]
    for t in ("Main camera at the start", "Focus sweep, objective 0", "Via search: candidate 1",
              "Via centred and 3x3 grid, objective 0", "Plate placement: rect hole edges", "Via re-found by its plate coordinates"):
        assert t in titles, titles
    assert all(f["jpg"][:2] == b"\xff\xd8" and f["expected"] and f["measured"] for f in ctrl._figures)
    assert st["nFigures"] == len(ctrl._figures) and ctrl.getFrameCalibrationFigures()[0]["id"] == "01"
    assert ctrl.getFrameCalibrationReportPdf().body[:5] == b"%PDF-"


def test_frame_calibration_with_pinhole_slides():
    """The alternative target: pinhole slides in slots 1 and 4 of the 4-slide insert. No
    focus texture (the pinhole's light is found first), no overview landmark; slot 1's
    0.3 mm pinhole takes the via's place, the other pinholes give the placement. Both
    objectives: the second one's pixel size, parfocal and parcentric offsets, and the
    switch back with them applied. The stand was calibrated before, with a sample 300 µm higher:
    the Z limit from then counts from the start and refuses nothing that the run needs."""
    ctrl, stage, cam, stored = _run_simulated("slides", two_objectives=True, before=300)
    st, res = ctrl._status, ctrl._status["result"]
    assert res["target"] == "slides"
    for k in (0, 1):
        A = np.array(stored[str(k)]["affineMatrix"])[:, :2]
        assert np.allclose(A, -np.linalg.inv(MAG[k] * J_TRUE), rtol=0, atol=2e-3), (k, A)
    # via centred through objective k at device position via' - axis offset: xyOffsets[1] = -AXIS_OFF[1]
    assert np.allclose(res["xyOffsets"][1], -np.array(AXIS_OFF[1]), atol=3.0), res["xyOffsets"]
    assert abs(res["focus"]["1"]["z"] - (Z_FOCUS + DZ[1])) <= 15, res["focus"]
    # switching back moves Y by -200 µm, against the approach direction of every measured
    # position: the carriage then lags by the Y backlash (no compensation in the simulation)
    assert abs(res["switchBackUm"] - BACKLASH["Y"]) < 3.0, res["switchBackUm"]
    R = np.array([[math.cos(THETA), -math.sin(THETA)], [math.sin(THETA), math.cos(THETA)]])
    lag = np.array([BACKLASH["X"], BACKLASH["Y"]]) / 2
    assert np.allclose(np.array([stage.offset["X"], stage.offset["Y"]]) + fct.SLIDES["via"],
                       D0 + R @ fct.SLIDES["via"] + lag, atol=2.0)
    pl = res["placement"]
    assert abs(pl["rotationDeg"] - math.degrees(THETA)) < 0.02 and abs(pl["baselineScale"] - 1) < 1e-4, pl
    assert set(pl["slides"]) == {"1", "4"}, pl
    for v in pl["slides"].values():       # the simulated slides have their 0.2 mm pinhole at -y
        assert abs(v["rotationDeg"] - math.degrees(THETA)) < 0.05 and v["smallEnd"] == "-y", pl
    assert abs(res["focus"]["0"]["z"] - Z_FOCUS) <= 20, res["focus"]
    assert res["verifyUm"] < 3.0 and cam.parameters["exposure"].value == 40.0
    assert {x["name"]: x["status"] for x in st["steps"]}["axes"] == "skipped"
    assert {"Pinhole light found, objective 0", "Pinhole light found, objective 1"} <= {f["title"] for f in ctrl._figures}
    assert ctrl._master.getController("Objective").turnedAt == [0.0]        # with Z at its end switch
    assert ctrl.getFrameCalibrationReportPdf().body[:5] == b"%PDF-"
    # never shorter than minExposureMs (2 ms); the 0.3 ms pinhole search ran at a lower gain
    # instead, and the user's exposure and gain come back at the end
    exposures = [v for n, v in cam.log if n == "exposure"]
    assert min(exposures[:-1]) >= 2.0 and exposures[-1] == 40.0, exposures
    assert min(v for n, v in cam.log if n == "gain") < GAIN_MAX and cam.parameters["gain"].value == 1.0


def test_the_low_power_lens_comes_first_in_either_slot(monkeypatch):
    """FRAME, 2026-12-31: the 20x was in the turret's first slot. With 1 mm of working distance it would
    have searched the pinhole and travelled 90 mm in focus."""
    for name in ("MAG", "AXIS_OFF", "DZ"):
        monkeypatch.setitem(globals(), name, globals()[name][::-1])
    ctrl, stage, cam, stored = _run_simulated("slides", two_objectives=True, before=300)
    res = ctrl._status["result"]
    assert list(res["objectives"]) == ["1", "0"]
    assert ctrl._master.getController("Objective").turnedAt == [0.0]        # with Z at its end switch
    for k in (0, 1):
        A = np.array(stored[str(k)]["affineMatrix"])[:, :2]
        assert np.allclose(A, -np.linalg.inv(MAG[k] * J_TRUE), rtol=0, atol=2e-3), (k, A)
    assert np.allclose(res["xyOffsets"][0], -np.array(AXIS_OFF[0]), atol=3.0) and res["xyOffsets"][1] == [0, 0]
    assert abs(res["focus"]["1"]["z"] - Z_FOCUS) <= 20 and abs(res["focus"]["0"]["z"] - Z_FOCUS - DZ[0]) <= 15, res["focus"]


def test_the_second_objective_is_measured_without_its_old_flip():
    """FRAME, 2026-12-08: the turret change put the 20x's stored flip back on the camera in the
    middle of the run; its matrix came out mirrored against the 4x's."""
    ctrl, stage, cam, stored = _run_simulated("slides", two_objectives=True,
                                              stored_flip={0: (True, True), 1: (True, False)})
    assert {x["name"]: x["status"] for x in ctrl._status["steps"]}["objective1"] in ("ok", "warn")
    for k in (0, 1):
        A = np.array(stored[str(k)]["affineMatrix"])[:, :2]
        assert np.allclose(A, -np.linalg.inv(MAG[k] * J_TRUE), rtol=0, atol=2e-3), (k, A)


def test_nothing_of_a_failed_second_objective_is_stored():
    """The same run lost the pinhole at the 20x, said so, and stored its matrix as valid."""
    def lost(self, *args):
        raise fc.StepError("lost the via")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(FrameCalibrationController, "_storeParfocal", lost)
        ctrl, stage, cam, stored = _run_simulated("slides", two_objectives=True)
    res = ctrl._status["result"]
    assert "failed: Second objective" in ctrl._status["message"]
    assert list(stored) == ["0"] and list(res["objectives"]) == ["0"] and "xyOffsets" not in res
    assert [lens.xyOffset for lens in ctrl._lenses()] == [[0, 0], [0, 0]]


def test_a_second_objective_that_cannot_be_is_refused():
    J0 = np.array([[1.68, 0.02], [-0.02, 1.67]])
    assert fct.second_objective_problems(J0, 5 * J0) == []
    assert "mirrored" in fct.second_objective_problems(J0, 5 * J0 @ np.diag([1, -1]))[0]
    assert "square" in fct.second_objective_problems(J0, 5 * J0 @ np.diag([1, 1.055]))[0]
    turned = np.array([[0.0, -1.0], [1.0, 0.0]]) @ J0 * 5
    assert "turned by 90" in fct.second_objective_problems(J0, turned)[0]


def test_the_second_matrix_is_the_first_one_scaled():
    """2 µm of a stage step are 3 % of the 20x's grid: the first objective's matrix knows the axes better."""
    turn = np.array([[math.cos(0.01), -math.sin(0.01)], [math.sin(0.01), math.cos(0.01)]])
    J0 = np.array([[1.67, 0.01], [0.0, -1.68]])
    assert np.allclose(fct.scaled_matrix(J0, 4.5 * turn @ J0), 4.5 * turn @ J0)
    m, first = fct.J_metrics(fct.scaled_matrix(J0, 4.5 * J0 @ np.diag([0.97, 1.0]))), fct.J_metrics(J0)
    assert m["condition_number"] == pytest.approx(first["condition_number"], abs=1e-3)
    assert first["scale_x_um_per_pixel"] / m["scale_x_um_per_pixel"] == pytest.approx(4.5, rel=0.02)


def test_a_ragged_hole_larger_than_the_frame():
    """FRAME, 2026-12-31: the 0.25 mm pinhole through the 20x is as large as the frame, its edge is
    ragged and part of the light in it stays where the lamp is."""
    h, w, step = 1024, 1536, 240
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    lamp = 150 + 60 * np.exp(-((xx - 700) ** 2 + (yy - 500) ** 2) / 300 ** 2)
    imgs, true = [], []
    for gx in (-1, 0, 1):
        for gy in (-1, 0, 1):
            x0, y0 = w / 2 + gx * step, h / 2 + gy * step
            a = np.arctan2(yy - y0, xx - x0)
            r = 490 + 12 * np.sin(9 * a) + 8 * np.sin(23 * a + 1) + 25 * np.sin(2 * a)
            imgs.append((4 + lamp * (np.hypot(xx - x0, yy - y0) < r)).astype(np.uint8))
            true.append((gx * step, gy * step))
    shifts, match = fct.outline_shifts(imgs, 4)
    assert match > 0.3 and np.abs(shifts - true).max() < 2, (match, shifts)


def test_parfocal_offset_from_one_spot_on_a_tilted_stage():
    """FRAME 2026-12-04: the objective switch's Z offset came out wrong on a tilted stage. The
    second objective works on the 0.2 mm pinhole 19 mm from the via; 5 µm/mm of tilt along Y
    puts the focus there ~95 µm off the via's. Both objectives are focused on that spot, so
    the stored offset - what a switch moves Z by - is the true parfocal one."""
    ctrl, stage, cam, stored = _run_simulated("slides", two_objectives=True, tilt=(0.001, 0.005))
    res, oc = ctrl._status["result"], ctrl._master.getController("Objective")
    true_dz = -stage.zIn * (DZ[1] - DZ[0])
    foci = [lens.focusZ for lens in oc.lenses]
    assert abs(foci[1] - foci[0] - true_dz) < 10, (foci, true_dz)
    assert abs(res["parfocal"]["dzUm"] - true_dz) < 10 and abs(res["parfocal"]["atUm"][1] - fct.SLIDES["via"][1]) > 15000
    assert abs(res["objectives"]["1"]["z"] - res["objectives"]["0"]["z"] - true_dz) < 10, res["objectives"]


def test_z_tilt_measured_and_lifts_resynced():
    """Option measureTilt: the focus at the six pinholes gives the plane; the Z lifts 5 µm/mm x
    178 mm = 890 µm apart are re-synchronised (Z-Stage Sync), the plane measured again (only
    the tilt along X stays), and the first objective's focus at the via updated."""
    ctrl, stage, cam, stored = _run_simulated("slides", tilt=(0.001, 0.005), settings={"measureTilt": True},
                                              stage_cls=SyncStage)
    t = ctrl._status["result"]["tilt"]
    assert abs(t["before"]["slopeXUmPerMm"] - 1) < 0.2 and abs(t["before"]["slopeYUmPerMm"] - 5) < 0.2, t["before"]
    assert stage.syncs == 1 and t["before"]["fit"]["n"] == 6
    assert abs(t["after"]["slopeXUmPerMm"] - 1) < 0.2 and abs(t["after"]["slopeYUmPerMm"]) < 0.2, t["after"]
    via_dev = D0 + np.array([[math.cos(THETA), -math.sin(THETA)], [math.sin(THETA), math.cos(THETA)]]) @ fct.SLIDES["via"]
    z_via = Z_FOCUS + 0.001 * via_dev[0]          # after the sync: the X tilt only
    assert abs(ctrl._status["result"]["objectives"]["0"]["z"] - z_via) < 10, (ctrl._status["result"]["objectives"], z_via)
    assert {x["name"]: x["status"] for x in ctrl._status["steps"]}["tilt"] == "warn"    # X tilt: adjust by hand
    assert any(f["title"].startswith("Z tilt") for f in ctrl._figures)
    found = ctrl._master.getController("Objective").inFocus     # the Z limit follows the target's tilt
    assert found == [{k: p[k] for k in "xyz"} for p in t["after"]["points"]] and len(found) == 6


def test_z_tilt_on_the_plate_without_a_lift_sync():
    """The plate: focus on the via, the via grid and the hole edges. A stage without Z-Stage
    Sync reports the tilt and the advice, nothing else. 25 µm focus steps: the simulated plate
    blurs so fast that a focus between two 100 µm steps shows no clear peak (the other plate
    tests have their focus on a step)."""
    ctrl, stage, cam, stored = _run_simulated(tilt=(0.002, 0.003), settings={"measureTilt": True, "focusStepUm": 25})
    t = ctrl._status["result"]["tilt"]
    assert "after" not in t and t["before"]["fit"]["n"] == 5, t
    assert abs(t["before"]["slopeXUmPerMm"] - 2) < 0.2 and abs(t["before"]["slopeYUmPerMm"] - 3) < 0.2, t["before"]
    warnings = next(x for x in ctrl._status["steps"] if x["name"] == "tilt")["warnings"]
    assert any("no Z-Stage Sync" in w for w in warnings), warnings


def test_landmarks_and_go_to():
    """Go-to buttons: the slides' pinholes as Left/Right 1..3 along +y, the measured position
    where the last placement check found one; X/Y only, from -X/-Y; refused while busy."""
    names = list(fct.landmarks(fct.SLIDES))
    assert names == ["Left 1", "Left 2", "Left 3", "Right 1", "Right 2", "Right 3"]
    assert fct.landmarks(fct.SLIDES)["Left 1"][1] < fct.landmarks(fct.SLIDES)["Left 3"][1]
    assert list(fct.landmarks(fct.PLATE)) == ["Centre via", "Round hole", "Rect hole"]
    stage = Stage()
    ctrl = _bare_controller(stage, Camera(stage))
    found = {"slot 4, +19 mm": {"plate": [108450.0, 59620.0], "diameterUm": 395.0}}
    ctrl._setupInfo = SimpleNamespace(frameCalibration={"settings": {"target": "slides"},
                                                        "result": {"target": "slides", "placement": {"pinholes": found}}})
    ctrl._ctx = {}
    lm = ctrl.getFrameCalibrationPlate()["landmarks"]
    assert lm["Right 3"] == {"x": 108450.0, "y": 59620.0, "measured": True, "diameterUm": 395.0}
    assert lm["Right 1"]["measured"] is False and lm["Right 1"]["y"] == 40600 - 19000
    moves = []
    stage.move = lambda value, axis, **kw: moves.append((axis, value))
    ctrl._master.getController = lambda name: None
    assert ctrl.moveToFrameCalibrationLandmark("Right 3")["success"]
    assert moves == [("X", 108350.0), ("Y", 59520.0), ("X", 108450.0), ("Y", 59620.0)] and all(a != "Z" for a, _ in moves)
    assert not ctrl.moveToFrameCalibrationLandmark("Nowhere")["success"]
    stage.move, really = lambda **kw: "stopped", stage.move
    assert "ended with 'stopped'" in ctrl.moveToFrameCalibrationLandmark("Right 3")["error"]
    stage.move = really
    busy = SimpleNamespace(getExperimentStatus=lambda: {"status": "running"})
    ctrl._master.getController = lambda name: busy if name == "Experiment" else None
    r = ctrl.moveToFrameCalibrationLandmark("Right 3")
    assert not r["success"] and "experiment" in r["error"] and len(moves) == 4


def test_via_work_below_the_shortest_exposure_takes_less_gain():
    """The plate's via work runs at 0.1x the plate exposure; a plate lit for 11 ms makes that
    1.1 ms, below minExposureMs (2 ms). At 2 ms the via work must be as dark as 1.1 ms would make
    it - rays dark, the via a disc - so the gain comes down instead (ideally 16 x 1.1 / 2 = 8.8)."""
    stage = Stage()
    cam = Camera(stage)
    cam.bright = 5.0                     # its auto exposure: rays at ~30 % of full scale at 11 ms
    ctrl = _bare_controller(stage, cam)
    R = np.array([[math.cos(THETA), -math.sin(THETA)], [math.sin(THETA), math.cos(THETA)]])
    ray = D0 + R @ (np.array(fct.PLATE["via"]) + [1700.0, 0.0])          # among the rays
    stage.move(float(ray[0]), "X")
    stage.move(float(ray[1]), "Y")
    cam.setParameter("exposure", 11.0)
    ctrl._ctx.update(gainRun=GAIN_MAX, gainBase=GAIN_MAX, expBase=11.0,
                     plateContrast=fct.contrast_level(cam.getLatestFrame()) / 4095.0)
    ctrl._exposure(0.1)
    assert cam.parameters["exposure"].value == 2.0
    assert 5.3 <= cam.parameters["gain"].value <= 13.2, cam.parameters["gain"].value
    ctrl._exposure(0.5)                    # 5.5 ms: the plate's own gain again
    assert cam.parameters["exposure"].value == 5.5 and cam.parameters["gain"].value == GAIN_MAX


def test_tilt_prediction_stays_near_the_focus():
    """Three pinholes of one slide are nearly on a line: their plane put the next point's focus
    1 m away, and the sweep started there would drive Z into the sample. The plane counts only
    once the points span an area; any prediction stays within the limit of the via's focus."""
    left = [{"x": 19525, "y": 20764, "z": -1375}, {"x": 19458, "y": 39764, "z": -1283},
            {"x": 19392, "y": 58764, "z": -1189}]
    assert fct.predict_focus(left, 109524, 21078, -1280, 2000) == -1375        # the nearest point
    both = left + [{"x": 109524, "y": 21078, "z": -1288}]
    assert abs(fct.predict_focus(both, 109458, 40078, -1280, 2000) + 1195) < 10
    steep = [{"x": 0, "y": 0, "z": 0}, {"x": 20000, "y": 0, "z": 0}, {"x": 0, "y": 20000, "z": 5000}]
    assert fct.predict_focus(steep, 0, 100000, 0, 2000) == 2000
    assert fct.predict_focus([], 5, 5, -1280, 2000) == -1280


def test_spot_core_level_meters_the_hole_not_a_bright_edge():
    """FRAME 2026-12-04: metered on the frame's brightest pixels, a lit edge (or the hole's
    bright rim) set a too short exposure for the hole. The core of the spot nearest the
    image centre counts."""
    yy, xx = np.mgrid[0:600, 0:900]
    img = np.full((600, 900), 10.0)
    hole = np.hypot(xx - 450, yy - 300)
    img[hole < 120] = 1000.0
    img[(hole >= 105) & (hole < 120)] = 4000.0          # bright rim
    img[:, 850:] = 4095.0                                # a lit edge at the frame border
    assert abs(fct.spot_core_level(img) - 1000.0) < 1, fct.spot_core_level(img)
    assert fct.spot_core_level(np.full((600, 900), 10.0)) is None
    assert fct.full_scale(img.astype(np.uint16)) == 4095.0 and fct.full_scale(img.astype(np.uint8)) == 255.0


def test_the_halo_beside_a_hole_is_not_the_hole():
    """Beside the hole only its halo is in the frame, and may lie nearer to the centre than the hole does in
    the frames that show it (simulated 20x, 2026-12-31: peaks of 107 and 2750): centring led away from it."""
    at = np.zeros(2)
    hole = np.array([-400.0, 0.0])

    def find(img):
        x, y = 500 + hole - at
        return {"x": x, "y": y, "peak": 2750.0} if 0 <= x < 1000 else {"x": 490, "y": 490, "peak": 107.0}
    ctrl = SimpleNamespace(_move=lambda x, y: at.__setitem__(slice(None), (x, y)), _grab=lambda: np.zeros((1000, 1000)),
                           _trace=lambda *a, **k: None)
    u = np.array([150.0, 0.0])
    for _ in range(4):
        u = FrameCalibrationController._roughCentre(ctrl, u, 0, 1000, find=find, fracs=(0.3,))
    assert np.hypot(*(u - hole)) < 200, u


def test_pinhole_slides_on_a_rig_that_homes_z_to_minus():
    """FRAME 10 (2026-11-12): Z homes to -Z, the sample is towards +Z. The focus sweeps must
    go away from the end stop; towards -Z they stalled at once ("Z did not reach -234 µm
    (reads -134 µm)")."""
    ctrl, stage, cam, stored = _run_simulated("slides", two_objectives=True, z_in=1)
    res = ctrl._status["result"]
    assert res["zDirection"]["towardSample"] == "+Z"
    assert abs(res["focus"]["0"]["z"] + Z_FOCUS) <= 20, res["focus"]
    assert abs(res["focus"]["1"]["z"] + Z_FOCUS + DZ[1]) <= 15, res["focus"]
    for k in (0, 1):
        A = np.array(stored[str(k)]["affineMatrix"])[:, :2]
        assert np.allclose(A, -np.linalg.inv(MAG[k] * J_TRUE), rtol=0, atol=2e-3), (k, A)


def test_pinhole_focus_beyond_the_sweep_range():
    """FRAME 10 (2026-11-12): the slides' focus lies more than focusSearchUm (6 mm) from the
    homed Z. The sweep, still rising at its end, must go on to the peak instead of stopping
    there (it stored the sweep's end as focus, and the 20x then found no light)."""
    ctrl, stage, cam, stored = _run_simulated("slides", two_objectives=True, z_in=1, z_focus=-7500.0)
    res = ctrl._status["result"]
    assert abs(res["focus"]["0"]["z"] - 7500) <= 20, res["focus"]
    assert abs(res["focus"]["1"]["z"] - (7500 - DZ[1])) <= 15, res["focus"]


def test_the_rim_on_the_sample_side_of_a_pinhole():
    """Two sweeps of the 4x through the same hole (FRAME, 2026-12-31). Taking the highest peak, the second
    one would have sent the 20x, with 1 mm of working distance, 1.6 mm into the board."""
    z = np.arange(6000, 10201, 200)
    bright = [.150, .165, .185, .207, .235, .254, .199, .180, .190, .193, .198, .204, .210, .222, .226, .198, .176,
              .160, .147, .134, .123, .118]
    short = [.058, .066, .074, .085, .089, .089, .100, .117, .131, .141, .144, .156, .170, .170, .155, .132, .111,
             .097, .085, .075, .066, .058]
    assert fct.near_rim(z, bright, 1600) == (7000.0, 0.0)
    assert fct.near_rim(z, short, 1600) == (8400.0, 1600.0)         # the near one is only a shoulder: assumed
    assert fct.near_rim(-z, bright, 1600) == (-7000.0, 0.0)         # a stand that focuses towards -Z
    assert fct.near_rim(z, [.45 * v if x > 7400 else v for x, v in zip(z, bright)], 1600) == (7000.0, 1600.0)


def test_pinhole_focus_metric_is_exposure_invariant_and_peaks_at_focus():
    img = np.zeros((600, 900), np.float32)
    img[np.hypot(*np.mgrid[-300:300, -450:450]) < 120] = 1.0
    vals = [fct.pinhole_focus_metric(np.clip(cv2.GaussianBlur(img, (0, 0), sg) * k + 2, 0, 255).astype(np.uint8))
            for sg, k in ((40, 200), (10, 200), (1, 200), (1, 60))]
    assert vals[0] < vals[1] < vals[2] and abs(vals[3] / vals[2] - 1) < 0.15, vals
    assert fct.pinhole_focus_metric(np.full((600, 900), 120, np.uint8)) == 0.0        # evenly lit: no edge


def _bare_controller(stage, cam):
    """Controller wired to the simulated stage and camera, without a run."""
    from imswitch.imcontrol.controller.controllers.FrameCalibrationController import DEFAULT_SETTINGS
    ctrl = FrameCalibrationController.__new__(FrameCalibrationController)
    ctrl._master = SimpleNamespace(
        positionersManager=type("PM", (), {"getAllDeviceNames": lambda s: ["S"], "__getitem__": lambda s, k: stage})(),
        detectorsManager=type("DM", (), {"__getitem__": lambda s, k: cam})())
    ctrl._logger = SimpleNamespace(info=print, warning=print, error=print)
    ctrl._abort = threading.Event()
    ctrl._status = ctrl._newStatus("running")
    ctrl._figures, ctrl._diskReport = [], None
    ctrl._ctx = {"s": {**DEFAULT_SETTINGS, "settleS": 0.0}, "det": "Cam", "images": {}}
    cam.parameters["gain"].value = GAIN_MAX       # as the run's preflight leaves it
    stage.move(Z_FOCUS, "Z")
    return ctrl


def test_via_search_goes_on_after_a_false_candidate():
    """A disc that cannot be centred (10x, Pi 2026-11-03: a ray tip at the frame edge) is
    not the via: the search continues, and gives up with a clear message after five."""
    import pytest
    from imswitch.imcontrol.controller.controllers.FrameCalibrationController import StepError
    stage = Stage()
    ctrl = _bare_controller(stage, Camera(stage))
    R = np.array([[math.cos(THETA), -math.sin(THETA)], [math.sin(THETA), math.cos(THETA)]])
    via = D0 + R @ fct.PLATE["via"]
    tries = []

    def centre_on(x, y, hit, img):
        tries.append((x, y))
        if len(tries) == 1:
            raise StepError("lost the via")       # the first candidate is a false one
        return "fit"
    assert ctrl._searchVia(via, 600, 300, fct.PLATE["viaDiameter"] / PS, centre_on) == "fit"
    assert len(tries) == 2 and tries[0] != tries[1]
    assert sum(f["title"].startswith("Via search: candidate") for f in ctrl._figures) == 2

    def never(x, y, hit, img):
        raise StepError("lost the via")
    with pytest.raises(StepError, match="5 via candidates could not be centred"):
        ctrl._searchVia(via, 2000, 150, fct.PLATE["viaDiameter"] / PS, never)


def test_second_objective_focus_follows_the_first_to_another_holder():
    """The slide insert holds the sample at another height than the plate holder (rig
    2026-11-04: 450 µm). The second objective's sweep must start around the new height, not
    around the stored Z: that is its only protection against a short working distance."""
    ctrl = FrameCalibrationController.__new__(FrameCalibrationController)
    ctrl._ctx = {"slot0": 0, "obj": {}, "zConfig": [-4420.0, -5820.0]}
    assert ctrl._zHint(0) == -4420.0 and ctrl._zHint(1) == -5820.0        # nothing measured yet
    ctrl._ctx["obj"][0] = {"z": -3970.0}
    assert ctrl._zHint(1) == -5370.0


def test_pixel_size_from_stage_moves():
    """The configured magnification can be far off (Pi 2026-11-02: the "20x" is 2.5x the
    4x, not 5x). The pixel size is measured from stage moves tracked by image correlation:
    right from a 2.5x wrong guess over 2-D texture (the via), refused over 1-D texture
    (ray edges only) instead of returning a distorted value."""
    stage = Stage()
    ctrl = _bare_controller(stage, Camera(stage))
    R = np.array([[math.cos(THETA), -math.sin(THETA)], [math.sin(THETA), math.cos(THETA)]])
    via = D0 + R @ fct.PLATE["via"]                       # device = user here (offset 0)
    fov_wrong = min(H, W) * 2.5 * PS
    ps = ctrl._measurePixelSize(0, via, fov_wrong)
    assert ps is not None and abs(ps / PS - 1) < 0.02, ps
    assert ctrl._figures[-1]["ok"] and "2.50x the configured" in ctrl._figures[-1]["measured"], ctrl._figures[-1]
    rays = D0 + R @ (np.array(fct.PLATE["via"]) + [1700.0, 0.0])   # inside one ray: parallel edges only
    assert ctrl._measurePixelSize(0, rays, fov_wrong) is None


def test_the_direction_and_the_foci_of_a_first_calibration_give_the_z_limit():
    """Z homes away from the sample; the first focus lies towards it. The save step stores the
    direction on the stage and in the setup: with the foci that makes the Z limit."""
    ctrl, stage, cam, stored = _run_simulated("slides", two_objectives=True)
    assert ctrl._status["result"]["zDirection"] == {"towardSample": "-Z", "source": "focus sweep"}     # z_in = -1
    assert ctrl.props == {"zTowardSample": "negative"}
    foci = [r["z"] for r in ctrl._status["result"]["objectives"].values()]
    limit = stage.zLimit()
    assert len(foci) == 2 and abs(limit.z - (max(foci) - 300)) < 0.2        # no working distance is known
    assert (f"Z limit {limit.z:.0f} µm here, set by the {limit.lens.name} (working distance not set)"
            in ctrl._status["steps"][-1]["detail"])


def test_operator_confirms_the_z_direction_without_an_overview_camera():
    ctrl, stage, *_ = _run_simulated(settings={"askZDirection": "auto"}, answer="towards the sample")
    step = next(x for x in ctrl._status["steps"] if x["name"] == "zdirection")
    assert step["status"] == "ok" and "operator" in step["detail"]
    assert ctrl._status["question"] is None


def test_z_homing_towards_the_sample_stops_the_run():
    ctrl, stage, *_ = _run_simulated(settings={"askZDirection": "always"}, answer="away from the sample",
                                     expect="failed")
    assert "Z homes towards the sample" in ctrl._status["message"]
    assert ctrl.props == {}                                  # nothing stored
    assert stage.cmd["Z"] == 0.0                             # back at the end switch


def test_a_wrong_answer_is_refused():
    ctrl = FrameCalibrationController.__new__(FrameCalibrationController)
    ctrl._status, ctrl._continue = {"question": None}, threading.Event()
    assert not ctrl.answerFrameCalibrationQuestion("up")["success"]
    ctrl._status["question"] = {"text": "?", "choices": ["towards the sample", "away from the sample"]}
    assert not ctrl.answerFrameCalibrationQuestion("up")["success"]
    assert ctrl.answerFrameCalibrationQuestion("towards the sample")["success"] and ctrl._continue.is_set()


def test_an_objective_the_run_skips_keeps_its_stored_focus():
    """FRAME, 2026-12-22: after a run with the second objective switched off the 4x alone set the
    limit, and the 20x (its focus 14.5 mm further) could not reach its own focus."""
    ctrl, stage, *_ = _run_simulated(two_objectives=True, settings={"secondObjective": False}, before=100)
    assert list(ctrl._status["result"]["objectives"]) == ["0"]
    first, skipped = (lens.focusZ for lens in stage.objectives.slots)
    assert abs(first - Z_FOCUS) < 20 and abs(skipped - first - DZ[1]) < 0.1      # it moves along
    limit = stage.zLimit()
    assert limit.lens.name == "6x" and limit.z == skipped - 500      # half its working distance of 1 mm


def test_the_working_distance_bounds_the_first_focus_search():
    """While the stage has no Z limit, a lens with a known working distance is kept half of it past
    the focus it is expected at; afterwards nothing of that is left."""
    from imswitch.imcontrol.controller.controllers.FrameCalibrationController import StepError
    stage = Stage(z_in=1)
    ctrl = _bare_controller(stage, Camera(stage))
    ctrl._zHint = lambda slot: 7000.0
    ctrl._setupInfo = SimpleNamespace(objective=ObjectiveInfo(slots=[Lens(), Lens(name="20x", workingDistanceMm=1.0)]))
    ctrl._ctx["zIn"] = 1

    def sweep(slot, s, f, hint, wd):
        ctrl._move(z=7500)
        with pytest.raises(StepError, match="Z not moved: the 20x would come too close to the sample: .* Z 7500 µm"):
            ctrl._move(z=7510)
        ctrl._move(z=6000)          # back it may always go
        return hint
    ctrl._focusSweep = sweep
    assert ctrl._focus(1, {}, 1.0) == 7000.0
    ctrl._move(z=7510)
    stage.zLimit = lambda: "one of the stage's own"         # it does it better
    ctrl._focusSweep = lambda *args: ctrl._move(z=7600)
    ctrl._focus(1, {}, 1.0)


def test_a_focus_sweep_ends_at_the_limit_only_on_its_way_to_it():
    stage = Stage(z_in=1)
    ctrl = _bare_controller(stage, Camera(stage))
    stage._positionerInfo = SimpleNamespace(managerProperties={})
    stage.objectives = ObjectiveInfo(slots=[Lens(name="4x", magnification=4, focusZ=1000.0)])
    stage.setZTowardSample(1)
    assert ctrl._sweepZ(1000, 100, 9)[0][-1] == 1300
    stage.setZTowardSample(-1)          # a wrong direction: seen from there the sweep goes away from the sample
    assert ctrl._sweepZ(1000, 100, 9)[0][-1] == 1800


def test_a_stored_direction_that_the_focus_proves_wrong_is_corrected_at_once():
    stage = Stage(z_in=-1)
    stage._positionerInfo = SimpleNamespace(managerProperties={})
    ctrl = _bare_controller(stage, Camera(stage))
    ctrl._noteZDirection(-1500.0, 0.0, "focus sweep")       # nothing was stored: the save step does it
    assert not stage.zTowardSampleKnown
    stage.setZTowardSample(1)
    ctrl._noteZDirection(-1500.0, 0.0, "focus sweep")
    assert stage.zTowardSign == -1


def test_a_stop_ends_the_step_and_is_not_followed_by_a_second_try():
    from imswitch.imcontrol.controller.controllers.FrameCalibrationController import StepError
    stage, moves = Stage(), []
    ctrl = _bare_controller(stage, Camera(stage))
    stage.move = lambda value, **kw: moves.append(value) or "stopped"
    with pytest.raises(StepError, match="X was stopped"):
        ctrl._move(x=100, y=200, approach=0)
    assert moves == [100]


def test_a_homing_that_did_not_end_at_the_switch_stops_the_run():
    from imswitch.imcontrol.controller.controllers.FrameCalibrationController import StepError
    stage = Stage()
    ctrl = _bare_controller(stage, Camera(stage))
    stage.doHome = lambda axis, isBlocking: "timeout" if axis == "X" else "reached"
    with pytest.raises(StepError, match="X homing: timeout"):
        ctrl._step_homing({"homeTurret": False})


def test_a_refusal_by_the_lens_protection_says_how_to_go_on():
    from imswitch.imcontrol.controller.controllers.FrameCalibrationController import StepError
    from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError
    stage = Stage()
    ctrl = _bare_controller(stage, Camera(stage))

    def refuse(*args, **kwargs):
        raise StageLimitError("Move refused: too close.", "objectiveGuard")
    stage.move = refuse
    with pytest.raises(StepError, match="too close. After changing a lens"):
        ctrl._move(z=100)
    with pytest.raises(StepError, match=r"too close\.$"):       # under the holder: the foci are not the reason
        ctrl._move(x=100, approach=0)

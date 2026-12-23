"""SlideScannerController: overview camera calibration and the tray picture, on fakes.

The fake overview camera renders a synthetic tray as seen with the stage where it
stands, so calibration, capture positions, stage moves and stitching run end to end.
"""
import base64
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import HTTPException

from imswitch.imcommon.model import dirtools
from imswitch.imcontrol.controller.controllers import SlideScannerController as module
from imswitch.imcontrol.controller.controllers.SlideScannerController import (
    OverviewAnchor, OverviewCalibration, OverviewLight, SlideScannerController, StageCalibration,
    TrayCapture)
from imswitch.imcontrol.model import overview_camera as oc
from imswitch.imcontrol.model import overview_stitch as ovs

UPP, T0 = 50.0, -20000.0       # tray texture: 50 µm/px from stage (-20 mm, -20 mm)
M = np.array([[100.0, 0, -20000], [0, 100.0, -15000], [0, 0, 1]])  # 400 x 300 px, 40 x 30 mm
START = (18400.0, 40600.0)      # centre of slot 1


def _tray():
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 255, (2400, 1600)).astype(np.uint8)
    return cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 4), None, 0, 255, cv2.NORM_MINMAX)


class Stage:
    def __init__(self):
        self.x, self.y, self.moves = *START, []

    def getPosition(self):
        return {"X": self.x, "Y": self.y, "Z": 0.0}

    def move(self, value, axis, is_absolute=True, is_blocking=True):
        self.x, self.y = value
        self.moves.append(tuple(value))


class Camera:
    def __init__(self, stage, tray):
        self.stage, self.tray, self.n = stage, tray, 0

    def getLatestFrame(self, returnFrameNumber=False):
        self.n += 1
        to_tray = np.array([[1 / UPP, 0, -T0 / UPP], [0, 1 / UPP, -T0 / UPP], [0, 0, 1]])
        H = to_tray @ ovs.at_stage(M, (0, 0), (self.stage.x, self.stage.y))
        frame = cv2.warpPerspective(self.tray, H, (400, 300),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        return (frame, self.n) if returnFrameNumber else frame


class StageMap:
    picture = None

    def isStageMapBusy(self):
        return False

    def yieldLiveMap(self, reason=""):
        return False

    def setPrescanPicture(self, picture, bounds, umPerPx, source="microscope"):
        self.picture, self.bounds, self.source = picture, bounds, source

    def hasOverviewPrescan(self):
        return self.picture is not None and self.source == "overview"


class Devices(dict):
    def getAllDeviceNames(self):
        return list(self)


@pytest.fixture
def scanner(tmp_path, monkeypatch):
    monkeypatch.setattr(dirtools.UserFileDirs, "Root", str(tmp_path))
    stage, stage_map = Stage(), StageMap()
    master = SimpleNamespace(
        detectorsManager=Devices(Cam=object(), ObservationCamera=Camera(stage, _tray())),
        positionersManager=Devices(Stage=stage),
        experimentManager=SimpleNamespace(overviewCameraName=None),
        getController=lambda name: stage_map if name == "StageMap" else None)
    c = object.__new__(SlideScannerController)
    c._master, c._capturing, c._calibration = master, False, {"running": False}
    c._setupInfo = SimpleNamespace(frameCalibration=None)
    c._logger = SimpleNamespace(info=print, warning=print)
    return c, stage, stage_map


def _calibrate(c):
    pixels = [[20, 30], [380, 25], [390, 280], [15, 290], [200, 150], [100, 200]]
    stage = (ovs.apply(M, pixels) + START).tolist()
    return c.calibrateOverviewCamera(OverviewCalibration(
        pixels=pixels, stage=stage, stageX=START[0], stageY=START[1], width=400, height=300))


def test_uncalibrated_capture_is_refused(scanner):
    c, _, _ = scanner
    with pytest.raises(HTTPException) as e:
        c.captureTrayOverview(TrayCapture(slots=[1]))
    assert e.value.status_code == 409


def test_clicked_points_calibrate_and_the_tray_is_stitched_where_it_lies(scanner):
    c, stage, stage_map = scanner
    assert _calibrate(c)["rmsUm"] < 1.0
    assert np.allclose(c._mapping()["M"], M, atol=1e-6)
    out = c.captureTrayOverview(TrayCapture(slots=[1]))
    assert out["shots"] == 3 and out["shown"] == 1.0         # 76 mm of slot 1 in 30 mm views
    assert (stage.x, stage.y) == START and len(stage.moves) == 4   # 3 shots, then back
    b = stage_map.bounds
    assert b == {"minX": 3900.0, "maxX": 32900.0, "minY": 2600.0, "maxY": 78600.0}
    r0, c0 = int((b["minY"] - T0) / UPP), int((b["minX"] - T0) / UPP)
    h, w = stage_map.picture.shape
    truth = _tray()[r0:r0 + h, c0:c0 + w].astype(float)
    assert np.abs(stage_map.picture[2:-2, 2:-2] - truth[2:-2, 2:-2]).mean() < 3


def test_the_tray_picture_is_kept_and_cut_into_its_slides(scanner):
    c, _, stage_map = scanner
    assert c.getTrayOverview() == {"available": False} and c.traySlidePictures() == {}
    _calibrate(c)
    taken = c.captureTrayOverview(TrayCapture(slots=[1, 2]))
    again = c.getTrayOverview()                              # from disk: also after a restart
    assert again["available"] and again["bounds"] == taken["bounds"] and again["slots"] == [1, 2]
    slides = c.traySlidePictures()
    assert list(slides) == ["1", "2"]
    b = slides["2"]["stageBounds"]
    assert (b["minX"], b["maxX"], b["minY"], b["maxY"]) == (33900.0, 62900.0, 2600.0, 78600.0)
    cut = cv2.imdecode(np.frombuffer(base64.b64decode(slides["2"]["imageBase64"]), np.uint8), 1)[..., 0]
    whole = stage_map.picture[:, -cut.shape[1]:]
    assert cut.shape == (1520, 580) and np.abs(cut.astype(float) - whole).mean() < 4


def test_the_tray_picture_follows_another_stage_offset(scanner):
    """FRAME, 2026-12-17: taken with one setup, shown with another whose Y offset was 5 mm
    different, and the plate map had the slides 5 mm away from the lens."""
    c, stage, _ = scanner
    offset = {"X": -1026.9, "Y": 6184.4}
    stage.getStageOffsetAxis = lambda axis: offset[axis]
    _calibrate(c)
    before = c.captureTrayOverview(TrayCapture(slots=[1]))["bounds"]
    offset.update(X=-725.4, Y=1155.8)                      # user position = device - offset
    after = c.getTrayOverview()["bounds"]
    assert after["minX"] - before["minX"] == pytest.approx(-301.5)
    assert after["maxY"] - before["maxY"] == pytest.approx(5028.6)
    slide = c.traySlidePictures()["1"]["stageBounds"]
    assert slide["minY"] >= after["minY"] - 50


def test_the_plate_map_shows_the_tray_overview():
    from imswitch.imcontrol.controller.controllers.experiment_controller.overview_api import OverviewRegistrationMixin
    tray = {k: {"updatedAt": "2026-12-17T10:00:00", "source": "tray overview"} for k in "123"}
    c = object.__new__(type("Experiment", (OverviewRegistrationMixin,), {}))
    c._logger = SimpleNamespace(warning=print)
    c._master = SimpleNamespace(getController=lambda name: SimpleNamespace(traySlidePictures=lambda: tray))
    assert c.getOverviewOverlayData()["slides"] == tray
    assert c.getOverviewOverlayData(layout_name="96 wells")["slides"] == {}


def test_the_newer_calibration_wins(scanner):
    c, _, _ = scanner
    _calibrate(c)
    other = M.copy()
    other[0, 2] += 500
    c._setupInfo.frameCalibration = {"result": {
        "timestamp": "2999-01-01T00:00:00",
        "overview": {"camera": "ObservationCamera", "H": np.linalg.inv(other).tolist()}}}
    found = c._mapping()
    assert found["source"] == "FRAME calibration" and np.allclose(found["M"], other)
    c._setupInfo.frameCalibration["result"]["timestamp"] = "2000-01-01T00:00:00"
    assert c._mapping()["source"].startswith("points clicked")


# -- calibration with the stage -----------------------------------------------------------------
SIZE = (640, 400)
# a tilted, slightly distorted camera, ~100 µm/px; the pixel under the objective is not the centre
CAMERA = oc.CameraModel([[0.0105, 0.0003, 300.0], [-0.0002, 0.0095, 170.0], [1e-7, -2.5e-6, 1.0]],
                        SIZE, (-0.04, 0.02))


class LitCamera:
    """Sees the tray through CAMERA, multiplied by a white background with a dark seam."""

    def __init__(self, stage, tray):
        self.stage, self.tray, self.n, self.exposure, self.used = stage, tray, 0, 20.0, set()
        cols, rows = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
        self.offsets = CAMERA.to_offset(np.c_[cols.ravel(), rows.ravel()]).reshape(SIZE[1], SIZE[0], 2)
        self.white = np.full((SIZE[1], SIZE[0]), 0.9) - 0.0003 * np.abs(cols - 320)
        self.white[:120] *= 0.1            # no white behind the upper part
        self.white[280:290] *= 0.3         # a seam

    def getParameter(self, name):
        return self.exposure

    def setParameter(self, name, value):
        self.exposure = value

    def getLatestFrame(self, returnFrameNumber=False):
        self.n += 1
        self.used.add((self.exposure, self.stage.z))
        at = ((self.offsets + [self.stage.x, self.stage.y] - T0) / UPP).astype(np.float32)
        seen = cv2.remap(self.tray, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderValue=0)
        frame = np.repeat((seen * self.white).astype(np.uint8)[..., None], 3, axis=2)
        return (frame, self.n) if returnFrameNumber else frame


class LimitedStage(Stage):
    zTowardSampleKnown, zTowardSign = True, 1

    def __init__(self):
        super().__init__()
        self.z, self.zs, self.misread = 0.0, [], 0

    def getTravelLimitsUser(self):
        return {"X": {"min": 1000.0, "max": 127000.0, "enabled": True},
                "Y": {"min": -6000.0, "max": 82000.0, "enabled": True}}

    def getPosition(self):
        if self.misread:                    # the board reports another axis' value as Y
            self.misread -= 1
            return {"X": self.x, "Y": 24807.8, "Z": self.z}
        return {"X": self.x, "Y": self.y, "Z": self.z}

    def move(self, value, axis, is_absolute=True, is_blocking=True, speed=None):
        if axis == "Z":
            self.z = value
            self.zs.append(value)
            return
        super().move(value, axis)
        self.misread = 2 if len(self.moves) % 7 == 3 else 0


def _loaded_tray():
    """Clear glass with sections and print on it, 50 µm/px from (T0, T0)."""
    rng = np.random.default_rng(3)
    tray = np.full((2800, 3600), 230, np.uint8)
    for _ in range(900):
        x, y = int(rng.uniform(400, 3200)), int(rng.uniform(400, 2300))
        axes = (int(rng.uniform(4, 26)), int(rng.uniform(3, 14)))
        cv2.ellipse(tray, (x, y), axes, float(rng.uniform(0, 180)), 0, 360, int(rng.uniform(60, 190)), -1)
    return cv2.GaussianBlur(tray, (0, 0), 1.0)


@pytest.fixture
def lit(scanner):
    c, _, stage_map = scanner
    stage = LimitedStage()
    camera = LitCamera(stage, _loaded_tray())
    c._master.positionersManager["Stage"] = stage
    c._master.detectorsManager["ObservationCamera"] = camera
    return c, stage, camera, stage_map


def _run(c, stage, **request):
    return c._runStageCalibration(c._overviewCamera(), stage, StageCalibration(**request), {"done": 0})


def test_the_stage_calibrates_the_camera_and_the_tray_comes_out_even(lit):
    c, stage, camera, stage_map = lit
    out = _run(c, stage, exposureMs=10.0, speed=60000.0)
    assert out["rmsUm"] < 60 and out["frames"] == 30 and out["anchored"] is False
    assert (stage.x, stage.y) == START and stage.zs == [] and camera.exposure == 20.0
    # a detail known to the stage sets the pixel under the objective
    model = c._mapping()["model"]
    detail = np.array([60000.0, 40000.0])
    shown = model.to_offset(CAMERA.to_pixel([detail - START]))[0] + START
    c.anchorOverviewCamera(OverviewAnchor(pictureX=shown[0], pictureY=shown[1], stageX=detail[0], stageY=detail[1]))
    pixels = [[60, 150], [320, 200], [600, 180], [80, 380], [580, 380], [300, 170]]
    error = c._mapping()["model"].to_offset(pixels) - CAMERA.to_offset(pixels)
    assert np.linalg.norm(error, axis=1).max() < 150

    stage.z = 8000.0                                    # in focus: Z goes up for it and back
    camera.used.clear()
    taken = c.captureTrayOverview(TrayCapture(slots=[2]))
    assert taken["shown"] == 1.0 and taken["source"] == "stage motion" and taken["anchored"]
    assert stage.zs == [0.0, 8000.0] and camera.used == {(10.0, 0.0)} and camera.exposure == 20.0
    b, picture = stage_map.bounds, stage_map.picture[..., 0].astype(float)
    r0, c0 = int((b["minY"] - T0) / UPP), int((b["minX"] - T0) / UPP)
    truth = _loaded_tray()[r0:r0 + picture.shape[0], c0:c0 + picture.shape[1]].astype(float)
    assert abs(np.median(picture) - oc.WHITE) < 12      # clear glass, no seam, no shading
    inner = (slice(60, -60), slice(60, -60))
    assert np.corrcoef(picture[inner].ravel(), truth[inner].ravel())[0, 1] > 0.93


def test_a_capture_does_not_move_z_towards_the_objective(lit):
    c, stage, _, _ = lit
    stage.z = 3000.0
    _run(c, stage)
    stage.z = 0.0
    with pytest.raises(HTTPException) as e:
        c.captureTrayOverview(TrayCapture(slots=[1]))
    assert e.value.status_code == 409 and stage.zs == []


def test_the_frame_waits_for_the_slower_axis(lit):
    c, stage, _, _ = lit
    ys = iter(np.linspace(80000.0, -5000.0, 12))
    stage.getPosition = lambda: {"X": 1500.0, "Y": next(ys), "Z": 0.0}
    assert c._moveXY(stage, (1500.0, -5000.0)) == (1500.0, -5000.0)


def test_a_wrong_position_reading_is_read_again(lit):
    c, stage, _, _ = lit
    c.STANDSTILL_S = 0.3
    stage.moves = [None, None]
    assert c._moveXY(stage, (5000.0, 6000.0)) == (5000.0, 6000.0)
    stage.moves, stage.getPosition = [], lambda: {"X": 0.0, "Y": 0.0, "Z": 0.0}
    with pytest.raises(HTTPException):
        c._moveXY(stage, (5000.0, 6000.0))


# -- light of the overview pictures --------------------------------------------------------------
class Lamp:
    valueRangeMin, valueRangeMax = 0, 255

    def __init__(self, power, enabled):
        self.power, self.enabled = power, enabled

    def setValue(self, value):
        self.power = value

    def setEnabled(self, enabled):
        self.enabled = enabled


def test_the_calibration_shortens_an_exposure_that_saturates_the_white(lit, monkeypatch):
    c, stage, camera, _ = lit
    monkeypatch.setattr(type(c), "EXPOSURE_S", 0.0)
    camera.exposure, see = 40.0, camera.getLatestFrame

    def exposed(returnFrameNumber=False):              # 10 ms gives what the tests above see
        frame, n = see(returnFrameNumber=True)
        frame = np.clip(frame.astype(np.float32) * camera.exposure / 10.0, 0, 255).astype(np.uint8)
        return (frame, n) if returnFrameNumber else frame
    camera.getLatestFrame = exposed
    out = _run(c, stage)
    assert out["rmsUm"] < 60 and camera.exposure == 40.0       # as it was found
    used = c._mapping()["exposureMs"]
    assert 8.0 < used < 12.5
    assert c.captureTrayOverview(TrayCapture(slots=[1]))["shown"] == 1.0


@pytest.fixture
def lamps(lit, monkeypatch):
    """The lamp is on, the strip off; camera.lights: which were on, how bright, in each frame."""
    c, stage, camera, _ = lit
    lamps = Devices(Lamp=Lamp(100, True), Strip=Lamp(0, False))
    c._master.lasersManager = lamps
    monkeypatch.setattr(module.configfiletools, "loadOptions", lambda: (None, None))
    monkeypatch.setattr(module.configfiletools, "saveSetupInfo", lambda _, info: c.saved.append(info.experiment))
    c.saved, camera.lights, see = [], [], camera.getLatestFrame

    def look(**kw):
        camera.lights.append({n: lamp.power for n, lamp in lamps.items() if lamp.enabled})
        return see(**kw)
    camera.getLatestFrame = look
    return c, stage, camera, lamps


def test_overview_pictures_are_taken_in_their_own_light(lamps):
    c, stage, camera, lights = lamps
    c.snapOverviewCamera()                                    # none chosen: as it was set by hand
    assert camera.lights[-1] == {"Lamp": 100}
    assert c.setOverviewLight(OverviewLight(name="Strip", value=200)) == {"light": {"name": "Strip", "value": 200.0}}
    assert c.saved[-1].overviewLight == {"name": "Strip", "value": 200.0}
    for take in (c.snapOverviewCamera, lambda: _run(c, stage),
                 lambda: c.captureTrayOverview(TrayCapture(slots=[2]))):
        camera.lights.clear()
        take()
        assert camera.lights and all(on == {"Strip": 200} for on in camera.lights)
        assert lights["Lamp"].enabled and lights["Lamp"].power == 100
        assert not lights["Strip"].enabled and not c.isSlideScannerBusy()
    info = c.getSlideScannerInfo()["overviewCamera"]          # calibrated in this light
    assert info["light"] == {"name": "Strip", "value": 200.0} and info["lightChanged"] is False


@pytest.mark.parametrize("white, changed", [("overview_white.png", True), (None, False)])
def test_a_white_reference_belongs_to_its_light(lamps, white, changed):
    c = lamps[0]
    c._storeCalibration({"camera": "ObservationCamera", "M": M.tolist(), "white": white})   # from before
    assert c.getSlideScannerInfo()["overviewCamera"]["lightChanged"] is False
    c.setOverviewLight(OverviewLight(name="Strip", value=200))
    assert c.getSlideScannerInfo()["overviewCamera"]["lightChanged"] is changed
    c.setOverviewLight(OverviewLight())
    info = c.getSlideScannerInfo()["overviewCamera"]
    assert info["light"] is None and info["lightChanged"] is False


def test_the_chosen_light_must_exist(lamps):
    c, _, camera, lights = lamps
    assert {"name": "Strip", "min": 0, "max": 255} in c.getSlideScannerInfo()["overviewLights"]
    for name, value, status in (("Sun", 10, 404), ("Strip", 300, 422), ("Strip", 0, 422)):
        with pytest.raises(HTTPException) as e:
            c.setOverviewLight(OverviewLight(name=name, value=value))
        assert e.value.status_code == status
    assert c.saved == []
    c._setupInfo.experiment = SimpleNamespace(overviewLight={"name": "Sun"})      # from the setup file
    with pytest.raises(HTTPException) as e:
        c.snapOverviewCamera()
    assert e.value.status_code == 503 and "Sun" in e.value.detail
    assert camera.lights == [] and lights["Lamp"].enabled and not c.isSlideScannerBusy()


def test_a_snapshot_leaves_a_running_scan_its_light(lamps):
    c, _, camera, _ = lamps
    recording, controllers = SimpleNamespace(isRecording=lambda: True), c._master.getController
    c._master.getController = lambda name: recording if name == "Recording" else controllers(name)
    c.snapOverviewCamera()                                    # switches no light: allowed
    c.setOverviewLight(OverviewLight(name="Strip", value=200))
    camera.lights.clear()
    with pytest.raises(HTTPException) as e:
        c.snapOverviewCamera()
    assert e.value.status_code == 409 and camera.lights == []


def test_a_camera_on_automatic_exposure_gets_time_for_the_new_light(lamps, monkeypatch):
    c, _, camera, _ = lamps
    waits = []
    monkeypatch.setattr(module.time, "sleep", waits.append)
    c.setOverviewLight(OverviewLight(name="Strip", value=200))
    c.snapOverviewCamera()
    assert c.AUTO_EXPOSURE_S not in waits
    camera.getParameter = lambda name: "auto"
    c.snapOverviewCamera()
    assert c.AUTO_EXPOSURE_S in waits


def test_the_anchor_needs_a_stage_calibration(scanner):
    c, _, _ = scanner
    _calibrate(c)
    with pytest.raises(HTTPException) as e:
        c.anchorOverviewCamera(OverviewAnchor(pictureX=0, pictureY=0, stageX=100, stageY=0))
    assert e.value.status_code == 409


def test_a_click_in_the_live_overview_gives_the_stage_position_under_the_objective(scanner):
    c, stage, _ = scanner
    _calibrate(c)                                       # 100 µm/px, pixel (200, 150) under the objective
    out = c.overviewPixelToStage(x=300, y=150)
    assert out == pytest.approx({"x": START[0] + 10000, "y": START[1]}) and stage.moves == []
    half = c.overviewPixelToStage(x=150, y=125, width=200, height=150)   # a stream at half size
    assert half == pytest.approx({"x": START[0] + 10000, "y": START[1] + 10000})
    with pytest.raises(HTTPException) as e:             # 4:3 stream of a 16:10 camera
        c.overviewPixelToStage(x=10, y=10, width=200, height=200)
    assert e.value.status_code == 409


def test_a_click_in_the_live_overview_warns_away_from_the_calibrated_z(lit):
    c, stage, _, _ = lit
    _run(c, stage)                                      # at Z 0, not anchored
    assert "not anchored" in c.overviewPixelToStage(x=320, y=200)["warning"]
    stage.z = 8917.0
    assert "Z stands 8.9 mm" in c.overviewPixelToStage(x=320, y=200)["warning"]


def test_a_camera_at_another_size_says_what_to_set(lit):
    c, stage, camera, _ = lit
    _run(c, stage)
    grab = camera.getLatestFrame
    camera.getLatestFrame = lambda returnFrameNumber=False: (
        (grab()[0][:300, :400], camera.n) if returnFrameNumber else grab()[:300, :400])
    problems = c._overviewProblems(c._mapping())
    assert len(problems) == 1 and problems[0].startswith("The overview camera sends 400 x 300 px")
    assert f"captureWidth {SIZE[0]} and captureHeight {SIZE[1]}" in problems[0]
    with pytest.raises(HTTPException) as e:
        c.captureTrayOverview(TrayCapture(slots=[1]))
    assert e.value.status_code == 409 and "captureWidth" in e.value.detail


def test_without_a_known_z_direction_the_overview_says_why_it_does_not_move_z(lit):
    c, stage, _, _ = lit
    _run(c, stage)                                      # calibrated at Z 0
    stage.z, stage.zTowardSampleKnown = 8917.0, False
    problems = c._overviewProblems(c._mapping())
    assert len(problems) == 1 and "zTowardSample" in problems[0] and "move Z to 0 µm" in problems[0]
    with pytest.raises(HTTPException) as e:
        c.captureTrayOverview(TrayCapture(slots=[1]))
    assert e.value.detail == problems[0] and stage.zs == []
    stage.zTowardSampleKnown = True                     # away from the objective: it goes there itself
    assert c._overviewProblems(c._mapping()) == []


def test_slides_not_taken_again_stay_in_the_overview(scanner):
    c, _, stage_map = scanner
    _calibrate(c)
    c.captureTrayOverview(TrayCapture(slots=[1, 2]))
    assert stage_map.source == "overview"               # the plate map draws it as the overview
    first = c.getTrayOverview()
    camera = c._master.detectorsManager["ObservationCamera"]
    camera.tray = 255 - camera.tray                     # slide 2 looks different now
    out = c.captureTrayOverview(TrayCapture(slots=[2]))
    assert out["slots"] == [1, 2] and out["bounds"] == first["bounds"]
    assert set(out["slotTimes"]) == {"1", "2"}
    picture, b = stage_map.picture[..., 0].astype(float), stage_map.bounds
    truth = _tray()[int((b["minY"] - T0) / UPP):, int((b["minX"] - T0) / UPP):][:picture.shape[0], :picture.shape[1]]
    split = int((33900.0 - b["minX"]) / UPP)            # slot 2's area starts here
    end = truth.shape[1] - 10                           # the texture ends before slot 2 does
    inner = slice(10, -10)
    assert np.abs(picture[inner, 10:split - 10] - truth[inner, 10:split - 10]).mean() < 4          # slide 1 kept
    assert np.abs(picture[inner, split + 10:end] - (255 - truth[inner, split + 10:end])).mean() < 4   # slide 2 new
    assert list(c.traySlidePictures()) == ["1", "2"]


def test_the_overview_lines_up_with_the_microscope(lit):
    c, stage, _, stage_map = lit
    _run(c, stage)                                      # not anchored: the overview is mm off
    with pytest.raises(HTTPException) as e:
        c.alignOverviewWithMicroscope()
    assert e.value.detail == "Take an overview first."
    c.captureTrayOverview(TrayCapture(slots=[2]))
    with pytest.raises(HTTPException) as e:
        c.alignOverviewWithMicroscope()
    assert "no picture from the microscope" in e.value.detail
    # the microscope's picture of 8 x 12 mm of slot 2, at 10 µm/px, where the stage was
    x0, y0 = 44000.0, 30000.0
    tray = _loaded_tray()
    r, col = int((y0 - T0) / UPP), int((x0 - T0) / UPP)
    seen = cv2.resize(tray[r:r + 240, col:col + 160], (800, 1200), interpolation=cv2.INTER_CUBIC)
    put = {"minX": x0, "maxX": x0 + 8000.0, "minY": y0, "maxY": y0 + 12000.0}
    stage_map.microscopePicture = lambda upp: (seen, put, None, "last scan")
    before = c.getTrayOverview()["bounds"]
    out = c.alignOverviewWithMicroscope()
    assert out["success"] and out["reference"] == "last scan" and out["score"] > 0.8
    assert np.hypot(out["shiftX"], out["shiftY"]) > 300      # it was off
    after = c.getTrayOverview()["bounds"]                    # the picture moved along, no new one
    assert after["minX"] - before["minX"] == pytest.approx(out["shiftX"])
    assert stage_map.bounds["minY"] == pytest.approx(after["minY"])
    pixels = [[60, 150], [320, 200], [600, 180], [80, 380], [580, 380], [300, 170]]
    error = c._mapping()["model"].to_offset(pixels) - CAMERA.to_offset(pixels)
    assert np.linalg.norm(error, axis=1).max() < 150 and c._mapping()["anchored"]
    again = c.alignOverviewWithMicroscope()
    assert np.hypot(again["shiftX"], again["shiftY"]) < 60
    stage_map.microscopePicture = lambda upp: (np.full((1200, 800), 230, np.uint8), put, None, "prescan")
    with pytest.raises(HTTPException) as e:                  # clear glass: nothing to go by
        c.alignOverviewWithMicroscope()
    assert "not clearly on the overview" in e.value.detail


def test_the_calibration_follows_another_stage_offset(lit):
    c, stage, _, _ = lit
    offset = {"X": -1026.9, "Y": 6184.4}
    stage.getStageOffsetAxis = lambda axis: offset[axis]
    _run(c, stage)
    pixels = [[60, 150], [320, 200], [600, 180]]
    before = c._mapping()["model"].to_offset(pixels)
    offset.update(X=-725.4, Y=1155.8)                       # a new FRAME calibration
    after = c._mapping()["model"].to_offset(pixels)
    assert np.allclose(after - before, [-301.5, 5028.6], atol=0.1)


# -- the focus of one slide -----------------------------------------------------------------------
@pytest.fixture
def focusing(lamps):
    """The microscope around focusSlide: the engine's autofocus notes what it saw and answers z."""
    c, stage, _, lights = lamps
    camera, seen = Camera(stage, None), []
    camera.exposure = 100.0
    camera.getParameter = lambda name: camera.exposure
    camera.setParameter = lambda name, value: setattr(camera, "exposure", value)
    autofocus = SimpleNamespace(status={"state": "finished"})
    autofocus.getAutofocusStatus = lambda: autofocus.status
    experiment = SimpleNamespace(mDetector=camera, z=5512.4, getExperimentStatus=lambda: {})

    def search(af_kwargs, group_id=""):
        seen.append({**af_kwargs, "at": (stage.x, stage.y), "exposure": camera.exposure,
                     "lit": {n: lamp.power for n, lamp in lights.items() if lamp.enabled}})
        return experiment.z
    experiment._autofocus_following_edge = search
    objective = SimpleNamespace(getstatus=lambda: {
        "currentObjective": 0, "FOV": [3000, 2200], "slotConfigured": [True, True],
        "availableObjectivesNames": ["4x", "20x"], "availableObjectiveMagnifications": [4, 20],
        "availableObjectiveZPositions": [5500.0, 15400.0], "availableObjectivePixelSizes": [0.6, 0.12]})
    controllers = {"Experiment": experiment, "Autofocus": autofocus, "Objective": objective}
    c._master.getController = controllers.get
    return c, stage, camera, lights, experiment, autofocus, seen


def _focus(c, **profile):
    return c.focusSlide(module.FocusRequest(x=50000, y=30000, profile={"objectiveSlot": 1, **profile}))


def test_one_slide_is_focused_in_the_light_of_the_scan(focusing):
    c, _, camera, lights, _, _, seen = focusing
    out = _focus(c, light="Strip", intensity=70, exposureMs=12.0)
    assert out == {"z": 5512.4, "objectiveSlot": 0}          # measured with the 4x in the beam
    [search] = seen
    assert search["at"] == (50000, 30000) and search["exposure"] == 12.0
    assert search["lit"]["Strip"] == 70
    # a 4x searches ±150 µm; the lights are the caller's
    assert (search["af_range"], search["af_two_stage"], search["illuminationChannel"]) == (150.0, False, None)
    assert camera.exposure == 100.0 and not lights["Strip"].enabled and not c.isSlideScannerBusy()


@pytest.mark.parametrize("status, reason", [
    ({"state": "aborted"}, "stopped"),
    ({"state": "error", "lastQuality": {"peak_at_edge": True}}, "no pictures"),
    ({"state": "finished", "lastQuality": {"peak_at_edge": True}}, "above or below"),
    ({"state": "finished", "lastQuality": {"is_valid": False}}, "Nothing sharp"),
    ({"state": "finished", "lastQuality": {"peak_at_edge": True, "flat": True}}, "Nothing sharp"),
])
def test_a_slide_without_focus_says_why(focusing, status, reason):
    c, _, _, _, experiment, autofocus, _ = focusing
    experiment.z, autofocus.status = None, status
    with pytest.raises(HTTPException, match=reason) as e:
        _focus(c)
    assert e.value.status_code == 409 and not c.isSlideScannerBusy()


def test_the_plan_compares_the_foci_as_the_turret_moves_them(focusing):
    """With the 4x in the beam and the 20x to scan, the current Z counts as the 20x's focus."""
    c, stage, _, _, _, _, _ = focusing
    stage.z = 5510.0
    inst = c._instrument(1)
    assert (inst.slot, inst.z, inst.focus_z) == (1, 15410.0, {0: 5500.0, 1: 15400.0})

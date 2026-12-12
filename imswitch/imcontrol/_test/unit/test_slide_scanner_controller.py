"""SlideScannerController: overview camera calibration and the tray picture, on fakes.

The fake overview camera renders a synthetic tray as seen with the stage where it
stands, so calibration, capture positions, stage moves and stitching run end to end.
"""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import HTTPException

from imswitch.imcommon.model import dirtools
from imswitch.imcontrol.controller.controllers.SlideScannerController import (
    OverviewCalibration, SlideScannerController, TrayCapture)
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

    def setPrescanPicture(self, picture, bounds, umPerPx):
        self.picture, self.bounds = picture, bounds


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
    c._master, c._capturing = master, False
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
    assert out["shots"] == 3 and out["skipped"] == 0         # 78 mm of slot 1 in 30 mm views
    assert (stage.x, stage.y) == START and len(stage.moves) == 4   # 3 shots, then back
    b = stage_map.bounds
    assert b == {"minX": 2900.0, "maxX": 33900.0, "minY": 1600.0, "maxY": 79600.0}
    r0, c0 = int((b["minY"] - T0) / UPP), int((b["minX"] - T0) / UPP)
    h, w = stage_map.picture.shape
    truth = _tray()[r0:r0 + h, c0:c0 + w].astype(float)
    assert np.abs(stage_map.picture[2:-2, 2:-2] - truth[2:-2, 2:-2]).mean() < 3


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

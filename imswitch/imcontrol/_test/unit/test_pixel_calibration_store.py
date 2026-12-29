"""Where the calibration of a camera is kept, and what the camera gets from it: with the record of the
lens it looks through, or in PixelCalibration for a camera without one."""
import logging
import types

import pytest

from imswitch.imcontrol.controller.controllers.PixelCalibrationController import PixelCalibrationController
from imswitch.imcontrol.model.managers.ObjectiveManager import ObjectiveManager
from imswitch.imcontrol.model.SetupInfo import ObjectiveInfo
from imswitch.imcontrol.model.stage_limits import Objective

MIRRORED = [[0.6, 0.01, 0.0], [0.01, -0.6, 0.0]]


class Camera:
    flip, pixelSize = (False, False), 1.0

    def setFlipImage(self, y, x):
        self.flip = (y, x)

    def setPixelSizeUm(self, um):
        self.pixelSize = um


class Cameras(dict):
    def getAllDeviceNames(self):
        return list(self)


@pytest.fixture
def rig():
    """A 4x whose camera is mirrored, a 20x of which only the pixel size is known; (controller,
    cameras, lenses)."""
    cameras = Cameras(Wide=Camera(), ObservationCamera=Camera())
    info = ObjectiveInfo(slots=[Objective(name="4x", magnification=4, cameras={"Wide": MIRRORED}),
                                Objective(name="20x", magnification=20, cameras={"Wide": 0.12})])
    c = PixelCalibrationController.__new__(PixelCalibrationController)
    c._logger = logging.getLogger("test")
    c._setupInfo = types.SimpleNamespace(PixelCalibration=None, objective=info)
    c._objective = types.SimpleNamespace(_currentObjective=0)
    c._master = types.SimpleNamespace(detectorsManager=cameras, objectiveManager=ObjectiveManager(info),
                                      _controllersRegistry={"Objective": c._objective})
    c._pendingCalibration, c.currentObjective = {}, "0"
    c._applyCalibrations()
    return c, cameras, info.slots


def test_the_camera_follows_the_lens(rig):
    c, cameras, _ = rig
    assert cameras["Wide"].flip == (True, False) and cameras["Wide"].pixelSize == pytest.approx(0.6, abs=1e-3)
    c._objective._currentObjective = 1
    c._onObjectiveChanged()
    # nothing was measured with the 20x: the same camera is still mirrored
    assert cameras["Wide"].flip == (True, False) and cameras["Wide"].pixelSize == 0.12
    assert not c.getCalibrationData("Wide")["success"] and c.getCalibrationData("Wide", "0")["success"]


def test_a_calibration_is_kept_with_its_lens(rig):
    c, cameras, lenses = rig
    answer = c.setCalibrationData("Wide", [[-0.12, 0, 0], [0, 0.12, 0]], objectiveId="1", metrics={"rmse_um": 0.1})
    assert answer["success"] and answer["scaleXUmPerPixel"] == -0.12 and answer["metrics"]["rmse_um"] == 0.1
    assert lenses[1].cameras == {"Wide": [[-0.12, 0, 0], [0, 0.12, 0]]} and lenses[0].cameras == {"Wide": MIRRORED}
    assert cameras["Wide"].flip == (True, False)            # the 4x is in the beam
    status = c.getAvailableDetectors()
    assert status["detectors"][0] == {"detectorName": "Wide", "calibratedObjectives": ["0", "1"]}
    assert "disagree on the image flip" in status["flipWarnings"][0]
    assert c.deleteCalibration("Wide")["success"] and lenses[0].cameras == {} == lenses[0].calibrated
    assert cameras["Wide"].flip == (False, False) and cameras["Wide"].pixelSize == 1.0
    assert not c.deleteCalibration("Wide")["success"]


def test_the_overview_camera_has_one_calibration_for_all_lenses(rig):
    c, cameras, lenses = rig
    assert c.setCalibrationData("ObservationCamera", [[-30, 0, 0], [0, -30, 0]])["success"]
    assert c._setupInfo.PixelCalibration.cameras == {"ObservationCamera": [[-30, 0, 0], [0, -30, 0]]}
    assert not any("ObservationCamera" in lens.cameras for lens in lenses)
    assert cameras["ObservationCamera"].flip == (True, True) and cameras["ObservationCamera"].pixelSize == 30
    assert c.getPixelSizeUm("ObservationCamera", "1")["pixelSizeUm"] == 30


def test_a_corrected_pixel_size_keeps_the_directions(rig):
    c, cameras, lenses = rig
    c._pendingCalibration["Wide::0"] = {"affine_matrix": MIRRORED, "metrics": {}}
    answer = c.applyPendingCalibration("Wide", metrics={"scale_x_um_per_pixel": 0.3, "scale_y_um_per_pixel": -0.3})
    assert answer["success"] and not c._pendingCalibration
    assert lenses[0].pixelSizeUm("Wide") == pytest.approx(0.3)
    assert lenses[0].cameras["Wide"][0][1] == pytest.approx(0.005, abs=1e-5)
    assert cameras["Wide"].flip == (True, False)
    assert lenses[0].calibrated["Wide"].startswith("20")
    typed = lenses[0].withPixelSize("Wide", 0.6)
    assert typed["cameras"]["Wide"][1][1] == pytest.approx(-0.6, abs=1e-3) and typed["calibrated"] == {}

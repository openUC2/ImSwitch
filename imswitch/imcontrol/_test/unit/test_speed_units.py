"""An ESP32 stage counts its speed in motor steps/s: who works in µm/s has to convert (stepUm)."""
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from imswitch.imcontrol.controller.controllers import LightsheetController as lightsheet
from imswitch.imcontrol.controller.controllers.LightsheetController import LightsheetController
from imswitch.imcontrol.controller.controllers.OpticalFlowController import OpticalFlowController
from imswitch.imcontrol.model.managers.positioners.PositionerManager import stepUm


class Stage:
    """0.3125 µm per motor step, as on a FRAME. A move takes 0.3 s."""
    stepSizes = {"X": 0.3125, "A": -0.3125}

    def __init__(self):
        self.speeds = []

    def getPosition(self):
        return {"X": 0.0, "Y": 0.0, "A": 0.0}

    def move(self, value, axis, speed=None, **_):
        if speed is not None:
            self.speeds.append(speed)
            time.sleep(0.3)


def test_step_size():
    assert stepUm(Stage(), "A") == 0.3125           # the sign is the direction
    assert stepUm(Stage(), "Z") == stepUm(SimpleNamespace(), "X") == 1


def test_optical_flow_moves_at_its_um_per_s():
    asked = {}
    controller = MagicMock()
    controller._grabFreshFrame.return_value = (np.zeros((8, 8)), 1)
    controller._moveController.stages = Stage()
    controller._moveController.move_to_position.side_effect = lambda **move: asked.update(move)
    controller._moveController.is_target_reached.return_value = True
    OpticalFlowController._runMeasurement(controller, 100.0, 100.0, "X", 0, 1.0)
    assert asked["speed"] == 320                    # steps/s: 100 µm/s


def test_light_sheet_planes_are_as_far_apart_as_the_stage_moved(tmp_path, monkeypatch):
    saved, number = {}, iter(range(10000))
    monkeypatch.setattr(lightsheet, "save_image", lambda path, stack, *_, **kw: saved.update(kw, planes=len(stack)))
    controller = MagicMock(stages=Stage(), isLightsheetRunning=True)
    controller._newScanDir.return_value = str(tmp_path)
    controller._stageAffine.return_value = (np.eye(2), True)
    controller.detector.pixelSizeUm = [1, 0.5, 0.5]

    def frame():
        time.sleep(0.01)
        return np.zeros((4, 4), np.uint16), next(number)
    controller._latestFrameAndNumber.side_effect = frame
    params = lightsheet.LightsheetScanParameters(minPos=0, maxPos=300, speed=3200, axis="A", illuSource="LED", illuValue=1,
                                                 scanMode="continuous", storageFormat="tiff", experimentName="t")
    monkeypatch.setattr(lightsheet.time, "sleep", lambda s, sleep=time.sleep: sleep(min(s, 0.3)))
    LightsheetController._continuousScanWithZarrThread(controller, params)
    assert controller.stages.speeds == [3200]       # the stage gets its own unit
    # 3200 steps/s are 1000 µm/s: 0.3 s are about 300 µm, not 960
    assert saved["z_step_um"] * (saved["planes"] - 1) == pytest.approx(300, rel=0.2)

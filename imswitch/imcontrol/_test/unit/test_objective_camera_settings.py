"""Each objective keeps the camera exposure and gain it was last used with.

A 20x needs about 25 times the exposure of a 4x for the same light. Switching
from the 20x to a 4x prescan gave white frames, back to the 20x black ones
(FRAME, 2026-11-28).
"""
import logging
import threading
import types

from imswitch.imcontrol.controller.controllers.ObjectiveController import ObjectiveController
from imswitch.imcontrol.model.managers.ObjectiveManager import ObjectiveManager


def _info(**extra):
    return types.SimpleNamespace(
        pixelsizes=[0.6, 0.13], NAs=[0.1, 0.75], magnifications=[4, 20],
        objectiveNames=["4x", "20x"], objectivePositions=[29000, 0], zPositions=[6960, 17340],
        homeDirection=1, homePolarity=0, homeSpeed=20000, homeAcceleration=20000,
        moveSpeed=20000, calibrateOnStart=False, active=True, **extra)


class _Param:
    def __init__(self, value):
        self.value = value


class _Settings:
    def __init__(self, camera):
        self.camera = camera
        self.calls = []

    def setDetectorExposureTime(self, name, exposure):
        self.calls.append((name, "exposure", exposure))
        self.camera.parameters["exposure"].value = exposure

    def setDetectorGain(self, name, gain):
        self.calls.append((name, "gain", gain))
        self.camera.parameters["gain"].value = gain


def _controller(manager, exposure=0.25, gain=0.0):
    c = ObjectiveController.__new__(ObjectiveController)
    c._logger = logging.getLogger("test")
    c._configManager = manager
    c._currentObjective = 0
    c._isSlotConfigured = [True, True]
    c._objectiveNames = ["4x", "20x"]
    c._zPositions = [6960, 17340]
    c._positioner = None
    c._hasMotor = False
    c._setupInfo = types.SimpleNamespace(objective=types.SimpleNamespace(xyOffsets=None))
    c._moveMotorToSlot = lambda slot: True
    c._updatePixelSize = lambda: None
    c._moveStateLock = threading.Lock()
    c._pendingMoveRequestId = c._pendingTargetSlot = None
    c._isMovingObjective = False
    c.detector = types.SimpleNamespace(
        name="WidefieldCamera",
        parameters={"exposure": _Param(exposure), "gain": _Param(gain)})
    settings = _Settings(c.detector)
    c._master = types.SimpleNamespace(getController=lambda name: settings)
    return c, settings


def test_a_setup_without_stored_settings_has_none_per_slot():
    manager = ObjectiveManager(_info())
    assert manager.getObjectiveParameters(0)["exposure"] is None
    assert manager.getAllConfig()["availableObjectiveGains"] == [None, None]


def test_switching_keeps_the_leaving_lens_settings_and_restores_the_arriving_ones():
    manager = ObjectiveManager(_info(exposures=[None, 6.0], gains=[None, 2.0]))
    c, settings = _controller(manager, exposure=0.25, gain=0.0)

    c.moveToObjectiveThread(1)                      # 4x -> 20x

    assert manager.getObjectiveParameters(0)["exposure"] == 0.25   # the 4x's, kept
    assert settings.calls == [("WidefieldCamera", "exposure", 6.0),
                              ("WidefieldCamera", "gain", 2.0)]

    settings.calls.clear()
    c.detector.parameters["exposure"].value = 8.0   # operator brightened the 20x
    c.moveToObjectiveThread(0)                      # 20x -> 4x

    assert manager.getObjectiveParameters(1)["exposure"] == 8.0
    assert settings.calls[0] == ("WidefieldCamera", "exposure", 0.25)


def test_a_lens_without_stored_settings_leaves_the_camera_alone():
    manager = ObjectiveManager(_info())
    c, settings = _controller(manager)

    c.moveToObjectiveThread(1)

    assert settings.calls == []
    assert manager.getObjectiveParameters(0)["exposure"] == 0.25


def test_staying_on_the_same_lens_changes_nothing():
    manager = ObjectiveManager(_info(exposures=[1.0, 6.0]))
    c, settings = _controller(manager, exposure=0.3)

    c.moveToObjectiveThread(0)

    assert settings.calls == []
    assert manager.getObjectiveParameters(0)["exposure"] == 1.0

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
from imswitch.imcontrol.model.SetupInfo import ObjectiveInfo
from imswitch.imcontrol.model.stage_limits import Objective


def _manager(four={}, twenty={}):
    """``four``, ``twenty``: the camera settings stored for the lens."""
    return ObjectiveManager(ObjectiveInfo(slots=[
        Objective(name="4x", magnification=4, NA=0.1, turretA=29000, focusZ=6960, **four),
        Objective(name="20x", magnification=20, NA=0.75, focusZ=17340, **twenty)]))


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
    c._positioner = None
    c._hasMotor = False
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


def test_switching_keeps_the_leaving_lens_settings_and_restores_the_arriving_ones():
    manager = _manager(twenty=dict(exposureMs=6.0, gain=2.0))
    c, settings = _controller(manager, exposure=0.25, gain=0.0)

    c.moveToObjectiveThread(1)                      # 4x -> 20x

    assert manager.slots[0].exposureMs == 0.25      # the 4x's, kept
    assert settings.calls == [("WidefieldCamera", "exposure", 6.0),
                              ("WidefieldCamera", "gain", 2.0)]

    settings.calls.clear()
    c.detector.parameters["exposure"].value = 8.0   # operator brightened the 20x
    c.moveToObjectiveThread(0)                      # 20x -> 4x

    assert manager.slots[1].exposureMs == 8.0
    assert settings.calls[0] == ("WidefieldCamera", "exposure", 0.25)


def test_a_lens_without_stored_settings_leaves_the_camera_alone():
    manager = _manager()
    c, settings = _controller(manager)

    c.moveToObjectiveThread(1)

    assert settings.calls == []
    assert manager.slots[0].exposureMs == 0.25


def test_staying_on_the_same_lens_changes_nothing():
    manager = _manager(dict(exposureMs=1.0), dict(exposureMs=6.0))
    c, settings = _controller(manager, exposure=0.3)

    c.moveToObjectiveThread(0)

    assert settings.calls == []
    assert manager.slots[0].exposureMs == 1.0

"""Every picture of a scan is taken for it: none is missing, none is the last one again.

The live view and the scan share the camera. Closing the live view during a scan stopped it: the
FRAME's camera then gave no pictures (black fields), others the last picture again and again, and
the scan went on as if nothing had happened.
"""
import types

import numpy as np
import pytest

from imswitch.imcontrol.controller.controllers.AutofocusController import AutofocusController
from imswitch.imcontrol.controller.controllers.aufgaben.host import ImSwitchMicroscope
from imswitch.imcontrol.controller.controllers.experiment_controller.hardware_api import HardwareMixin


class _Camera:
    """A triggered camera like the FRAME's: one picture per snapSync() while it runs."""

    name = "Widefield"

    def __init__(self, running=True, counts=True, broken=0):
        self._running, self.counts, self.broken = running, counts, broken
        self.taken, self.log = 0, []

    def snapSync(self, timeout=None):
        if not self._running or self.broken > 0:
            return None
        self.taken += 1
        return np.full((2, 2), self.taken)

    def getFrameNumber(self):
        return self.taken if self.counts else -1

    def setTriggerSource(self, source):
        self.log.append(source)
        return True

    def startAcquisition(self):
        self.log.append("start")
        self._running, self.broken = True, self.broken - 1

    def stopAcquisition(self):
        self.log.append("stop")
        self._running = False


def _controller(camera, live=None):
    controller = HardwareMixin.__new__(HardwareMixin)
    controller.mDetector, controller.warnings = camera, []
    controller._logger = types.SimpleNamespace(debug=lambda *a: None, info=lambda *a: None,
                                               warning=controller.warnings.append)
    controller._getExposureTimeSec = lambda: 0.01
    controller._useTriggeredGrab = True
    controller._master = types.SimpleNamespace(getController=lambda name: live)
    return controller


def test_every_field_gets_a_new_picture():
    controller = _controller(_Camera())
    assert [controller.acquire_frame("LED")[0, 0] for _ in range(3)] == [1, 2, 3]
    assert controller.mDetector.log == []


def test_a_camera_stopped_under_the_scan_is_started_again():
    camera = _Camera()
    controller = _controller(camera)
    controller.acquire_frame("LED")
    camera._running = False                         # somebody closed the live view
    assert controller.acquire_frame("LED")[0, 0] == 2
    assert camera.log == ["stop", "start", "software"]      # triggered again, as before


def test_a_silent_camera_ends_the_run():
    controller = _controller(_Camera(broken=10))
    with pytest.raises(RuntimeError, match="sends no pictures"):
        controller.acquire_frame("LED")
    assert len(controller.warnings) == controller.GRAB_ATTEMPTS


def test_the_last_picture_again_is_not_a_picture_of_the_next_field():
    camera = _Camera()
    controller = _controller(camera)
    old = controller.acquire_frame("LED")
    snap = camera.snapSync
    camera.snapSync = lambda timeout=None: snap() if camera._running else old
    camera._running = False
    assert controller.acquire_frame("LED")[0, 0] == 2


def test_two_runs_of_one_picture_each():
    """The camera counts from the start again in every run: both pictures are number 1."""
    controller = _controller(_Camera())
    for _ in range(2):
        controller.mDetector.taken = 0
        controller._beginTriggeredAcquisition()
        assert controller.acquire_frame("LED")[0, 0] == 1
    assert controller.warnings == []


def test_a_camera_without_a_counter_is_taken_at_its_word():
    controller = _controller(_Camera(counts=False))
    assert [controller.acquire_frame("LED")[0, 0] for _ in range(2)] == [1, 2]
    controller.mDetector.getFrameNumber = None
    assert controller.acquire_frame("LED")[0, 0] == 3


@pytest.mark.parametrize("scanning, same, running, modes", [
    (True, True, True, []), (True, False, True, ["software", "continuous"]),
    (False, True, True, ["software", "continuous"]), (True, True, False, ["start", "stop"]),
    (False, True, False, ["start", "software", "continuous", "stop"])])
def test_an_autofocus_in_a_scan_leaves_its_camera_as_it_is(scanning, same, running, modes):
    """It used to end in free-running mode: the scan's own triggers failed from then on."""
    camera = _Camera(running=running)
    scan = _controller(camera if same else _Camera())
    scan._useTriggeredGrab = scanning
    autofocus = AutofocusController.__new__(AutofocusController)
    autofocus.camera = camera
    autofocus._AutofocusController__logger = scan._logger
    autofocus._master = types.SimpleNamespace(getController=lambda name: scan if name == "Experiment" else None)
    assert autofocus._beginTriggeredAcquisition() and autofocus.grabCameraFrame()[0, 0] == 1
    autofocus._endTriggeredAcquisition()
    assert camera.log == modes and autofocus._useTriggeredGrab is False and scan._useTriggeredGrab is scanning


@pytest.mark.parametrize("watched", [True, False])
def test_an_aufgaben_job_has_a_running_camera(watched):
    """Without a live view a job's pictures were None."""
    camera = _Camera(running=watched)
    scan = _controller(camera)
    host = ImSwitchMicroscope(types.SimpleNamespace(getController=lambda name: scan if name == "Experiment" else None), None)
    host.begin()
    assert host.snap()[0, 0] == 1
    host.end()
    assert camera.log == (["software", "continuous"] if watched else ["start", "software", "continuous", "stop"])


@pytest.mark.parametrize("started, live, stopped", [
    (True, None, True), (True, False, True), (True, True, False), (False, False, False)])
def test_the_camera_after_the_run(started, live, stopped):
    view = None if live is None else types.SimpleNamespace(isStreaming=lambda name: live and name == "Widefield")
    camera = _Camera()
    controller = _controller(camera, view)
    controller._startedAcquisitionForRun = started
    controller._stopCameraAfterRun()
    assert camera._running is not stopped
    assert controller._startedAcquisitionForRun is False

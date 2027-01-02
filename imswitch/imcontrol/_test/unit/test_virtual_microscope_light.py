"""Virtual microscope: one light channel does not switch another off; snaps are fresh; the camera
takes a picture for every software trigger."""
import time
from types import SimpleNamespace

import numpy as np

from imswitch.imcontrol._test.unit.simulated_stage import wait_for
from imswitch.imcontrol.model import DetectorInfo
from imswitch.imcontrol.model.managers.detectors.VirtualCameraManager import VirtualCameraManager
from imswitch.imcontrol.model.managers.rs232.VirtualMicroscopeManager import VirtualMicroscopy


def test_switching_one_source_off_keeps_the_other_on():
    scope = VirtualMicroscopy("smlm")
    light = scope.illuminator
    light.set_intensity(1, 300)        # LED
    light.set_intensity(2, 0)          # laser switched off afterwards
    assert light.get_intensity(1) == 300 and light.get_intensity() == 300
    light.set_intensity(2, 50)
    assert light.get_intensity() == 350 and light.intensity == 350


def test_get_last_returns_the_newest_queued_frame():
    camera = VirtualMicroscopy("smlm").camera
    camera.acquisition_active = True   # frames come from the queue, no producer thread here
    for n in range(3):
        camera.frame_queue.put((np.full((4, 4), n, np.uint16), n))
    frame, number = camera.getLast(returnFrameNumber=True)
    assert number == 2 and frame[0, 0] == 2 and camera.frame_queue.empty()
    camera.acquisition_active = False


def test_a_picture_for_every_software_trigger_and_none_without():
    scope, numbers = VirtualMicroscopy("smlm"), []
    camera = VirtualCameraManager(DetectorInfo(None, None, "VirtualCameraManager", {"virtcam": {}}, forAcquisition=True),
                                  "cam", rs232sManager={"VirtualMicroscope": SimpleNamespace(_camera=scope.camera)})
    camera.setFrameTap(lambda picture, number, timestamp: numbers.append(number))
    assert camera.setTriggerSource("Internal trigger")
    camera.startAcquisition()
    assert camera._running
    camera.getLatestFrame()                 # the live view asks for pictures all the time
    time.sleep(0.3)
    assert numbers == []
    for n in range(1, 4):
        camera.sendSoftwareTrigger()
        wait_for(lambda: len(numbers) == n)
        camera.getLatestFrame()
    assert numbers == [1, 2, 3]             # no gap: that would be a lost picture
    camera.setTriggerSource("External trigger")
    camera.sendSoftwareTrigger()
    time.sleep(0.3)
    assert len(numbers) == 3
    camera.setTriggerSource("Continuous")
    wait_for(lambda: len(numbers) > 5)
    camera.stopAcquisition()
    assert not camera._running

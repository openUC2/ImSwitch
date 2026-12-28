"""Frame taps of the camera drivers against fake SDKs: deep queues for a burst, none flushed."""
import collections
import logging
import threading
from types import SimpleNamespace

import numpy as np

import imswitch.imcontrol.model.interfaces.hikcamera as hik
from imswitch.imcontrol.model.interfaces.tucsencamera import CameraTucsen

log = logging.getLogger("test_frame_tap")
FRAME = np.zeros((4, 6), np.uint16)


def test_hik_queues_every_frame_for_a_burst_and_goes_back_to_the_newest():
    calls = []

    class Sdk:
        def __getattr__(self, name):
            def call(*args):
                calls.append((name, args))
                return 1 if name == "MV_CC_SetImageNodeNum" and args[0] > 30 else 0
            return call

    cam = object.__new__(hik.CameraHIK)
    cam.camera, cam._CameraHIK__logger = Sdk(), log
    cam.is_streaming, cam.isRGB, cam._bufferLock = False, False, threading.Lock()
    cam.SensorWidth, cam.SensorHeight, cam.DEBUG = 256, 256, False
    cam._hostRate = None
    for name in ("frame_buffer", "frameid_buffer", "triggerindex_buffer", "arrival_buffer"):
        setattr(cam, name, collections.deque(maxlen=3))
    got = []
    cam.setFrameTap(lambda frame, number, timestamp: got.append(number))
    cam.start_live()
    for n in range(10):
        cam._on_frame(FRAME, n, 0)
        cam.flushBuffer()               # live view and snaps do this
    assert got == list(range(10))       # more than the ring buffer holds
    names = [name for name, _ in calls]
    assert "MV_CC_ClearImageBuffer" not in names
    assert ("MV_CC_SetImageNodeNum", (30,)) in calls      # 400 was refused
    assert ("MV_CC_SetGrabStrategy", (hik.MV_GrabStrategy_OneByOne,)) in calls

    calls.clear()
    cam.is_streaming = False
    cam.setFrameTap(None)
    cam.start_live()
    assert ("MV_CC_SetImageNodeNum", (2,)) in calls
    assert ("MV_CC_SetGrabStrategy", (hik.MV_GrabStrategy_LatestImagesOnly,)) in calls
    assert "MV_CC_ClearImageBuffer" in [name for name, _ in calls]


def test_tucsen_unwraps_the_8_bit_index_so_a_lost_frame_leaves_a_gap():
    cam = object.__new__(CameraTucsen)
    cam._CameraTucsen__logger = log
    cam.SensorHeight, cam.SensorWidth, cam.global_frameid = 4, 6, 0
    cam.frame_buffer, cam.frameid_buffer = collections.deque(maxlen=5), collections.deque(maxlen=5)
    got = []
    cam.setFrameTap(lambda frame, number, timestamp: got.append(number))
    for index in (253, 254, 255, 0, 1, 4, 5):      # 2 and 3 are lost
        cam._on_frame_callback(FRAME, index, 0.0)
    assert np.diff(got).tolist() == [1, 1, 1, 1, 3, 1]
    got.clear()
    cam._last_index = None
    for _ in range(3):                             # a camera that does not count
        cam._on_frame_callback(FRAME, 0, 0.0)
    assert np.diff(got).tolist() == [1, 1]


def test_toupcam_deepens_both_sdk_queues_for_a_burst():
    from imswitch.imcontrol._test.unit.test_toupcam_lownoise import _make_camera
    from imswitch.imcontrol.model.interfaces.toupcamsdk import toupcam
    options = {}
    cam = _make_camera(SimpleNamespace(put_Option=options.__setitem__))
    cam.shape, cam.frame_buffer, cam.frameid_buffer = (512, 512), [], []
    front, back = (toupcam.TOUPCAM_OPTION_FRONTEND_DEQUE_LENGTH,
                   toupcam.TOUPCAM_OPTION_BACKEND_DEQUE_LENGTH)
    cam.setFrameTap(lambda *args: None)
    assert options[front] == options[back] == 512            # 256 MB of 512 x 512 x 16 bit
    cam.flushBuffer()
    assert toupcam.TOUPCAM_OPTION_FLUSH not in options
    cam.setFrameTap(None)
    assert (options[front], options[back]) == (4, 3)
    cam.flushBuffer()
    assert options[toupcam.TOUPCAM_OPTION_FLUSH] == 3

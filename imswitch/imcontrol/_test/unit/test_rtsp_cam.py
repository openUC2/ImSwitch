"""RTSPCamManager against a video file, which OpenCV's FFmpeg backend opens like a stream."""
import time

import cv2
import numpy as np
import pytest

from imswitch.imcontrol.model.SetupInfo import DetectorInfo
from imswitch.imcontrol.model.managers.detectors.RTSPCamManager import RTSPCamManager


def _manager(url, **props):
    info = DetectorInfo(analogChannel=None, digitalLine=None, managerName='RTSPCamManager',
                        managerProperties={'url': url, 'reconnectS': 0.1, 'timeoutS': 2, **props},
                        forAcquisition=True)
    return RTSPCamManager(info, 'Tele')


def _wait(condition, seconds=10):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def redVideo(tmp_path):
    """Twenty red frames of 64 x 48 px."""
    path = str(tmp_path / 'red.avi')
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    assert writer.isOpened()
    for _ in range(20):
        writer.write(np.full((48, 64, 3), (0, 0, 255), np.uint8))   # BGR
    writer.release()
    return path


def test_frames_arrive_in_rgb_with_the_streams_size(redVideo):
    manager = _manager(redVideo)
    try:
        assert manager.getLatestFrame().shape == (1080, 1920, 3)   # black until the first frame
        assert _wait(lambda: manager.getLatestFrame(returnFrameNumber=True)[1] > 0)
        frame, number = manager.getLatestFrame(returnFrameNumber=True)
        assert frame.shape == (48, 64, 3) and number > 0
        red, green, blue = frame[24, 32]
        assert red > 200 and green < 60 and blue < 60
        assert manager.shape == (64, 48) and manager.fullShape == (64, 48)
        assert manager.isRGB
        assert manager._running   # LiveViewController reads it before it streams
        # the file ends and is opened again: the frame number keeps counting
        assert _wait(lambda: manager.getLatestFrame(returnFrameNumber=True)[1] > 20)
    finally:
        manager.finalize()


def test_grey_frames(redVideo):
    manager = _manager(redVideo, isRGB=False)
    try:
        assert _wait(lambda: manager.getLatestFrame(returnFrameNumber=True)[1] > 0)
        assert manager.getLatestFrame().shape == (48, 64)
        assert not manager.isRGB
    finally:
        manager.finalize()


def test_no_stream_gives_a_black_frame_that_never_counts(tmp_path):
    manager = _manager(str(tmp_path / 'missing.avi'), width=320, height=240)
    try:
        time.sleep(0.5)
        frame, number = manager.getLatestFrame(returnFrameNumber=True)
        assert frame.shape == (240, 320, 3) and not frame.any() and number == 0
        assert manager.getCameraStatus()['isConnected'] is False
    finally:
        manager.finalize()

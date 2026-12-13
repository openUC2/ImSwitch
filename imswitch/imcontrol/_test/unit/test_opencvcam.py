"""The OpenCV webcam driver against a fake capture device (no camera needed)."""
import time

import numpy as np
import pytest

from imswitch.imcontrol.model.interfaces import opencvcam

B, G, R = 10, 20, 30      # what the fake camera delivers, in OpenCV's order


class FakeCapture:
    """cv2.VideoCapture as far as the driver uses it; ``log`` records open and set calls."""
    log = []

    def __init__(self, device, *_):
        self.props = {opencvcam.cv2.CAP_PROP_FRAME_WIDTH: 640, opencvcam.cv2.CAP_PROP_FRAME_HEIGHT: 480}
        self.released = False
        FakeCapture.log.append(("open", device))

    def isOpened(self):
        return not self.released

    def set(self, prop, value):
        self.props[prop] = value
        FakeCapture.log.append(("set", prop, value))
        return True

    def get(self, prop):
        return self.props.get(prop, 0)

    def getBackendName(self):
        return "V4L2"

    def read(self):
        time.sleep(0.005)
        w, h = int(self.props[opencvcam.cv2.CAP_PROP_FRAME_WIDTH]), int(self.props[opencvcam.cv2.CAP_PROP_FRAME_HEIGHT])
        frame = np.zeros((h, w, 3), np.uint8)
        frame[:] = (B, G, R)
        return True, frame

    def release(self):
        self.released = True


@pytest.fixture
def camera(monkeypatch):
    FakeCapture.log = []
    monkeypatch.setattr(opencvcam.cv2, "VideoCapture", FakeCapture)
    opened = []

    def make(**kwargs):
        cam = opencvcam.CameraOpenCV(0, **kwargs)
        opened.append(cam)
        return cam

    yield make
    for cam in opened:
        cam.close()


def next_frame(cam, timeout=3.0):
    """A frame grabbed after now."""
    n0, t0 = cam.frame_id_last, time.time()
    while cam.frame_id_last < n0 + 2 and time.time() - t0 < timeout:
        time.sleep(0.01)
    return cam.getLast()


def test_colour_frames_are_rgb(camera):
    cam = camera(isRGB=True)
    assert tuple(cam.getLast()[0, 0]) == (R, G, B)          # already after opening
    assert tuple(next_frame(cam)[0, 0]) == (R, G, B)


def test_grey_camera_averages_the_channels(camera):
    cam = camera(isRGB=False)
    frame = next_frame(cam)
    assert frame.ndim == 2 and frame[0, 0] == (B + G + R) // 3


def test_flip_follows_the_pixel_calibration(camera, monkeypatch):
    def read(self):
        time.sleep(0.005)
        frame = np.zeros((4, 6, 3), np.uint8)
        frame[0, 0] = 255
        return True, frame

    monkeypatch.setattr(FakeCapture, "read", read)
    cam = camera(isRGB=True)
    cam.setFlipImage(True, True)
    assert next_frame(cam)[-1, -1, 0] == 255

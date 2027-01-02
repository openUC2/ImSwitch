"""The OpenCV webcam driver against a fake capture device (no camera needed)."""
import sys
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


linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="device paths and V4L2: Linux")


@linux
def test_a_named_camera_or_none(camera, tmp_path):
    node = tmp_path / "usb-cam-video-index0"
    node.touch()
    camera(devicePath=str(node))
    assert ("open", str(node)) in FakeCapture.log
    FakeCapture.log = []
    with pytest.raises(RuntimeError):          # unplugged: no other camera in its place
        camera(devicePath=str(tmp_path / "unplugged"))
    assert not [e for e in FakeCapture.log if e[0] == "open"]


def test_size_is_asked_after_the_format(camera):
    cam = camera(isRGB=True, captureSize=(1280, 800))
    props = [e[1] for e in FakeCapture.log if e[0] == "set"]
    if sys.platform.startswith("linux"):       # elsewhere the driver leaves the format to the camera
        assert props.index(opencvcam.cv2.CAP_PROP_FOURCC) < props.index(opencvcam.cv2.CAP_PROP_FRAME_WIDTH)
    assert next_frame(cam).shape == (800, 1280, 3)
    assert (cam.SensorWidth, cam.SensorHeight) == (1280, 800)


class FakeV4L2:
    """V4L2Controls of a camera that forgets its settings when it is unplugged."""
    DEFAULTS = {"auto_exposure": 3, "exposure_time_absolute": 166, "white_balance_automatic": 1,
                "white_balance_temperature": 4600, "power_line_frequency": 0}
    values = {}

    def __init__(self, device):
        self.device = device

    def controls(self, refresh=False):
        return {k: {"min": 0, "max": 10000, "value": v} for k, v in FakeV4L2.values.items()}

    def has(self, name):
        return name in FakeV4L2.values

    def set(self, name, value):
        FakeV4L2.values[name] = int(round(value))
        return FakeV4L2.values[name]


@linux
def test_settings_are_sent_again_at_a_reopen(camera, monkeypatch, tmp_path):
    from imswitch.imcontrol.model.interfaces import v4l2_controls
    monkeypatch.setattr(v4l2_controls, "V4L2Controls", FakeV4L2)
    FakeV4L2.values = dict(FakeV4L2.DEFAULTS)
    node = tmp_path / "usb-cam-video-index0"
    node.touch()
    cam = camera(isRGB=True, devicePath=str(node), controls={"power_line_frequency": 1})
    for name, value in (("exposure", 10), ("exposure_mode", "manual"),
                        ("white_balance_temperature", 5000), ("awb_mode", "manual")):
        cam.setPropertyValue(name, value)
    fixed = {"auto_exposure": 1, "exposure_time_absolute": 100, "white_balance_automatic": 0,
             "white_balance_temperature": 5000, "power_line_frequency": 1}
    assert FakeV4L2.values == fixed
    FakeV4L2.values = dict(FakeV4L2.DEFAULTS)       # unplugged and back: the camera's own defaults
    cam.close()
    cam.start_live()
    assert FakeV4L2.values == fixed
    assert cam.getPropertyValue("awb_mode") == "manual"


def test_v4l2_names_and_requests():
    pytest.importorskip("fcntl")
    from imswitch.imcontrol.model.interfaces import v4l2_controls as v
    assert v.control_name("Exposure Time, Absolute") == "exposure_time_absolute"
    assert v.control_name("White Balance, Automatic") == "white_balance_automatic"
    # _IOWR('V', nr, struct) as in videodev2.h
    assert (v.VIDIOC_QUERYCTRL, v.VIDIOC_G_CTRL, v.VIDIOC_S_CTRL) == (0xC0445624, 0xC008561B, 0xC008561C)

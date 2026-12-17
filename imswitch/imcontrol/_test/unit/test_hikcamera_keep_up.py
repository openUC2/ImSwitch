"""HIK callback: the picture's flip is cheap, and a camera faster than the host is capped."""
import logging
import time

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

import imswitch.imcontrol.model.interfaces.hikcamera as hik  # noqa: E402


@pytest.mark.parametrize("flip", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("bayer", ["RG", "BG", "GB", "GR"])
def test_turning_the_mosaic_first_gives_the_same_picture(bayer, flip):
    ramp = np.add.outer(np.arange(64) * 2, np.arange(96)).astype(np.uint8)       # smooth, no symmetry
    raw = ramp.copy()
    raw[::2, ::2] //= 2                                                        # one colour differs
    code = getattr(cv2, f"COLOR_Bayer{bayer}2RGB")
    expected = cv2.cvtColor(raw, code)
    expected = expected[::-1] if flip[0] else expected
    expected = expected[:, ::-1] if flip[1] else expected
    out = hik.debayer(raw, code, flip)
    assert out.flags.c_contiguous and out.flags.owndata
    assert np.abs(out[4:-4, 4:-4].astype(int) - expected[4:-4, 4:-4]).max() <= 2


def test_flip_frame_mono16():
    frame = np.arange(24, dtype=np.uint16).reshape(4, 6)
    assert np.array_equal(hik.flip_frame(frame, (True, True)), frame[::-1, ::-1])
    assert np.array_equal(hik.flip_frame(frame, (True, False)), frame[::-1])
    assert hik.flip_frame(frame, (False, False)) is frame


@pytest.fixture
def cam():
    cam = object.__new__(hik.CameraHIK)
    cam._CameraHIK__logger = logging.getLogger("hik")
    cam.trigger_source, cam.frame_rate, cam._autoRate, cam.rates = "Continuous", -1, None, []

    def set_frame_rate(rate):
        cam.rates.append(rate)
        cam.frame_rate = rate
    cam.set_frame_rate = set_frame_rate
    return cam


def look(cam, frames, gaps, callback_ms, fps):
    s = {"frames": frames, "frame_gaps": gaps, "callback_ms_avg": callback_ms, "fps_callback": fps,
         "_gaps_before": getattr(cam, "before", 0)}
    cam._keepUp(s)
    cam.before = s["_gaps_before"]
    time.sleep(0.05)


def test_a_camera_the_host_cannot_follow_is_capped_and_let_go_again(cam):
    look(cam, 40, 30, 70.0, 14.0)                # the first frames: slow, says nothing yet
    assert cam.rates == []
    look(cam, 80, 160, 70.0, 14.2)
    assert len(cam.rates) == 1 and 11.0 < cam.rates[0] < 11.6
    assert cam.frame_rate == -1                  # what the user asked for stays
    look(cam, 120, 160, 70.0, 11.4)
    assert len(cam.rates) == 1                   # it keeps up: nothing to do
    look(cam, 160, 160, 14.0, 11.4)              # the load is gone
    assert len(cam.rates) == 2 and 49.0 < cam.rates[1] < 51.0


def test_a_triggered_camera_is_left_alone(cam):
    cam.trigger_source = "External trigger"
    look(cam, 80, 160, 70.0, 14.2)
    assert cam.rates == []

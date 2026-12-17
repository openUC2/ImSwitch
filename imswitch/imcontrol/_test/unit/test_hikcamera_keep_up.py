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
    cam.trigger_source, cam.frame_rate, cam._autoRate, cam._hostRate, cam.rates = "Continuous", -1, None, None, []

    def set_frame_rate(rate):
        cam.rates.append(rate)
        cam.frame_rate = rate
    cam.set_frame_rate = set_frame_rate
    return cam


def look(cam, frames, gaps, callback_ms, fps, lag=None, camera_fps=60.0):
    s = {"frames": frames, "frame_gaps": gaps, "callback_ms_avg": callback_ms, "fps_callback": fps,
         "_gaps_before": getattr(cam, "before", 0), "_late_before": getattr(cam, "late", None),
         "cam_lag_ms_now": lag, "resulting_fps": camera_fps}
    cam._keepUp(s)
    cam.before, cam.late = s["_gaps_before"], s["_late_before"]
    time.sleep(0.05)


def test_a_camera_the_host_cannot_follow_is_capped_and_settles(cam):
    look(cam, 40, 30, 70.0, 14.0)                # the first frames: slow, says nothing yet
    assert cam.rates == []
    look(cam, 80, 160, 70.0, 14.2)               # 60 fps offered, 14 taken
    assert len(cam.rates) == 1 and 9.8 < cam.rates[0] < 10.0      # 70 %: the queue drains
    assert cam.frame_rate == -1                  # what the user asked for stays
    look(cam, 120, 160, 70.0, 9.9, lag=400)      # still draining: wait
    look(cam, 140, 160, 70.0, 9.9, lag=300)
    assert len(cam.rates) == 1
    look(cam, 160, 160, 70.0, 9.9, lag=10)       # drained: up to 85 %
    assert len(cam.rates) == 2 and 12.0 < cam.rates[1] < 12.1
    look(cam, 200, 160, 70.0, 12.0, lag=10)      # keeps up there: stays
    assert len(cam.rates) == 2


def test_a_cap_that_was_still_too_high_comes_down_for_good(cam):
    look(cam, 80, 30, 11.5, 46.0)                # 59 fps offered, 46 taken (FRAME, 2026-12-17)
    look(cam, 120, 30, 11.5, 32.0, lag=10)       # drained: up to 39
    assert [round(r) for r in cam.rates] == [32, 39]
    look(cam, 160, 60, 11.5, 36.0)               # 39 was too many after all: 36 taken
    look(cam, 200, 60, 11.5, 25.0, lag=10)
    assert [round(r) for r in cam.rates] == [32, 39, 25, 31]
    assert max(cam.rates[2:]) < 36


def test_a_queue_that_grows_slowly_without_drops_is_seen_by_its_lag(cam):
    look(cam, 80, 0, 11.5, 57.8, lag=40)         # 58.9 fps offered, 57.8 taken: no drops
    assert cam.rates == []
    look(cam, 120, 0, 11.5, 57.8, lag=180)
    assert len(cam.rates) == 1 and 40.0 < cam.rates[0] < 41.5


def test_a_triggered_camera_is_left_alone(cam):
    cam.trigger_source = "External trigger"
    look(cam, 80, 160, 70.0, 14.2)
    assert cam.rates == []

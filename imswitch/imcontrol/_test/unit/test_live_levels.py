"""Levels, histogram, detail window and kept settings of the live view."""
import base64
import logging
import types

import cv2
import numpy as np

from imswitch.imcontrol.controller.controllers.LiveViewController import (
    BinaryStreamWorker, JPEGStreamWorker, LiveViewController, StreamParams)
from imswitch.imcontrol.model.live_levels import Levels, crop


def _frame(shape=(600, 800), black=120):
    """A dim camera image: black level, noise and one bright spot near the right edge."""
    frame = np.random.default_rng(1).normal(black, 3, shape).astype(np.uint16)
    frame[300:304, 700:704] = 900
    return frame


def _stream(worker_class, frame, count=1, **params):
    detector = types.SimpleNamespace(name="cam", pixelSizeUm=[1, 0.1, 0.1])
    worker = worker_class(detector, 50, StreamParams(**params))
    sent = []
    worker.sigStreamFrame.connect(sent.append)
    for _ in range(count):
        assert worker._captureAndEmit(frame)
    return sent


def _decode(text, flags=cv2.IMREAD_GRAYSCALE):
    return cv2.imdecode(np.frombuffer(base64.b64decode(text), np.uint8), flags)


def test_the_detail_window_stays_inside_the_frame():
    frame = np.arange(600 * 800).reshape(600, 800)
    assert crop(frame, 0)[1] == (0, 0, 800, 600)
    assert crop(frame, 256)[1] == (272, 172, 256, 256)
    view, where = crop(frame, 256, 1.0, 0.0)
    assert where == (544, 0, 256, 256) and view[0, 0] == 544
    assert crop(frame, 700)[1] == (50, 0, 700, 600)      # wider than the frame is high
    assert crop(frame, 5000)[1] == (0, 0, 800, 600)


def test_jpeg_levels_are_camera_counts():
    """The black level of the camera is subtracted and the histogram comes in counts."""
    message = _stream(JPEGStreamWorker, _frame(), subsampling_factor=1, jpeg_quality=95,
                      window_low=110, window_high=210)[0]["data"]
    image = _decode(message["image"])
    assert abs(np.median(image) - 25) < 4               # (120 - 110) / 100 * 255
    about = message["metadata"]
    assert about["levels"] == {"low": 110.0, "high": 210.0, "auto": False}
    histogram = about["histogram"]
    edges = np.linspace(histogram["from"], histogram["to"], 257)
    assert abs(edges[int(np.argmax(histogram["counts"]))] - 120) < 3
    assert histogram["from"] <= 110 and histogram["to"] >= 210
    assert histogram["top"] == 1023


def test_the_histogram_is_not_sent_with_every_frame():
    sent = _stream(JPEGStreamWorker, _frame(), count=3)
    assert [("histogram" in m["data"]["metadata"]) for m in sent] == [True, False, False]


def test_8_bit_cameras_have_levels_too():
    frame = np.full((100, 100), 60, np.uint8)
    plain = _stream(JPEGStreamWorker, frame, subsampling_factor=1)[0]["data"]
    stretched = _stream(JPEGStreamWorker, frame, subsampling_factor=1, window_low=50,
                        window_high=70)[0]["data"]
    assert abs(int(_decode(plain["image"])[50, 50]) - 60) < 3
    assert abs(int(_decode(stretched["image"])[50, 50]) - 127) < 4


def test_a_detail_window_comes_with_a_picture_of_the_whole_field():
    for worker in (JPEGStreamWorker, BinaryStreamWorker):
        sent = _stream(worker, _frame(), count=2, crop_size=128, crop_x=0.88, crop_y=0.5,
                       subsampling_factor=4)
        about = [m["data"]["metadata"] if worker is JPEGStreamWorker else m["metadata"]
                 for m in sent]
        assert about[0]["view"] == {"x": 640, "y": 236, "width": 128, "height": 128,
                                    "sensorWidth": 800, "sensorHeight": 600, "subsampling": 1}
        overview = _decode(about[0]["overview"])
        assert overview.shape == (200, 267) and overview.max() > 200
        assert "overview" not in about[1]           # not with every frame


def test_the_whole_field_needs_no_overview():
    about = _stream(JPEGStreamWorker, _frame(), subsampling_factor=4)[0]["data"]["metadata"]
    assert "overview" not in about and about["view"]["subsampling"] == 4


def test_automatic_subsampling_keeps_a_small_camera_region_sharp():
    steps = []
    for width in (3000, 1440, 1024, 512):
        for worker in (JPEGStreamWorker, BinaryStreamWorker):
            sent = _stream(worker, np.zeros((width, width), np.uint16))[0]
            about = sent["data"]["metadata"] if worker is JPEGStreamWorker else sent["metadata"]
            steps.append(about["view"]["subsampling"])
    assert steps == [4, 4, 2, 2, 1, 1, 1, 1]


def test_levels_follow_the_image_smoothly_but_a_new_light_at_once():
    levels, params = Levels(), StreamParams(auto_contrast=True)
    first = levels.window(_frame(), params)
    assert 105 < first[0] < 120
    assert abs(levels.window(_frame(black=122), params)[0] - first[0]) < 2
    assert levels.window(_frame(black=3000), params)[0] > 2900


def _controller(folder):
    ctl = LiveViewController.__new__(LiveViewController)
    ctl._logger = logging.getLogger("test_live_levels")
    ctl._activeStreams = {}
    ctl._streamParams = {p: StreamParams(protocol=p) for p in ("jpeg", "binary")}
    ctl._detectorParams = {}
    ctl._keptPath = lambda: str(folder / "liveview_streams.json")
    return ctl


def test_stream_settings_survive_a_restart_but_the_detail_window_does_not(tmp_path):
    ctl = _controller(tmp_path)
    ctl.setDetectorStreamParameters("cam", {"protocol": "binary", "subsampling_factor": 2,
                                            "crop_size": 256, "auto_contrast": True})
    later = _controller(tmp_path)
    later._detectorParams["cam"] = StreamParams(throttle_ms=33, broadcast_frames=False)
    later._loadKeptStreamParams()
    kept = later._detectorParams["cam"]
    assert (kept.protocol, kept.subsampling_factor, kept.auto_contrast) == ("binary", 2, True)
    assert kept.crop_size == 0 and kept.broadcast_frames is False


def test_a_broken_settings_file_is_ignored(tmp_path):
    ctl = _controller(tmp_path)
    (tmp_path / "liveview_streams.json").write_text("{not json")
    ctl._loadKeptStreamParams()
    assert ctl._detectorParams == {}


def test_clients_get_the_subsampling_in_use_not_the_word_for_automatic(tmp_path):
    ctl = _controller(tmp_path)
    ctl._master = types.SimpleNamespace(detectorsManager={"cam": types.SimpleNamespace(
        shape=(3000, 2000))})
    reported = ctl.getStreamParameters(detectorName="cam")
    assert reported["protocols"]["jpeg"]["subsampling_factor"] == 4
    worker = JPEGStreamWorker(types.SimpleNamespace(name="cam"), 50, StreamParams())
    worker._captureAndEmit(np.zeros((1600, 1600), np.uint16), 1)
    ctl._activeStreams["cam"] = ("jpeg", worker)
    reported = ctl.getStreamParameters()
    assert reported["protocols"]["jpeg"]["subsampling_factor"] == 2
    assert StreamParams().subsampling_factor == 0

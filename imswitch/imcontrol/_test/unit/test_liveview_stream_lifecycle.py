"""Live view with two cameras: a stream start or stop never leaves a worker that nobody can stop,
and a stopped worker sends no more frames."""
import logging
import threading
import time
import types

import numpy as np

from imswitch.imcommon.framework import Signal
from imswitch.imcontrol.controller.controllers.LiveViewController import (
    LiveViewController, StreamParams)


class _Detectors(dict):
    def getAllDeviceNames(self):
        return list(self)


class _CommChannel:
    sigUpdateStreamFrame = Signal(dict)
    sigUpdateImage = Signal(str, np.ndarray, bool, bool, float, bool)


class _Worker:
    sigStreamFrame = Signal(dict)
    sigUpdateFrame = Signal(str, np.ndarray, bool, bool, float, bool)

    def __init__(self):
        self._stopped = threading.Event()

    def run(self):
        self._stopped.wait(5)

    def stop(self):
        self._stopped.set()

    def enableFrameBroadcast(self, enable):
        pass


def _controller(create_delay_s=0.0):
    ctl = LiveViewController.__new__(LiveViewController)
    ctl._logger = logging.getLogger("test_liveview_stream_lifecycle")
    ctl._activeStreams, ctl._streamThreads, ctl._webrtc_peers = {}, {}, {}
    ctl._streamLock = threading.Lock()
    ctl._lifecycleLock = threading.RLock()
    ctl._streamParams = {"jpeg": StreamParams(protocol="jpeg")}
    ctl._detectorParams = {}
    camera = lambda: types.SimpleNamespace(_running=True, parameters={},  # noqa: E731
                                           stopAcquisition=lambda: None)
    ctl._master = types.SimpleNamespace(
        detectorsManager=_Detectors(Widefield=camera(), Observation=camera()))
    ctl._commChannel = _CommChannel()
    ctl.created = []

    def create_worker(detector, protocol, params):
        time.sleep(create_delay_s)  # a camera that takes a moment to set up
        worker = _Worker()
        ctl.created.append(worker)
        return worker

    ctl._createWorker = create_worker
    return ctl


def test_concurrent_starts_of_one_camera_make_one_worker():
    ctl = _controller(create_delay_s=0.1)
    gate = threading.Barrier(2)
    results = []

    def start():
        gate.wait()
        results.append(ctl.startLiveView("Widefield", "jpeg"))

    threads = [threading.Thread(target=start) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)

    assert sorted(r["status"] for r in results) == ["already_running", "success"]
    assert len(ctl.created) == 1
    assert ctl.stopLiveView("Widefield")["status"] == "success"
    assert ctl._activeStreams == {}


def test_a_stopped_worker_sends_no_more_frames():
    ctl = _controller()
    received = []
    ctl._commChannel.sigUpdateStreamFrame.connect(received.append)
    ctl.startLiveView("Widefield", "jpeg")
    ctl.startLiveView("Observation", "jpeg")
    widefield, observation = ctl.created

    widefield.sigStreamFrame.emit({"metadata": {"detector_name": "Widefield"}})
    ctl.stopLiveView("Widefield")
    widefield.sigStreamFrame.emit({"metadata": {"detector_name": "Widefield"}})  # late frame
    observation.sigStreamFrame.emit({"metadata": {"detector_name": "Observation"}})

    assert [m["metadata"]["detector_name"] for m in received] == ["Widefield", "Observation"]
    assert list(ctl._activeStreams) == ["Observation"]
    ctl.stopLiveView("Observation")

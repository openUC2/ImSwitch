"""Bursts: every frame the camera delivers is on disk, and a lost one is counted, never hidden."""
import threading
import time

import numpy as np
import pytest
import tifffile
import zarr

from imswitch.imcontrol.model.io.burst import BurstRecorder
from imswitch.imcontrol.model.io.recording_service import RecordingService


class _Camera:
    """Delivers numbered frames from its own thread, like a camera SDK."""
    name, shape, pixelSizeUm, dtype = "cam", (40, 30), [1, 0.1, 0.1], "uint16"
    parameters = {}

    def __init__(self, fps=2000, skip=(), shape=(30, 40), tap=True):
        self.fps, self.skip, self.frame_shape, self.has_tap = fps, set(skip), shape, tap
        self._running, self.tap, self.latest = False, None, (None, 0)

    def setFrameTap(self, tap):
        if tap is not None and self.tap is not None:
            raise RuntimeError("cam is already being recorded")     # as DetectorManager does
        self.tap = tap if self.has_tap else None
        return self.has_tap

    def startAcquisition(self):
        self._running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stopAcquisition(self):
        self._running = False

    def getLatestFrame(self, returnFrameNumber=False):
        return self.latest

    def _run(self):
        n, t0 = 0, time.perf_counter()
        while self._running:
            n += 1
            time.sleep(max(0, t0 + n / self.fps - time.perf_counter()))
            if n in self.skip:
                continue
            frame = np.full(self.frame_shape, n, np.uint16)
            self.latest = (frame, n)
            if self.tap is not None and self.has_tap:
                self.tap(frame, n, n * 500)


def _until(condition, timeout=60):
    """Wait for it, however slow the computer is (GitHub's are)."""
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.005)


@pytest.mark.parametrize("suffix", [".ome.tiff", ".ome.zarr"])
def test_every_frame_is_written_in_order(tmp_path, suffix):
    camera = _Camera()
    burst = BurstRecorder(camera, tmp_path / f"run{suffix}", n_frames=500,
                          pixel_size_um=0.1).start()
    assert burst.wait(60)
    status = burst.status()
    assert (status["received"], status["written"]) == (500, 500), status
    assert status["lostCamera"] == status["lostDisk"] == 0 and status["error"] is None
    assert not camera._running and camera.tap is None          # the camera is given back
    if suffix == ".ome.tiff":
        with tifffile.TiffFile(burst.path) as tif:
            assert tif.is_ome and tif.series[0].shape == (500, 30, 40)
            data = tif.asarray()
    else:
        data = zarr.open_group(str(burst.path), mode="r")["0"][:, 0, 0]
    assert np.array_equal(data[:, 0, 0], np.arange(data[0, 0, 0], data[0, 0, 0] + 500))
    rows = (tmp_path / "run_frames.csv").read_text().splitlines()
    assert len(rows) == 501 and rows[1].startswith(f"0,{data[0, 0, 0]},")


def test_lost_frames_are_counted(tmp_path):
    """A gap in the camera's numbers is lostCamera; a full queue is lostDisk."""
    burst = BurstRecorder(_Camera(skip=range(20, 25)), tmp_path / "a.ome.tiff",
                          n_frames=100).start()
    assert burst.wait(60) and burst.status()["lostCamera"] == 5

    slow = BurstRecorder(_Camera(), None, n_frames=300, queue_bytes=20 * 30 * 40 * 2,
                         on_frames=lambda frames, first: time.sleep(0.05)).start()
    assert slow.wait(60)
    status = slow.status()
    assert status["lostDisk"] > 0 and status["written"] + status["lostDisk"] == 300


def test_stops_after_a_time_by_hand_and_when_the_frame_changes(tmp_path):
    timed = BurstRecorder(_Camera(fps=200), tmp_path / "t.ome.tiff", duration_s=0.5).start()
    assert timed.wait(60) and 0 < timed.status()["written"] <= 101

    camera = _Camera(fps=200)
    manual = BurstRecorder(camera, tmp_path / "m.ome.tiff").start()
    _until(lambda: manual.status()["received"] > 10)
    assert manual.running and manual.stop()["written"] > 10
    assert len(tifffile.TiffFile(manual.path).pages) == manual.written

    camera = _Camera(fps=200)
    cropped = BurstRecorder(camera, tmp_path / "c.ome.tiff").start()
    _until(lambda: cropped.status()["received"])
    camera.frame_shape = (10, 10)
    assert cropped.wait(60) and "frame changed" in cropped.status()["error"]
    assert len(tifffile.TiffFile(cropped.path).pages) == cropped.written > 0


def test_a_camera_without_a_callback_is_polled(tmp_path):
    burst = BurstRecorder(_Camera(fps=100, tap=False), tmp_path / "p.ome.tiff", n_frames=50).start()
    assert burst.wait(60)
    status = burst.status()
    assert status["written"] == 50 and status["lossless"] is False


def test_a_polled_camera_that_still_shows_an_old_picture():
    """In trigger mode the newest picture may be from before the burst: it is not the first of it."""
    camera, taken = _Camera(tap=False), []
    camera._running, camera.latest = True, (np.full((3, 4), 7, np.uint16), 7)
    burst = BurstRecorder(camera, n_frames=2, on_frames=lambda frames, first: taken.extend(frames)).start()
    for number in (8, 9):
        time.sleep(0.05)
        camera.latest = (np.full((3, 4), number, np.uint16), number)
    assert burst.wait(60) and [int(frame[0, 0]) for frame in taken] == [8, 9]


def test_after_lost_frames_the_next_ones_keep_their_place():
    places, frames_seen = [], []

    def take(frames, first):
        places.extend(burst.place(i) for i in range(first, first + len(frames)))
        frames_seen.extend(int(frame[0, 0]) for frame in frames)
    burst = BurstRecorder(_Camera(skip=(3, 4, 10)), n_frames=20, on_frames=take)
    burst.start()
    assert burst.wait(60) and len(places) == 20
    assert places == [number - frames_seen[0] for number in frames_seen]


def test_recording_takes_every_camera_frame(tmp_path):
    """Live View's recording: no live stream runs here, the camera's frames are all there."""
    camera, service = _Camera(), RecordingService()

    class Detectors(dict):
        def getAllDeviceNames(self):
            return list(self)

    try:
        assert service.start_streaming(str(tmp_path / "rec"), Detectors(cam=camera),
                                       write_zarr=False, write_tiff=True)
        assert not service.start_streaming(str(tmp_path / "again"), Detectors(cam=camera))
        _until(lambda: service.get_status_dict()["cameras"]["cam"]["received"] > 200)
        live = service.get_status_dict()
        stats = service.stop_streaming()
    finally:
        service.shutdown()
    assert live["is_recording"] and live["cameras"]["cam"]["received"] > 0
    data = tifffile.imread(tmp_path / "rec" / "rec.ome.tiff")[:, 0, 0]
    assert len(data) == stats["frames"] > 200 and (np.diff(data.astype(int)) == 1).all()
    assert not service.is_recording and service.burst_status()["cam"]["lostCamera"] == 0


def test_a_second_recording_is_refused_and_the_first_goes_on(tmp_path):
    camera = _Camera()
    first = BurstRecorder(camera, tmp_path / "a.ome.tiff").start()
    with pytest.raises(RuntimeError, match="already"):
        BurstRecorder(camera, tmp_path / "b.ome.tiff").start()
    received = first.status()["received"]
    _until(lambda: first.status()["received"] > received)
    status = first.stop()
    assert status["received"] > received and status["lostCamera"] == 0
    assert not (tmp_path / "b.ome.tiff").exists()

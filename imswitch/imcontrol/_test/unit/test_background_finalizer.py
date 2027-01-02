"""Stitched images written in the background while the scan goes on.

The experiment finalized each scan area's writer on the workflow thread right
after handing its last frame to the frame saver: the stage stood still during
the export, and a frame still queued was missing from the stitched OME-TIFF
(a scan ending in the canvas's top row lost that row). BackgroundFinalizer
queues the finalize behind the area's frames and runs it on its own thread;
the scan waits only when the writer falls behind or free RAM runs low.
"""

import os
import threading
import time

import numpy as np
import pytest
import tifffile

from imswitch.imcontrol.model.aufgaben.storage import ImageSpec, NgffImage
from imswitch.imcontrol.model.io.background_finalizer import BackgroundFinalizer
from imswitch.imcontrol.model.io.frame_save_worker import FrameSaveWorker
from imswitch.imcontrol.model.io.ome_writers.ome_writer import (
    OMEFileStorePaths, OMEWriter, OMEWriterConfig,
)

H, W, N = 48, 64, 3
GB = 1024 ** 3


class _Log:
    def __init__(self):
        self.lines = []

    def __getattr__(self, level):
        return lambda text, *a, **k: self.lines.append((level, str(text)))


def _area(tmp_path, name="area0"):
    cfg = OMEWriterConfig(write_zarr=False, write_stitched_tiff=True, pyramid=False)
    positions = [(x * W, y * H) for y in range(N) for x in range(N)]
    writer = OMEWriter(OMEFileStorePaths(str(tmp_path / name)), (H, W), (N, N), (0, 0, W, H),
                       cfg, logger=_Log(), tile_positions=positions)
    return writer, positions


@pytest.fixture
def saver():
    s = FrameSaveWorker(maxsize=32)
    yield s
    s.stop(drain=True, timeout=5)


def test_the_export_waits_for_frames_still_queued(tmp_path, saver):
    """Bottom-up scan, slow disk: the last row reaches the stitched image."""
    writer, positions = _area(tmp_path)
    finalizer = BackgroundFinalizer(saver, max_pending=2, reserve_bytes=0)

    def slow_write(frame, meta):
        time.sleep(0.03)                       # the disk is slower than the scan
        return writer.write_frame(frame, meta)

    for i, (x, y) in reversed(list(enumerate(positions))):   # ends in row 0
        frame = np.full((H, W), 100 + i, dtype=np.uint16)
        saver.submit(slow_write, frame, {"x": x, "y": y})
    assert saver.pending() > 0                 # frames still queued at the hand-over
    assert finalizer.schedule(writer)
    assert finalizer.wait_idle(timeout=30)

    img = tifffile.imread(os.path.join(writer.file_paths.base_dir, "stitched.ome.tif")).squeeze()
    for i, (x, y) in enumerate(positions):
        assert img[y + H // 2, x + W // 2] == 100 + i
    assert not os.path.exists(os.path.join(writer.file_paths.base_dir, ".canvas.ome.zarr"))
    assert finalizer.status()["stitchedDone"] == 1


class _SlowWriter:
    def __init__(self, name, gate=None, fail=False):
        self.name, self.gate, self.fail = name, gate, fail
        self.finalized = threading.Event()
        self.file_paths = type("P", (), {"base_dir": f"/data/{name}"})()

    def finalize(self, memory_budget=None):
        if self.gate is not None:
            self.gate.wait(5)
        if self.fail:
            raise RuntimeError("disk full")
        self.finalized.set()


def test_the_scan_waits_when_too_many_areas_are_being_written(saver):
    gate = threading.Event()
    finalizer = BackgroundFinalizer(saver, max_pending=1, reserve_bytes=0)
    assert finalizer.schedule(_SlowWriter("a", gate))
    second = threading.Thread(target=finalizer.schedule, args=(_SlowWriter("b"),))
    second.start()
    second.join(0.3)
    assert second.is_alive()                   # the workflow waits at the hand-over
    gate.set()
    second.join(5)
    assert not second.is_alive()
    assert finalizer.wait_idle(timeout=5)
    assert finalizer.status()["stitchedDone"] == 2


def test_a_stop_ends_the_wait_without_handing_over(saver):
    gate = threading.Event()
    finalizer = BackgroundFinalizer(saver, max_pending=1, reserve_bytes=0)
    finalizer.schedule(_SlowWriter("a", gate))
    later = _SlowWriter("b")
    assert finalizer.schedule(later, should_stop=lambda: True) is False
    gate.set()
    assert finalizer.wait_idle(timeout=5)
    assert not later.finalized.is_set()        # the run's cleanup finalizes it


def test_a_failed_area_does_not_stop_the_next_one(saver):
    log = _Log()
    finalizer = BackgroundFinalizer(saver, logger=log, max_pending=2, reserve_bytes=0)
    ok = _SlowWriter("ok")
    finalizer.schedule(_SlowWriter("bad", fail=True))
    finalizer.schedule(ok)
    assert finalizer.wait_idle(timeout=5)
    assert ok.finalized.is_set()
    assert finalizer.status()["errors"] == ["bad: disk full"]
    assert any(level == "error" and "disk full" in text for level, text in log.lines)


class _FakeSaver:
    def __init__(self, busy=True):
        self._busy = busy

    def busy(self):
        return self._busy

    def pending(self):
        return 3 if self._busy else 0

    def submit(self, fn, *args, **kwargs):
        fn(*args)


def test_imaging_waits_for_free_memory_while_the_writer_works():
    free = {"bytes": 1 * GB}
    saver = _FakeSaver(busy=True)
    log = _Log()
    finalizer = BackgroundFinalizer(saver, logger=log, reserve_bytes=1 * GB,
                                    available_bytes=lambda: free["bytes"])
    threading.Timer(0.3, lambda: free.update(bytes=2 * GB)).start()   # the writer catches up
    waited = finalizer.wait_for_memory(100 * 1024 ** 2)
    assert waited >= 0.25
    assert finalizer.status()["waitedForMemoryS"] >= 0.2
    assert any("imaging waits" in text for _, text in log.lines)


def test_what_waits_for_the_disk_is_not_free(monkeypatch, tmp_path):
    """The system calls it available; the FRAME stood still for 12 s with 800 MB "available"."""
    from imswitch.imcontrol.model.io import background_finalizer as module
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable: 2097152 kB\nDirty: 524288 kB\nWriteback: 262144 kB\nWritebackTmp: 9 kB\n")
    monkeypatch.setattr(module.psutil, "virtual_memory", lambda: type("M", (), {"available": 2 * GB, "total": 8 * GB}))
    monkeypatch.setattr(module, "open", lambda *a: open(meminfo), raising=False)
    monkeypatch.delenv("IMSWITCH_MIN_FREE_RAM_MB", raising=False)
    assert module.free_bytes() == 1.25 * GB
    finalizer = BackgroundFinalizer(_FakeSaver(busy=True))
    assert finalizer.reserve_bytes == int(1.6 * GB)
    assert finalizer.wait_for_memory(1, should_stop=lambda: finalizer._memory_wait) > 0    # 1.25 GB: it waits


def test_low_memory_with_nothing_to_write_lets_the_frame_through():
    log = _Log()
    finalizer = BackgroundFinalizer(_FakeSaver(busy=False), logger=log, reserve_bytes=1 * GB,
                                    available_bytes=lambda: 512 * 1024 ** 2)
    assert finalizer.wait_for_memory(10 * 1024 ** 2) < 0.1
    finalizer.wait_for_memory(10 * 1024 ** 2)
    said = [text for _, text in log.lines if "nothing is left to write" in text]
    assert len(said) == 1                      # once, not once per frame


def test_a_stop_ends_the_memory_wait():
    finalizer = BackgroundFinalizer(_FakeSaver(busy=True), reserve_bytes=1 * GB,
                                    available_bytes=lambda: 0)
    assert finalizer.wait_for_memory(1, should_stop=lambda: True) < 0.1


def test_flush_waits_for_the_frame_being_written():
    s = FrameSaveWorker(maxsize=4)
    done = threading.Event()
    s.submit(lambda: (time.sleep(0.3), done.set()))
    time.sleep(0.05)                            # taken off the queue, still writing
    assert s.pending() == 0 and s.busy()
    assert s.flush(timeout=5)
    assert done.is_set()
    s.stop()


def test_two_threads_finalizing_one_writer_export_once(tmp_path):
    writer, positions = _area(tmp_path)
    for x, y in positions:
        writer.write_frame(np.ones((H, W), np.uint16), {"x": x, "y": y})
    calls = []
    original = writer._finalize_outputs
    writer._finalize_outputs = lambda budget: (calls.append(1), time.sleep(0.2), original(budget))
    threads = [threading.Thread(target=writer.finalize) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert calls == [1]
    assert os.path.exists(os.path.join(writer.file_paths.base_dir, "stitched.ome.tif"))


def test_the_stitched_tiff_appears_when_it_is_whole(tmp_path, monkeypatch):
    """It takes minutes for a slide; opened before, it is a broken file."""
    writer, positions = _area(tmp_path)
    for x, y in positions:
        writer.write_frame(np.full((H, W), 7, np.uint16), {"x": x, "y": y, "z": 0.0})
    final = os.path.join(writer.file_paths.base_dir, "stitched.ome.tif")
    export, seen = NgffImage.export_ome_tiff, []

    def watched(self, path, progress=None):
        out = export(self, path, progress)
        seen.append((os.path.exists(path), os.path.exists(final)))
        return out

    monkeypatch.setattr(NgffImage, "export_ome_tiff", watched)
    writer.finalize()
    assert seen == [(True, False)] and tifffile.imread(final).shape == (N * H, N * W)
    assert os.listdir(writer.file_paths.base_dir) == ["stitched.ome.tif"]


def test_a_failed_export_leaves_no_broken_tiff(tmp_path, monkeypatch):
    writer, positions = _area(tmp_path)
    writer.write_frame(np.full((H, W), 7, np.uint16), {"x": 0, "y": 0, "z": 0.0})

    def disk_full(self, path, progress=None):
        with open(path, "wb") as f:
            f.write(b"II")
        raise OSError("No space left on device")

    monkeypatch.setattr(NgffImage, "export_ome_tiff", disk_full)
    writer.finalize()
    assert os.listdir(writer.file_paths.base_dir) == []
    assert any("No space left" in text for _, text in writer.logger.lines)


def _ngff(tmp_path, h=1024, w=2048, chunks=(256, 256)):
    spec = ImageSpec(shape=(1, 2, 1, h, w), dtype="uint16", pixel_size_um=1.0,
                     channel_names=["a", "b"], chunks_yx=chunks)
    img = NgffImage.create(tmp_path / "c.ome.zarr", spec)
    rng = np.random.default_rng(1)
    for c in range(2):
        img.write(rng.integers(0, 4000, (h, w), dtype=np.uint16), 0, c, 0)
    return img


def test_the_pyramid_memory_budget_bounds_bands_and_keeps_the_pixels(tmp_path):
    img = _ngff(tmp_path)
    row = 2048 * 2 * 1.25
    band, workers = img._bands(2048, 2, memory_budget=int(256 * row))
    assert (band, workers) == (256, 1)          # one plane at a time, one chunk row
    band, workers = img._bands(2048, 2, memory_budget=100 * 1024)
    assert workers == 1 and band % 2 == 0 and band * row <= 100 * 1024
    assert img._bands(2048, 2, None) == (img.BAND_ROWS, 2)

    img.finalize(min_size=64, max_levels=3, memory_budget=100 * 1024)
    ref = _ngff(tmp_path / "ref")
    ref.finalize(min_size=64, max_levels=3)
    for level in ("1", "2"):
        assert np.array_equal(img.group[level][:], ref.group[level][:])


def test_the_saver_says_how_long_imaging_waited_for_the_disk():
    """The scan stands still while the frame queue is full (SD card too slow): counted, so
    the run can say so; the frames waiting are counted in MB."""
    import numpy as np
    s = FrameSaveWorker(maxsize=1)
    gate = threading.Event()
    s.submit(lambda a: gate.wait(5), np.zeros(1000, np.uint8))     # the disk is busy with this one
    time.sleep(0.1)
    s.submit(lambda a: None, np.zeros(2 * 1024 ** 2, np.uint8))    # fills the queue
    assert s.stats()["queuedMB"] >= 2
    threading.Thread(target=lambda: (time.sleep(0.3), gate.set()), daemon=True).start()
    s.submit(lambda a: None, np.zeros(10, np.uint8))               # waits for a free slot
    st = s.stats()
    assert st["blockedS"] >= 0.2 and st["capacity"] == 1
    assert s.flush(5) and s.stats()["queuedMB"] == 0
    s.reset_blocked()
    assert s.stats()["blockedS"] == 0
    s.stop()

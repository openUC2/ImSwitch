"""Every frame a camera delivers, at its full rate, to one file.

Live view, snaps and timelapses read the newest frame and may skip some. Blinking and
fluctuation data (SMLM, SOFI, SRRF) need all of them: ``BurstRecorder`` takes each frame in
the camera's own callback (``DetectorManager.setFrameTap``), queues it in RAM and writes it
on a thread of its own, next to a running live view. Frames that go missing are counted,
never hidden: ``lostCamera`` from gaps in the camera's frame numbers, ``lostDisk`` when the
queue is full because the disk is slower than the camera for too long.

    burst = BurstRecorder(detector, "run.ome.tiff", n_frames=10_000)
    burst.start()
    burst.wait()               # or burst.stop() at any time
    print(burst.status())
"""
import collections
import logging
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import psutil

from imswitch.imcontrol.model.aufgaben.storage import ImageSpec, StackWriter

from .background_finalizer import default_reserve_bytes

MIN_FREE_DISK = 2 * 2 ** 30     # stop before the disk is full, or the file cannot be closed


def queue_budget() -> int:
    """RAM (bytes) for frames that wait for the disk: half of what is free."""
    return max(64 * 2 ** 20, (psutil.virtual_memory().available - default_reserve_bytes()) // 2)


class BurstRecorder:
    """Records one detector until ``n_frames``, ``duration_s`` (from the first frame) or stop().

    Args:
        detector: The DetectorManager. One without a per-frame callback is polled, which may
            miss frames on a fast camera (they are counted when it numbers its frames).
        path: ``*.ome.tiff`` (uncompressed, fastest) or ``*.ome.zarr`` (compressed, several
            times slower); None only counts and passes the frames on.
        n_frames, duration_s: When to stop on its own; both None: until stop().
        on_frames: Called as ``on_frames(frames, first_index)`` on the writer thread for every
            block: return fast (hand over to another thread) or the queue fills up.
        channel, pixel_size_um, exposure_ms, name, annotations: Image metadata.
        queue_bytes: RAM for frames waiting for the disk; default queue_budget().
    """

    BLOCK = 64            # most frames written at once
    LATENCY_S = 0.1       # frames wait at most this long for a block to fill

    def __init__(self, detector, path=None, *, n_frames: Optional[int] = None,
                 duration_s: Optional[float] = None,
                 on_frames: Optional[Callable[[Sequence[np.ndarray], int], None]] = None,
                 channel: Optional[str] = None, pixel_size_um: Optional[float] = None,
                 exposure_ms: Optional[float] = None, name: Optional[str] = None,
                 annotations: Optional[Dict[str, Any]] = None,
                 queue_bytes: Optional[int] = None):
        self.detector, self.path = detector, Path(path) if path else None
        self.n_frames, self.duration_s, self.on_frames = n_frames, duration_s, on_frames
        self._queue_limit = queue_bytes or queue_budget()
        self._writer = None
        if self.path is not None:
            self._writer = StackWriter(self.path, ImageSpec(
                shape=(1, 1, 1, 1, 1), pixel_size_um=pixel_size_um, origin_um=None,
                channel_names=[channel or getattr(detector, "name", "camera")],
                exposure_ms=[exposure_ms], name=name or self.path.name.split(".")[0],
                annotations=dict(annotations or {})))
        self._logger = logging.getLogger(self.__class__.__name__)
        self._wake = threading.Condition()
        self._queue: collections.deque = collections.deque()
        self._queued_bytes = 0
        self._accepting = False
        self._done = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._poller: Optional[threading.Thread] = None
        self._shape = None
        self._times: List[tuple] = []       # (camera frame number, camera timestamp, host time)
        self._last_number: Optional[int] = None
        self._t_first = self._t_last = None
        self.received = self.written = self.lost_camera = self.lost_disk = 0
        self.error: Optional[str] = None
        self.lossless = True                # False: polled, the camera has no callback

    # ------------------------------------------------------------------ control
    def start(self) -> "BurstRecorder":
        detector = self.detector
        self._tapped = False
        self._started_camera = not getattr(detector, "_running", True)
        self._accepting = True
        self._thread = threading.Thread(target=self._write_loop, name="BurstWriter", daemon=True)
        self._thread.start()
        try:
            self._tapped = bool(getattr(detector, "setFrameTap", lambda tap: False)(self._take))
            self.lossless = self._tapped
            if self._started_camera:
                detector.startAcquisition()
        except Exception as e:
            self._finish(f"camera did not start: {e}")
            self.stop()
            raise
        if not self.lossless:
            self._logger.warning(f"{getattr(detector, 'name', detector)} has no frame callback: "
                                 "polling it, frames may be missed")
            try:
                before = self._latest()     # from before the burst
            except Exception:
                before = None, None         # the loop meets it again, and says so
            self._poller = threading.Thread(target=self._poll_loop, args=before, name="BurstPoll", daemon=True)
            self._poller.start()
        return self

    def stop(self, wait: bool = True) -> Dict[str, Any]:
        """Take no more frames, write what is queued, close the file; returns ``status()``.

        ``wait=False`` returns at once; ``wait()`` tells when the file is closed.
        """
        self._finish()
        if wait and self._thread is not None:
            self._thread.join()
        return self.status()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until the burst ended on its own and the file is closed; False on timeout."""
        return self._done.wait(timeout)

    @property
    def running(self) -> bool:
        """True until the file is closed."""
        return self._thread is not None and not self._done.is_set()

    def status(self) -> Dict[str, Any]:
        """Counters of the burst; times in s, rate in frames per s."""
        first, last = self._t_first, self._t_last
        seconds = (last - first) if first is not None else 0.0
        return {
            "running": self.running,
            "path": str(self.path) if self.path else None,
            "received": self.received, "written": self.written,
            "target": self.n_frames, "targetSeconds": self.duration_s,
            "lostCamera": self.lost_camera, "lostDisk": self.lost_disk,
            "fps": (self.received - 1) / seconds if seconds > 0 else 0.0,
            "seconds": seconds,
            "queuedFrames": len(self._queue),
            "queueFill": self._queued_bytes / self._queue_limit,
            "frameBytes": int(np.prod(self._shape[0])) * self._shape[1].itemsize
            if self._shape else None,
            "lossless": self.lossless, "error": self.error,
        }

    def place(self, index: int) -> int:
        """Which of the camera's frames the frame ``index`` of ``on_frames`` is, counted from the
        first one: more than ``index`` once frames were lost, if the camera numbers them."""
        number, first = self._times[index][0], self._times[0][0]
        return index if number is None or number < first else number - first

    # ------------------------------------------------------------------ camera side
    def _take(self, frame: np.ndarray, number=None, timestamp=None) -> None:
        """One frame, on the camera's thread. Must not block."""
        now = time.time()
        with self._wake:
            if not self._accepting:
                return
            if self._t_first is None:
                self._t_first = now
            elif self.duration_s is not None and now - self._t_first >= self.duration_s:
                self._finish_locked()
                return
            self._t_last = now
            number = self._count_lost(number)
            if self._shape is None:
                self._shape = (frame.shape, frame.dtype)
            elif self._shape != (frame.shape, frame.dtype):
                self._finish_locked(f"the frame changed from {self._shape[0]} to {frame.shape}")
                return
            self.received += 1
            if self._queued_bytes + frame.nbytes > self._queue_limit:
                self.lost_disk += 1
                if self.lost_disk == 1:
                    self._logger.error("Burst: the disk is slower than the camera, the queue is "
                                       "full and frames are lost")
            else:
                self._queue.append((frame, number, timestamp, now))
                self._queued_bytes += frame.nbytes
            if self.n_frames is not None and self.received >= self.n_frames:
                self._finish_locked()
            elif len(self._queue) >= self.BLOCK:
                self._wake.notify()

    def _count_lost(self, number) -> Optional[int]:
        if number is None:
            return None
        number, last = int(number), self._last_number
        # A counter that went back was restarted or rolled over: no loss to count.
        if last is not None and number > last + 1:
            self.lost_camera += number - last - 1
        self._last_number = number
        return number

    def _latest(self) -> tuple:
        """The newest frame and its number, None if the camera gives none."""
        try:
            result = self.detector.getLatestFrame(returnFrameNumber=True)
        except TypeError:
            result = self.detector.getLatestFrame()
        return result if isinstance(result, tuple) else (result, None)

    def _poll_loop(self, last_frame, last_number) -> None:
        while self._accepting:
            try:
                frame, number = self._latest()
            except Exception as e:
                self._finish(f"camera: {e}")
                return
            new = frame is not None and (number != last_number if number is not None
                                         else frame is not last_frame)
            if new:
                self._take(np.array(frame, copy=True), number)
                last_number, last_frame = number, frame
            else:
                time.sleep(0.0005)

    def _finish(self, error: Optional[str] = None) -> None:
        with self._wake:
            self._finish_locked(error)

    def _finish_locked(self, error: Optional[str] = None) -> None:
        self._accepting = False
        if error and not self.error:
            self.error = error
            self._logger.error(f"Burst stopped: {error}")
        self._wake.notify_all()

    # ------------------------------------------------------------------ disk side
    def _next_block(self) -> tuple:
        """The frames to write next, and whether more may come."""
        with self._wake:
            if self._accepting and len(self._queue) < self.BLOCK:
                self._wake.wait(self.LATENCY_S)
            if (self._accepting and self.duration_s is not None and self._t_first
                    and time.time() - self._t_first >= self.duration_s):
                self._accepting = False     # also when no more frames come
            block = [self._queue.popleft() for _ in range(min(self.BLOCK, len(self._queue)))]
            return block, self._accepting

    def _write_loop(self) -> None:
        try:
            while True:
                block, open_end = self._next_block()
                if not block:
                    if not open_end:
                        break
                    continue
                frames = [entry[0] for entry in block]
                if self._writer is not None:
                    if shutil.disk_usage(self.path.parent if self.path.parent.exists()
                                         else self.path.parent.parent).free < MIN_FREE_DISK:
                        self._finish("the disk is almost full")
                    self._writer.append(frames)
                first = self.written
                self.written += len(frames)
                self._times.extend(entry[1:] for entry in block)
                with self._wake:
                    self._queued_bytes -= sum(f.nbytes for f in frames)
                if self.on_frames is not None:
                    try:
                        self.on_frames(frames, first)
                    except Exception as e:      # a consumer must not cost us the data
                        self._logger.error(f"Burst consumer failed: {e}", exc_info=True)
        except Exception as e:
            self._finish(f"writing failed: {e}")
        finally:
            self._release_camera()
            self._close_file()
            with self._wake:
                self._queue.clear()
                self._queued_bytes = 0
            self._done.set()

    def _release_camera(self) -> None:
        detector = self.detector
        try:
            if self._started_camera:
                detector.stopAcquisition()
            if self._tapped:
                detector.setFrameTap(None)
        except Exception as e:
            self._logger.warning(f"Could not give the camera back: {e}")

    def _close_file(self) -> None:
        if self._writer is None:
            return
        try:
            status = self.status()
            period = 1 / status["fps"] if status["fps"] else None
            self._writer.close(t_step_s=period, annotations={"burst": {
                k: status[k] for k in ("received", "written", "lostCamera", "lostDisk", "fps",
                                       "lossless", "error")}})
            if self._times:
                self._write_times()
                self._times = []
        except Exception as e:
            self.error = self.error or f"could not close {self.path.name}: {e}"
            self._logger.error(self.error, exc_info=True)

    def _write_times(self) -> None:
        """``<name>_frames.csv``: which camera frame is at which T, and when it came."""
        path = self.path.with_name(self.path.name.split(".")[0] + "_frames.csv")
        with open(path, "w") as f:
            f.write("t,camera_frame,camera_timestamp,host_time_s\n")
            f.writelines(f"{t},{'' if n is None else n},{'' if ts is None else ts},{host:.6f}\n"
                         for t, (n, ts, host) in enumerate(self._times))

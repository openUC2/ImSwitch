"""Finalizes OME writers on a thread of their own while the scan goes on.

At the end of every scan area the experiment used to finalize that area's
writer on the workflow thread: export the stitched OME-TIFF from the canvas,
build the pyramid, wait for OMERO. The stage stood still meanwhile ("Finalize
OME writer for tile N"), for minutes on a large slide area. Here the next area
is imaged while the previous one is written.

Order. ``schedule`` does not finalize at once: it queues the hand-over in the
frame saver (``FrameSaveWorker``, one thread, FIFO), behind every frame of the
area already queued there. The finalize therefore starts only once the area's
last frame is on its canvas. (Finalizing at once missed the frames still
queued: a scan ending in the canvas's top row lost that row in the stitched
OME-TIFF.)

Back-pressure: the scan slows down, nothing is dropped.

- ``schedule`` blocks while ``max_pending`` areas wait or are being written,
  so the backlog of open canvases stays bounded.
- ``wait_for_memory`` is called before each frame is copied into the saver
  queue. While free RAM minus the frame would drop below the reserve, and the
  writer still has work whose end frees memory (queued frames, a running
  export), the acquisition waits.
- A busy CPU makes the saver fall behind; its bounded queue then blocks the
  acquisition (``FrameSaveWorker.submit``).
- The finalize gets a memory budget for its pyramid bands (``NgffImage``).

The reserve is ``IMSWITCH_MIN_FREE_RAM_MB`` when set, else 20 % of the RAM,
at least 400 MB and at most 2 GB. With 10 %, and with what waits for the disk
counted as free, a 20x scan on the FRAME left the computer so little that it
stood still for 5 to 12 s at a time (2027-01-01 and -02).
"""

import collections
import os
import threading
import time
from typing import Callable, Optional

import psutil

MB = 1024 ** 2


def default_reserve_bytes() -> int:
    """Free RAM the acquisition keeps for everything else (see module docstring)."""
    env = os.environ.get("IMSWITCH_MIN_FREE_RAM_MB", "").strip()
    if env:
        return int(float(env) * MB)
    total = psutil.virtual_memory().total
    return int(min(max(0.2 * total, 400 * MB), 2048 * MB))


def free_bytes() -> int:
    """RAM that can be had at once.

    The system's "available" includes file data that is not on the disk yet: with a slow SD card
    hundreds of MB that are free only when they are written."""
    free = psutil.virtual_memory().available
    try:
        with open("/proc/meminfo") as f:
            waiting = sum(int(line.split()[1]) for line in f if line.startswith(("Dirty:", "Writeback:")))
    except OSError:             # not Linux
        return free
    return free - waiting * 1024


class BackgroundFinalizer:
    """One thread that finalizes writers handed over through the frame saver."""

    POLL_S = 0.1

    def __init__(self, saver, logger=None, max_pending: int = 2,
                 reserve_bytes: Optional[int] = None,
                 available_bytes: Optional[Callable[[], int]] = None):
        self._saver = saver
        self._logger = logger
        self.max_pending = max(1, int(max_pending))
        self.reserve_bytes = (default_reserve_bytes() if reserve_bytes is None
                              else int(reserve_bytes))
        self._available = available_bytes or free_bytes
        self._cond = threading.Condition()
        self._queue = collections.deque()
        self._outstanding = 0       # scheduled, not finished (saver queue, here, running)
        self._current = None        # name of the writer being finalized
        self._done = 0
        self._errors = []
        self._waited_s = {"pending": 0.0, "memory": 0.0}
        self._memory_wait = False
        self._low_noted = False     # "below the reserve, nothing to wait for" said once
        self._thread = threading.Thread(target=self._run, name="OMEFinalizer", daemon=True)
        self._thread.start()

    # -- workflow side ------------------------------------------------------------------------
    def schedule(self, writer, should_stop: Callable[[], bool] = lambda: False) -> bool:
        """Finalize ``writer`` once the frames queued before it are written.

        Blocks while ``max_pending`` writers are outstanding. Returns False
        without scheduling when ``should_stop`` turns true while waiting; the
        caller's cleanup then finalizes the writer itself.
        """
        t0 = time.monotonic()
        with self._cond:
            while self._outstanding >= self.max_pending:
                if should_stop():
                    return False
                self._cond.wait(self.POLL_S)
            self._outstanding += 1
        waited = time.monotonic() - t0
        if waited > 1.0:
            self._waited_s["pending"] += waited
            self._log("info", f"Waited {waited:.1f} s for the writer: {self.max_pending} areas "
                              "were still being written")
        self._saver.submit(self._enqueue, writer)
        return True

    def wait_for_memory(self, nbytes: int,
                        should_stop: Callable[[], bool] = lambda: False) -> float:
        """Hold the acquisition while a frame of ``nbytes`` would leave too little free RAM.

        Waits only while the writer has work whose end frees memory; with
        nothing queued it lets the frame through (and says so once). Returns
        the seconds waited.
        """
        t0 = time.monotonic()
        while True:
            free = self._available()
            if free - nbytes >= self.reserve_bytes:
                self._low_noted = False
                break
            if not (self._saver.busy() or self.busy()):
                if not self._low_noted:   # once per low-memory spell, not per frame
                    self._low_noted = True
                    self._log("warning", f"Free memory {free / MB:.0f} MB is below the "
                                         f"{self.reserve_bytes / MB:.0f} MB reserve and nothing "
                                         "is left to write: imaging goes on")
                break
            if should_stop():
                break
            if not self._memory_wait:
                self._memory_wait = True
                self._log("warning", f"Free memory {free / MB:.0f} MB is below the "
                                     f"{self.reserve_bytes / MB:.0f} MB reserve: imaging waits for "
                                     f"the writer ({self._saver.pending()} frames queued, "
                                     f"{self._outstanding} stitched images)")
            time.sleep(self.POLL_S)
        waited = time.monotonic() - t0
        if self._memory_wait and waited > 0:
            self._waited_s["memory"] += waited
            self._log("info", f"Imaging waited {waited:.1f} s for free memory")
        self._memory_wait = False
        return waited

    def wait_idle(self, timeout: Optional[float] = None,
                  should_stop: Callable[[], bool] = lambda: False) -> bool:
        """Block until every scheduled writer is finalized. False on timeout or stop."""
        t_end = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._outstanding:
                if should_stop() or (t_end is not None and time.monotonic() >= t_end):
                    return False
                self._cond.wait(self.POLL_S)
        return True

    def busy(self) -> bool:
        return self._outstanding > 0

    def status(self) -> dict:
        saver = self._saver.stats() if hasattr(self._saver, "stats") else {}
        with self._cond:
            return {
                "framesQueued": self._saver.pending(),
                # how full the frame queue is, and how long imaging waited for the disk
                "queueCapacity": saver.get("capacity"),
                "queuedMB": saver.get("queuedMB"),
                "waitedForDiskS": saver.get("blockedS", 0.0),
                "stitchedPending": self._outstanding,
                "writing": self._current,
                # share of the current stitched image's OME-TIFF export done (None before it)
                "writingProgress": getattr(getattr(self, "_currentWriter", None), "export_progress", None)
                if self._current else None,
                "stitchedDone": self._done,
                "errors": list(self._errors[-5:]),
                "waitingForMemory": self._memory_wait,
                "waitedForWriterS": round(self._waited_s["pending"], 1),
                "waitedForMemoryS": round(self._waited_s["memory"], 1),
                "reserveMB": round(self.reserve_bytes / MB),
            }

    def reset_stats(self) -> None:
        """New run: counters start at zero (pending work is kept)."""
        with self._cond:
            self._done = 0
            self._errors = []
            self._waited_s = {"pending": 0.0, "memory": 0.0}
        if hasattr(self._saver, "reset_blocked"):
            self._saver.reset_blocked()

    # -- saver and finalizer threads ----------------------------------------------------------
    def _enqueue(self, writer) -> None:
        """Runs on the saver thread, after the writer's frames."""
        with self._cond:
            self._queue.append(writer)
            self._cond.notify_all()

    def _budget(self) -> int:
        """Memory the pyramid build may hold: half of what is free above the reserve."""
        try:
            spare = self._available() - self.reserve_bytes
        except Exception:
            spare = 0
        return max(64 * MB, spare // 2)

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._queue:
                    self._cond.wait()
                writer = self._queue.popleft()
                paths = getattr(writer, "file_paths", None)
                name = getattr(paths, "base_dir", None) or repr(writer)
                self._current = os.path.basename(str(name))
                self._currentWriter = writer
            t0 = time.monotonic()
            try:
                writer.finalize(memory_budget=self._budget())
                self._log("info", f"Stitched image of {self._current} written in the background "
                                  f"({time.monotonic() - t0:.1f} s)")
            except Exception as err:   # the next area must still be written
                self._errors.append(f"{self._current}: {err}")
                self._log("error", f"Finalizing {self._current} failed: {err}")
            finally:
                with self._cond:
                    self._outstanding -= 1
                    self._done += 1
                    self._current = None
                    self._currentWriter = None
                    self._cond.notify_all()

    def _log(self, level: str, text: str) -> None:
        if self._logger is not None:
            getattr(self._logger, level)(text)

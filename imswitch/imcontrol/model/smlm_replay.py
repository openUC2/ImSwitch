"""Plays a stored STORM stack to the analysis, as ``BurstRecorder`` does with a camera."""
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np


class _Stack:
    """Frames (t, y, x) of an OME-TIFF or an OME-Zarr, read block by block."""

    def __init__(self, path):
        self.path, self._tif = Path(path), None
        self.pixel_nm: Optional[float] = None
        if self.path.suffix.lower() == ".zarr":
            import zarr
            group = zarr.open_group(str(self.path), mode="r")
            self._array = group["0"]
            self.shape = (self._array.shape[0],) + tuple(self._array.shape[-2:])
            attributes = dict(group.attrs)
            scales = attributes.get("ome", attributes).get("multiscales", [{}])[0]
            try:
                self.pixel_nm = 1000 * float(scales["datasets"][0]["coordinateTransformations"][0]
                                             ["scale"][-1])
            except (KeyError, IndexError, TypeError):
                pass
        else:
            import tifffile

            from .smlm_report import _pixel_nm
            self._tif = tifffile.TiffFile(self.path)
            self.shape = (len(self._tif.pages),) + tuple(self._tif.pages[0].shape[:2])
            self.pixel_nm = _pixel_nm(self._tif)

    def read(self, first: int, last: int) -> np.ndarray:
        if self._tif is None:
            return np.asarray(self._array[first:last]).reshape((-1,) + self.shape[1:])
        block = self._tif.asarray(key=range(first, last))
        return block[None] if last - first == 1 else block

    def close(self) -> None:
        if self._tif is not None:
            self._tif.close()


class StackReplay:
    """Same face as ``BurstRecorder``: start, stop, wait, status; but no frame is ever skipped.

    Args:
        path: ``*.tif(f)`` or ``*.zarr`` with one frame per T.
        on_frames: ``on_frames(frames, first_index)``, called on the replay's thread.
        ready: Asked before every block; the replay waits while it returns False.
    """

    BLOCK = 64

    def __init__(self, path, on_frames: Callable, ready: Callable[[], bool] = lambda: True):
        self.stack = _Stack(path)
        self.path, self.on_frames, self._ready = Path(path), on_frames, ready
        self.n_frames = self.stack.shape[0]
        self.done = 0
        self.error: Optional[str] = None
        self._stop = threading.Event()
        self._done = threading.Event()
        self._t0 = time.time()
        self._seconds: Optional[float] = None

    def start(self) -> "StackReplay":
        self._t0 = time.time()
        threading.Thread(target=self._run, name="STORMReplay", daemon=True).start()
        return self

    def stop(self, wait: bool = True) -> Dict[str, Any]:
        self._stop.set()
        if wait:
            self._done.wait()
        return self.status()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._done.wait(timeout)

    def status(self) -> Dict[str, Any]:
        seconds = self._seconds if self._seconds is not None else time.time() - self._t0
        return {"running": not self._done.is_set(), "replay": True, "path": str(self.path),
                "received": self.done, "written": self.done, "target": self.n_frames,
                "targetSeconds": None, "lostCamera": 0, "lostDisk": 0,
                "fps": self.done / seconds if seconds > 0 else 0.0, "seconds": seconds,
                "queuedFrames": 0, "queueFill": 0.0, "frameBytes": None, "lossless": True,
                "error": self.error}

    def _run(self) -> None:
        try:
            for first in range(0, self.n_frames, self.BLOCK):
                while not self._ready() and not self._stop.is_set():
                    time.sleep(0.02)
                if self._stop.is_set():
                    break
                last = min(first + self.BLOCK, self.n_frames)
                self.on_frames(list(self.stack.read(first, last)), first)
                self.done = last
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            logging.getLogger(__name__).error("STORM replay failed", exc_info=True)
        finally:
            self.stack.close()
            self._seconds = time.time() - self._t0
            self._done.set()

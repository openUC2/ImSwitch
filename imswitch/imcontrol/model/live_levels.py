"""What the live view shows of a camera frame: the part of it (a detail window at full resolution,
with a small picture of the whole field beside it) and the brightness levels of the 8-bit streams.

The levels are camera counts, also for JPEG: the 8 bits sent are the counts between ``low`` and
``high``, so the black level of the camera and a dim sample cost nothing. The histogram goes
along in counts, so the browser can set the levels as in Micro-Manager without the raw frames.
"""
import time
from typing import Optional

import numpy as np

HISTOGRAM_BINS = 256
HISTOGRAM_EVERY_S = 0.4
OVERVIEW_EVERY_S = 0.5
OVERVIEW_WIDTH_PX = 320
SAMPLES = 100_000  # pixels looked at for levels and histogram, whatever the sensor


def sample(frame: np.ndarray, count: int = SAMPLES) -> np.ndarray:
    """About ``count`` pixels on a regular grid, a view of ``frame``."""
    step = max(1, int((frame.shape[0] * frame.shape[1] / count) ** 0.5))
    return frame[::step, ::step]


def crop(frame: np.ndarray, size: int, centre_x: float = 0.5, centre_y: float = 0.5):
    """(view, (x, y, width, height)): the square of ``size`` camera pixels around the centre given
    as a fraction of the frame, moved inside where it would stick out. size 0 = the whole frame."""
    height, width = frame.shape[:2]
    if size <= 0 or size >= max(height, width):
        return frame, (0, 0, width, height)
    w, h = min(size, width), min(size, height)
    x = int(round(np.clip(centre_x * width - w / 2, 0, width - w)))
    y = int(round(np.clip(centre_y * height - h / 2, 0, height - h)))
    return frame[y:y + h, x:x + w], (x, y, w, h)


class Levels:
    """Camera counts → the 8 bits on the screen, for one stream.

    ``window(frame, params)`` picks the counts shown black and white: ``auto_contrast`` follows
    the image, ``window_low``/``window_high`` hold it, neither keeps the full range of the camera
    (a fixed shift, so brightness is comparable but a dim sample is nearly black).
    """

    def __init__(self):
        self.low, self.high = 0.0, 4095.0
        self.top = 255          # 2^n - 1 that holds every count seen so far
        self.auto = False
        self._smooth: Optional[np.ndarray] = None
        self._table = None      # ((low, high, entries), table)
        self._histogram_at = 0.0

    def window(self, frame: np.ndarray, params) -> tuple:
        values = sample(frame)
        self.auto = bool(params.auto_contrast)
        brightest = int(values.max()) if values.size else 0
        if brightest > self.top:
            self.top = 2 ** brightest.bit_length() - 1
        if self.auto:
            self.low, self.high = self._follow(values)
        elif params.window_high is not None:
            self.low = float(params.window_low or 0)
            self.high = max(float(params.window_high), self.low + 1)
        else:
            self._smooth = None
            self.low = 0.0
            self.high = 255.0 if frame.dtype == np.uint8 else float(max(self.top, 4095))
        return self.low, self.high

    def _follow(self, values: np.ndarray) -> tuple:
        window = np.percentile(values, (0.5, 99.95))
        if self._smooth is None or abs(window - self._smooth).max() > 2 * np.ptp(self._smooth):
            self._smooth = window       # first frame, or the light changed: no slow fade
        else:
            self._smooth = self._smooth + 0.2 * (window - self._smooth)
        low, high = self._smooth
        return float(low), float(max(high, low + 8))

    def table(self, entries: int) -> np.ndarray:
        """uint8 look-up table for the present window, kept while the window stays."""
        key = (self.low, self.high, entries)
        if self._table is None or self._table[0] != key:
            scaled = (np.arange(entries, dtype=np.float32) - self.low) * (
                255 / (self.high - self.low))
            self._table = (key, np.clip(scaled, 0, 255).astype(np.uint8))
        return self._table[1]

    def histogram(self, frame: np.ndarray, now: Optional[float] = None) -> Optional[dict]:
        """The histogram in counts, every HISTOGRAM_EVERY_S, else None:
        {"counts": [256], "from", "to": the counts it spans, "top": the largest count possible}.

        It spans the values that are there and the present window, not the whole range of the
        camera, so a dim image does not end up in two bins; pixels outside are in the end bins.
        """
        now = time.monotonic() if now is None else now
        if now - self._histogram_at < HISTOGRAM_EVERY_S:
            return None
        self._histogram_at = now
        values = sample(frame).ravel()
        lo, hi = np.percentile(values, (0.01, 99.99))
        if not self.auto and self.high < self.top:
            lo, hi = min(lo, self.low), max(hi, self.high)
        margin = max(4.0, 0.1 * (hi - lo))
        start, stop = max(0.0, lo - margin), min(float(self.top), hi + margin)
        stop = max(stop, start + 8)
        counts, _ = np.histogram(np.clip(values, start, stop), HISTOGRAM_BINS, (start, stop))
        return {"counts": counts.tolist(), "from": float(start), "to": float(stop),
                "top": int(self.top)}

    def as_dict(self) -> dict:
        return {"low": round(self.low, 1), "high": round(self.high, 1), "auto": self.auto}


class Overview:
    """A small picture of the whole field, now and then, while a detail window is shown. It is
    for finding the way, so its levels always follow the image."""

    class _Follow:
        auto_contrast = True

    def __init__(self, encode):
        self._encode = encode   # (uint8 image, quality) -> JPEG bytes
        self._levels = Levels()
        self._at = 0.0

    def picture(self, frame: np.ndarray, now: Optional[float] = None) -> Optional[bytes]:
        """JPEG bytes at most every OVERVIEW_EVERY_S, else None."""
        now = time.monotonic() if now is None else now
        if now - self._at < OVERVIEW_EVERY_S:
            return None
        self._at = now
        step = max(1, -(-max(frame.shape[:2]) // OVERVIEW_WIDTH_PX))
        small = frame[::step, ::step]
        if small.dtype not in (np.uint8, np.uint16):
            small = np.clip(small, 0, 65535).astype(np.uint16)
        self._levels.window(small, self._Follow)
        small = self._levels.table(256 if small.dtype == np.uint8 else 65536)[small]
        if small.ndim == 3:
            small = small[..., ::-1]    # the encoder takes BGR
        return self._encode(np.ascontiguousarray(small), 70)

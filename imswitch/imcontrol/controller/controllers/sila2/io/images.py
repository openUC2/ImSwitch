"""Image outputs of the SiLA server: previews and the returned OME-TIFFs.

- Previews (IMPLEMENTATION.md 5.5): 8-bit JPEG stretched from the 0.1 to the 99.9 percentile
  (a 12-bit image in uint16 would otherwise be black), the window recorded as display
  minimum/maximum, quality lowered until the JPEG fits its budget. An RGB frame is one
  channel with 3 samples. ``RateLimiter`` drops previews above sila2.previewRate.
- Returned images (step 12.6): reduced by the mean of n x n blocks to fit MaximalEdgeLength
  (pixel size times n), 16 bit raw or 8 bit scaled linearly from the camera range, written
  as OME-TIFF through ``storage.save_image`` (the one image writer of ImSwitch) into memory.
  ``output_bytes`` gives the size before any pixel is read, for the maxBinaryBytes check.
"""
import io
import os
import tempfile
import threading
import time
from typing import Optional, Sequence, Tuple

import numpy as np

KIB = 1024


def stretch(frame: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """8-bit copy stretched from the 0.1 to the 99.9 percentile; (u8, lo, hi)."""
    data = np.asarray(frame)
    sample = data[::max(1, data.shape[0] // 512), ::max(1, data.shape[1] // 512)]
    lo, hi = (float(v) for v in np.percentile(sample, (0.1, 99.9)))
    if hi <= lo:
        hi = lo + 1.0
    scaled = (data.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(scaled, 0, 255).astype(np.uint8), lo, hi


def jpeg(frame: np.ndarray, max_edge: int, max_bytes: int) -> Tuple[bytes, float, float]:
    """A preview JPEG of at most max_edge pixels and max_bytes; (bytes, lo, hi)."""
    from PIL import Image
    u8, lo, hi = stretch(frame)
    base = Image.fromarray(u8 if u8.ndim == 2 or u8.shape[-1] == 3 else u8[..., 0])
    edge, data = int(max_edge), b""
    while edge >= 16:
        img = base.copy()
        img.thumbnail((edge, edge))
        if img.mode not in ("L", "RGB"):
            img = img.convert("L")
        for quality in (90, 75, 60, 45, 30, 15):
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=quality)
            data = buf.getvalue()
            if len(data) <= max_bytes:
                return data, lo, hi
        edge //= 2
    return data, lo, hi


def block_factor(height: int, width: int, max_edge: int) -> int:
    """Smallest n with ceil(max(h, w) / n) <= max_edge."""
    longest = max(height, width)
    n = 1
    while -(-longest // n) > max_edge:
        n += 1
    return n


def reduce(plane: np.ndarray, n: int) -> np.ndarray:
    """Mean of n x n blocks (edges padded by replication); YX or YXS."""
    if n <= 1:
        return plane
    h, w = plane.shape[:2]
    ph, pw = (-h) % n, (-w) % n
    pad = [(0, ph), (0, pw)] + [(0, 0)] * (plane.ndim - 2)
    p = np.pad(plane, pad, mode="edge").astype(np.float32)
    shape = (p.shape[0] // n, n, p.shape[1] // n, n) + p.shape[2:]
    return p.reshape(shape).mean(axis=(1, 3))


def to_bit_depth(plane: np.ndarray, out_bits: int, camera_bits: int) -> np.ndarray:
    if out_bits == 16:
        return np.clip(np.rint(plane), 0, 65535).astype(np.uint16) \
            if plane.dtype != np.uint16 else plane
    top = float(2 ** max(1, int(camera_bits)) - 1)
    return np.clip(np.rint(plane.astype(np.float32) * (255.0 / top)), 0, 255).astype(np.uint8)


def output_bytes(shape: Sequence[int], max_edge: int, out_bits: int, samples: int = 1) -> int:
    """Approximate size of a returned image before reading its pixels: shape is (..., Y, X)."""
    *lead, h, w = shape
    n = block_factor(h, w, max_edge)
    planes = int(np.prod(lead)) if lead else 1
    return planes * (-(-h // n)) * (-(-w // n)) * samples * (out_bits // 8) + 16 * KIB


def ome_tiff(data: np.ndarray, axes: str, *, pixel_size_um: Optional[float],
             z_step_um: float = 1.0, origin_um=None, channel_names=(), bit_depth=None,
             name: str = "image", annotations=None, objective=None) -> bytes:
    """OME-TIFF bytes written by storage.save_image (through a temporary file)."""
    from imswitch.imcontrol.model.aufgaben.storage import save_image
    fd, path = tempfile.mkstemp(suffix=".ome.tif")
    os.close(fd)
    try:
        save_image(path, data, axes, pixel_size_um=pixel_size_um, z_step_um=z_step_um,
                   origin_um=origin_um, channel_names=list(channel_names), bit_depth=bit_depth,
                   name=name, annotations=annotations or {}, objective=objective)
        with open(path, "rb") as f:
            return f.read()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def output_image(plane: np.ndarray, max_edge: int, out_bits: int, camera_bits: int,
                 pixel_size_um: Optional[float], **meta) -> Tuple[bytes, int, int, int]:
    """One plane as a returned OME-TIFF; (bytes, width, height, block factor n)."""
    n = block_factor(plane.shape[0], plane.shape[1], max_edge)
    small = to_bit_depth(reduce(plane, n), out_bits, camera_bits)
    rgb = small.ndim == 3 and small.shape[-1] == 3
    data = ome_tiff(small, "YXS" if rgb else "YX",
                    pixel_size_um=pixel_size_um * n if pixel_size_um else None,
                    bit_depth=out_bits if out_bits == 8 else camera_bits, **meta)
    return data, int(small.shape[1]), int(small.shape[0]), n


class RateLimiter:
    """A token bucket: at most ``rate`` events per second, bursts of one second."""

    def __init__(self, rate: float, clock=time.monotonic):
        self.rate = float(rate)
        self._clock = clock
        self._tokens = max(1.0, self.rate)
        self._t = clock()
        self._mutex = threading.Lock()

    def allow(self) -> bool:
        if self.rate <= 0:
            return False
        with self._mutex:
            now = self._clock()
            self._tokens = min(max(1.0, self.rate), self._tokens + (now - self._t) * self.rate)
            self._t = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
            return False

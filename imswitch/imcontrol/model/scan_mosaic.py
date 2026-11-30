"""A coarse picture of a running scan for the plate map.

Every tile a scan takes is shrunk to UM_PER_PX (a strided view first, so a
20x frame costs a few thousand pixels of work, not millions) and painted into
square blocks of BLOCK_UM (stage µm, aligned to multiples of BLOCK_UM). The
picture is composed only when the plate map asks for it, as one image of the
painted area no larger than ``max_px`` on its long side; nothing is pushed per
tile. At most MAX_BLOCKS blocks are kept (10 µm/px RGB: 120 kB each, so the
cap is ~40 MB, i.e. about 13 cm² of scan); tiles beyond them are left out.
16-bit frames are scaled with the range of the first tile of the run, so the
blocks match each other.

No ImSwitch imports.
"""
import math
from typing import Dict, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:      # pragma: no cover - plain subsampling then
    cv2 = None

BLOCK_UM = 2000.0
UM_PER_PX = 10.0
MAX_BLOCKS = 320


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    if img.shape[1] == w and img.shape[0] == h:
        return img
    if cv2 is not None:
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    ys = (np.arange(h) * img.shape[0] / h).astype(int)
    xs = (np.arange(w) * img.shape[1] / w).astype(int)
    return img[ys][:, xs]


class ScanMosaic:

    def __init__(self, block_um: float = BLOCK_UM, um_per_px: float = UM_PER_PX,
                 max_blocks: int = MAX_BLOCKS):
        self.block_um, self.um_per_px = float(block_um), float(um_per_px)
        self.block_px = int(round(self.block_um / self.um_per_px))
        self.max_blocks = int(max_blocks)
        self.blocks: Dict[Tuple[int, int], np.ndarray] = {}
        self.full = False                 # a tile was left out at the block cap
        self._range: Optional[Tuple[float, float]] = None
        self._bbox: Optional[list] = None  # painted extent in mosaic pixels [x0, y0, x1, y1)

    def clear(self):
        self.blocks.clear()
        self.full = False
        self._range = None
        self._bbox = None

    def _to8bit(self, img: np.ndarray) -> np.ndarray:
        if img.dtype == np.uint8:
            return img
        if self._range is None:
            lo, hi = np.percentile(img, (1.0, 99.8))
            self._range = (float(lo), float(max(hi, lo + 1)))
        lo, hi = self._range
        return np.clip((img.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)

    def _shrink(self, frame: np.ndarray, pixel_um: float) -> np.ndarray:
        img = frame[..., 0] if frame.ndim == 3 and frame.shape[2] == 1 else frame
        w = max(1, int(round(img.shape[1] * pixel_um / self.um_per_px)))
        h = max(1, int(round(img.shape[0] * pixel_um / self.um_per_px)))
        # every k-th pixel first (a view, no copy), then area-average the rest
        k = max(1, int(self.um_per_px / pixel_um / 2))
        return self._to8bit(_resize(img[::k, ::k], w, h))

    def paint(self, frame: np.ndarray, x_um: float, y_um: float, pixel_um: float) -> int:
        """Paint a tile centred at (x_um, y_um); returns the number of blocks touched."""
        if pixel_um <= 0 or frame is None or frame.size == 0:
            return 0
        small = self._shrink(frame, pixel_um)
        h, w = small.shape[:2]
        gx0 = int(math.floor(x_um / self.um_per_px - w / 2))
        gy0 = int(math.floor(y_um / self.um_per_px - h / 2))
        n = self.block_px
        keys = [(bx, by) for by in range(gy0 // n, (gy0 + h - 1) // n + 1)
                for bx in range(gx0 // n, (gx0 + w - 1) // n + 1)]
        if len(self.blocks) + sum(k not in self.blocks for k in keys) > self.max_blocks:
            self.full = True
            return 0
        for key in keys:
            bx, by = key
            block = self.blocks.get(key)
            if block is None or block.ndim != small.ndim:
                shape = (n, n, small.shape[2]) if small.ndim == 3 else (n, n)
                block = self.blocks[key] = np.zeros(shape, np.uint8)
            x0, y0 = max(gx0, bx * n), max(gy0, by * n)
            x1, y1 = min(gx0 + w, (bx + 1) * n), min(gy0 + h, (by + 1) * n)
            block[y0 - by * n:y1 - by * n, x0 - bx * n:x1 - bx * n] = \
                small[y0 - gy0:y1 - gy0, x0 - gx0:x1 - gx0]
        b = self._bbox
        self._bbox = ([gx0, gy0, gx0 + w, gy0 + h] if b is None else
                      [min(b[0], gx0), min(b[1], gy0), max(b[2], gx0 + w), max(b[3], gy0 + h)])
        return len(keys)

    def bbox_um(self) -> Optional[Tuple[float, float, float, float]]:
        """Painted extent (x0, y0, x1, y1) in stage µm, or None."""
        if self._bbox is None:
            return None
        return tuple(v * self.um_per_px for v in self._bbox)

    def compose(self, max_px: int = 1600) -> Optional[Tuple[np.ndarray, Tuple[float, ...]]]:
        """The painted area as one image (long side <= max_px) and its extent in µm."""
        if self._bbox is None:
            return None
        x0, y0, x1, y1 = self._bbox
        s = min(1.0, float(max_px) / max(x1 - x0, y1 - y0))
        W, H = max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))
        sample = next(iter(self.blocks.values()))
        out = np.zeros((H, W, sample.shape[2]) if sample.ndim == 3 else (H, W), np.uint8)
        n = self.block_px
        for (bx, by), block in self.blocks.items():
            # block corners in output pixels; neighbours share their rounded edge
            ox0, ox1 = round((bx * n - x0) * s), round(((bx + 1) * n - x0) * s)
            oy0, oy1 = round((by * n - y0) * s), round(((by + 1) * n - y0) * s)
            if ox1 <= ox0 or oy1 <= oy0:
                continue
            part = _resize(block, ox1 - ox0, oy1 - oy0) if s < 1.0 else block
            cx0, cy0 = max(ox0, 0), max(oy0, 0)
            cx1, cy1 = min(ox1, W), min(oy1, H)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            out[cy0:cy1, cx0:cx1] = part[cy0 - oy0:cy1 - oy0, cx0 - ox0:cx1 - ox0]
        return out, self.bbox_um()

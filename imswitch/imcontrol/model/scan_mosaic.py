"""A coarse picture of a running scan for the plate map, in square blocks.

Every tile a scan takes is shrunk to UM_PER_PX and painted into the blocks it
covers (BLOCK_UM wide, stage µm, aligned to multiples of BLOCK_UM). A block is
one stage-map tile that is replaced as the scan fills it in, so a slide of
several thousand 20x tiles costs a few dozen previews instead of thousands
(the stage map keeps at most 600). 16-bit frames are scaled with a range set
by the first tile of the run, so the blocks match each other.

No ImSwitch imports; the caller encodes and sends the blocks.
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:      # pragma: no cover - plain subsampling then
    cv2 = None

BLOCK_UM = 2000.0
UM_PER_PX = 4.0


class ScanMosaic:

    def __init__(self, block_um: float = BLOCK_UM, um_per_px: float = UM_PER_PX):
        self.block_um, self.um_per_px = float(block_um), float(um_per_px)
        self.block_px = int(round(self.block_um / self.um_per_px))
        self.blocks: Dict[Tuple[int, int], np.ndarray] = {}
        self.dirty = set()
        self._range: Optional[Tuple[float, float]] = None

    def clear(self):
        self.blocks.clear()
        self.dirty.clear()
        self._range = None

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
        if cv2 is not None:
            small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        else:
            small = img[::max(1, img.shape[0] // h), ::max(1, img.shape[1] // w)][:h, :w]
        return self._to8bit(small)

    def paint(self, frame: np.ndarray, x_um: float, y_um: float, pixel_um: float) -> int:
        """Paint a tile centred at (x_um, y_um); returns the number of blocks touched."""
        if pixel_um <= 0 or frame is None or frame.size == 0:
            return 0
        small = self._shrink(frame, pixel_um)
        h, w = small.shape[:2]
        # tile corner in mosaic pixels (global grid: pixel i covers [i, i+1) * um_per_px)
        gx0 = int(math.floor((x_um - w * self.um_per_px / 2) / self.um_per_px))
        gy0 = int(math.floor((y_um - h * self.um_per_px / 2) / self.um_per_px))
        touched = 0
        n = self.block_px
        for by in range(gy0 // n, (gy0 + h - 1) // n + 1):
            for bx in range(gx0 // n, (gx0 + w - 1) // n + 1):
                key = (bx, by)
                block = self.blocks.get(key)
                if block is None:
                    shape = (n, n, small.shape[2]) if small.ndim == 3 else (n, n)
                    block = self.blocks[key] = np.zeros(shape, np.uint8)
                if block.ndim != small.ndim:      # channel layout changed: start the block again
                    block = self.blocks[key] = np.zeros(
                        (n, n, small.shape[2]) if small.ndim == 3 else (n, n), np.uint8)
                x0, y0 = max(gx0, bx * n), max(gy0, by * n)
                x1, y1 = min(gx0 + w, (bx + 1) * n), min(gy0 + h, (by + 1) * n)
                if x1 <= x0 or y1 <= y0:
                    continue
                block[y0 - by * n:y1 - by * n, x0 - bx * n:x1 - bx * n] = \
                    small[y0 - gy0:y1 - gy0, x0 - gx0:x1 - gx0]
                self.dirty.add(key)
                touched += 1
        return touched

    def take_dirty(self) -> List[Dict]:
        """The blocks painted since the last call: key, centre and size (stage µm), image."""
        out = []
        for key in sorted(self.dirty):
            bx, by = key
            out.append({"key": key,
                        "x": (bx + 0.5) * self.block_um, "y": (by + 0.5) * self.block_um,
                        "widthUm": self.block_um, "heightUm": self.block_um,
                        "image": self.blocks[key]})
        self.dirty.clear()
        return out

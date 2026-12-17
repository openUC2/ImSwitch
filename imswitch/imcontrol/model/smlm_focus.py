"""Keeps a STORM run in focus by the width of the blinks themselves.

A molecule looks narrowest in focus, and the square of its width is a parabola of the height:
sigma^2 = s0^2 (1 + (z / d)^2). The width alone says that the focus is lost, not in which
direction. So when the median width has grown, ``FocusKeeper`` looks a small step below and
above, lays the parabola through the three widths and goes to its minimum. All three heights
are approached from the same side, so that backlash does not matter. No extra camera, laser
or calibration; it costs a few seconds of frames that are a little less sharp.

It never goes further than ``limit_um`` from where the run started and goes back to the start
of a check that found too few molecules. Z in µm.
"""
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .smlm import FRAME, SIGMA


class WidthMeter:
    """Median width (px) of the molecules of frames that are still to come."""

    def __init__(self, newest_frame: Callable[[], int], need: int = 150, timeout_s: float = 30.0):
        self._newest, self.need, self.timeout_s = newest_frame, need, timeout_s
        self._wake = threading.Condition()
        self._from: Optional[int] = None
        self._widths: List[np.ndarray] = []
        self._stopped = False

    def on_found(self, found: np.ndarray) -> None:
        with self._wake:
            if self._from is not None:
                self._widths.append(found[found[:, FRAME] >= self._from, SIGMA])
                self._wake.notify_all()

    def stop(self) -> None:
        with self._wake:
            self._stopped = True
            self._wake.notify_all()

    def measure(self) -> Optional[float]:
        """Waits for ``need`` molecules; None when too few came in ``timeout_s``."""
        end = time.monotonic() + self.timeout_s
        with self._wake:
            # the frame being exposed now has still seen the move
            self._from, self._widths = self._newest() + 2, []
            while (sum(map(len, self._widths)) < self.need and not self._stopped
                   and time.monotonic() < end):
                self._wake.wait(0.2)
            widths, self._from = self._widths, None
        widths = np.concatenate(widths) if widths else np.empty(0)
        return float(np.median(widths)) if len(widths) >= self.need else None


class FocusKeeper:
    """``check()`` every ``every_s`` seconds on its own thread, between start() and stop().

    Args:
        move: ``move(um)`` moves Z by this much (relative) and returns when it stands.
        meter: A ``WidthMeter``, or anything with ``measure()`` (median width now, or None) and
            ``stop()`` (ends a measurement).
        step_um: How far to look to both sides. About half the depth of focus.
        away: -1 when negative Z leads away from the sample, +1 when positive Z does; the
            backlash is taken up on this side.
    """

    GROWN = 1.03            # looks for the focus when the width grew by this factor

    def __init__(self, move: Callable[[float], None], meter, every_s: float = 60.0,
                 step_um: float = 0.3, limit_um: float = 3.0, away: int = -1):
        self._move, self._meter, self._measure = move, meter, meter.measure
        self.every_s, self.step, self.limit, self.away = every_s, step_um, limit_um, away
        self.moved = 0.0                        # µm since the start
        self.best: Optional[float] = None       # narrowest median width so far
        self.checks: List[Dict[str, Any]] = []
        self.message = ""
        self._at = 0.0                          # µm from the height of this check
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="STORMFocus", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._meter.stop()
        if self._thread is not None:
            self._thread.join()

    def status(self) -> Dict[str, Any]:
        return {"movedUm": round(self.moved, 3), "message": self.message,
                "checks": self.checks[-50:]}

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s if self.best else min(5.0, self.every_s)):
            try:
                if not self.check():
                    return
            except Exception as e:      # a refused move: the run goes on without the focus
                self.message = f"The focus is no longer followed: {e}"
                logging.getLogger(__name__).error(self.message, exc_info=True)
                return

    def _go(self, z: float) -> None:
        """To ``z`` (µm from the height of this check), always arriving from the same side."""
        start = z + self.away * self.step
        for target in (start, z):
            if abs(target - self._at) > 1e-6:
                self._move(target - self._at)
                self._at = target

    def check(self) -> bool:
        """One look; False when the focus has left the permitted range."""
        width = self._measure()
        if width is None:
            self.message = "Too few molecules to judge the focus."
            return True
        if self.best is not None and width < self.GROWN * self.best:
            self.message = "In focus."
            return True
        self._at, target = 0.0, 0.0
        widths = []
        try:
            for z in (-self.step, 0.0, self.step):
                self._go(z)
                widths.append(None if self._stop.is_set() else self._measure())
            if None in widths:
                self.message = "Too few molecules to find the focus."
                return True
            below, here, above = np.square(widths)
            curvature = below - 2 * here + above
            shift = 0.5 * self.step * (below - above) / curvature if curvature > 0 else (
                np.sign(below - above) * self.step)
            target = float(np.clip(shift, -self.step, self.step))
            if abs(self.moved + target) > self.limit:
                target = 0.0
                self.message = (f"The focus drifted by more than {self.limit:g} µm: it is no "
                                "longer followed.")
                return False
            if abs(target) >= self.step:
                self.best = None        # the focus lies further off: look again soon
            elif abs(target) < 0.1 * self.step:
                self.best = here ** 0.5     # in focus, and wider for another reason
            else:
                self.best = float(min(widths))
            self.message = f"Moved by {target:+.2f} µm."
            return True
        finally:
            self._go(target)
            self.moved += target
            self.checks.append({"time": time.time(), "movedUm": round(target, 3),
                                "widths": [w and round(w, 3) for w in widths]})

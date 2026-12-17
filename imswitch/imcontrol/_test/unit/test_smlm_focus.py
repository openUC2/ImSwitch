"""The focus keeper finds the narrowest blinks, within its limit, and returns when in doubt."""
import threading
import time
import types

import numpy as np
import pytest

from imswitch.imcontrol.model.smlm import COLUMNS, FRAME, SIGMA
from imswitch.imcontrol.model.smlm_focus import FocusKeeper, WidthMeter


class _Stage:
    """A stage with backlash, and the width of the blinks at its height."""

    def __init__(self, z=0.0, backlash=0.2, molecules=True):
        self.z, self.backlash, self.molecules = z, backlash, molecules
        self._slack = 0.0       # 0 ... backlash
        self.path = [z]
        self._random = np.random.default_rng(1)

    def move(self, um):
        slack = min(max(self._slack + um, 0), self.backlash)
        self.z += um - (slack - self._slack)
        self._slack = slack
        self.path.append(self.z)

    def measure(self):
        if not self.molecules:
            return None
        return float(1.1 * np.sqrt(1 + (self.z / 0.6) ** 2) * self._random.normal(1, 0.003))


@pytest.mark.parametrize("start", [0.25, -0.25, 0.7, -0.9])
def test_it_finds_the_focus_from_both_sides(start):
    stage = _Stage(start)
    keeper = FocusKeeper(stage.move, stage)
    for _ in range(5):
        assert keeper.check()
    assert abs(stage.z) < 0.1 and abs(keeper.moved + start) < 0.35
    assert max(np.abs(stage.path)) < abs(start) + 0.65      # never far from where it was


def test_it_follows_a_drift_and_rests_in_focus():
    stage = _Stage()
    keeper = FocusKeeper(stage.move, stage)
    for _ in range(40):
        stage.z += 0.05
        assert keeper.check()
        assert abs(stage.z) < 0.35
    moves = len(stage.path)
    for _ in range(10):
        keeper.check()
    assert len(stage.path) <= moves + 12     # at most two more searches without drift


def test_it_goes_back_without_molecules_and_stops_at_the_limit():
    stage = _Stage(0.5, backlash=0)
    widths = iter([1.5, 1.4, None, None])
    keeper = FocusKeeper(stage.move, types.SimpleNamespace(measure=lambda: next(widths)))
    assert keeper.check() and stage.z == pytest.approx(0.5) and "Too few" in keeper.message

    stage = _Stage(5.0, backlash=0)
    keeper = FocusKeeper(stage.move, stage, limit_um=1.0)
    while keeper.check():
        pass
    assert abs(keeper.moved) <= 1.0 and stage.z == pytest.approx(5.0 + keeper.moved, abs=1e-6)
    assert "no longer followed" in keeper.message


def test_the_width_counts_only_frames_after_the_call():
    meter, measured = WidthMeter(lambda: 10, need=5, timeout_s=60), threading.Event()

    def block(first, width):
        found = np.zeros((4, len(COLUMNS)))
        found[:, FRAME], found[:, SIGMA] = np.arange(first, first + 4), width
        return found

    def feed():
        meter.on_found(block(8, 9.0))
        first = 12
        while not measured.wait(0.01):
            meter.on_found(block(first, 1.2))
            first += 4
    threading.Thread(target=feed, daemon=True).start()
    assert meter.measure() == pytest.approx(1.2)
    measured.set()
    meter.timeout_s = 0.1
    assert meter.measure() is None

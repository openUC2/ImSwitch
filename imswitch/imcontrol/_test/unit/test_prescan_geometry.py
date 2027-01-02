#!/usr/bin/env python3
"""WP-17 — prescan strips and the overview must be in stage micrometres.

Everything downstream (drawing on the plate map, planning a 20x acquisition
from a 10x prescan) depends on the strip's width in um matching the distance
the stage actually travelled, and on the overview reporting the extent it
covers. Runs standalone: `.venv/bin/python <this file>`.
"""

import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../.."))

from imswitch.imcontrol.controller.controllers.StageMapController import (  # noqa: E402
    StageMapController, _Sweep,
)


def _controller(pixel_size=1.0):
    stub = types.SimpleNamespace(
        _logger=types.SimpleNamespace(
            debug=lambda *a, **k: None, info=lambda *a, **k: None,
            warning=lambda *a, **k: None, error=lambda *a, **k: None,
        ),
        _getPixelSizeUm=lambda: pixel_size,
        PRESCAN_MAX_STRIP_MB=StageMapController.PRESCAN_MAX_STRIP_MB,
        PRESCAN_SUBSAMPLE=StageMapController.PRESCAN_SUBSAMPLE,
        PRESCAN_MAX_FRAMES=StageMapController.PRESCAN_MAX_FRAMES,
    )
    stub._centreBand = types.MethodType(StageMapController._centreBand, stub)
    stub._resizeGray = StageMapController._resizeGray
    return stub


def test_resize_preserves_the_requested_shape():
    img = np.arange(64, dtype=np.uint8).reshape(8, 8)
    assert StageMapController._resizeGray(img, 20, 5).shape == (5, 20)
    assert StageMapController._resizeGray(img, 8, 8) is img  # no-op when it fits


def test_centre_band_is_the_middle_of_the_frame_subsampled():
    stub = _controller()
    frame = np.arange(100 * 400, dtype=np.uint16).reshape(100, 400)
    band = stub._centreBand(frame, widthPx=200, subsample=4)
    assert band.shape == (25, 50)
    assert band.base is None  # a copy — the camera may reuse its buffer
    np.testing.assert_array_equal(band, frame[::4, 100:300:4])


class _FakeClock:
    """time.time() we can step, so the sweep runs in zero real time."""

    def __init__(self):
        self.now = 1000.0

    def time(self):
        return self.now

    def sleep(self, dt):
        self.now += dt


def _sweep_controller(pixel_size, frame_shape, speed, frames_per_s):
    """A controller whose camera returns a NEW frame every 1/frames_per_s of
    fake time, valued by the X the stage had reached when it was exposed."""
    c = _controller(pixel_size)
    clock = _FakeClock()
    c.clock = clock
    c._shouldStop = types.SimpleNamespace(is_set=lambda: False)
    c._stage = types.SimpleNamespace(move=lambda **kw: None, combinedAxes=["XY"])

    started = {"t": None}

    def latest(returnFrameNumber=False):
        t = clock.now - (started["t"] if started["t"] is not None else clock.now)
        n = max(0, int(t * frames_per_s))
        # µm since the start; the stage stops at the end of the line, and
        # frames grabbed after that show where it came to rest.
        x_when_exposed = min(c.span, speed * (n / frames_per_s))
        # +1 so that 0 can only mean "never written".
        frame = np.full(frame_shape, min(65535, int(x_when_exposed) + 1), np.uint16)
        return (frame, n) if returnFrameNumber else frame

    c._detector = types.SimpleNamespace(shape=frame_shape, getLatestFrame=latest)
    c._sweepLine = types.MethodType(StageMapController._sweepLine, c)
    c._toLineStart = types.MethodType(StageMapController._toLineStart, c)
    c._placeSweep = types.MethodType(StageMapController._placeSweep, c)
    c._spreadSamples = types.MethodType(StageMapController._spreadSamples, c)
    c.PRESCAN_TAIL_S = StageMapController.PRESCAN_TAIL_S
    c._on_move_start = lambda: started.__setitem__("t", clock.now)
    return c


def test_exposure_k_lands_in_the_columns_slot_k_covers(monkeypatch):
    """The whole point of clock-based sampling: at constant speed, exposure k
    is due k·dx/speed after the start and must fill exactly the strip
    columns [k·dx, (k+1)·dx) — whatever the frame rate."""
    import imswitch.imcontrol.controller.controllers.StageMapController as sm

    speed, dx, span, px = 10000.0, 300.0, 3000.0, 0.12
    c = _sweep_controller(px, (400, 3000), speed, frames_per_s=1000.0)
    c.span = span

    class Move:
        def __init__(self, stage, value, axis, speed_):
            self.finished = False
            self.error = None
            self.t_end = c.clock.now + abs(value) / speed_

        def start(self):
            c._on_move_start()

        @property
        def finished(self):
            return c.clock.now >= self.t_end

        @finished.setter
        def finished(self, _):
            pass

        def join(self, timeout=None):
            c.clock.now = max(c.clock.now, self.t_end)

    monkeypatch.setattr(sm, "_NonBlockingMove", Move)
    monkeypatch.setattr(sm.time, "time", c.clock.time)
    monkeypatch.setattr(sm.time, "sleep", c.clock.sleep)

    sweep = c._sweepLine(0.0, span, 0.0, speed, dx, 4)
    strip, scale = c._placeSweep(sweep, 0.0), sweep.scale

    assert scale == px * 4
    assert strip.shape[1] == int(np.ceil(span / scale))
    assert strip.min() > 0  # every column was written by some exposure
    # Each column holds a frame exposed when the stage was near that column's
    # position: within one exposure pitch, plus one frame period of jitter.
    xs = np.arange(strip.shape[1]) * scale
    err = np.abs(strip[0].astype(float) - 1 - xs)
    assert err.max() <= dx + speed / 1000.0 + scale, err.max()


def test_spread_places_bands_by_measured_time_not_assumed_speed():
    """The stage took twice as long as speedX predicted (acceleration, wrong
    units, whatever) — placement must still pin the ends of the line to the
    ends of the strip, so the middle exposure lands in the middle."""
    c = _controller(pixel_size=1.0)
    c._spreadSamples = types.MethodType(StageMapController._spreadSamples, c)
    # Bands 1.25x wider than their spacing, as the real loop keeps them.
    band = lambda v: np.full((3, 625), v, np.uint16)
    t0, t1 = 100.0, 120.0                     # 20 s measured
    samples = [(100.0, band(1)), (110.0, band(2)), (120.0, band(3))]
    strip = c._spreadSamples(samples, t0, t1, span=1000.0, scale=1.0)
    assert strip.shape == (3, 1000)
    assert strip[0, 500] == 2                 # the t=110 exposure is at 50 %
    assert strip[0, 5] == 1 and strip[0, 994] == 3
    assert strip.min() > 0                    # no gaps between bands


def test_spread_leaves_a_gap_dark_rather_than_stretching_a_narrow_band():
    c = _controller(pixel_size=1.0)
    c._spreadSamples = types.MethodType(StageMapController._spreadSamples, c)
    band = lambda v: np.full((2, 10), v, np.uint16)   # 10 px bands, 500 px apart
    strip = c._spreadSamples([(0.25, band(1)), (0.75, band(2))], 0.0, 1.0, 1000.0, 1.0)
    # exactly the two bands, unstretched, each with its middle where it was taken
    assert np.flatnonzero(strip[0] == 1).tolist() == list(range(245, 255))
    assert np.flatnonzero(strip[0] == 2).tolist() == list(range(744, 754))


def _recording_controller(pixel_size=1.0):
    """A controller stub that records the line sweeps it was asked to run."""
    c = _controller(pixel_size)
    c.sweeps = []
    c.strips = []
    c._shouldStop = types.SimpleNamespace(is_set=lambda: False)
    c._prescanThread = None
    c._lastError = ""
    c._lineUpOverview = lambda: None
    c._emitStatus = lambda: None
    c._master = types.SimpleNamespace(getController=lambda name: None)
    c._detector = None
    c._stage = types.SimpleNamespace(
        getPosition=lambda: {"X": 1.0, "Y": 2.0, "Z": 3.0},
        move=lambda **kw: None,
        combinedAxes=["XY"],
    )

    # A pinned lag: the loop must not spend a calibration sweep.
    c.params = types.SimpleNamespace(prescanLagMs=0.0)
    c._prescanLagS = 0.0

    def fake_line(startX, endX, y, speedX, dx, subsample):
        c.sweeps.append((startX, endX, y))
        # Ten exposures along the travel, each a band whose value is the X it
        # was taken at (in tenths of the line). Camera pixel order is the same
        # whichever way the stage goes, so a band never needs mirroring.
        samples = []
        for k in range(10):
            x = startX + (endX - startX) * (k + 0.5) / 10
            samples.append((float(k), np.full((2, 100), int(x / 100), np.uint8)))
        return _Sweep(samples, -0.5, 9.5, abs(endX - startX), 1.0, endX >= startX)

    c._sweepLine = fake_line
    c._addStrip = lambda strip, minX, maxX, y, pixelSize: c.strips.append((y, strip.copy()))
    for name in ("_prescanLoop", "_enterPrescanOptics", "_restorePrescanOptics",
                 "_objectiveController", "_placeSweep", "_spreadSamples",
                 "_startCamera", "_stopCamera", "_prescanLightOn", "_prescanLightBack",
                 "_placeLine", "_lagFromNeighbour",
                 "_placeAndKeep", "_coarseSweep", "_placeAgain"):
        setattr(c, name, types.MethodType(getattr(StageMapController, name), c))
    c.PRESCAN_REPLACE_LAG_S = StageMapController.PRESCAN_REPLACE_LAG_S
    c.PRESCAN_LAG_SEED_S = StageMapController.PRESCAN_LAG_SEED_S
    return c


def test_lines_alternate_direction():
    """The stage is already at the far end, so drive straight back."""
    c = _recording_controller()
    c._prescanLoop(0.0, 1000.0, 0.0, 200.0, 100.0, 5000.0, None, 0.0, 4)

    assert [(s[0], s[1]) for s in c.sweeps] == [
        (0.0, 1000.0), (1000.0, 0.0), (0.0, 1000.0),
    ]
    assert [s[2] for s in c.sweeps] == [0.0, 100.0, 200.0]


def test_reverse_lines_are_stored_left_to_right():
    """Otherwise every other line of the map is mirrored."""
    c = _recording_controller()
    c._prescanLoop(0.0, 1000.0, 0.0, 100.0, 100.0, 5000.0, None, 0.0, 4)

    forward, reverse = c.strips[0][1], c.strips[1][1]
    # Column c of either strip shows the exposure taken nearest X = c.
    cols = np.arange(50, 1000, 100)
    np.testing.assert_array_equal(forward[0, cols], cols // 100)
    np.testing.assert_array_equal(reverse[0, cols], cols // 100)  # un-mirrored


def test_auto_lag_drives_a_plain_serpentine():
    """No line is driven out and back to measure the camera lag: that broke the
    zig-zag on the first lines (and on every line of a dark slide). The lines
    measure it between each other instead."""
    c = _recording_controller()
    c.params = types.SimpleNamespace(prescanLagMs=-1.0)
    c._prescanLoop(0.0, 1000.0, 0.0, 200.0, 100.0, 5000.0, None, 0.0, 4)

    assert [(s[0], s[1], s[2]) for s in c.sweeps] == [
        (0.0, 1000.0, 0.0), (1000.0, 0.0, 100.0), (0.0, 1000.0, 200.0),
    ]
    assert [y for y, _ in c.strips] == [0.0, 100.0, 200.0]


def test_auto_lag_starts_from_the_last_prescan_or_the_seed():
    c = _recording_controller()
    c.params = types.SimpleNamespace(prescanLagMs=-1.0)
    used = []
    place = c._placeSweep
    c._placeSweep = lambda sweep, lagS: (used.append(lagS), place(sweep, lagS))[1]

    c._prescanLagS = 0.0
    c._prescanLoop(0.0, 1000.0, 0.0, 0.0, 100.0, 5000.0, None, 0.0, 4)
    assert used[0] == StageMapController.PRESCAN_LAG_SEED_S

    used.clear()
    c._prescanLagS = 0.042
    c._prescanLoop(0.0, 1000.0, 0.0, 0.0, 100.0, 5000.0, None, 0.0, 4)
    assert used[0] == 0.042


def test_stage_position_is_restored_after_the_sweep():
    c = _recording_controller()
    moves = []
    c._stage.move = lambda **kw: moves.append(kw)
    c._prescanLoop(0.0, 1000.0, 0.0, 0.0, 100.0, 5000.0, None, 0.0, 4)

    # Last moves put X/Y and Z back where they were found.
    assert moves[-2]["value"] == (1.0, 2.0)
    assert moves[-1]["value"] == 3.0 and moves[-1]["axis"] == "Z"



class _Light:
    def __init__(self, power=0.0, enabled=False):
        self.power, self.enabled = power, enabled

    def setValue(self, value):
        self.power = value

    def setEnabled(self, enabled):
        self.enabled = enabled


def _lit_controller(light):
    c = _recording_controller()
    c._master.lasersManager = {"LED": light}
    seen = []
    sweep = c._sweepLine
    c._sweepLine = lambda *a: (seen.append((light.enabled, light.power)), sweep(*a))[1]
    return c, seen


def test_prescan_switches_its_light_on_and_back_off():
    """A prescan with the LED off swept 4 minutes of black slides (FRAME 2026-11-28)."""
    led = _Light(power=200.0, enabled=False)
    c, seen = _lit_controller(led)
    c._prescanLoop(0.0, 1000.0, 0.0, 100.0, 100.0, 5000.0, None, 0.0, 4,
                   light={"name": "LED", "intensity": 1023})

    assert seen == [(True, 1023), (True, 1023)]
    assert (led.enabled, led.power) == (False, 200.0)


def test_prescan_light_without_intensity_uses_its_own_value():
    led = _Light(power=300.0, enabled=True)
    c, seen = _lit_controller(led)
    c._prescanLoop(0.0, 1000.0, 0.0, 0.0, 100.0, 5000.0, None, 0.0, 4,
                   light={"name": "LED", "intensity": 0})

    assert seen == [(True, 300.0)]
    assert (led.enabled, led.power) == (True, 300.0)


def test_prescan_without_a_light_leaves_the_lights_alone():
    led = _Light(power=0.0, enabled=False)
    c, seen = _lit_controller(led)
    c._prescanLoop(0.0, 1000.0, 0.0, 0.0, 100.0, 5000.0, None, 0.0, 4)

    assert seen == [(False, 0.0)]

class _Camera:
    def __init__(self, running):
        self._running = running
        self.calls = []

    def startAcquisition(self):
        self.calls.append("start")
        self._running = True

    def stopAcquisition(self):
        self.calls.append("stop")
        self._running = False


def test_prescan_leaves_a_running_live_view_camera_running():
    """The live view starts the camera without a detectorsManager handle, so
    the prescan's stopAcquisition stopped it under the live stream."""
    c = _recording_controller()
    c._detector = cam = _Camera(running=True)
    c._prescanLoop(0.0, 1000.0, 0.0, 0.0, 100.0, 5000.0, None, 0.0, 4)

    assert cam.calls == [] and cam._running


def test_prescan_stops_the_camera_only_when_it_started_it():
    c = _recording_controller()
    c._detector = cam = _Camera(running=False)
    c._prescanLoop(0.0, 1000.0, 0.0, 0.0, 100.0, 5000.0, None, 0.0, 4)

    assert cam.calls == ["start", "stop"]

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all passed")

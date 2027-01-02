"""Strobed StageMap prescan (WP8): pairing, v·D placement, delay calibration,
the manager pass-throughs, and the whole strobed path in simulation.

In a strobed sweep the firmware triggers the camera, flashes the LED ``D`` µs
later and latches the stage X at every CANopen SYNC. Frame k (by the camera's
trigger index) belongs to SYNC n = k + 1 and was taken at ``x_n + v·D``.
"""

import logging
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from imswitch.imcontrol._test.unit.simulated_stage import make_stage, wait_for
from imswitch.imcontrol.controller.controllers.StageMapController import (
    StageMapController, StageMapParams, estimateProfileShift, pairStrobeFrames, spreadBands,
    pickStrobeDelay, strobeAutoDelayUs, strobeFrameKeys, strobeRowScore, strobeSweepResult,
    applyStrobeSettings, strobeSettings, strobeFullScale, strobeLitRange,
    strobeWidthForLevel, strobeFrameCheck, strobeCheckHints, STROBE_PERSISTED_FIELDS)
from imswitch.imcontrol.model.managers.positioners.VirtualStageManager import VirtualStageManager

PERIOD_US = 33333.0


# --------------------------------------------------------------------------- #
# Pure functions
# --------------------------------------------------------------------------- #

def test_auto_delay_puts_the_flash_near_the_end_of_the_window():
    assert strobeAutoDelayUs(30000, 20) == 30000 - 20 - 1000
    assert strobeAutoDelayUs(500, 20) == 0.0            # clamped, never negative
    assert strobeAutoDelayUs(30000, 20, 1200) == 1200   # an explicit delay wins
    assert strobeAutoDelayUs(30000, 20, 0) == 0.0       # ... including zero


def test_pairing_is_relative_to_the_first_trigger_index():
    keys = np.arange(1000, 1010)        # camera counter does not start at 0
    n = np.arange(1, 11)
    x = 100.0 + 10.0 * (n - 1)
    pairs = pairStrobeFrames(keys, n, x, PERIOD_US, 0.0)
    assert [(i, fn) for i, fn, _ in pairs] == [(i, i + 1) for i in range(10)]
    assert [p[2] for p in pairs] == pytest.approx(list(x))


def test_after_the_last_trigger_the_stage_is_on_its_way_to_the_end():
    """Three places are too few for a ramp; the flash comes half a period after its trigger."""
    for end, last in ((500.0, 250.0), (230.0, 230.0)):      # µm; it stops there
        pairs = pairStrobeFrames([7, 8, 9], [1, 2, 3], [0.0, 100.0, 200.0], 100000, 50000, (0.0, end, 1000.0))
        assert [x for _, _, x in pairs] == pytest.approx([50, 150, last])


def test_pairing_tolerates_gaps_in_frames_and_in_reports():
    n = np.arange(1, 13)
    x = 5.0 * (n - 1)
    # frames for SYNC 3 and 8 never arrived; SYNC 12 has a frame but no report
    frameN = [1, 2, 4, 5, 6, 7, 9, 10, 11, 12]
    keys = np.array(frameN) + 499
    # reports for SYNC 5..6 were lost with a CAN frame, and 12 never came
    keep = ~np.isin(n, [5, 6, 12])
    pairs = pairStrobeFrames(keys, n[keep], x[keep], PERIOD_US, 0.0)
    got = {fn: xx for _, fn, xx in pairs}
    assert sorted(got) == [1, 2, 4, 5, 6, 7, 9, 10, 11]   # 12 is outside the reports
    assert got[5] == pytest.approx(20.0) and got[6] == pytest.approx(25.0)  # bridged
    assert all(got[k] == pytest.approx(5.0 * (k - 1)) for k in got)
    # frame indices point back into the input list
    assert [i for i, _, _ in pairs] == list(range(9))


@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_a_frame_belongs_where_the_stage_was_at_its_flash(direction):
    delayUs = 0.6 * PERIOD_US
    # speeds up over the first interval, slows down in the last one, then rests
    x = 1000.0 + direction * np.array([0.0, 40, 140, 240, 340, 400, 420])
    n = np.arange(1, 8)
    pairs = pairStrobeFrames(n + 7, n, x, PERIOD_US, delayUs)
    assert [p[2] for p in pairs] == pytest.approx(list(1000 + direction * np.array([24, 100, 200, 300, 376, 412, 420])))


@pytest.mark.parametrize("speed, period", [(25000.0, 0.067), (7800.0, 0.176), (-25000.0, 0.067)])
def test_the_ramps_at_the_ends_of_a_line_are_followed(speed, period):
    """Too few positions there to draw a line between two of them: measured on a FRAME, up to 100 um off."""
    a, length, v = 300000.0, 5500.0, abs(speed)
    end = length / v + v / a

    def way(t):
        t = np.clip(t, 0, end)
        d = np.where(t < v / a, a * t * t / 2, np.where(t < end - v / a, v * (t - v / a / 2), length - a * (end - t) ** 2 / 2))
        return 1000.0 + d if speed > 0 else 1000.0 + length - d

    n = np.arange(1, 6)
    x = way((n - 1) * period - 0.003)
    true, move = way((n - 1) * period - 0.003 + 0.039), (x[0], 6500.0 if speed > 0 else 1000.0, v)
    placed = [p[2] for p in pairStrobeFrames(n, n, x, period * 1e6, 39000.0, move)]
    assert placed == pytest.approx(list(true), abs=1)
    assert np.abs([p[2] for p in pairStrobeFrames(n, n, x, period * 1e6, 39000.0)] - true).max() > 40
    # a stage that does not move so is placed between its positions
    odd = x + np.array([0, 0, 400, 0, 0])
    *between, last = pairStrobeFrames(n, n, odd, period * 1e6, 39000.0, move)
    assert between == pairStrobeFrames(n, n, odd, period * 1e6, 39000.0)[:-1] and last[2] == move[1]


def test_a_lost_report_is_bridged():
    n = np.array([1, 2, 3, 7, 8, 9])
    pairs = pairStrobeFrames(np.arange(9), n, 3.0 * (n - 1), 1e6, 0.5e6)
    assert [p[2] for p in pairs[:-1]] == pytest.approx([3.0 * (k + 0.5) for k in range(8)])


def test_unevenly_spaced_pictures_show_everything_in_its_place():
    """The ends of a line, where the stage speeds up and slows down: the pictures lie closer there."""
    world = np.tile(np.arange(400.0), (3, 1))
    strip = spreadBands([(x, world[:, x - 40:x + 40]) for x in (40, 60, 120, 180, 215)], 0.0, 400.0, 400.0, 1.0)
    seen = strip.max(axis=0) > 0
    assert strip[1][seen] == pytest.approx(np.arange(400.0)[seen], abs=1) and seen[1:254].all()


def test_frame_keys_fall_back_when_the_camera_reports_no_trigger_index():
    keys, source = strobeFrameKeys([7, 8, 10], [1, 2, 3])
    assert source == "trigger" and list(keys) == [7, 8, 10]
    keys, source = strobeFrameKeys([0, 0, 0], [41, 42, 44])
    assert source == "frame" and list(keys) == [41, 42, 44]
    keys, source = strobeFrameKeys([0, 0, 0], [5, 5, 5])
    assert source == "arrival" and list(keys) == [0, 1, 2]


def test_frame_keys_from_arrival_times_show_skipped_triggers_as_gaps():
    """No trigger index, but arrival times: a camera that took triggers 1, 3, 4
    and 6 of a 31 ms cadence delivers frames 62, 93 and 155 ms apart. The
    frame number would say 1, 2, 3, 4 and pull everything after the first
    gap back by a pulse; the timing says where the gaps are."""
    t0 = 1000.0
    arrivals = [t0, t0 + 0.0625, t0 + 0.0928, t0 + 0.1553]       # ±1.5 ms of USB jitter
    keys, source = strobeFrameKeys([0, 0, 0, 0], [1, 2, 3, 4], arrivals, 31000.0)
    assert source == "timing" and list(keys) == [0, 2, 3, 5]
    # two frames inside one period cannot be told apart: back to frame numbers
    keys, source = strobeFrameKeys([0, 0, 0], [1, 2, 3], [t0, t0 + 0.005, t0 + 0.062], 31000.0)
    assert source == "frame"
    # no period, or a time missing, and the timing is not used either
    assert strobeFrameKeys([0, 0], [1, 2], arrivals[:2], 0.0)[1] == "frame"
    assert strobeFrameKeys([0, 0], [1, 2], [t0, float("nan")], 31000.0)[1] == "frame"
    # a real trigger index still wins
    assert strobeFrameKeys([3, 4, 6], [1, 2, 3], arrivals[:3], 31000.0)[1] == "trigger"


def test_min_period_follows_the_camera_frame_rate_and_the_sweeps_findings():
    """A HIK camera exposing 30 ms reports 15.9 fps (30 ms exposure + 33 ms
    readout): triggers must not come faster than that, whatever the window
    rule says, or every second one is skipped."""
    ctrl = StageMapController.__new__(StageMapController)
    ctrl._logger = logging.getLogger("test")
    ctrl.params = StageMapParams(strobeMinPeriodMs=0.0)
    ctrl._detector = SimpleNamespace(getResultingFrameRate=lambda: 15.942)
    assert ctrl._strobeMinPeriodUs(30000) == pytest.approx(1e6 / 15.942 + 1000, rel=1e-6)
    # a sweep that saw the camera skip triggers doubles it for the next lines
    assert ctrl._strobeMinPeriodUs(30000, {"periodScale": 2.0}) == pytest.approx(
        2 * (1e6 / 15.942 + 1000), rel=1e-6)
    # no report (other cameras, the mock): the old rule
    ctrl._detector = SimpleNamespace(getResultingFrameRate=lambda: None)
    assert ctrl._strobeMinPeriodUs(30000) == 31000
    ctrl._detector = SimpleNamespace()
    assert ctrl._strobeMinPeriodUs(30000) == 31000
    # the window to try next: readout + flash + 5 ms of all-rows range, else x1.5
    assert ctrl._longerStrobeWindowUs(30000, 200, 32700) == pytest.approx(37900)
    assert ctrl._longerStrobeWindowUs(30000, 200, 0.0) == pytest.approx(45000)
    assert ctrl._longerStrobeWindowUs(200000, 200, 0.0) is None


def test_sweep_events_are_merged_in_arrival_order():
    events = [{"type": "report", "n": [1, 2], "x": [0.0, 5.0]},
              {"type": "report", "n": [3, 4, 5], "x": [10.0, 15.0]},   # short x: cut
              {"type": "done", "frames": 5, "camera": 5}]
    n, x, done = strobeSweepResult(events)
    assert n == [1, 2, 3, 4] and x == [0.0, 5.0, 10.0, 15.0]
    assert done["frames"] == 5
    assert strobeSweepResult(events[:1])[2] is None


def rolling_shutter_frame(delayUs, rows=64, cols=16, lineUs=100.0, windowUs=10000.0,
                          widthUs=20.0, black=100.0, lit=1000.0, rng=None):
    """Row r is open from r·line to r·line + window; lit if the flash fits inside."""
    r = np.arange(rows)[:, None]
    open_ = (delayUs >= r * lineUs) & (delayUs + widthUs <= r * lineUs + windowUs)
    frame = np.where(open_, black + lit, black) * np.ones((rows, cols))
    if rng is not None:
        frame = frame + rng.normal(0, 5, frame.shape)
    return frame


def test_metric_prefers_the_bright_and_even_frame():
    rng = np.random.default_rng(0)
    dark = strobeRowScore(rolling_shutter_frame(-50000, rng=rng))
    half = strobeRowScore(rolling_shutter_frame(3200, rng=rng))    # rows 33.. dark
    full = strobeRowScore(rolling_shutter_frame(8000, rng=rng))    # every row open
    assert full["score"] > 5 * half["score"] and full["score"] > 5 * dark["score"]
    assert dark["uniformity"] > 0.9 and half["uniformity"] < 0.2
    assert full["uniformity"] > 0.95


def test_calibration_picks_a_delay_where_every_row_is_open():
    rng = np.random.default_rng(1)
    delays = np.arange(0, 10000, 250.0)
    scores = [strobeRowScore(rolling_shutter_frame(d, rng=rng))["score"] for d in delays]
    best = pickStrobeDelay(delays, scores)
    # all 64 rows are open for delays in [6300, 9980]; the middle keeps margin
    assert 6300 <= best <= 9980
    assert abs(best - (6300 + 9980) / 2) < 600
    assert pickStrobeDelay(delays, np.zeros(delays.size)) is None


# --------------------------------------------------------------------------- #
# Manager pass-throughs
# --------------------------------------------------------------------------- #

def test_esp32_stage_sweeps_in_the_user_frame():
    stage, board = make_stage(offsets={"X": 500})
    got = []
    stage.registerStrobeSweepCallback(got.append)
    stage.move(0, "X", is_absolute=True)
    assert stage.startStrobeSweep(axis="X", target=1500, speed=50000, period_us=10000, laser=4, delay_us=1200, width_us=20)
    wait_for(lambda: got and got[-1]["type"] == "done")
    sent = board.requests[-1]["strobesweep"]
    assert (sent["axis"], sent["target"], sent["speed"]) == (1, 2000, 50000)       # device = user + offset
    assert (sent["laser"], sent["delayUs"], sent["widthUs"]) == (4, 1200, 20)
    assert strobeSweepResult(got) == ([1, 2, 3, 4], [0, 500, 1000, 1500], got[-1])
    assert (got[-1]["end"], got[-1]["frames"], got[-1]["camera"]) == ("reached", 4, 4)
    stage.unregisterStrobeSweepCallback(got.append)
    assert stage.startStrobeSweep(target=0, speed=100)
    assert stage.stopStrobeSweep() and got[-1]["frames"] == 4


def test_esp32_stage_respects_the_soft_limits():
    stage, board = make_stage(limitXenabled=True, minX=0, maxX=5000)
    assert stage.startStrobeSweep(axis="X", target=6000.0, speed=1000) is False
    assert not any("strobesweep" in request for request in board.requests)


def test_firmware_without_the_strobe_module():
    stage, board = make_stage()
    for modules, can in (({"strobesweep": 1}, True), ({}, False)):
        board.answers["/modules_get"] = {"modules": modules}
        assert stage.hasStrobeSweep() is can


# --------------------------------------------------------------------------- #
# Simulation: VirtualStageManager + a triggered fake camera + the controller
# --------------------------------------------------------------------------- #

MARGIN = 128


class FakePositioner:
    def __init__(self):
        self.position = {"X": 0.0, "Y": 0.0, "Z": 0.0, "A": 0.0}
        self.lock = threading.Lock()

    def move(self, x=None, y=None, z=None, a=None, is_absolute=False):
        with self.lock:
            for axis, v in (("X", x), ("Y", y), ("Z", z), ("A", a)):
                if v is not None:
                    self.position[axis] = v if is_absolute else self.position[axis] + v

    def get_position(self):
        with self.lock:
            return dict(self.position)


def virtual_stage():
    info = SimpleNamespace(
        axes=["X", "Y", "Z", "A"], stageOffsets={}, forPositioning=True,
        forScanning=False, resetOnClose=False,
        managerProperties={"stepsizeX": 1, "stepsizeY": 1, "stepsizeZ": 1, "stepsizeA": 1})
    comm = SimpleNamespace(sigUpdateMotorPosition=SimpleNamespace(emit=lambda *a: None))
    return VirtualStageManager(info, "VirtualStage", commChannel=comm,
                               rs232sManager={"VirtualMicroscope": SimpleNamespace(
                                   _positioner=FakePositioner())})


class TriggeredCamera:
    """Exposes one frame per simulated trigger while in external-trigger mode.

    ``scene`` mode shows the 1-D ``world`` around where the stage really was
    at the flash (latched X plus the motion during the delay). ``rolling``
    mode ignores the scene and lights the rows whose exposure contained the
    flash, as a rolling shutter would.
    """

    def __init__(self, stage, world, shape=(32, 64), trig0=1000, dropN=(), mode="scene",
                 lineUs=30.0, perUs=None, minPeriodUs=0.0, readoutUs=None, withArrivals=False):
        self.stage, self.world, self.mode, self.lineUs = stage, world, mode, lineUs
        # perUs: counts per µs of flash (None = fixed 1100); minPeriodUs: the
        # camera ignores triggers that come sooner after its last frame.
        self.perUs, self.minPeriodUs, self._lastN = perUs, minPeriodUs, None
        # readoutUs: when set, the camera reports a frame rate of
        # 1 / (exposure + readout) like a HIK camera does; trig0=None models a
        # camera whose trigger index stays 0; withArrivals adds the host
        # arrival time of every frame to the chunk, as the HIK driver does.
        self.readoutUs, self.withArrivals = readoutUs, withArrivals
        self.H, self.W = shape
        self.trig0, self.dropN = trig0, set(dropN)
        self.parameters = {"exposure": SimpleNamespace(value=10.0),
                           "trigger_source": SimpleNamespace(value="Continous")}
        self.pixelSizeUm = [1, 1.0, 1.0]
        self.shape = (self.W, self.H)
        self._buffer, self._lock, self.frameNum = [], threading.Lock(), 0
        self._start, self.cable, self.softwareTriggers = 0.0, True, 0
        stage.strobeTriggerListeners.append(self.onTrigger)

    def render(self, x):
        c = int(round(x)) + MARGIN
        return np.tile(self.world[c - self.W // 2:c + self.W // 2], (self.H, 1))

    def getLatestFrame(self, returnFrameNumber=False):
        frame = self.render(self.stage.getPosition()["X"])
        return (frame, self.frameNum) if returnFrameNumber else frame

    def getParameter(self, name):
        return self.parameters[name].value

    def setParameter(self, name, value):
        self.parameters[name].value = value

    def setTriggerSource(self, source):
        self.parameters["trigger_source"].value = source

    def sendSoftwareTrigger(self):
        self.softwareTriggers += 1
        if self.parameters["trigger_source"].value == "Internal trigger":
            n = self.stage.strobeSweepRequest["reported"] = self.stage.strobeSweepRequest.get("reported", 0) + 1
            self.expose(n, self.stage.getPosition()["X"])

    def flushBuffers(self):
        with self._lock:
            self._buffer = []

    def getResultingFrameRate(self):
        if self.readoutUs is None:
            return None
        return 1e6 / (self.parameters["exposure"].value * 1000.0 + self.readoutUs)

    def getChunkWithTriggerIndex(self):
        with self._lock:
            items, self._buffer = self._buffer, []
        if not items:
            empty = (np.zeros((0,)), np.zeros((0,), int), np.zeros((0,), int))
            return empty + (np.zeros((0,)),) if self.withArrivals else empty
        frames, ids, trigs, times = zip(*items)
        chunk = (np.array(frames), np.array(ids), np.array(trigs))
        return chunk + (np.array(times),) if self.withArrivals else chunk

    def onTrigger(self, n, x):
        if self.cable and self.parameters["trigger_source"].value == "External trigger":
            self.expose(n, x)

    def expose(self, n, x):
        req = self.stage.strobeSweepRequest
        delay = float(req["delay_us"] or 0.0)
        if self.mode == "rolling":
            windowUs = self.parameters["exposure"].value * 1000.0
            r = np.arange(self.H)[:, None]
            opens = r * self.lineUs
            lit = (delay >= opens) & (delay + req["width_us"] <= opens + windowUs)
            level = 1100 if self.perUs is None else min(100 + self.perUs * req["width_us"], 4095)
            frame = np.where(lit, level, 100) * np.ones((self.H, self.W))
        else:
            if n == 1:
                self._start = x
            dist = req["target"] - self._start
            t = (n - 1) * req["period_us"] * 1e-6 + delay * 1e-6
            frame = self.render(self._start + np.sign(dist) * min(abs(dist), req["speed"] * t))
        if n == 1:
            self._lastN, self._arrival0 = None, time.time()
        # Arrival on the trigger clock, as with a firmware timer: the virtual
        # sweep thread catches up after a stall (busy CI runner) and would
        # otherwise stamp two kept frames with the same trigger period.
        arrival = self._arrival0 + (n - 1) * req["period_us"] * 1e-6
        if self.minPeriodUs and self._lastN is not None and \
                (n - self._lastN) * req["period_us"] < self.minPeriodUs:
            return                      # still reading out: the trigger is ignored
        self._lastN = n
        self.frameNum += 1
        if n in self.dropN:
            return                      # lost between camera and host
        trig = 0 if self.trig0 is None else self.trig0 + n
        with self._lock:
            self._buffer.append((frame, self.frameNum, trig, arrival))


class Lasers(dict):
    def getAllDeviceNames(self):
        return list(self.keys())


class StrobeLaser:
    def __init__(self, channel=4):
        self.channel_index, self.enabled, self.calls, self.longest = channel, False, [], 1000

    def setStrobe(self, enable, delayUs=0, widthUs=20):
        self.calls.append((bool(enable), delayUs, widthUs))
        return {"strobe": {"supported": 1, "widthUs": min(widthUs, self.longest)}}


def controller(stage, camera, lasers, **params):
    ctrl = StageMapController.__new__(StageMapController)
    ctrl._logger = logging.getLogger("test")
    ctrl.params = StageMapParams(**params)
    ctrl._detector, ctrl._detectorName, ctrl._stage = camera, "cam", stage
    ctrl._master = SimpleNamespace(lasersManager=Lasers(lasers))
    ctrl._tiles, ctrl._tilesLock, ctrl._nextTileId = [], threading.Lock(), 0
    ctrl._initScanMosaic()
    ctrl._sessionPath, ctrl._startedCamera, ctrl._isRunning = None, False, False
    ctrl._shouldStop, ctrl._snapRequested = threading.Event(), threading.Event()
    ctrl._monitorThread = ctrl._prescanThread = None
    ctrl._prescanLagS, ctrl._strobeCalibrating, ctrl._lastError = 0.0, False, ""
    return ctrl


def world(rng, spanPx):
    x = np.arange(-MARGIN, spanPx + MARGIN, dtype=float)
    w = np.full_like(x, 200.0)
    for c in rng.uniform(0, spanPx, 30):
        w -= 120 * np.exp(-((x - c) ** 2) / (2 * rng.uniform(8, 40) ** 2))
    return np.clip(w, 20, 255).astype(np.uint16)


def test_strobed_prescan_fills_the_strip_where_the_frames_were_taken():
    rng = np.random.default_rng(5)
    span, speed, delayUs = 2000.0, 20000.0, 1500.0
    stage = virtual_stage()
    w = world(rng, int(span))
    camera = TriggeredCamera(stage, w, dropN={5, 17})
    laser = StrobeLaser()
    # v·D = 30 µm = 7.5 strip px: uncorrected strips would miss by that much,
    # in opposite directions on the two lines.
    ctrl = controller(stage, camera, {"LED": laser}, prescanStrobe=True,
                      strobeWindowMs=2.0, strobeDelayUs=delayUs)
    strips = []
    realAdd = ctrl._addStrip
    ctrl._addStrip = lambda strip, *a: (strips.append((strip, a)), realAdd(strip, *a))
    freeRunLines = []
    ctrl._sweepLine = lambda *a: freeRunLines.append(a)

    ctrl._prescanLoop(0.0, span, 0.0, 100.0, 100.0, speed, None, 0.0, 4)

    assert len(strips) == 2 and freeRunLines == []
    assert stage.strobeSweepRequest["laser"] == 4
    assert stage.strobeSweepRequest["delay_us"] == delayUs
    assert stage.strobeSweepRequest["width_us"] == 20.0
    for strip, (minX, maxX, y, scale) in strips:
        assert (minX, maxX, scale) == (0.0, span, 4.0)
        assert strip.shape == (8, 500)
        assert (strip.max(axis=0) > 0).mean() > 0.9
        cols = np.round(np.linspace(0, span, strip.shape[1])).astype(int) + MARGIN
        truth = np.tile(w[cols], (strip.shape[0], 1))
        assert abs(estimateProfileShift(strip, truth, maxShiftPx=40)) <= 1
    # everything put back: camera free-running at its exposure, strobe off
    assert camera.parameters["trigger_source"].value == "Continous"
    assert camera.parameters["exposure"].value == 10.0
    assert laser.calls[-1][0] is False
    assert len(ctrl._tiles) == 2 and ctrl._tiles[0]["kind"] == "prescan"


def _strips_of(ctrl):
    strips = []
    realAdd = ctrl._addStrip
    ctrl._addStrip = lambda strip, *a: (strips.append((strip, a)), realAdd(strip, *a))
    return strips


def _truth(w, span, strip):
    cols = np.round(np.linspace(0, span, strip.shape[1])).astype(int) + MARGIN
    return np.tile(w[cols], (strip.shape[0], 1))


def test_strobed_sweep_counts_the_speed_in_motor_steps():
    """A motor step of 0.5 µm: 1000 steps/s are 500 µm/s, one 64 µm field per 128 ms,
    and the camera's limit of 64 µm per 33 ms is twice as many steps."""
    for speed, expected in ((1000.0, 1000.0), (20000.0, 2 * 64.0 / 0.033)):
        stage = virtual_stage()
        stage.stepSizes = {"X": -0.5}
        ctrl = controller(stage, TriggeredCamera(stage, world(np.random.default_rng(6), 2000), readoutUs=30000.0),
                          {"LED": StrobeLaser()}, prescanStrobe=True, strobeWindowMs=2.0, strobeDelayUs=100.0)
        asked = []
        ctrl._runStrobeSweep = lambda target, speed, periodUs, *a, **k: asked.append((speed, periodUs))
        ctrl._sweepLine = lambda *a: None
        ctrl._prescanLoop(0.0, 2000.0, 0.0, 0.0, 100.0, speed, None, 0.0, 4)
        steps, periodUs = asked[0]
        assert steps == pytest.approx(expected, rel=1e-3)
        assert steps * 0.5 * periodUs * 1e-6 <= 64.0 + 1e-6          # no gap between the fields


def test_strobed_sweep_paces_itself_by_the_cameras_frame_rate():
    """The camera reports 1/(2 ms + 30 ms) fps at the window: the firmware is
    asked for one frame per 33 ms, and the stage slows from the requested
    20 mm/s to one field per frame, so the strip has no gaps."""
    span, dx = 2000.0, 64.0                       # dx = the 64 px field at 1 µm/px
    stage = virtual_stage()
    w = world(np.random.default_rng(6), int(span))
    camera = TriggeredCamera(stage, w, readoutUs=30000.0)
    ctrl = controller(stage, camera, {"LED": StrobeLaser()}, prescanStrobe=True,
                      strobeWindowMs=2.0, strobeDelayUs=100.0)
    strips = _strips_of(ctrl)
    ctrl._prescanLoop(0.0, span, 0.0, 100.0, 100.0, 20000.0, None, 0.0, 4)

    req = stage.strobeSweepRequest
    assert req["period_us"] == pytest.approx(33000)
    assert req["speed"] == pytest.approx(dx / 0.033, rel=1e-3)
    assert len(strips) == 2
    for strip, _ in strips:
        assert (strip.max(axis=0) > 0).mean() > 0.9
        assert abs(estimateProfileShift(strip, _truth(w, span, strip), maxShiftPx=40)) <= 1


def test_skipped_triggers_without_trigger_index_leave_gaps_not_a_shift():
    """The failure seen on the FRAME setup: the camera reports no trigger
    index and takes only every second trigger. Pairing by frame number
    packed the frames into the first half of each line (black second half,
    lines misaligned). Arrival times keep each frame where it was taken, and
    the following lines run at twice the period so nothing is skipped."""
    span, dx, window = 2000.0, 64.0, 15.0        # 16 ms period: real-time sleeps are reliable
    stage = virtual_stage()
    w = world(np.random.default_rng(7), int(span))
    camera = TriggeredCamera(stage, w, trig0=None, withArrivals=True,
                             minPeriodUs=1.5 * (window + 1.0) * 1000.0)
    ctrl = controller(stage, camera, {"LED": StrobeLaser()}, prescanStrobe=True,
                      strobeWindowMs=window, strobeDelayUs=100.0)
    strips = _strips_of(ctrl)
    requests = []
    realStart = stage.startStrobeSweep
    stage.startStrobeSweep = lambda **kw: (requests.append(kw), realStart(**kw))[1]
    ctrl._prescanLoop(0.0, span, 0.0, 100.0, 100.0, 20000.0, None, 0.0, 4)

    assert len(strips) == 2 and len(requests) == 2
    first, second = strips[0][0], strips[1][0]
    filled = first.max(axis=0) > 0
    half = filled.size // 2
    # every other field: about 60 % covered, and the same in both halves
    assert 0.4 < filled[:half].mean() < 0.8 and 0.4 < filled[half:].mean() < 0.8
    assert abs(estimateProfileShift(first, _truth(w, span, first), maxShiftPx=40)) <= 1
    # line two: twice the period, half the speed, every trigger taken, no gaps
    assert requests[1]["period_us"] == pytest.approx(2 * requests[0]["period_us"])
    assert requests[1]["speed"] == pytest.approx(requests[0]["speed"] / 2, rel=1e-3)
    assert (second.max(axis=0) > 0).mean() > 0.9
    assert abs(estimateProfileShift(second, _truth(w, span, second), maxShiftPx=40)) <= 1


def test_strobe_mode_falls_back_to_the_free_running_prescan():
    stage = virtual_stage()
    camera = TriggeredCamera(stage, world(np.random.default_rng(0), 100))
    laser = StrobeLaser()
    # off (the default): nothing is even asked
    ctrl = controller(stage, camera, {"LED": laser})
    ctrl._strobeSetup = lambda: pytest.fail("capability probed although strobe is off")
    assert ctrl._enterStrobeMode() is None
    # on, but no laser can strobe
    ctrl = controller(stage, camera, {"LED": SimpleNamespace(channel_index=0)},
                      prescanStrobe=True)
    assert ctrl._enterStrobeMode() is None
    # on, but the camera cannot report trigger indices
    plain = SimpleNamespace(getLatestFrame=lambda: np.zeros((4, 4)))
    ctrl = controller(stage, plain, {"LED": laser}, prescanStrobe=True)
    assert ctrl._strobeSetup()[0] is None and ctrl._enterStrobeMode() is None
    # on, but the firmware has no strobe sweep
    stage.hasStrobeSweep = lambda: False
    ctrl = controller(stage, camera, {"LED": laser}, prescanStrobe=True)
    laserFound, reason = ctrl._strobeSetup()
    assert laserFound is None and "strobesweep" in reason
    assert ctrl._enterStrobeMode() is None
    # the camera was never touched on the way out
    assert camera.parameters["trigger_source"].value == "Continous"
    assert camera.parameters["exposure"].value == 10.0



def test_old_laser_node_behind_a_new_master_falls_back():
    """New master firmware, old illumination-node firmware: the strobe-off probe
    answers supported=0 (or nothing), so the free-running prescan runs."""
    stage = virtual_stage()
    camera = TriggeredCamera(stage, world(np.random.default_rng(0), 100))

    class OldNodeLaser(StrobeLaser):
        def setStrobe(self, enable, delayUs=0, widthUs=20):
            self.calls.append((bool(enable), delayUs, widthUs))
            return {"strobe": {"supported": 0}, "return": 0,
                    "error": "laser node has no strobe support (firmware too old)"}

    old = OldNodeLaser()
    ctrl = controller(stage, camera, {"LED": old}, prescanStrobe=True)
    laserFound, reason = ctrl._strobeSetup()
    assert laserFound is None and "firmware too old" in reason
    assert old.calls == [(False, 0, 20)]           # the probe only ever switches the strobe off
    assert ctrl._enterStrobeMode() is None

    class SilentLaser(StrobeLaser):
        def setStrobe(self, enable, delayUs=0, widthUs=20):
            return None                              # old uc2rest or no answer
    ctrl = controller(stage, camera, {"LED": SilentLaser()}, prescanStrobe=True)
    assert ctrl._strobeSetup()[0] is None
    assert camera.parameters["trigger_source"].value == "Continous"


def test_delay_calibration_in_simulation_stores_the_best_delay():
    stage = virtual_stage()
    camera = TriggeredCamera(stage, world(np.random.default_rng(0), 100), mode="rolling")
    laser = StrobeLaser()
    ctrl = controller(stage, camera, {"LED": laser}, strobeWindowMs=2.0)
    result = ctrl.calibrateStageMapStrobeDelay(delayMinUs=0, delayMaxUs=-1,
                                               delayStepUs=100, framesPerDelay=2)
    assert result["success"], result
    assert len(result["table"]) == 20 and all(r["frames"] == 2 for r in result["table"])
    # rows open together for delays in [31 * 30, 2000 - 20] µs
    assert 930 <= result["bestDelayUs"] <= 1980
    assert ctrl.params.strobeDelayUs == result["bestDelayUs"]
    assert stage.strobeSweepRequest["max_frames"] == 2          # no motion, N frames
    assert stage.getPosition()["X"] == pytest.approx(0.0)
    assert camera.parameters["trigger_source"].value == "Continous"
    assert camera.parameters["exposure"].value == 10.0
    assert laser.calls[-1][0] is False


def test_stopping_mid_line_switches_the_strobe_off_and_restores_the_camera():
    stage = virtual_stage()
    camera = TriggeredCamera(stage, world(np.random.default_rng(2), 2000))
    laser = StrobeLaser()
    ctrl = controller(stage, camera, {"LED": laser}, prescanStrobe=True, strobeWindowMs=2.0)
    run = threading.Thread(target=ctrl._prescanLoop,
                           args=(0.0, 2000.0, 0.0, 1000.0, 100.0, 1000.0, None, 0.0, 4))
    run.start()
    deadline = threading.Event()
    while not stage.strobeSweepRequest and not deadline.wait(0.01):
        pass
    ctrl._shouldStop.set()
    run.join(timeout=10)
    assert not run.is_alive()
    assert not stage._strobeThread.is_alive()          # the sweep was stopped
    assert laser.calls and laser.calls[-1][0] is False
    assert camera.parameters["trigger_source"].value == "Continous"
    assert camera.parameters["exposure"].value == 10.0


def test_start_prescan_strobe_flag_reports_whether_strobing_runs(monkeypatch):
    """startPrescan(strobe=...) sets the param and answers up front whether the
    strobed sweep will run; the prescan thread reuses that check."""
    stage = virtual_stage()
    camera = TriggeredCamera(stage, world(np.random.default_rng(0), 100))
    laser = StrobeLaser()
    ctrl = controller(stage, camera, {"LED": laser})
    ctrl._createSession = lambda: setattr(ctrl, "_sessionPath", "/tmp/x")
    ctrl._dropTiles = lambda kind: None
    ctrl._emitStatus = lambda: None
    started = []
    monkeypatch.setattr(threading.Thread, "start", lambda self: started.append(self))

    res = ctrl.startPrescan(0, 100, 0, 0, dy=10, speedX=100, strobe=True)
    assert res["success"] and res["strobe"] is True and res["strobeReason"] == ""
    assert ctrl.params.prescanStrobe is True and ctrl._strobePreflight[0] is laser

    ctrl._prescanThread = None
    stage.hasStrobeSweep = lambda: False
    res = ctrl.startPrescan(0, 100, 0, 0, dy=10, speedX=100)       # keeps the setting
    assert res["strobe"] is False and "strobesweep" in res["strobeReason"]

    ctrl._prescanThread = None
    res = ctrl.startPrescan(0, 100, 0, 0, dy=10, speedX=100, strobe=False)
    assert "strobe" not in res and ctrl.params.prescanStrobe is False
    assert len(started) == 3



# --------------------------------------------------------------------------- #
# Strobe settings persistence and the full calibration
# --------------------------------------------------------------------------- #

def test_strobe_settings_roundtrip_and_bad_input():
    p = StageMapParams(prescanStrobe=True, strobeWidthUs=35, strobeDelayUs=21000,
                       strobeWindowMs=25, strobeMinPeriodMs=31.5)
    data = strobeSettings(p)
    assert set(data) == set(STROBE_PERSISTED_FIELDS)
    back = applyStrobeSettings(StageMapParams(), data)
    assert (back.prescanStrobe, back.strobeWidthUs, back.strobeDelayUs,
            back.strobeWindowMs, back.strobeMinPeriodMs) == (True, 35, 21000, 25, 31.5)
    # unknown keys ignored, a bad value leaves only that field at its default
    junk = applyStrobeSettings(StageMapParams(), {"strobeWidthUs": "wide", "strobeDelayUs": 900,
                                                  "minMoveFraction": 0.9, "nope": 1})
    assert junk.strobeWidthUs == 20.0 and junk.strobeDelayUs == 900
    assert junk.minMoveFraction == StageMapParams().minMoveFraction   # not a strobe field
    assert applyStrobeSettings(StageMapParams(), ["not", "a", "dict"]) == StageMapParams()


def test_settings_file_written_by_set_params_and_read_back(tmp_path):
    stage = virtual_stage()
    camera = TriggeredCamera(stage, world(np.random.default_rng(0), 100))
    ctrl = controller(stage, camera, {})
    ctrl._emitStatus = lambda: None
    ctrl._strobeSettingsFile = str(tmp_path / "config" / "stagemap_strobe.json")
    ctrl.setStageMapParams(StageMapParams(prescanStrobe=True, strobeWidthUs=42, strobeWindowMs=12))
    fresh = controller(stage, camera, {})
    fresh._strobeSettingsFile = ctrl._strobeSettingsFile
    fresh._loadStrobeSettings()
    assert fresh.params.prescanStrobe is True
    assert (fresh.params.strobeWidthUs, fresh.params.strobeWindowMs) == (42, 12)
    # a broken file is reported and ignored
    (tmp_path / "config" / "stagemap_strobe.json").write_text("{not json")
    broken = controller(stage, camera, {})
    broken._strobeSettingsFile = ctrl._strobeSettingsFile
    broken._loadStrobeSettings()
    assert broken.params == StageMapParams()


def test_full_scale_lit_range_and_width_rule():
    assert strobeFullScale(np.array([[3, 200]], np.uint8)) == 255
    assert strobeFullScale(np.array([[3, 4000]], np.uint16)) == 4095
    assert strobeFullScale(np.array([[3, 9000]], np.uint16)) == 16383
    assert strobeFullScale(np.array([[3, 60000]], np.uint16)) == 65535
    assert strobeLitRange([0, 1, 2, 3, 4], [0, 0.97, 1.0, 0.96, 0.2]) == (1.0, 3.0)
    assert strobeLitRange([0, 1], [0, 0]) is None
    # linear in width above the dark level: 20 us gives 100 counts over 100 dark
    assert strobeWidthForLevel(20, 200, 100, 4095, 0.6) == pytest.approx(200.0)      # capped x10
    assert strobeWidthForLevel(200, 1100, 100, 4095, 0.6) == pytest.approx(471.4, rel=1e-3)
    assert strobeWidthForLevel(900, 3000, 100, 4095, 0.9) == 1000.0                  # firmware limit
    assert strobeWidthForLevel(20, 100, 100, 4095, 0.6) == 20.0                      # no signal: keep


def test_frame_check_classifies_every_way_a_frame_can_miss_its_flash():
    ok = strobeFrameCheck([1100] * 5, [1.0] * 5, [11, 12, 13, 14, 15], 5, 1100, 100, 1.0)
    assert ok["ok"] and ok["missing"] == 0
    # a trigger gap (camera index 13 missing) counts even if pulses match frames
    gap = strobeFrameCheck([1100] * 4, [1.0] * 4, [11, 12, 14, 15], 4, 1100, 100, 1.0)
    assert gap["missing"] == 1 and not gap["ok"]
    mixed = strobeFrameCheck([1100, 150, 2300, 1100], [1.0, 1.0, 1.0, 0.5], [1, 2, 3, 4], 6,
                             1100, 100, 1.0)
    assert (mixed["dark"], mixed["double"], mixed["uneven"], mixed["missing"]) == (1, 1, 1, 2)
    hints = strobeCheckHints(dict(mixed, periodUs=31000), (20000, 21000), 30000, 0.5)
    text = " ".join(hints)
    assert "skipped 2 of 6" in text and "stayed dark" in text and "two flashes" in text
    assert "1.0 ms of timing margin" in text
    good = strobeCheckHints(dict(ok, periodUs=31000), (10000, 25000), 30000, 0.6)
    assert good == ["Every trigger gave one frame lit by one flash, at one frame per 31.0 ms."]
    tight = strobeCheckHints(dict(ok, periodUs=31000), (10000, 11000), 30000, 0.6)
    assert tight[0].startswith("Every trigger") and "timing margin" in tight[1]


def test_without_a_trigger_cable_the_computer_triggers_the_camera():
    stage = virtual_stage()
    camera = TriggeredCamera(stage, world(np.random.default_rng(0), 100), mode="rolling", minPeriodUs=0)
    camera.cable = False
    ctrl = controller(stage, camera, {"LED": StrobeLaser()}, strobeWindowMs=2.0)
    ctrl._emitStatus = lambda: None
    result = ctrl.calibrateStageMapStrobe(delayStepUs=500, framesPerDelay=2, testFrames=4)
    assert not result["success"] and "Trigger cable missing" in result["error"]
    ctrl.params.strobeSoftwareTrigger = True
    result = ctrl.calibrateStageMapStrobe(delayStepUs=500, framesPerDelay=2, testFrames=4)
    assert result["success"] and result["matched"], result
    assert result["periodUs"] == 2000 + 1000 + 5000             # the computer's trigger is not as even
    assert result["bestDelayUs"] == result["litRangeUs"][1]     # it comes late at times, never early
    assert camera.softwareTriggers and stage.strobeSweepRequest["report"] == 1
    assert camera.parameters["trigger_source"].value == "Continous"


def test_a_prescan_without_a_trigger_cable_ends_after_its_first_line_and_says_why():
    stage = virtual_stage()
    camera = TriggeredCamera(stage, world(np.random.default_rng(0), 500))
    camera.cable = False
    ctrl = controller(stage, camera, {"LED": StrobeLaser()}, prescanStrobe=True, strobeWindowMs=2.0)
    asked, sweep = [], ctrl._runStrobeSweep
    ctrl._runStrobeSweep = lambda *a, **k: (asked.append(a[0]), sweep(*a, **k))[1]
    ctrl._prescanLoop(0.0, 500.0, 0.0, 300.0, 100.0, 20000.0, None, 0.0, 4)
    assert len(asked) == 1 and ctrl._lastError.startswith("Trigger cable missing")


def test_the_flash_is_not_calibrated_beyond_what_the_board_allows():
    stage = virtual_stage()
    camera = TriggeredCamera(stage, world(np.random.default_rng(0), 100), mode="rolling", perUs=5.0)
    laser = StrobeLaser()
    laser.longest = 20
    ctrl = controller(stage, camera, {"LED": laser}, strobeWindowMs=3.0, strobeWidthUs=15)
    ctrl._emitStatus = lambda: None
    result = ctrl.calibrateStageMapStrobe(delayStepUs=250, framesPerDelay=2, testFrames=4)
    assert result["success"] and result["widthUs"] == 20
    assert any("dim" in hint for hint in result["hints"])


def test_full_calibration_in_simulation_sets_delay_width_and_frame_rate(tmp_path):
    """Rolling shutter (31 rows x 30 us readout), 3 ms window, dim flash, and a
    camera that needs 6 ms between frames: the calibration finds a delay where
    all rows are lit, raises the width to 60 % of full scale, and lengthens
    the frame period until no trigger is skipped. Everything is persisted."""
    stage = virtual_stage()
    camera = TriggeredCamera(stage, world(np.random.default_rng(0), 100), mode="rolling",
                             perUs=5.0, minPeriodUs=6000.0)
    laser = StrobeLaser()
    ctrl = controller(stage, camera, {"LED": laser}, strobeWindowMs=3.0, strobeWidthUs=20)
    ctrl._emitStatus = lambda: None
    ctrl._strobeSettingsFile = str(tmp_path / "stagemap_strobe.json")
    result = ctrl.calibrateStageMapStrobe(adjustWidth=True, delayStepUs=250,
                                          framesPerDelay=2, testFrames=8)
    assert result["success"] and result["matched"], result
    lo, hi = result["litRangeUs"]
    assert 930 <= lo <= result["bestDelayUs"] <= hi
    assert result["widthFromUs"] == 20
    assert 400 <= result["widthUs"] <= 520                  # ~60 % of 4095 at 5 counts/us
    assert result["level"] == pytest.approx(0.6, abs=0.06)
    periods = [c["periodUs"] for c in result["checks"]]
    assert periods[0] == pytest.approx(4000) and result["checks"][0]["missing"] > 0
    assert result["check"]["missing"] == 0 and result["periodUs"] >= 6000
    assert ctrl.params.strobeMinPeriodMs == pytest.approx(result["periodUs"] / 1000)
    assert ctrl.params.strobeDelayUs == result["bestDelayUs"]
    assert ctrl.params.strobeWidthUs == result["widthUs"]
    assert "one frame lit by one flash" in result["hints"][0]
    # the wider flash shrank the all-rows range; the delay was re-centred inside it
    lo, hi = result["litRangeUs"]
    assert lo <= result["bestDelayUs"] <= hi and hi - lo >= 500
    assert any("timing margin" in h for h in result["hints"][1:]) or hi - lo >= 2000
    # persisted, and the camera is back as it was
    saved = __import__("json").loads((tmp_path / "stagemap_strobe.json").read_text())
    assert saved["strobeWidthUs"] == result["widthUs"]
    assert saved["strobeMinPeriodMs"] == pytest.approx(result["periodUs"] / 1000)
    assert camera.parameters["trigger_source"].value == "Continous"
    assert camera.parameters["exposure"].value == 10.0
    assert laser.calls[-1][0] is False
    # the prescan now uses the calibrated minimum period
    assert ctrl._strobeMinPeriodUs(3000) == pytest.approx(result["periodUs"])


def test_full_calibration_lengthens_a_window_shorter_than_the_readout(tmp_path):
    """Readout 6.2 ms (31 rows x 200 us), 3 ms window: no delay can light every
    row — the FRAME failure ("No delay lit every row at once"). The camera
    reports no frame rate, so the window grows by half until it does, and
    the longer window is stored; the live exposure is put back afterwards."""
    stage = virtual_stage()
    camera = TriggeredCamera(stage, world(np.random.default_rng(0), 100), mode="rolling",
                             lineUs=200.0)
    ctrl = controller(stage, camera, {"LED": StrobeLaser()}, strobeWindowMs=3.0)
    ctrl._emitStatus = lambda: None
    ctrl._strobeSettingsFile = str(tmp_path / "stagemap_strobe.json")
    result = ctrl.calibrateStageMapStrobe(delayStepUs=500, framesPerDelay=1, testFrames=4)
    assert result["success"] and result["matched"], result
    assert result["windowTries"] == [3000.0, 4500.0, 6750.0]
    assert result["windowUs"] == 6750.0 and result["windowFromUs"] == 3000.0
    assert 6200 <= result["bestDelayUs"] <= 6750 - 20
    assert 5500 <= result["readoutUs"] <= 6800
    assert ctrl.params.strobeWindowMs == pytest.approx(6.75)
    assert any("lengthened from 3.0 to 6.8 ms" in h for h in result["hints"])
    saved = __import__("json").loads((tmp_path / "stagemap_strobe.json").read_text())
    assert saved["strobeWindowMs"] == pytest.approx(6.75)
    assert camera.parameters["exposure"].value == 10.0


def test_full_calibration_takes_the_readout_from_the_cameras_frame_rate():
    """Same sensor, but the camera reports its frame rate: one try is enough,
    and the window lands at readout + flash + 5 ms of all-rows range."""
    stage = virtual_stage()
    camera = TriggeredCamera(stage, world(np.random.default_rng(0), 100), mode="rolling",
                             lineUs=200.0, readoutUs=6200.0)
    ctrl = controller(stage, camera, {"LED": StrobeLaser()}, strobeWindowMs=3.0,
                      strobeWidthUs=20)
    ctrl._emitStatus = lambda: None
    result = ctrl.calibrateStageMapStrobe(delayStepUs=500, framesPerDelay=1, testFrames=4)
    assert result["success"], result
    assert result["windowTries"] == [3000.0, pytest.approx(11220.0)]
    assert 5500 <= result["readoutUs"] <= 6800
    # and the frame check ran at the camera's pace: window + readout + margin
    assert result["periodUs"] >= 11220 + 6200 + 1000 - 1


def test_full_calibration_reports_when_no_window_lights_every_row():
    stage = virtual_stage()
    camera = TriggeredCamera(stage, world(np.random.default_rng(0), 100), mode="rolling",
                             lineUs=10000.0)              # readout 310 ms > the 200 ms cap
    ctrl = controller(stage, camera, {"LED": StrobeLaser()}, strobeWindowMs=3.0)
    ctrl._emitStatus = lambda: None
    result = ctrl.calibrateStageMapStrobe(delayStepUs=500, framesPerDelay=1, testFrames=4)
    assert result["success"] is False and result["matched"] is False
    assert "every row" in result["error"]
    assert len(result["windowTries"]) == StageMapController.STROBE_CAL_WINDOW_TRIES
    assert ctrl.params.strobeDelayUs == -1.0               # nothing stored
    assert ctrl.params.strobeWindowMs == 3.0


def test_virtual_stage_speed_stays_a_per_axis_dict():
    """PositionerController reads speed[axis]; a scalar here kept it from starting."""
    stage = virtual_stage()
    assert set(stage.speed) == {"X", "Y", "Z", "A"}
    stage.setSpeed(5000)
    assert stage.speed["Z"] == 5000 and stage._travelSpeed == 5000
    stage.setSpeed(200, axis="X")
    assert stage.speed["X"] == 200 and stage.speed["Y"] == 5000

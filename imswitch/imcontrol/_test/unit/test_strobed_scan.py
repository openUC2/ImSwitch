"""The strobed scan: the stage travels through the lines of an area without a stop, a flash takes each picture.

On uc2rest's simulated board. A picture of the camera here shows where the stage was at its flash.
"""
import json
import glob
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from imswitch.imcontrol._test.unit.test_performance_mode_scan import (  # noqa: F401 (scope is a fixture)
    FOCUS, _Camera, _images, _over, _parameters, scope)
from imswitch.imcontrol._test.unit.test_stagemap_strobe import StrobeLaser, controller as stage_map_controller
from imswitch.imcontrol.controller.controllers.experiment_controller import strobed_sweep
from imswitch.imcontrol.controller.controllers.experiment_controller.models import (
    Experiment, FocusMapConfig, NeighborPoint, Point)
from imswitch.imcontrol.model import slide_scan
from imswitch.imcontrol.model.aufgaben import storage

PX = 100            # µm; a field has 4 x 4 pixels
STEP = 400
DELAY_US, WINDOW_MS = 20000.0, 25.0


class _Flashed(_Camera):
    """One picture per trigger of a sweep, each showing X, Y, Z (µm) at its flash."""

    def __init__(self, board, lose=lambda sweep, n: False, cable=True):
        super().__init__(board, cable=False)
        self.pixelSizeUm, self.pictures, self.sweeps, self.exposure, self.exposures = [1, PX, PX], [], [], 7.0, []
        send = board._send

        def heard(line):
            if line.get("event") == "sweep" and cable and self.source == "External trigger":
                asked = [r["strobesweep"] for r in list(board.requests) if "target" in r.get("strobesweep", {})][-1]
                way = math.copysign(asked["speed"] * asked["delayUs"] * 1e-6, asked["target"] - line["x"][0])
                self.sweeps.append(asked)
                self.exposures.append(self.exposure)
                for n, x in zip(line["n"], line["x"]):
                    if not lose(len(self.sweeps), n):
                        shows = [round(x + way), round(board.at("Y")), round(board.at("Z")), n]
                        self.pictures.append((np.array([shows] * 4, np.uint16), n, time.time()))
            send(line)
        board._send = heard

    def getChunkWithTriggerIndex(self):
        chunk, self.pictures = self.pictures, []
        frames, numbers, _ = zip(*chunk) if chunk else ((), (), ())
        return np.array(frames), np.array(numbers, int), np.array(numbers, int)

    def getParameter(self, name):
        return self.exposure

    def setParameter(self, name, value):
        self.exposure = value


@pytest.fixture
def strobed(scope):  # noqa: F811
    """strobed(camera's, ...) is an ExperimentController whose lamp can flash, .fly() starts a strobed scan."""
    def make(**camera):
        c = scope()
        c.mDetector = _Flashed(c.board, **camera)
        c.board.answers["/modules_get"] = {"modules": {"strobesweep": 1}}
        c.lamp = StrobeLaser()
        stage_map = stage_map_controller(c.mStage, c.mDetector, {"lamp": c.lamp, "red": object()},
                                         strobeWindowMs=WINDOW_MS, strobeDelayUs=DELAY_US)
        stage_map.paintScanTile = lambda *a: None
        found = c._master.getController
        c._master.getController = lambda name: stage_map if name == "StageMap" else found(name)
        c.fly = lambda *a, **k: _fly(c, *a, **k)
        return c
    return make


def _fly(c, areas=((1000, 2000),), nx=5, ny=2, without=(), focusMap=None, **parameters):
    points = []
    for i, (x0, y0) in enumerate(areas):
        fields = [NeighborPoint(x=x0 + STEP * ix, y=y0 + STEP * iy, iX=ix, iY=iy)
                  for iy in range(ny) for ix in range(nx) if (ix, iy) not in without]
        points.append(Point(name=f"area {i}", x=x0, y=y0, neighborPointList=fields))
    return c.startWellplateExperiment(Experiment(name="run", pointList=points, focusMap=focusMap, parameterValue=_parameters(
        performanceStrobe=True, acceleration=1e12, **parameters)))      # the simulated stage has no ramps


def _shown(path, nx=5, ny=2):
    """{(plane, row, column): (X, Y, Z) that the picture there shows, None without one}"""
    image = zarr.open(path, mode="r")["0"][0][0]
    assert image.shape[1:] == (4 * ny, 4 * nx)
    return {(k, j, i): tuple(int(v) for v in image[k, 4 * j, 4 * i:4 * i + 3]) if image[k, 4 * j:4 * j + 4, 4 * i:4 * i + 4].any()
            else None for k in range(image.shape[0]) for j in range(ny) for i in range(nx)}


def _right(shown, x0=1000, y0=2000, z=lambda plane, column: FOCUS, without=()):
    for (plane, row, column), there in shown.items():
        if (column, row) in without:
            assert there is None
        else:
            assert there is not None, (plane, row, column)
            assert np.allclose(there, (x0 + STEP * column, y0 + STEP * row, z(plane, column)), atol=3), (plane, row, column)


def test_every_picture_is_at_its_place(strobed, tmp_path):
    c, areas = strobed(), [(1000, 2000), (6000, 3000)]
    assert c.fly(areas, without=[(4, 0)], zStack=True, zStackMin=-10, zStackMax=10, zStackStepSize=10) == {
        "status": "running", "mode": "performance"}
    _over(c)
    assert c._runError is None
    for image, (x0, y0) in zip(_images(tmp_path), areas, strict=True):
        _right(_shown(image), x0, y0, lambda plane, column: FOCUS - 10 + 10 * plane, without=[(4, 0)])
    assert c.performance_mode.get_scan_status()["frames_received"] == c.performance_mode._expected == 2 * 9 * 3
    assert len(c.mDetector.sweeps) == 2 * 2 * 3                     # one way for each line and plane
    assert {(s["laser"], s["widthUs"], s["delayUs"]) for s in c.mDetector.sweeps} == {(4, 20, DELAY_US)}
    # afterwards everything is as it was
    assert set(c.mDetector.exposures) == {WINDOW_MS} and c.mDetector.exposure == 7.0
    assert c.mDetector.source == "Continuous" and not c.lamp.calls[-1][0] and c.board.at("Z") == FOCUS
    protocol = json.load(open(glob.glob(str(tmp_path / "**" / "*_run_protocol.json"), recursive=True)[0]))
    assert protocol["trigger"] == "strobed" and [len(tiles) for tiles in protocol["snake_tiles"]] == [9, 9]


@pytest.mark.parametrize("lost", [(1,), (3,), (5,), (1, 2, 3, 4)])
def test_a_line_with_a_missing_picture_is_scanned_again(strobed, tmp_path, lost):
    """Without the first or the last picture it is not clear which one was taken where."""
    c = strobed(lose=lambda sweep, n: sweep == 1 and n in lost)
    c.fly()
    _over(c)
    assert c._runError is None and len(c.mDetector.sweeps) == 3
    _right(_shown(_images(tmp_path)[0]))


@pytest.mark.parametrize("nx, late_ms", [(5, 6), (5, -6), (1, 6)])
def test_a_stage_that_starts_late_is_sent_off_earlier(strobed, tmp_path, nx, late_ms):
    """A picture too far beside its field is no good: the line comes again, and the next ones start right."""
    c = strobed()
    move = c.move_stage_xy
    c.move_stage_xy = lambda posX, posY: move(posX - math.copysign(round(15.384 * late_ms), 2000 - posX), posY)
    c.fly(nx=nx, ny=6)
    _over(c)
    assert c._runError is None and len(c.mDetector.sweeps) <= 8
    _right(_shown(_images(tmp_path)[0], nx, 6))


def test_a_camera_that_misses_triggers_all_the_time_ends_the_scan(strobed):
    c = strobed(lose=lambda sweep, n: n == 1)
    c.fly()
    _over(c)
    assert "no picture after 4 sweeps" in c._runError and not c.lamp.calls[-1][0]


def test_without_a_trigger_cable_it_says_so(strobed):
    c = strobed(cable=False)
    c._master.getController("StageMap").PRESCAN_TAIL_S = 0.1
    c.fly()
    _over(c)
    assert c._runError.startswith("Trigger cable missing") and c.mDetector.source == "Continuous"


def test_every_sweep_has_the_height_of_its_fields(strobed, tmp_path, monkeypatch):
    """The focus map rises by 1 µm a field: 20x/0.75 is sharp over 2 µm, so a sweep takes two fields, or three."""
    monkeypatch.setattr(storage, "current_objective", lambda: {"na": 0.75})
    c = strobed()
    c._run_focus_map_phase = lambda *a, **k: None
    c._focus_map_af_kwargs = lambda p: {}
    c.apply_focus_map_z = lambda x, y, group_id: 4990 + (x - 1000) / STEP
    c.fly(focusMap=FocusMapConfig(enabled=True))
    _over(c)
    assert c._runError is None
    _right(_shown(_images(tmp_path)[0]), z=lambda plane, column: 4990 + column)
    for (_, _, column), (_, _, z) in _shown(_images(tmp_path)[0]).items():
        assert abs(z - 4990 - column) <= 1.5        # the board counts whole µm here
    assert len(c.mDetector.sweeps) == 2 * 3


def test_the_slide_scanner_can_scan_strobed(strobed, tmp_path):
    """The run as SlideScannerController builds it; two sections, one of them with a hole."""
    c = strobed()
    tiles = [{"x": 1000.0 + STEP * i, "y": 2000.0 + STEP * j, "iX": i, "iY": j} for j in range(2) for i in range(5)]
    sections = [slide_scan.Section(id="a", tiles=tiles[:9]),
                slide_scan.Section(id="b", tiles=[{**tile, "x": tile["x"] + 5000} for tile in tiles])]
    plan = slide_scan.build_plan(
        slide_scan.PlanRequest(slides=[slide_scan.SlideToScan(slot=1, sections=sections)], profile=slide_scan.ScanProfile(
            objectiveSlot=1, light="lamp", intensity=100, focus="none", shading=False, strobed=True)),
        slide_scan.Instrument(fov=(400, 400), pixel_um=PX, magnification=20, z=FOCUS, sources=["lamp", "red"]), "T1")
    assert c.startWellplateExperiment(Experiment(**plan["experiment"]))["mode"] == "performance"
    _over(c)
    assert c._runError is None
    first, second = _images(tmp_path)
    _right(_shown(first), without=[(4, 1)])
    _right(_shown(second), x0=6000)


def test_a_line_is_split_where_it_must_be(monkeypatch):
    monkeypatch.setattr(storage, "current_objective", lambda: {"na": 0.1})      # 110 µm
    assert strobed_sweep.split_line([0, 1, 2, 5, 6, 10], [0] * 6) == [[0, 1, 2, 5, 6], [10]]
    assert strobed_sweep.split_line([0, 1, 2, 3], [0, 100, 200, 190]) == [[0, 1], [2, 3]]
    assert strobed_sweep.split_line(list(range(5)), [0] * 5, most=2) == [[0, 1], [2, 3], [4]]


def test_what_cannot_be_strobed_runs_in_the_normal_mode(strobed):
    c = strobed()
    for lights, why in ((("lamp", "red"), "one light"), ((), "one light"), (("red",), "'red' cannot strobe")):
        answer = c.fly(lights=lights)
        assert answer["mode"] == "normal" and why in answer["note"]
    c.board.answers["/modules_get"] = {"modules": {}}
    assert "no strobesweep module" in c.fly()["note"] and not c.mDetector.sweeps


def test_a_pause_waits_after_the_line_and_a_stop_ends_it(strobed):
    c = strobed()
    c.fly(ny=20)
    mode, started = c.performance_mode, time.monotonic()
    while not c.mDetector.sweeps and time.monotonic() - started < 5:
        time.sleep(0.01)
    assert mode.pause_scan() == {"status": "paused"}
    time.sleep(0.8)
    there = len(c.mDetector.sweeps)
    time.sleep(0.5)
    assert len(c.mDetector.sweeps) == there < 20 and mode.get_scan_status()["status"] == "paused"
    mode.pause_scan(False)
    assert mode.stop_scan()["status"] in ("stopped", "stopping")
    _over(c)
    assert c._runError is None and not c.lamp.calls[-1][0] and len(c.mDetector.sweeps) < 20


def test_the_speed_keeps_the_pictures_sharp_and_the_camera_in_step():
    strobe = {"windowUs": 30000, "widthUs": 60, "delayUs": 29000}
    c = SimpleNamespace(mStage=SimpleNamespace(stepSizes={"X": 0.3125}), SPEED_X=80000, detectorPixelSize=[1, 0.12, 0.12],
                        _master=SimpleNamespace(getController=lambda name: SimpleNamespace(
                            _strobeMinPeriodUs=lambda window, strobe: 50000)))
    sweep = strobed_sweep.StrobedSweep(c, None)
    sweep._strobe = strobe
    assert sweep.timing(330) == pytest.approx((2000, 0.165))            # 0.12 µm in 60 µs
    strobe["widthUs"] = 1
    assert sweep.timing(330) == pytest.approx((6600, 0.05))             # a picture every 50 ms
    c.detectorPixelSize = [1, 1, 1]
    assert sweep.timing(2000) == pytest.approx((25000, 0.08))           # the stage's own speed

"""Performance mode: what the simulated stage controller scans, and which pictures are saved where.

A picture of the camera here shows where the stage stood and the how many-th since its start it is,
so the finished image tells whether every one is at its place.
"""
import glob
import json
import re
import threading
import time
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import zarr
from fastapi import HTTPException

from imswitch.imcontrol._test.unit.simulated_stage import AT_ONCE, make_stage, wait_for
from imswitch.imcontrol.controller.controllers import ExperimentController as module
from imswitch.imcontrol.controller.controllers.aufgaben.host import ImSwitchMicroscope
from imswitch.imcontrol.controller.controllers.experiment_controller import experiment_performance_mode as performance
from imswitch.imcontrol.controller.controllers.experiment_controller.experiment_normal_mode import ExperimentNormalMode
from imswitch.imcontrol.controller.controllers.experiment_controller.models import (
    Experiment, FocusMapConfig, NeighborPoint, ParameterValue, Point, SyntheticChannel)
from imswitch.imcontrol.model.io.background_finalizer import BackgroundFinalizer
from imswitch.imcontrol.model.io.frame_save_worker import FrameSaveWorker
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError

STEP = 4            # µm between fields: the width of a picture, its pixels are 1 µm
FOCUS = 5000
LIVE = 65535


class _Log:
    def __init__(self):
        self.lines = []

    def __getattr__(self, level):
        return lambda text, *a, **k: self.lines.append((level, str(text)))


class _Camera:
    """One picture per trigger, by cable or by the computer, or live. As the Hik camera it numbers
    its pictures from 0 whenever it starts."""

    name, _shape, pixelSizeUm = "Camera", (STEP, STEP), [1, 1, 1]

    def __init__(self, board, cable=True, lost=(), missed=(), numbers=True, exposure_ms=1):
        """lost: these pictures do not arrive. missed: it does not notice these triggers."""
        self.board, self.lost, self.missed, self.numbers = board, lost, missed, numbers
        self.parameters = {"trigger_source": SimpleNamespace(value="Continuous")}
        self.exposure_ms, self.sources, self._running, self._tap = exposure_ms, ["Continuous"], False, None
        if cable:                   # the pulse itself, not the message about it, which may come late
            send = board._send
            board._send = lambda line: (line.get("event") == "cam" and self.source == "External trigger"
                                        and self._expose(), send(line))

    @property
    def source(self):
        return self.sources[-1]

    def setTriggerSource(self, source):
        running = self._running
        self.stopAcquisition()
        self.sources.append(source)
        if running:
            self.startAcquisition()
        return True

    snapSync = None

    def sendSoftwareTrigger(self):
        if self.source == "Internal trigger":
            self._expose()

    def startAcquisition(self):
        self._running, self._triggers, self._number = True, 0, 0
        if self.source == "Continuous":
            self._deliver(np.full(self._shape, LIVE, np.uint16))

    def stopAcquisition(self):
        self._running = False

    def _expose(self):
        n, self._triggers = self._triggers, self._triggers + 1
        if self._running and n not in self.missed:
            number, self._number = self._number, self._number + 1
            if number not in self.lost:
                shows = [round(self.board.at(axis)) for axis in "XYZ"] + [n]
                self._deliver(np.array([shows] * STEP, np.uint16), number)

    def _deliver(self, picture, number=None):
        if self._tap is not None:
            self._tap(picture, number if self.numbers else None)

    def setFrameTap(self, tap):
        self._tap = tap
        return True

    def getParameter(self, name):
        return {"exposure": self.exposure_ms}[name]

    def flushBuffers(self):
        pass


class _Laser:
    def __init__(self, name, channel):
        self.name, self.channel_index, self.set = name, channel, []

    def setEnabled(self, enabled):
        self.set.append(enabled)

    setValue = setEnabled


@pytest.fixture
def scope(tmp_path, monkeypatch):
    """scope(camera's, ...) is an ExperimentController on a simulated board, .run() starts an experiment."""
    monkeypatch.setattr(module.dirtools.UserFileDirs, "getValidatedDataPath", lambda: str(tmp_path))
    monkeypatch.setattr(performance, "PICTURE_TIMEOUT_S", 0.4)
    monkeypatch.setattr(performance, "LAST_PICTURE_S", 0.3)

    def make(**camera):
        stage, board = make_stage()
        board.put(Z=FOCUS)
        c = module.ExperimentController.__new__(module.ExperimentController)
        c._logger, c.mStage, c.mDetector, c.isRGB = _Log(), stage, _Camera(board, **camera), False
        c.board, c._ledMatrix = board, None
        lasers = {name: _Laser(name, channel) for name, channel in (("red", 1), ("lamp", 4), ("matrix", "LED"))}
        c.availableIlluminations = list(lasers.values())
        c.finished, c.tiles, c.lasers = [], [], lasers
        signal = SimpleNamespace(emit=lambda *a: None)
        c._commChannel = SimpleNamespace(sigDisplayStatus=signal, sigExperimentFinished=SimpleNamespace(emit=c.finished.append),
                                         sharedAttrs=SimpleNamespace(sigAttributeSet=lambda key, value: None))
        c.sigUpdateOMEZarrStore, c.sigExperimentTileAcquired = signal, SimpleNamespace(emit=c.tiles.append)
        manager = type("Lasers", (dict,), {"getAllDeviceNames": lambda self: list(self)})(lasers)
        settings = SimpleNamespace(setDetectorExposureTime=lambda name, ms: setattr(c.mDetector, "exposure_ms", ms),
                                   setDetectorGain=lambda name, gain: setattr(c.mDetector, "gain", gain))
        c._master = SimpleNamespace(getController={"Experiment": c, "Settings": settings}.get, lasersManager=manager)
        c.workflow_manager = SimpleNamespace(get_status=lambda: {"status": "idle"})
        c.ExperimentParams, c.labware_manager = SimpleNamespace(performanceMode=False), None
        c.SPEED_X_default = c.SPEED_Y_default = c.SPEED_Z_default = AT_ONCE
        c.ACCELERATION_default = c.ACCELERATION_Z_default = 1000
        c.SPEED_X = c.SPEED_Y = c.SPEED_Z = AT_ONCE
        c.ACCELERATION = c.ACCELERATION_Z = 1000
        c._ome_write_tiff = c._ome_write_stitched_tiff = c._ome_write_individual_tiffs = c._ome_pyramid = False
        c._ome_write_zarr, c._runError, c.save_dir = True, None, str(tmp_path)
        c._af_successes, c._af_failures, c._experiment_af_offsets = 0, 0, {}
        c._cameraFree, c._experiment_starting = threading.Event(), False
        c._cameraFree.set()
        c._frame_saver = FrameSaveWorker()
        c._finalizer = BackgroundFinalizer(c._frame_saver)
        c.performance_mode = performance.ExperimentPerformanceMode(c)
        c._run_normal_mode = lambda ctx: c.finished.append("normal mode")
        c.run = lambda *a, **k: _run(c, *a, **k)
        return c
    return make


def _parameters(lights=("lamp",), trigger="hardware", **more):
    needed = {name: False if field.annotation is bool else 0 for name, field in ParameterValue.model_fields.items()
              if field.is_required()}
    return ParameterValue(**{**needed, "illumination": list(lights) or ["lamp"],
                             "illuIntensities": [100] * len(lights) or [0], "gains": [0] * len(lights),
                             "exposureTimes": [1] * len(lights), "numberOfImages": 1, "performanceMode": True,
                             "performanceTriggerMode": trigger, "performanceTPreMs": 0, "performanceTPostMs": 0,
                             "z_speed": AT_ONCE, **more})


def _run(c, areas=((0, 0),), nx=3, ny=2, heights=None, corner=True, focusMap=None, **parameters):
    """areas: the first field of each. heights: of every area, one for all its fields or a list.
    corner: with the field in the last column of the first row."""
    points = []
    for i, (x0, y0) in enumerate(areas):
        z = heights[i] if heights else None
        fields = [NeighborPoint(x=x0 + STEP * ix, y=y0 + STEP * iy, iX=ix, iY=iy,
                                z=z[ix + nx * iy] if isinstance(z, list) else z)
                  for iy in range(ny) for ix in (range(nx) if iy % 2 == 0 else reversed(range(nx)))
                  if corner or (ix, iy) != (nx - 1, 0)]
        points.append(Point(name=f"area {i}", x=x0, y=y0, neighborPointList=fields))
    return c.startWellplateExperiment(Experiment(name="run", pointList=points, focusMap=focusMap,
                                                 parameterValue=_parameters(**parameters)))


def _over(c, timeout=15):
    """Waits for the end of the scan and of its images."""
    threads = [thread for thread in threading.enumerate() if thread.name == "PerformanceScan"]
    assert c.performance_mode.wait(timeout)
    assert c.mDetector._tap is None                     # nobody takes live pictures for the scan's
    for thread in threads:
        thread.join(timeout)
        assert not thread.is_alive()


def _scans(c):
    """What the board was asked to scan."""
    return [r["stagescan"] for r in list(c.board.requests) if "nX" in r.get("stagescan", {})]


def _images(tmp_path):
    return sorted(glob.glob(str(tmp_path / "**" / "*.ome.zarr"), recursive=True))


def _pictures(path, nx=3, ny=2):
    """{(light, plane, row, column): what the picture there shows, None without one}"""
    image = zarr.open(path, mode="r")["0"][0]
    assert image.shape[2:] == (STEP * ny, STEP * nx)
    lights, planes = image.shape[:2]
    there = {(c, k, j, i): [int(v) for v in image[c, k, STEP * j, STEP * i:STEP * (i + 1)]]
             for c, k, j, i in product(range(lights), range(planes), range(ny), range(nx))}
    return {key: shows if any(shows) else None for key, shows in there.items()}


@pytest.mark.parametrize("trigger", ["hardware", "software"])
def test_every_picture_is_at_its_place(scope, tmp_path, trigger):
    c, areas = scope(cable=trigger == "hardware"), [(100, 200), (1000, 600)]
    assert c.run(areas, lights=("lamp", "red"), trigger=trigger, zStack=True, zStackMin=-10, zStackMax=10,
                 zStackStepSize=10) == {"status": "running", "mode": "performance"}
    assert c.getExperimentStatus()["status"] == "running"
    with pytest.raises(HTTPException):
        c.run()
    _over(c)
    assert c._runError is None and c.getExperimentStatus()["status"] == "idle"
    for image, (x0, y0) in zip(_images(tmp_path), areas, strict=True):
        for (light, plane, row, column), (x, y, z, n) in _pictures(image).items():
            assert (x, y, z) == (x0 + STEP * column, y0 + STEP * row, FOCUS - 10 + 10 * plane)
            assert n % 2 == light                   # as the board fires them: channel 1, then 4
        labels = zarr.open(image, mode="r").attrs["omero"]["channels"]
        assert [channel["label"] for channel in labels] == ["red", "lamp"]
    assert [(scan["illumination"], scan["led"]) for scan in _scans(c)] == 2 * [([0, 100, 0, 0, 100], 0)]
    assert c.performance_mode.get_scan_status()["frames_received"] == 2 * 6 * 3 * 2
    assert len(c.tiles) == 12                       # the plate map shades each field once
    assert c.board.at("Z") == FOCUS                 # in focus again
    assert c.mDetector.source == "Continuous" and not c.mDetector._running
    assert sorted(c.finished[0]["canvases"]) == _images(tmp_path)
    protocol = json.load(open(glob.glob(str(tmp_path / "**" / "*_run_protocol.json"), recursive=True)[0]))
    assert protocol["mode"] == "performance" and protocol["total_frames"] == 72 and len(protocol["scans"]) == 2


def test_a_stack_has_the_scale_of_its_steps_in_both_modes(scope, tmp_path):
    c, tile = scope(), {"region_id": "area", "x": 0, "y": 0, "iX": 0, "iY": 0}
    c.run(zStack=True, zStackMin=-5, zStackMax=5, zStackStepSize=2.5)
    _over(c)
    normal, = ExperimentNormalMode(c)._setup_ome_writers(
        [[tile]], {}, 0, "run", str(tmp_path / "normal"), "run", [5, 2.5, 0, -2.5, -5], [100], isRGB=False)
    normal.finalize()
    images = _images(tmp_path)
    assert len(images) == 2
    for image in images:
        first, = zarr.open(image, mode="r").attrs["multiscales"][0]["datasets"]
        assert first["coordinateTransformations"][0]["scale"][2] == 2.5


def test_a_picture_has_the_number_of_its_field_in_the_protocol(scope, tmp_path):
    """Stitching programs look a picture up by it. A full rectangle is scanned, also when the area is none."""
    c = scope()
    c.run(ome_write_individual_tiffs=True, ome_write_zarr=False, corner=False)
    _over(c)
    protocol = json.load(open(glob.glob(str(tmp_path / "**" / "*_run_protocol.json"), recursive=True)[0]))
    fields = {tile["iterator"]: (tile["iX"], tile["iY"], tile["x"], tile["y"]) for tile in protocol["snake_tiles"][0]}
    assert fields == {i: (i % 3, i // 3, STEP * (i % 3), STEP * (i // 3)) for i in range(6)}
    names = [re.search(r"_x(\d+)_y(\d+)_.*_i(\d+)_", path).groups()
             for path in glob.glob(str(tmp_path / "**" / "t*.tif"), recursive=True)]
    assert {int(i): (int(x) / 1000, int(y) / 1000) for x, y, i in names} == {i: field[2:] for i, field in fields.items()}


def test_an_area_has_the_height_that_was_given_for_it(scope, tmp_path):
    c = scope()
    c.run([(0, 0), (100, 0)], heights=[4900, 5050])
    _over(c)
    for image, height in zip(_images(tmp_path), (4900, 5050), strict=True):
        assert {shows[2] for shows in _pictures(image).values()} == {height}
    assert not any("zStart" in scan for scan in _scans(c)) and c.board.at("Z") == FOCUS


def test_every_time_point_begins_at_the_start_and_on_time(scope, tmp_path):
    c, starts = scope(), []
    c.board.client.camera_trigger.register_callback("time", lambda info: info["frame"] or starts.append(time.monotonic()))
    c.run(nx=10, ny=5, numberOfImages=3, timeLapsePeriod=0.6)       # each scan takes 0.3 s
    _over(c)
    assert np.allclose(np.diff(starts), 0.6, atol=0.15)
    assert len(_images(tmp_path)) == 3
    for image in _images(tmp_path):
        assert all(shows[:2] == [STEP * column, STEP * row] for (_, _, row, column), shows in _pictures(image, 10, 5).items())


@pytest.mark.parametrize("fields, scans", [(17, [(5, 2), (5, 2)]), (8, 4 * [(5, 1)]), (3, 4 * [(3, 1), (2, 1)])])
def test_an_area_too_large_for_the_memory_is_scanned_in_parts(scope, tmp_path, monkeypatch, fields, scans):
    monkeypatch.setattr(performance, "queue_budget", lambda: fields * 2 * STEP * STEP * 2 + 1)
    c = scope()
    c.run([(40, 80)], nx=5, ny=4, lights=("red", "lamp"))
    _over(c)
    assert [(scan["nX"], scan["nY"]) for scan in _scans(c)] == scans and c._runError is None
    for (light, _, row, column), (x, y, _, n) in _pictures(_images(tmp_path)[0], 5, 4).items():
        assert (x, y, n % 2) == (40 + STEP * column, 80 + STEP * row, light)


@pytest.mark.parametrize("camera, trigger, why", [
    ({"cable": False}, "hardware", performance.NO_SIGNAL),
    ({"missed": range(9999)}, "software", performance.NO_PICTURES)])
def test_without_pictures_it_stops_and_says_why(scope, camera, trigger, why):
    c, started = scope(**camera), time.monotonic()
    c.run([(0, 0), (1000, 0)], nx=50, ny=50, trigger=trigger)
    _over(c)
    assert time.monotonic() - started < 4
    assert c._runError == why and len(_scans(c)) == 1 and not c.board._scan     # the stage does not go on alone
    assert c.performance_mode.get_scan_status()["frames_received"] == 0
    c.mDetector.missed = ()
    c.run(trigger="software")                       # and the next one runs
    _over(c)
    assert c._runError is None


def test_the_stage_waits_for_a_computer_that_triggers_late(scope, tmp_path):
    """With the SD card busy it was up to 0.45 s late, once 2.4 s."""
    c, late = scope(cable=False), iter([0, 0.2, 0, 0, 0.1, 0])
    trigger = c.mDetector.sendSoftwareTrigger
    c.mDetector.sendSoftwareTrigger = lambda: (time.sleep(next(late)), trigger())
    c.run(trigger="software")
    _over(c)
    assert c._runError is None
    assert all(shows[:2] == [STEP * key[3], STEP * key[2]] for key, shows in _pictures(_images(tmp_path)[0]).items())


def test_a_light_that_does_not_switch_ends_the_scan(scope):
    c = scope()
    c.board.answers["/laser_act"] = {"ok": 0, "error": "unreachable", "message": "node 60 did not answer"}
    c.run([(0, 0), (1000, 0)])
    _over(c)
    assert c._runError == "The stage controller ended the scan: node 60 did not answer."
    assert len(_scans(c)) == 1 and c.performance_mode.get_scan_status()["triggers"] == 0


def test_lost_pictures_leave_their_places_empty(scope, tmp_path):
    c = scope(lost=(1, 4))
    c.run()
    _over(c)
    assert c._runError == "2 of 6 pictures are missing."
    pictures = _pictures(_images(tmp_path)[0])
    assert [key[2:] for key, shows in pictures.items() if shows is None] == [(0, 1), (1, 1)]
    assert all(shows[:2] == [STEP * key[3], STEP * key[2]] for key, shows in pictures.items() if shows)


@pytest.mark.parametrize("camera", [{"missed": (1,)}, {"lost": (1,), "numbers": False}])
def test_it_says_when_it_cannot_know_which_picture_is_missing(scope, camera):
    c = scope(**camera)
    c.run()
    _over(c)
    assert c._runError == "1 of 6 pictures are missing. It is not known which: others may be at the wrong place."


def test_a_long_scan_runs_on_while_pictures_come(scope):
    c, started = scope(), time.monotonic()
    c.run(nx=10, ny=10)
    _over(c)
    assert c._runError is None and time.monotonic() - started > performance.PICTURE_TIMEOUT_S


@pytest.mark.parametrize("more", [{"areas": [(0, 0), (500, 0)]}, {"numberOfImages": 3, "timeLapsePeriod": 0.2},
                                  {"zStack": True, "zStackMin": 0, "zStackMax": 50, "zStackStepSize": 10}])
@pytest.mark.parametrize("by", ["scan", "stage"])
def test_a_stop_reaches_all_that_would_come(scope, tmp_path, more, by):
    c = scope()
    c.run(**{"nx": 20, "ny": 20, **more})
    wait_for(lambda: c.performance_mode._pictures > 10)
    if by == "scan":
        assert c.performance_mode.stop_scan()["status"] == "stopped"
    else:
        c.mStage.stopAll()              # the Stop button of the stage
    _over(c)
    here = {axis: c.board.at(axis) for axis in "XYZ"}
    time.sleep(0.5)
    assert {axis: c.board.at(axis) for axis in "XYZ"} == here and len(_scans(c)) == 1
    assert c._runError == (None if by == "scan" else performance.STOPPED)
    taken = [shows for shows in _pictures(_images(tmp_path)[0], 20, 20).values() if shows]
    assert 10 < len(taken) < 400 and len(taken) == c.performance_mode.get_scan_status()["frames_received"]


@pytest.mark.parametrize("trigger", ["hardware", "software"])
def test_a_paused_scan_waits_and_misses_no_picture(scope, tmp_path, trigger):
    c = scope(cable=trigger == "hardware")
    assert c.pauseWorkflow()["status"] == "error"               # nothing runs
    c.run(nx=10, ny=4, trigger=trigger)
    wait_for(lambda: c.performance_mode._pictures > 5)
    assert c.pauseWorkflow() == {"status": "paused"} and c.getExperimentStatus()["status"] == "paused"
    time.sleep(0.1)
    here, taken = [c.board.at(axis) for axis in "XY"], c.performance_mode._triggers
    time.sleep(2 * performance.PICTURE_TIMEOUT_S)               # no picture comes, and that is no fault
    assert [c.board.at(axis) for axis in "XY"] == here and c.performance_mode._triggers == taken < 40
    assert c.resumeExperiment() == {"status": "resumed"} and c.getExperimentStatus()["status"] == "running"
    _over(c)
    assert c._runError is None and len(_scans(c)) == 1
    assert all(shows[:2] == [STEP * i, STEP * j] for (_, _, j, i), shows in _pictures(_images(tmp_path)[0], 10, 4).items())


def test_no_time_point_begins_during_a_pause(scope, tmp_path):
    c = scope()
    c.run(nx=2, ny=1, numberOfImages=3, timeLapsePeriod=0.3)
    wait_for(lambda: c.performance_mode._pictures == 2)
    assert c.pauseWorkflow() == {"status": "paused"}
    time.sleep(0.5)
    assert len(_scans(c)) == 1
    assert c.performance_mode.stop_scan()["status"] == "stopped" and c.performance_mode._go.is_set()
    _over(c)
    assert len(_scans(c)) == 1 and c._runError is None


def test_a_board_that_cannot_pause_scans_on(scope):
    c = scope()
    c.board.answers["/motor_act"] = lambda request: (
        {"ok": 0, "error": "bad_request", "message": "no such key"} if "paused" in request.get("stagescan", {})
        else c.board._motor(request))
    c.run(nx=10, ny=4)
    with pytest.raises(StageLimitError, match="was not paused: .*no such key"):
        c.pauseWorkflow()
    assert c.getExperimentStatus()["status"] == "running"
    _over(c)
    assert c._runError is None and c.performance_mode._pictures == 40


def test_a_stop_on_the_way_to_the_height_of_an_area(scope):
    c = scope()
    c.run(heights=[9000], z_speed=1000)
    wait_for(lambda: c.board.at("Z") > FOCUS)
    assert c.performance_mode.stop_scan()["status"] == "stopped"
    _over(c)
    assert c.board.at("Z") < 8000 and not _scans(c) and c._runError is None


def test_a_second_scan_leaves_the_first_one_alone(scope):
    c = scope()
    first = c.mStage.start_stage_scanning(xstart=0, xstep=1, nx=100, ystart=0, ystep=1, ny=1, tsettle=0, tExposure=10)
    c.run()
    _over(c)
    assert "scan" in c._runError and first.end is None
    assert first.wait(5) == "reached" and first.result["frames"] == 100


def test_light_and_stage_wait_for_the_exposure(scope):
    c = scope()
    c.run(nx=2, ny=1, exposureTimes=[40], gains=[3], performanceTPreMs=7, performanceTPostMs=20)
    _over(c)
    assert (_scans(c)[0]["tPre"], _scans(c)[0]["tPost"]) == (7, 45) and c.mDetector.gain == 3
    c.mDetector.getResultingFrameRate = lambda: 20              # with its readout: 50 ms a picture
    c.run(nx=2, ny=1, trigger="software")
    _over(c)
    assert _scans(c)[1]["tPost"] == 55
    c.run(nx=2, ny=1, performanceTPostMs=100)
    _over(c)
    assert _scans(c)[2]["tPost"] == 100


def test_without_a_chosen_light_it_leaves_them_alone(scope, tmp_path):
    c = scope()
    c.run(lights=())
    _over(c)
    assert not any(_scans(c)[0]["illumination"]) and not _scans(c)[0]["led"]
    assert not any(laser.set for laser in c.lasers.values())
    assert None not in _pictures(_images(tmp_path)[0]).values()


def test_a_picture_that_cannot_be_saved_ends_the_scan(scope, monkeypatch):
    def full(self, frame, metadata):
        raise OSError("No space left on device")
    monkeypatch.setattr(performance.OMEWriter, "write_frame", full)
    c = scope()
    c.run([(0, 0), (500, 0)], nx=30, ny=30)
    _over(c)
    assert c._runError == "The pictures could not be saved: No space left on device"
    assert len(_scans(c)) == 1 and c.performance_mode.get_scan_status()["triggers"] < 900


@pytest.mark.parametrize("asked, why", [
    ({"lights": ("lamp", "matrix")}, "cannot switch matrix"),
    ({"syntheticChannels": [SyntheticChannel(name="ring", kind="ring", enabled=True, intensityR=9)]}, "cannot switch ring"),
    ({"lights": ("lamp", "red"), "exposureTimes": [1, 2]}, "different exposures"),
    ({"zStack": True, "zStackMode": "individual", "zStackOffsets": [0, 1, 5]}, "not evenly spaced"),
    ({"heights": [[1, 2, 1, 1, 1, 1]]}, "different heights"),
    ({"stage": "scanTriggersFrames"}, "triggers no camera"),
    ({"camera": "trigger_source"}, "cannot be triggered")])
def test_what_the_controller_cannot_do_runs_in_normal_mode(scope, asked, why):
    c = scope()
    if asked.pop("stage", None):
        c.mStage.scanTriggersFrames = False
    if asked.pop("camera", None):
        c.mDetector.parameters.clear()
    started = c.run(**asked)
    assert (started["status"], started["mode"]) == ("running", "normal") and c.finished == ["normal mode"]
    assert not c.ExperimentParams.performanceMode and not _scans(c)
    assert why in started["note"] and ("warning", started["note"]) in c._logger.lines


def test_the_grid_of_an_area():
    grid_of = performance.ExperimentPerformanceMode.grid_of
    line = [{"x": x, "y": 7} for x in (300, 0, 100.4)]      # 200 is missing, and 100.4 is as good as 100
    assert grid_of(line) == {"xstart": 0, "xstep": 100, "nx": 4, "ystart": 7, "ystep": 0, "ny": 1}
    assert grid_of(line + [{"x": 140, "y": 7}]) is None


@pytest.mark.parametrize("wanted", [True, False])
def test_no_focus_map_is_measured_for_it(scope, monkeypatch, wanted):
    """The board scans an area at one height, so the minutes for a map would be for nothing."""
    c, maps = scope(), []
    monkeypatch.setattr(c, "_run_focus_map_phase", lambda *a, **k: maps.append(a))
    monkeypatch.setattr(c, "_focus_map_af_kwargs", lambda p: {})
    c.run(performanceMode=wanted, focusMap=FocusMapConfig(enabled=True))
    _over(c)
    assert len(maps) == (0 if wanted else 1) and bool(_scans(c)) == wanted


def test_the_endpoint_scans_from_where_the_stage_stands(scope, tmp_path):
    c = scope()
    c.board.put(X=300, Y=400)
    path = c.startFastStageScanAcquisition(xstep=STEP, nx=3, ystep=STEP, ny=2, tsettle=0, tExposure=0)
    assert c.getExperimentStatus()["mode"] == "performance"
    with pytest.raises(HTTPException) as refused:
        c.startFastStageScanAcquisition()
    assert refused.value.status_code == 409 and "an experiment is running" in refused.value.detail
    _over(c)
    assert [str(tmp_path) + path] == _images(tmp_path) and c._runError is None
    assert all(shows[:3] == [300 + STEP * column, 400 + STEP * row, FOCUS]
               for (_, _, row, column), shows in _pictures(_images(tmp_path)[0]).items())
    assert not any(_scans(c)[0]["illumination"])
    c.startFastStageScanAcquisition(xstart=0, xstep=STEP, nx=3, ystart=0, ystep=STEP, ny=2, zstart=4000, zstep=10, nz=2,
                                    tsettle=0, tExposure=0, illumination=[0, 5], led=9, nTimes=2, tPeriod=0,
                                    triggerMode="software")
    _over(c)
    assert len(_images(tmp_path)) == 3 and _scans(c)[-1]["zStart"] == 4000 and c.board.at("Z") == FOCUS
    assert {(plane, shows[2]) for (_, plane, _, _), shows in _pictures(_images(tmp_path)[-1]).items()} == {(0, 4000), (1, 4010)}


def test_the_endpoint_says_what_is_missing(scope):
    c = scope()
    c.mDetector.parameters.clear()
    with pytest.raises(HTTPException) as refused:
        c.startFastStageScanAcquisition()
    assert refused.value.status_code == 409 and "the camera cannot be triggered" in refused.value.detail


def test_a_live_view_goes_on_after_the_scan(scope):
    c = scope()
    c.mDetector.startAcquisition()
    c.performance_mode.scan_grid(xstep=STEP, nx=2, ystep=STEP, ny=1, tsettle=0, tExposure=0)
    _over(c)
    assert c.mDetector.source == "Continuous" and c.mDetector._running


def test_the_step_of_a_job(scope, tmp_path):
    c = scope(cable=False)
    job = ImSwitchMicroscope(c._master, c._logger)
    job.begin()

    def step(source="lamp", timeout_s=10, n=3, **trigger):
        return job.fast_stage_scan(8, 12, n, 2, STEP, STEP, [source], [50], 20, 0, timeout_s, **trigger)
    path = step(trigger="computer")
    assert all(shows[:2] == [8 + STEP * column, 12 + STEP * row]
               for (_, _, row, column), shows in _pictures(str(tmp_path) + path).items())
    assert _scans(c)[0]["illumination"] == [0, 0, 0, 0, 50] and _scans(c)[0]["tPost"] == 25     # exposure 20, reaction 5
    assert c.mDetector.source == "software" and c.mDetector._running        # the job's next picture
    with pytest.raises(RuntimeError, match="no trigger signal"):
        step()
    with pytest.raises(ValueError, match="cannot switch matrix"):
        step("matrix")
    with pytest.raises(TimeoutError):
        step(timeout_s=0.3, n=50, trigger="computer")
    assert not c.board._scan and c.performance_mode.wait(5) and len(_scans(c)) == 3
    job.end()
    assert c.mDetector.source == "continuous" and not c.mDetector._running

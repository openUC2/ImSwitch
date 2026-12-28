"""A hardware-triggered scan ends, whatever became of its pictures.

FRAME, 2026-12-22: a scan of 2871 fields without a trigger cable waited 5 minutes for pictures,
called itself completed, and set the camera free. The writer, still waiting, then took every live
picture: the live view stood still, and 232 of them were saved as pictures of the scan. Stop did
not reach the next area either. A Z stack was sent as an absolute height (-10 µm instead of 10 µm
below the sample), and every further time point began where the last one had ended.
"""
import threading
import time
import types

import numpy as np
import pytest

from imswitch.imcontrol.controller.controllers.experiment_controller import (
    experiment_performance_mode as performance, frame_saving)
from imswitch.imcontrol.controller.controllers.experiment_controller.fast_stage_scan import FastStageScanMixin
from imswitch.imcontrol.controller.controllers.experiment_controller.frame_saving import FrameSavingMixin

SCAN, LIVE = 1, 255     # what the pictures show


class _Log:
    def __init__(self):
        self.lines = []

    def __getattr__(self, level):
        return lambda text, *a, **k: self.lines.append((level, str(text)))


class _Camera:
    """Free running it always has a live picture, else one per trigger."""

    _shape = (4, 4)

    def __init__(self):
        self.source, self.buffer, self.frame_id = "Continuous", [], 0

    def trigger(self):
        self.buffer.append((np.full((4, 4), SCAN, np.uint8), self.frame_id))
        self.frame_id += 1

    def getChunk(self):
        if self.source == "Continuous":
            return np.full((1, 4, 4), LIVE, np.uint8), np.array([0])
        chunk, self.buffer = self.buffer, []
        return np.array([f for f, _ in chunk]), np.array([i for _, i in chunk])

    def setTriggerSource(self, source):
        self.source = source

    def flushBuffers(self):
        self.buffer, self.frame_id = [], 0

    def startAcquisition(self):
        pass

    stopAcquisition = startAcquisition


class _Stage:
    """The firmware: one trigger per field, then its message that the scan is over."""

    def __init__(self, camera, lost=(), dead=False, tells_the_end=True, field_s=0.01):
        self.camera, self.lost, self.dead = camera, lost, dead
        self.tells_the_end, self.field_s = tells_the_end, field_s
        self.scans, self.stopped, self.callbacks = [], threading.Event(), []
        self.z, self.moves = 5000.0, []

    def getPosition(self):
        return {"X": 0.0, "Y": 0.0, "Z": self.z}

    def start_stage_scanning(self, nx, ny, nz, xstart=None, ystart=None, zstart=None, **_):
        assert xstart is ystart is zstart is None           # from here
        self.moves.append(("scan", nz))
        self.scans.append((nx, ny))
        self.stopped.clear()
        threading.Thread(target=self._scan, args=(nx * ny * nz,), daemon=True).start()

    def _scan(self, fields):
        for i in range(fields):
            if self.stopped.wait(self.field_s):
                break
            if not self.dead and i not in self.lost:
                self.camera.trigger()
        if self.tells_the_end:
            for callback in list(self.callbacks):
                callback({"end": "stopped" if self.stopped.is_set() else "reached", "frames": fields, "message": ""})

    def stop_stage_scanning(self):
        self.stopped.set()

    def register_stagescan_callback(self, callback):
        self.callbacks.append(callback)

    def unregister_stagescan_callback(self, callback):
        self.callbacks.remove(callback)


@pytest.fixture
def scan(tmp_path, monkeypatch):
    """scan(areas, **stage) runs performance mode; .saved are the pictures in the file."""
    saved = []

    class Writer:
        def __init__(self, **_):
            pass

        def write_frame(self, frame, meta):
            saved.append(int(frame[0, 0]))

        def finalize(self):
            pass

    monkeypatch.setattr(frame_saving, "OMEWriter", Writer)
    monkeypatch.setattr(performance, "FRAME_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(performance.dirtools.UserFileDirs, "getValidatedDataPath", lambda: str(tmp_path))

    class Controller(FrameSavingMixin, FastStageScanMixin):
        _writer_thread = _writer_thread_ome = _runError = None
        _ome_write_zarr = _ome_write_single_tiff = _ome_write_individual_tiffs = False
        fastStageScanIsRunning = False
        availableIlluminations = []

        def __init__(self, stage):
            self.mStage, self.mDetector, self._logger = stage, stage.camera, _Log()
            self._stop_writer_evt = threading.Event()
            self.led = []

        def move_stage_xy(self, posX, posY, relative):
            self.mStage.moves.append(("xy", posX, posY))

        def move_stage_z(self, posZ, relative):
            self.mStage.moves.append(("z", posZ))
            self.mStage.z = posZ

        def _switch_off_all_illumination(self):
            pass

        def setOmeZarrUrl(self, url):
            self.url = url

        def getOmeZarrUrl(self):
            return self.url

        def set_led_status(self, status):
            self.led.append(status)

        def _stopCameraAfterRun(self):
            self.led.append("camera stopped")

    def start(areas=1, nx=3, ny=2, n_times=1, period=0, z=(0.0,), **stage):
        controller = Controller(_Stage(_Camera(), **stage))
        mode = performance.ExperimentPerformanceMode(controller)
        tiles = [[{"region_id": f"area{i}", "x": 100 * x, "y": 100 * y} for y in range(ny) for x in range(nx)]
                 for i in range(areas)]
        mode.execute_experiment(snake_tiles=tiles, illumination_intensities=[], experiment_params={
            "dirPath": str(tmp_path), "mFileName": "run", "nTimes": n_times, "tPeriod": period,
            "exposures": [1], "z_positions": list(z)})
        return types.SimpleNamespace(mode=mode, controller=controller, stage=controller.mStage,
                                     camera=controller.mDetector, saved=saved)
    return start


def _ended(run, timeout=8):
    run.mode._scan_thread.join(timeout)
    assert not run.mode._scan_thread.is_alive()
    assert run.mode.get_scan_status()["status"] == "idle"
    assert run.camera.source == "Continuous"        # the live view has its camera back
    assert run.controller.led.pop() == "camera stopped"     # or it is stopped, if the scan started it
    taken = len(run.saved)
    time.sleep(0.1)
    assert len(run.saved) == taken and LIVE not in run.saved    # and nobody takes its pictures


def test_every_picture_is_saved(scan):
    run = scan()
    _ended(run)
    assert run.saved == [SCAN] * 6
    assert run.controller._runError is None and run.controller.led[-1] == "idle"


def test_it_ends_with_the_last_picture_when_the_firmware_says_nothing(scan):
    run = scan(tells_the_end=False)
    _ended(run)
    assert len(run.saved) == 6 and run.controller._runError is None
    assert run.stage.stopped.is_set()           # nobody has to wait for the message that got lost


def test_without_a_trigger_the_scan_stops_and_says_why(scan):
    run = scan(nx=50, ny=50, dead=True)
    started = time.time()
    _ended(run)
    assert time.time() - started < 3
    assert run.saved == [] and run.stage.stopped.is_set()       # the stage does not go on alone
    assert run.controller._runError == performance.NO_TRIGGER_SIGNAL
    assert run.controller.led[-1] == "error"


def test_lost_pictures_are_counted_and_not_replaced_by_live_ones(scan):
    run = scan(lost=(1, 4))
    _ended(run)
    assert run.saved == [SCAN] * 4
    assert run.controller._runError == "2 of 6 pictures are missing."


def test_a_long_scan_runs_on_while_pictures_come(scan):
    run = scan(nx=10, ny=10, field_s=0.012)     # longer than the time allowed without a picture
    _ended(run)
    assert len(run.saved) == 100 and run.controller._runError is None


@pytest.mark.parametrize("more", [{"areas": 3}, {"n_times": 3, "period": 0.2}])
def test_stop_reaches_the_areas_and_time_points_to_come(scan, more):
    run = scan(nx=20, ny=20, **more)
    time.sleep(0.3)
    assert run.mode.stop_scan()["status"] == "stopped"
    _ended(run)
    time.sleep(0.4)
    assert run.stage.scans == [(20, 20)]
    assert 0 < len(run.saved) < 400 and run.controller._runError is None


def test_an_area_too_large_for_the_firmware_is_refused_with_a_reason(scan):
    run = scan(nx=101, ny=1)
    _ended(run)
    assert "101 x 1" in run.controller._runError and run.stage.scans == []


def test_a_z_stack_lies_around_the_focus_and_the_focus_comes_back(scan):
    run = scan(nx=2, ny=1, areas=2, z=(-10.0, 0.0, 10.0))
    _ended(run)
    assert run.stage.moves == 2 * [("xy", 0, 0), ("z", 4990.0), ("scan", 3), ("z", 5000.0)]
    assert len(run.saved) == 12


def test_every_time_point_begins_at_the_start(scan):
    run = scan(n_times=3)
    _ended(run)
    assert run.stage.moves == 3 * [("xy", 0, 0), ("scan", 1)]
    assert len(run.saved) == 18


@pytest.mark.parametrize("ends, scans", [("reached", 3), ("stopped", 1)])
def test_a_series_of_fast_scans_does_one_after_the_other(tmp_path, monkeypatch, ends, scans):
    monkeypatch.setattr(performance.dirtools.UserFileDirs, "getValidatedDataPath", lambda: str(tmp_path))
    c, starts, running = FastStageScanMixin(), [], []

    def start(xstart, ystart, **_):
        assert not running      # the board would refuse it
        running.append(True)
        starts.append((xstart, ystart))
        return types.SimpleNamespace(wait=lambda: (time.sleep(0.05), running.clear(), ends)[-1])
    c.mStage = types.SimpleNamespace(start_stage_scanning=start)
    c.save_dir, c._logger, c._stop_writer_evt = str(tmp_path), _Log(), threading.Event()
    c._stop = c._switch_off_all_illumination = lambda: None
    c.move_stage_xy = c.setOmeZarrUrl = c._writer_loop_ome = lambda *a, **k: None
    c.getOmeZarrUrl = lambda: ""
    c.startFastStageScanAcquisition(xstart=100, ystart=200, nTimes=3, tPeriod=0)
    assert starts == scans * [(100, 200)]


@pytest.mark.parametrize("capable, measured", [(True, 0), (False, 1)])
def test_no_focus_map_is_measured_for_it(tmp_path, monkeypatch, capable, measured):
    """The firmware scans at one height, so the minutes for a map would be for nothing."""
    from imswitch.imcontrol.controller.controllers import ExperimentController as module
    from imswitch.imcontrol.controller.controllers.experiment_controller.models import (
        Experiment, FocusMapConfig, ParameterValue)

    monkeypatch.setattr(module.dirtools.UserFileDirs, "getValidatedDataPath", lambda: str(tmp_path))
    c = module.ExperimentController.__new__(module.ExperimentController)
    c._logger, c.isRGB, maps, started = _Log(), False, [], []
    c.workflow_manager = types.SimpleNamespace(get_status=lambda: {"status": "idle"})
    c.ExperimentParams = types.SimpleNamespace(performanceMode=False)
    c.mStage = types.SimpleNamespace(getPosition=lambda: {"X": 0, "Y": 0, "Z": 0})
    c.mDetector = types.SimpleNamespace(_running=True)
    c.performance_mode = types.SimpleNamespace(
        is_hardware_capable=lambda: capable, execute_experiment=lambda ctx: started.append("performance"))
    for name in ("_apply_run_settings", "set_led_status", "_announceDisplay", "_switch_off_all_illumination",
                 "_start_i2c_logging"):
        monkeypatch.setattr(c, name, lambda *a, **k: None)
    monkeypatch.setattr(c, "_run_focus_map_phase", lambda *a, **k: maps.append(a))
    monkeypatch.setattr(c, "_focus_map_af_kwargs", lambda p: {})
    monkeypatch.setattr(c, "_run_normal_mode", lambda ctx: started.append("normal"))
    values = {name: False for name, field in ParameterValue.model_fields.items()
              if field.is_required() and field.annotation is bool}
    values |= {name: 0 for name, field in ParameterValue.model_fields.items()
               if field.is_required() and field.annotation in (int, float)}
    p = ParameterValue(**{**values, "illumination": ["LED"], "illuIntensities": [10], "gains": [0],
                          "exposureTimes": [1], "numberOfImages": 1, "performanceMode": True})
    c._start_wellplate_experiment(Experiment(name="x", parameterValue=p, pointList=[],
                                             focusMap=FocusMapConfig(enabled=True)))
    assert started == (["performance"] if capable else ["normal"])
    assert len(maps) == measured

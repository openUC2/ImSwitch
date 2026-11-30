"""A live stage map left on gives way to a prescan or an experiment instead of refusing them.

On the FRAME (2026-11-28) the WellPlate prescan answered "A scan is already
running" until the Stage Map app was stopped by hand.
"""
import logging
import threading
import types

from imswitch.imcontrol.controller.busy import busy_reasons, stop_live_map
from imswitch.imcontrol.controller.controllers.StageMapController import (
    StageMapController, StageMapParams)


def _controller(running=True, prescan=None, strobe=False):
    c = StageMapController.__new__(StageMapController)
    c._initScanMosaic()
    c._logger = logging.getLogger("test")
    c.params = StageMapParams()
    c._isRunning = running
    c._prescanThread = prescan
    c._strobeCalibrating = strobe
    c.stopped = 0

    def stop():
        c.stopped += 1
        c._isRunning = False
        return True

    c.stopStageMap = stop
    return c


def _master(stage_map):
    return types.SimpleNamespace(
        getController=lambda name: stage_map if name == "StageMap" else None)


def test_the_live_map_stops_for_a_scan():
    c = _controller()
    master = _master(c)
    assert busy_reasons(master) == ["the stage map or its prescan is running"]
    assert stop_live_map(master, reason="the experiment")
    assert c.stopped == 1 and busy_reasons(master) == []


def test_a_prescan_or_strobe_calibration_does_not_yield():
    for c in (_controller(prescan=object()), _controller(strobe=True)):
        assert not stop_live_map(_master(c))
        assert c.stopped == 0 and busy_reasons(_master(c))


def test_nothing_to_stop_when_the_map_is_off():
    c = _controller(running=False)
    assert not stop_live_map(_master(c)) and c.stopped == 0
    assert not stop_live_map(_master(None))


def test_a_prescan_starts_while_the_live_map_runs():
    c = _controller()
    c._detector, c._stage, c._sessionPath = object(), object(), "/tmp/map"
    c._strobePreflight = None
    c._shouldStop = threading.Event()
    c._dropTiles = lambda kind: None
    c._emitStatus = lambda: None
    ran = threading.Event()
    c._prescanLoop = lambda *args: ran.set()
    res = c.runPrescan(0.0, 1000.0, 0.0, 1000.0, dy=500.0, speedX=10000.0)
    assert res["success"] and res["stoppedLiveMap"] and c.stopped == 1
    assert ran.wait(2.0)

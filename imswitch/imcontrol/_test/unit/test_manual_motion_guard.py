"""Manual stage moves over HTTP are refused (409) while a run drives the stage; the run's own
moves (in-process calls), stops and reads pass. controller/busy.py + ImSwitchServer middleware."""
import asyncio
import time
import types

import httpx
import pytest
from fastapi import FastAPI

from imswitch.imcontrol._test.unit.simulated_stage import make_stage, wait_for
from imswitch.imcontrol.controller import busy
from imswitch.imcontrol.controller.server.ImSwitchServer import _stage_motion_guard
from imswitch.imcontrol.model.managers.positioners.PositionerManager import PositionerManager
from imswitch.imcontrol.model.managers.PositionersManager import PositionersManager

API = "/imswitch/api"


def _master(positioners=(), **controllers):
    return types.SimpleNamespace(getController=lambda name: controllers.get(name),
                                 positionersManager=list(positioners))


def _experiment(status):
    return types.SimpleNamespace(getExperimentStatus=lambda: {"status": status})


def _aufgaben(state, question=None):
    return types.SimpleNamespace(getAufgabenStatus=lambda: {"state": state, "question": question})


def _frame_calibration(state):
    return types.SimpleNamespace(isFrameCalibrationRunning=lambda: True,
                                 getFrameCalibrationStatus=lambda: {"state": state})


@pytest.fixture
def guard():
    refused = []

    def install(master):
        busy.guard_manual_motion(master, refused.append)
        return refused
    yield install
    busy.guard_manual_motion(None)


def test_runs_that_drive_the_stage():
    master = _master(Experiment=_experiment("running"), Aufgaben=_aufgaben("running"),
                     StageMap=types.SimpleNamespace(isStageMapScanning=lambda: True),
                     Autofocus=types.SimpleNamespace(isAutofusRunning=True),
                     FrameCalibration=_frame_calibration("running"))
    assert busy.stage_busy_reasons(master) == [
        "an experiment drives the stage", "an Aufgaben job drives the stage",
        "a stage-map prescan drives the stage", "a FRAME calibration drives the stage",
        "an autofocus or sample search moves Z"]


def test_paused_runs_and_runs_waiting_for_the_user_let_the_user_move():
    master = _master(Experiment=_experiment("paused"),
                     Aufgaben=_aufgaben("running", {"text": "Focus?"}),
                     FrameCalibration=_frame_calibration("waiting"),   # "focus with the Z buttons"
                     StageMap=types.SimpleNamespace(isStageMapScanning=lambda: False),  # live map
                     Recording=types.SimpleNamespace(isRecording=lambda: True))     # no stage
    assert busy.stage_busy_reasons(master) == []


def test_frame_homing_counts():
    stage = types.SimpleNamespace(isFrameHomingActive=lambda: True,
                                  isZStageSyncActive=lambda: False)
    master = _master(positioners=[("ESP32Stage", stage)])
    assert busy.stage_busy_reasons(master) == ["ESP32Stage is homing"]


def test_manual_moves_are_refused_while_a_run_drives(guard):
    refused = guard(_master(Experiment=_experiment("running")))
    detail = busy.manual_motion_refusal(f"{API}/PositionerController/movePositioner", {"axis": "X"})
    assert detail["reason"] == "busy" and "an experiment drives the stage" in detail["message"]
    assert refused == [detail]                                   # the toast
    for path in ("ObjectiveController/moveToObjective", "StageMapController/gotoStagePosition",
                 "PositionerController/movePositionerForever"):
        assert busy.manual_motion_refusal(f"{API}/{path}", {"speed": "5000"})


def test_stops_reads_and_other_endpoints_pass(guard):
    guard(_master(Experiment=_experiment("running")))
    for path, query in (("PositionerController/stopAllAxes", {}),
                        ("PositionerController/getPositionerPositions", {}),
                        ("PositionerController/movePositionerForever", {"is_stop": "true"}),
                        ("PositionerController/movePositionerForever", {"speed": "0"}),
                        ("PositionerController/movePositionerForeverXYZA",
                         {"speedX": "0", "is_stop": "false"}),
                        ("ExperimentController/stopExperiment", {}),
                        ("LaserController/setLaserValue", {})):
        assert busy.manual_motion_refusal(f"{API}/{path}", query) is None, path


def test_nothing_is_refused_when_idle_or_without_a_guard(guard):
    path = f"{API}/PositionerController/movePositioner"
    assert busy.manual_motion_refusal(path) is None              # no PositionerController
    guard(_master(Experiment=_experiment("idle")))
    assert busy.manual_motion_refusal(path) is None


def test_the_gamepad_is_locked_while_a_run_drives():
    stage, board = make_stage()
    run = {"status": "running"}
    master = _master([("ESP32Stage", stage), ("Another", types.SimpleNamespace())],
                     Experiment=types.SimpleNamespace(getExperimentStatus=lambda: run))
    locks = lambda: [r["joysticklock"] for r in list(board.requests) if "joysticklock" in r]
    over = busy.lock_gamepad(master, every=0.02)
    wait_for(lambda: locks() == [1])
    board.drive(1, 500)                                         # the gamepad moves X, and nothing happens
    time.sleep(0.1)
    assert locks() == [1] and board.at("X") == 0                # it is told only what changes
    run["status"] = "paused"
    wait_for(lambda: locks() == [1, 0])
    board.drive(1, 500)
    assert board.at("X") == 500
    board.silent, run["status"] = True, "running"               # no answer: it is told again
    wait_for(lambda: locks().count(1) > 2, 10)
    board.silent = False
    over.set()


def test_a_board_that_cannot_lock_the_gamepad_is_told_once():
    stage, board = make_stage()
    board.answers["/motor_act"] = lambda request: (
        {"ok": 0, "error": "bad_request", "message": "no such key"} if "joysticklock" in request else {})
    over = busy.lock_gamepad(_master([("ESP32Stage", stage)]), every=0.02)
    time.sleep(0.3)
    over.set()
    assert sum("joysticklock" in request for request in list(board.requests)) == 1


def test_nothing_is_homed_while_homing_is_locked(guard, monkeypatch):
    """SLM/DMD active: a printing plate or a vat may be in the way. Other moves pass."""
    refused = guard(_master())
    monkeypatch.setattr(PositionerManager, "homingLock", "the DMD is active.")
    homing = [f"{controller}/{method}" for controller, methods in busy.HOMING.items()
              for method in methods]
    for path in homing:
        detail = busy.manual_motion_refusal(f"{API}/{path}")
        assert detail["reason"] == "homingLocked" and "the DMD is active" in detail["message"], path
    assert len(refused) == len(homing) == 9                      # a toast each
    for path in ("movePositioner", "getHomingStatus", "setHomingAllowed", "cancelFrameHoming"):
        assert busy.manual_motion_refusal(f"{API}/PositionerController/{path}") is None, path
    monkeypatch.setattr(PositionerManager, "homingLock", "")
    assert busy.manual_motion_refusal(f"{API}/PositionerController/homeAxis") is None


def test_the_user_can_allow_homing_until_the_next_print(monkeypatch):
    from imswitch.imcontrol.controller.controllers.PositionerController import PositionerController
    monkeypatch.setattr(PositionerManager, "homingLock", "")     # put back after the test
    manager = PositionersManager({}, None, homingLock="a vat may be in the way.")
    manager._subManagers["Stage"] = types.SimpleNamespace(axes=["Z", "A"],
                                                          isAxisHomed=lambda axis: axis == "Z")
    c = PositionerController.__new__(PositionerController)
    c._PositionerController__logger = types.SimpleNamespace(warning=lambda text: None)
    c._hasHomedSinceStartup = c._homingRecommendationDismissed = False
    c._master = types.SimpleNamespace(positionersManager=manager)
    status = c.getHomingStatus()
    assert status["homingLocked"] == "a vat may be in the way." == PositionerManager.homingLock
    assert status["homed"] == {"Z": True, "A": False}
    assert c.setHomingAllowed(True)["homingLocked"] == ""
    assert manager.allowHoming(False) and c.getHomingStatus()["homingLocked"]   # a print starts
    PositionersManager({}, None)                                 # a setup without a DMD
    assert not c.getHomingStatus()["homingLocked"]
    manager._subManagers.clear()                                 # a board whose firmware does not fit
    assert c.getHomingStatus()["homingLocked"] == "There is no stage."


def _call(path):
    app = FastAPI()
    app.middleware("http")(_stage_motion_guard)
    moved = []

    @app.get(f"{API}/PositionerController/movePositioner")
    def move():
        moved.append(1)
        return "moved"

    @app.get(f"{API}/PositionerController/stopAllAxes")
    def stop():
        return "stopped"

    async def get():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            return await c.get(path)
    return asyncio.run(get()), moved


def test_the_server_answers_409_and_does_not_move(guard):
    guard(_master(Experiment=_experiment("running")))
    r, moved = _call(f"{API}/PositionerController/movePositioner?axis=X&dist=100")
    assert r.status_code == 409 and r.json()["detail"]["reason"] == "busy" and not moved
    r, _ = _call(f"{API}/PositionerController/stopAllAxes")
    assert r.status_code == 200
    guard(_master(Experiment=_experiment("idle")))
    r, moved = _call(f"{API}/PositionerController/movePositioner?axis=X&dist=100")
    assert r.status_code == 200 and moved

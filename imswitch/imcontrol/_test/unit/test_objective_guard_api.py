"""Lens protection in the ObjectiveController: endpoints, the safe objective change, the sample
surface; on the ESP32 stage manager with a fake serial link (no hardware)."""
import logging
import threading
import types

import pytest
from fastapi import HTTPException

from imswitch.imcontrol._test.unit.test_objective_guard import gets_there_at_once
from imswitch.imcontrol._test.unit.test_stage_travel_limits import sent_moves, stage_with_signal
from imswitch.imcontrol.controller.controllers import objective_guard_api as api
from imswitch.imcontrol.controller.controllers.ObjectiveController import ObjectiveController
from imswitch.imcontrol.model.SetupInfo import ObjectiveInfo
from imswitch.imcontrol.model.managers.ObjectiveManager import ObjectiveManager
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError

F4, F20 = 4156.0, 7166.0


class Stages(dict):
    def getAllDeviceNames(self):
        return list(self)


def make(slot=1, z=F20, wd=(17.3, 1.0), enabled=True, info=None, **props):
    """A FRAME with a 4x (A 29000) and a 20x (A 0); returns (controller, stage, parent)."""
    stage, parent, refused = stage_with_signal(**{"zTowardSample": "positive", "homeDirectionZ": -1,
                                                  "homeZenabled": True, "homeAenabled": True, **props})
    info = info or ObjectiveInfo(
        pixelsizes=[0.6, 0.12], NAs=[0.1, 0.75], magnifications=[4, 20], objectiveNames=["4x", "20x"],
        objectivePositions=[29000, 0], zPositions=[F4, F20], workingDistances=list(wd),
        guard={"enabled": enabled})
    c = ObjectiveController.__new__(ObjectiveController)
    c._logger = logging.getLogger("test")
    c._configManager = ObjectiveManager(info)
    c._setupInfo = types.SimpleNamespace(objective=info, positioners={})
    c._master = types.SimpleNamespace(positionersManager=Stages(ESP32Stage=stage), _controllersRegistry={})
    c._currentObjective = slot
    c._isHomed, c._hasMotor, c._positioner = True, True, stage
    for name in ("objectivePositions", "zPositions", "pixelsizes", "NAs", "magnifications", "objectiveNames",
                 "immersions"):
        setattr(c, "_" + name, list(getattr(c._configManager, name)))
    c._isSlotConfigured = c._computeIsSlotConfigured()
    c._moveStateLock = threading.Lock()
    c._pendingMoveRequestId = c._pendingTargetSlot = c._lastMoveError = c._lastFocusError = None
    c._isMovingObjective = False
    c._updatePixelSize = lambda: None
    c._rememberCameraSettings = c._applyCameraSettings = lambda slot: None
    c.states = []
    c.sigObjectiveGuardChanged = types.SimpleNamespace(emit=c.states.append)
    stage._position.update(X=0, Y=0, Z=z, A=info.objectivePositions[slot])
    # the "board": reports what was asked for last
    stage._readDevicePositions = lambda: [stage._position[ax] + stage.stageOffsetPositions[ax] for ax in "AXYZ"]
    gets_there_at_once(parent, lambda i: stage._readDevicePositions()[i])
    c._initObjectiveGuard()
    c.refused = refused
    parent.sent.clear()
    return c, stage, parent


def moves(parent):
    return [{"AXYZ"[s["stepperid"]]: s["position"] for s in p["motor"]["steppers"]} for p in sent_moves(parent)]


def test_state():
    c, stage, _ = make()
    s = c.getObjectiveGuard()
    assert s["supported"] and s["enabled"] and s["active"] and s["problem"] is None
    assert s["slot"] == 1 and s["zTowardSample"] == "positive" and s["parkedDistance"] == 29000
    assert s["limit"] == {"z": F20 + 500, "distance": 500, "slot": 1, "name": "20x", "why": "focus"}
    assert s["clearZ"] == F20 - 1000
    four, twenty = s["lenses"]
    assert (four["allowed"], twenty["allowed"], twenty["gap"]) == (8650, 500, 1000)
    assert four["depthOfField"] == pytest.approx(55)


def test_the_offset_does_not_change_what_is_shown():
    c, stage, _ = make(stageOffsetPositionZ=300)
    stage.stageOffsetPositions["Z"] = 300
    s = c.getObjectiveGuard()
    assert s["limit"]["z"] == F20 + 500
    stage.move(F20 + 450, "Z", is_absolute=True)
    with pytest.raises(StageLimitError, match=f"limit here is Z {F20 + 500:.0f}"):
        stage.move(F20 + 600, "Z", is_absolute=True)


def test_it_cannot_be_switched_on_while_something_is_missing():
    c, stage, _ = make(wd=(17.3, None), enabled=False)
    s = c.getObjectiveGuard()
    assert s["problem"]["code"] == "lenses" and s["lenses"][1]["missing"] == ["workingDistance"]
    assert s["lenses"][1]["suggestion"]["workingDistanceMm"] == 1.0
    with pytest.raises(HTTPException) as e:
        c.setObjectiveGuardEnabled(True)
    assert e.value.status_code == 409 and not stage.objectiveGuard.active
    c.setObjectiveParameters(1, workingDistance=1.0, noseDiameter=24)
    assert c.setObjectiveGuardEnabled(True)["active"]
    assert c._setupInfo.objective.guard["enabled"] and c._setupInfo.objective.workingDistances == [17.3, 1.0]
    assert "surface" not in c._setupInfo.objective.guard
    with pytest.raises(StageLimitError):
        stage.move(600, "Z")
    assert not c.setObjectiveGuardEnabled(False)["active"]
    stage.move(600, "Z")


def test_when_it_is_switched_on_or_works_again_the_board_says_where_the_axes_stand():
    """Without the protection the stage may have taken Z to be where it never got to."""
    c, stage, _ = make(enabled=False)
    really = {"A": 0, "X": 0, "Y": 0, "Z": F20 + 400}
    stage._readDevicePositions = lambda: [really[ax] for ax in "AXYZ"]
    stage._position["Z"] = 1000
    assert c.setObjectiveGuardEnabled(True)["active"] and stage.position["Z"] == F20 + 400

    for slot in (0, 1):
        c.setObjectiveParameters(slot, limitMode="off")
    assert c.getObjectiveGuard()["enabled"] and not c.getObjectiveGuard()["active"]     # no lens to protect
    stage.move(1000, "Z", is_absolute=True)
    assert stage.position["Z"] == 1000
    c.setObjectiveParameters(1, limitMode="auto")
    assert c.getObjectiveGuard()["active"] and stage.position["Z"] == F20 + 400


def test_the_z_direction_has_to_be_known(monkeypatch):
    c, stage, _ = make(enabled=False, zTowardSample=None)
    assert c.getObjectiveGuard()["problem"]["code"] == "direction"
    c._storeZDirection = lambda d: stage.setFocusGuard(towardSign=1 if d == "positive" else -1)
    s = c.setObjectiveGuardSettings(api.ObjectiveGuardSettings(zTowardSample="positive", turretClearanceUm=1500))
    assert s["problem"] is None and s["zTowardSample"] == "positive" and s["turretClearanceUm"] == 1500


def test_an_incomplete_setup_with_the_protection_on_says_so():
    c, stage, _ = make(wd=(17.3, None))
    s = c.getObjectiveGuard()
    assert s["enabled"] and not s["active"] and "workingDistance" in s["suspended"]
    c.setObjectiveParameters(1, workingDistance=1.0)
    assert c.getObjectiveGuard()["active"]


def test_values_that_cannot_be_meant():
    c, _, _ = make()
    for bad in (dict(workingDistance=0), dict(noseDiameter=0), dict(limitMode="some"), dict(limitMargin=-1),
                dict(limitMargin=1000)):
        with pytest.raises(HTTPException) as e:
            c.setObjectiveParameters(1, **bad)
        assert e.value.status_code == 422
    c.setObjectiveParameters(1, limitMode="custom", limitMargin=150)
    assert c.getObjectiveGuard()["limit"]["z"] == F20 + 150


def test_changing_the_objective_goes_back_turns_and_comes_up():
    c, stage, parent = make(slot=1, z=F20)
    c.moveToObjectiveThread(0)
    assert moves(parent) == [{"Z": F20 - 1000}, {"A": 29000}, {"Z": F4}]
    assert c._currentObjective == 0 and c._lastFocusError is None
    parent.sent.clear()
    c.moveToObjectiveThread(1)          # the 4x at its focus is below the clear height already
    assert moves(parent) == [{"A": 0}, {"Z": F20}]
    assert c._currentObjective == 1


def test_the_new_lens_stays_back_where_it_would_come_too_close():
    c, stage, parent = make(slot=0, z=F4 + 600)     # with the 4x 600 µm past its focus
    c.moveToObjectiveThread(1)
    assert moves(parent) == [{"A": 0}]
    assert c._currentObjective == 1 and "stays retracted" in c._lastFocusError
    assert "too close" in c.refused[-1]["message"]


def test_a_turret_that_does_not_turn_leaves_the_lens_where_it_was():
    c, stage, parent = make(slot=1, z=F20)
    c._moveMotorToSlot = lambda slot: False
    c.moveToObjectiveThread(0)
    assert moves(parent) == [{"Z": F20 - 1000}, {"Z": F20}]
    assert c._currentObjective == 1 and c._lastMoveError


def stopped_at(stage, parent, axis, value):
    """From now on ``axis`` is stopped at ``value`` on its way (Stop button)."""
    send, sid = parent.post_json, stage.axisIds[axis]

    def post_json(path, payload, **kwargs):
        answer = send(path, payload, **kwargs)
        if any(s["stepperid"] == sid and "position" in s for s in payload.get("motor", {}).get("steppers", [])):
            parent.motor._callback_motor_status({"steppers": [{"stepperid": sid, "position": value, "isDone": 1}]})
        return answer
    parent.post_json = post_json


def test_stop_during_a_change_of_the_objective_stops_all_of_it():
    c, stage, parent = make(slot=1, z=F20)
    stopped_at(stage, parent, "Z", F20 - 100)       # on the way back: no turret, and Z not up again
    c.moveToObjectiveThread(0)
    assert moves(parent) == [{"Z": F20 - 1000}]
    assert c._currentObjective == 1 and "stopped on its way back" in c._lastMoveError
    c, stage, parent = make(slot=1, z=F20)
    stopped_at(stage, parent, "A", 12000)           # while the turret turns: the lens stays back
    c.moveToObjectiveThread(0)
    assert moves(parent) == [{"Z": F20 - 1000}, {"A": 29000}]
    assert c._currentObjective == 1 and c._lastMoveError and "stays retracted" in c._lastFocusError


STEPS = [{"Z": F20 - 1000}, {"X": 500}, {"Y": 300}, {"A": 29000}, {"Z": F4}]


def change_with(c, stage, stop, done, when):
    """From the 20x to the 4x with ``stop()`` from another thread after ``done`` steps: right
    before the next one starts ("starting"), or as soon as the last one is over ("over")."""
    c._setupInfo.objective.xyOffsets = [[500, 300], [0, 0]]
    c._isMovingObjective = True
    name, calls = {"starting": "_guardBegin", "over": "_guardArrived"}[when], []
    call = getattr(stage, name)

    def meanwhile(*args, **kwargs):
        calls.append(args)
        if when == "starting" and len(calls) == done + 1:
            stop()
        answer = call(*args, **kwargs)
        if when == "over" and len(calls) == done:
            stop()
        return answer
    setattr(stage, name, meanwhile)
    c.moveToObjectiveThread(0)


@pytest.mark.parametrize("done, when", [(n, "starting") for n in range(5)] + [(n, "over") for n in range(1, 5)])
def test_a_stop_ends_the_whole_change_at_any_step(done, when):
    c, stage, parent = make(slot=1, z=F20)
    change_with(c, stage, stage.stopAll, done, when)
    assert moves(parent) == STEPS[:done]
    assert not c._isMovingObjective         # ready for the next one
    if done == 4:                           # the turret is there, only the lens stays back
        assert c._currentObjective == 0 and "stopped" in c._lastFocusError
    else:
        assert c._currentObjective == 1 and c._lastMoveError
        assert "stopped" in f"{c._lastMoveError} {c._lastFocusError}"
    c._setupInfo.objective.xyOffsets = None
    parent.sent.clear()
    c.moveToObjectiveThread(1 if done == 4 else 0)
    assert c._lastMoveError is None and {"A": 0 if done == 4 else 29000} in moves(parent)


@pytest.mark.parametrize("done", [1, 2, 3, 4])
def test_a_stop_for_another_axis_does_not_end_the_change(done):
    c, stage, parent = make(slot=1, z=F20)
    change_with(c, stage, lambda: stage.forceStop("X"), done, "over")
    assert moves(parent) == STEPS and c._currentObjective == 0 and c._lastFocusError is None


@pytest.mark.parametrize("enabled", [True, False])
def test_a_refused_step_ends_the_change_and_not_the_controller(enabled):
    c, stage, parent = make(slot=1, z=F20, enabled=enabled, limitXenabled=True, minX=-100, maxX=100)
    change_with(c, stage, lambda: None, 0, "over")
    assert moves(parent) == STEPS[:1 if enabled else 0]
    assert c._currentObjective == 1 and "Objective not changed" in c._lastMoveError and not c._isMovingObjective


def test_without_protection_z_and_the_turret_move_together():
    c, stage, parent = make(enabled=False)
    c.moveToObjectiveThread(0)
    assert moves(parent) == [{"Z": F4, "A": 29000}]


def test_homing_the_turret_retracts_first_and_homes_an_unknown_z():
    c, stage, parent = make()
    c.calibrateObjective(isBlocking=True)
    assert moves(parent) == [{"Z": F20 - 1000}]
    assert [p["home"]["steppers"][0]["stepperid"] for p in parent.sent if "home" in p] == [0]
    c, stage, parent = make()
    stage.isAxisHomed = lambda axis: False if axis == "Z" and not any("home" in p for p in parent.sent) else True
    c.calibrateObjective(isBlocking=True)
    assert [p["home"]["steppers"][0]["stepperid"] for p in parent.sent if "home" in p] == [3, 0]


def test_a_stop_while_the_lens_goes_back_keeps_the_turret_from_homing():
    c, stage, parent = make()
    retract = stage.guardRetract
    stage.guardRetract = lambda: (retract(), stage.stopAll())
    c.calibrateObjective(isBlocking=True)
    assert moves(parent) == [{"Z": F20 - 1000}] and not any("home" in p for p in parent.sent)
    assert c._currentObjective == 1


def test_retract():
    c, stage, _ = make()
    assert c.retractObjective() == {"moved": True, "z": F20 - 1000}
    assert c.retractObjective()["moved"] is False
    c.setObjectiveGuardEnabled(False)
    with pytest.raises(HTTPException):
        c.retractObjective()


def test_the_sample_surface():
    c, stage, _ = make(slot=0, z=F4 + 250)
    s = c.addObjectiveGuardPoint(api.SurfacePointRequest(glassUm=0))
    assert s["surface"]["kind"] == "offset" and s["surface"]["rise"] == 250
    assert s["limit"]["z"] == F20 + 250 + 500                       # the 20x beside the 4x
    assert s["lenses"][1]["focusHere"] == F20 + 250
    stage._position["X"] = 20000
    assert len(c.addObjectiveGuardPoint(api.SurfacePointRequest(glassUm=0))["surface"]["points"]) == 2
    s = c.addObjectiveGuardPoint(api.SurfacePointRequest())         # the same place again
    assert len(s["surface"]["points"]) == 2 and s["surface"]["glassUm"] is None
    assert c.clearObjectiveGuardSurface()["surface"]["kind"] == "none"
    stage._position["Z"] = F4 + 5000
    with pytest.raises(HTTPException, match="store its focus again"):
        c.addObjectiveGuardPoint(api.SurfacePointRequest())


def test_storing_a_focus_on_a_measured_sample_moves_the_other_one_along():
    c, stage, _ = make(slot=0, z=F4 + 250)
    c.addObjectiveGuardPoint(api.SurfacePointRequest(glassUm=0))
    before = c.getObjectiveGuard()["limit"]["z"]
    c.setPositions(z0=F4 + 250)
    assert c._zPositions == [F4 + 250, F20 + 250]
    s = c.getObjectiveGuard()
    assert s["surface"]["rise"] == 0 and s["limit"]["z"] == before
    c.addObjectiveGuardPoint(api.SurfacePointRequest(glassUm=0))
    c.setPositions(z1=7000)             # typed in: it says nothing about this sample
    assert c._zPositions == [F4 + 250, 7000] and c.getObjectiveGuard()["surface"]["kind"] == "none"
    c.setPositions(z0=1000, z1=2000)
    assert c.getObjectiveGuard()["lenses"][1]["limit"] == 2500


def test_the_holder_is_taught_from_the_stage():
    c, stage, _ = make(z=5000)
    s = c.setObjectiveGuardSettings(api.ObjectiveGuardSettings(
        holder=dict(enabled=True, windowMm=[100, 60]), parkedLens=False))
    assert s["problem"]["code"] == "holder" and not s["active"]
    s = c.teachHolderEdge("centre")
    assert s["holder"]["openings"] == [[-50000, -30000, 50000, 30000]] and s["active"]
    stage._position["Y"] = 26000
    s = c.teachHolderEdge("yMax")
    assert s["holder"]["openings"] == [[-50000, -30000, 50000, 26000]] and s["holder"]["windowMm"] == [100, 56]
    with pytest.raises(HTTPException):
        c.teachHolderEdge("yMin")       # the same place: no window left
    found = c.getObjectiveGuardMap(nx=9, ny=9)
    assert len(found["z"]) == 9 and len(found["z"][0]) == 9
    assert max(v for row in found["z"] for v in row) == F20 + 500
    assert min(v for row in found["z"] for v in row) == F20 + 1000 - 3100 == found["clearZ"]


def test_a_stage_without_support_is_told_apart():
    c, stage, _ = make()
    c._positioner = c._guardStage = None
    c._master.positionersManager = Stages(Other=types.SimpleNamespace(axes=["Z"]))
    c._initObjectiveGuard()
    s = c.getObjectiveGuard()
    assert not s["supported"] and s["problem"]["code"] == "stage"
    with pytest.raises(HTTPException):
        c.setObjectiveGuardEnabled(True)


def test_the_limit_of_the_lens_replaces_the_one_ceiling_for_all():
    c, stage, _ = make(slot=1, z=F20, focusCeilingZ=F20 + 300)
    stage.move(F20 + 400, "Z", is_absolute=True)
    c.setObjectiveGuardEnabled(False)
    with pytest.raises(StageLimitError) as e:
        stage.move(F20 + 410, "Z", is_absolute=True)
    assert e.value.reason == "focusCeiling"


def test_autofocus_stays_inside_the_limit():
    from imswitch.imcontrol.controller.controllers.AutofocusController import AutofocusController
    c, stage, _ = make(slot=1, z=F20)
    af = AutofocusController.__new__(AutofocusController)
    af.stages, af._minZ, af._maxZ = stage, 0.0, 21000.0
    assert af._zBounds() == (0.0, F20 + 500)
    c.setObjectiveGuardEnabled(False)
    assert af._zBounds() == (0.0, 21000.0)

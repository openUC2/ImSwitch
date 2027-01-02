"""Lens protection in the ObjectiveController: endpoints, the safe objective change, the sample
surface; on the ESP32 stage manager with uc2rest's simulated board (no hardware)."""
import json
import logging
import threading
import types
from pathlib import Path

import pytest
from fastapi import HTTPException

from imswitch.imcontrol._test.unit.simulated_stage import AT_ONCE, Board, make_stage
from imswitch.imcontrol.controller.controllers import objective_guard_api as api
from imswitch.imcontrol.controller.controllers.ObjectiveController import ObjectiveController
from imswitch.imcontrol.model.aufgaben.focus_map import FocusMapManager
from imswitch.imcontrol.model.SetupInfo import ObjectiveInfo
from imswitch.imcontrol.model.managers.ObjectiveManager import ObjectiveManager
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError
from imswitch.imcontrol.model.stage_limits import Objective

F4, F20 = 4156.0, 7166.0
WEB_APP = Path(__file__).resolve().parents[4] / "frontend/src/__tests__/fixtures/objectiveGuard.json"


class Stages(dict):
    def getAllDeviceNames(self):
        return list(self)


def make(slot=1, z=F20, wd=(17.3, 1.0), enabled=True, offsets=None, **props):
    """A FRAME with a 4x (A 29000) and a 20x (A 0); returns (controller, stage, board)."""
    board = Board(homed=True)
    stage, _ = make_stage(board=board, offsets=offsets, **{"zTowardSample": "positive", "homeDirectionZ": -1,
                                                           "homeZenabled": True, "homeAenabled": True, **props})
    info = ObjectiveInfo(moveSpeed=AT_ONCE, protect=enabled, slots=[
        Objective(name="4x", magnification=4, NA=0.1, turretA=29000, focusZ=F4, workingDistanceMm=wd[0]),
        Objective(name="20x", magnification=20, NA=0.75, turretA=0, focusZ=F20, workingDistanceMm=wd[1])])
    c = ObjectiveController.__new__(ObjectiveController)
    c._logger = logging.getLogger("test")
    c._configManager = ObjectiveManager(info)
    c._configManager.sigObjectiveParametersChanged.connect(c._onConfigParametersChanged)
    c._setupInfo = types.SimpleNamespace(positioners={})
    c._master = types.SimpleNamespace(positionersManager=Stages(ESP32Stage=stage), _controllersRegistry={})
    c._master.getController = c._master._controllersRegistry.get
    c._currentObjective = slot
    c._isHomed, c._hasMotor, c._positioner = True, True, stage
    c.detector = types.SimpleNamespace(name="Cam")
    c._moveStateLock = threading.Lock()
    c._pendingMoveRequestId = c._pendingTargetSlot = c._lastMoveError = c._lastFocusError = None
    c._isMovingObjective = False
    c._updatePixelSize = lambda: None
    c._rememberCameraSettings = c._applyCameraSettings = lambda slot: None
    c.states = []
    c.sigObjectiveGuardChanged = types.SimpleNamespace(emit=c.states.append)
    c._initObjectiveGuard()
    board.put(Z=z + stage.stageOffsetPositions["Z"], A=info.slots[slot].turretA)
    stage.getPosition()
    board.requests.clear()
    return c, stage, board


def homed(board):
    """The axes that were homed."""
    return "".join("AXYZ"[s["stepperid"]] for steppers in board.sent("home") for s in steppers)


def test_state():
    c, stage, _ = make()
    s = c.getObjectiveGuard()
    assert s["supported"] and s["enabled"] and s["active"] and s["problem"] is None
    assert s["slot"] == 1 and s["zTowardSample"] == "positive" and s["parkedDistance"] == 29000
    assert s["limit"] == {"z": F20 + 500, "distance": 500, "slot": 1, "name": "20x", "why": "sample"}
    assert s["clearZ"] == F20 - 1000
    four, twenty = s["lenses"]
    assert (four["allowed"], twenty["allowed"], twenty["gap"]) == (8650, 500, 1000)
    assert four["depthOfField"] == pytest.approx(55)


def test_the_offset_does_not_change_what_is_shown():
    c, stage, board = make(offsets={"Z": 300})
    assert board.at("Z") == F20 + 300
    s = c.getObjectiveGuard()
    assert s["limit"]["z"] == F20 + 500
    stage.move(F20 + 450, "Z", is_absolute=True)
    with pytest.raises(StageLimitError, match=f"limit here is Z {F20 + 500:.0f}"):
        stage.move(F20 + 600, "Z", is_absolute=True)


def test_it_is_switched_off_to_store_a_focus():
    c, stage, _ = make()
    with pytest.raises(StageLimitError):
        stage.move(600, "Z")
    s = c.setObjectiveGuardEnabled(False)
    assert not s["active"] and not c._configManager.info.protect and c.states[-1] == s
    assert s["limit"]["z"] == F20 + 500 and s["limit"]["distance"] == 500      # still shown
    stage.move(600, "Z")
    c.saveCurrentZPosition()
    s = c.setObjectiveGuardEnabled(True)
    assert s["active"] and c._configManager.info.protect and s["limit"]["z"] == F20 + 600 + 500


def test_the_stored_focus_goes_along_in_steps_and_the_limit_with_it():
    c, stage, _ = make(z=F20 + 500)         # at the limit, and the picture is not sharp yet
    with pytest.raises(StageLimitError):
        stage.move(10, "Z")
    assert c.stepStoredFocus(100) == {"z": F20 + 600, "focus": F20 + 100, "end": "reached"}
    s = c.states[-1]
    assert s["active"] and s["limit"]["z"] == F20 + 600 and s["limit"]["distance"] == 0
    with pytest.raises(StageLimitError):    # the limit is that much further, not away
        stage.move(10, "Z")
    assert c.stepStoredFocus(-10)["focus"] == c._lenses[1].focusZ == F20 + 90
    assert stage.getPosition()["Z"] == F20 + 590
    for too_far in (0, 101, -101):
        with pytest.raises(HTTPException) as e:
            c.stepStoredFocus(too_far)
        assert e.value.status_code == 422


@pytest.mark.parametrize("setup, message", [
    ({"z": F20 - 500}, "500 µm before the stored focus"),       # nobody can see there what the step does
    ({"slot": 0, "z": F20 + 500}, "20x"),                       # not this lens, the one beside it is at its limit
])
def test_a_step_that_must_not_be_changes_nothing(setup, message):
    c, stage, board = make(**setup)
    foci = [lens.focusZ for lens in c._lenses]
    with pytest.raises(HTTPException, match=message) as e:
        c.stepStoredFocus(100)
    assert e.value.status_code == 409 and [lens.focusZ for lens in c._lenses] == foci
    assert not board.sent("motor")


def test_a_lens_without_a_working_distance_gets_a_fixed_range():
    c, stage, _ = make(wd=(17.3, None))
    s = c.getObjectiveGuard()
    assert s["active"] and s["problem"] is None and s["lenses"][1]["missing"] == ["workingDistance"]
    assert s["limit"]["z"] == F20 + 300 and s["lenses"][1]["suggestion"]["workingDistanceMm"] == 1.0
    s = c.setObjectiveParameters(1, workingDistance=1.0, noseDiameter=24, pixelsize=0.12)
    assert c._lenses[1].cameras == {"Cam": 0.12} and c._lenses[1].calibrated == {}
    assert c._lenses[1].workingDistanceMm == 1.0 and c.getObjectiveGuard()["limit"]["z"] == F20 + 500


def test_the_z_direction_has_to_be_known(monkeypatch):
    c, stage, _ = make(enabled=False, zTowardSample=None)
    assert c.getObjectiveGuard()["problem"]["code"] == "direction"
    s = c.setObjectiveGuardSettings(api.ObjectiveGuardSettings(zTowardSample="positive", turretClearanceUm=1500))
    assert s["problem"] is None and s["zTowardSample"] == "positive" and s["turretClearanceUm"] == 1500


def test_a_lens_that_nothing_is_known_about_is_named():
    c, stage, _ = make()
    c._lenses[1].focusZ = None
    s = c.getObjectiveGuard()
    assert s["problem"]["code"] == "focus" and "for 20x: nothing keeps it away" in s["problem"]["message"]
    assert s["active"] and s["limit"]["name"] == "4x" and s["lenses"][1]["limit"] is None
    c._lenses[0].focusZ = None
    s = c.getObjectiveGuard()
    assert not s["active"] and s["limit"] is None and c.getObjectiveGuardMap() == {"x": [], "y": [], "z": []}
    c._lenses[1].name = ""          # an empty slot is not a lens
    assert len(c.getObjectiveGuard()["lenses"]) == 1


def test_a_lens_that_another_one_keeps_out_of_focus_is_named():
    c, stage, _ = make(z=F4, wd=(None, 1.0))        # the 4x may pass its focus by 300 µm, the 20x focuses 3 mm further
    assert c.getObjectiveGuard()["problem"] == {
        "code": "pair", "message": "The 20x cannot be brought into focus: the 4x (working distance not set) "
                                   "would touch the sample first."}
    with pytest.raises(StageLimitError, match=r"the 4x \(working distance not set\) would come too close"):
        stage.move(F4 + 301, "Z", is_absolute=True)
    assert c.setObjectiveParameters(0, workingDistance=17.3) and c.getObjectiveGuard()["problem"] is None


def test_values_that_cannot_be_meant():
    c, _, _ = make()
    for bad in (dict(workingDistance=0), dict(noseDiameter=0)):
        with pytest.raises(HTTPException) as e:
            c.setObjectiveParameters(1, **bad)
        assert e.value.status_code == 422


def test_changing_the_objective_goes_back_turns_and_comes_up():
    c, stage, board = make(slot=1, z=F20)
    c.moveToObjectiveThread(0)
    assert board.moves() == [{"Z": F20 - 1000}, {"A": 29000}, {"Z": F4}]
    assert c._currentObjective == 0 and c._lastFocusError is None
    board.requests.clear()
    c.moveToObjectiveThread(1)          # the 4x at its focus is below the clear height already
    assert board.moves() == [{"A": 0}, {"Z": F20}]
    assert c._currentObjective == 1


def test_the_new_lens_stays_back_where_it_would_come_too_close():
    c, stage, board = make(slot=0, z=F4 + 600)      # with the 4x 600 µm past its focus
    c.moveToObjectiveThread(1)
    assert board.moves() == [{"A": 0}]
    assert c._currentObjective == 1 and "stays retracted" in c._lastFocusError
    assert "too close" in stage.ui.refused[-1]["message"]


def test_a_turret_that_does_not_turn_leaves_the_lens_where_it_was():
    c, stage, board = make(slot=1, z=F20)
    c._moveMotorToSlot = lambda slot: False
    c.moveToObjectiveThread(0)
    assert board.moves() == [{"Z": F20 - 1000}, {"Z": F20}]
    assert c._currentObjective == 1 and c._lastMoveError


def stopped_at(board, axis, value):
    """From now on ``axis`` is stopped at ``value`` on its way."""
    start, stopped = board._start, "AXYZ".index(axis)

    def _start(number, goal, speed, word, group):
        start(number, value if number == stopped else goal, speed, "stopped" if number == stopped else word, group)
    board._start = _start


def test_stop_during_a_change_of_the_objective_stops_all_of_it():
    c, stage, board = make(slot=1, z=F20)
    stopped_at(board, "Z", F20 - 100)       # on the way back: no turret, and Z not up again
    c.moveToObjectiveThread(0)
    assert board.moves() == [{"Z": F20 - 1000}]
    assert c._currentObjective == 1 and "stopped on its way back" in c._lastMoveError
    c, stage, board = make(slot=1, z=F20)
    stopped_at(board, "A", 12000)           # while the turret turns: the lens stays back
    c.moveToObjectiveThread(0)
    assert board.moves() == [{"Z": F20 - 1000}, {"A": 29000}]
    assert c._lastMoveError and "stays retracted" in c._lastFocusError
    assert c._currentObjective is None      # neither: the way back to the 20x is a move, too


STEPS = [{"Z": F20 - 1000}, {"X": 500}, {"Y": 300}, {"A": 29000}, {"Z": F4}]


def change_with(c, stage, stop, done, when):
    """From the 20x to the 4x with ``stop()`` from another thread after ``done`` steps: right
    before the next one starts ("starting"), or as soon as the last one is over ("over")."""
    c._lenses[0].xyOffset = [500, 300]
    c._isMovingObjective = True
    name, calls = {"starting": "_startMove", "over": "_ended"}[when], []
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
    c, stage, board = make(slot=1, z=F20)
    change_with(c, stage, stage.stopAll, done, when)
    assert board.moves() == STEPS[:done]
    assert not c._isMovingObjective         # ready for the next one
    if done == 4:                           # the turret is there, only the lens stays back
        assert c._currentObjective == 0 and "stopped" in c._lastFocusError
    else:
        assert c._currentObjective == 1 and c._lastMoveError
        assert "stopped" in f"{c._lastMoveError} {c._lastFocusError}"
    c._lenses[0].xyOffset = [0, 0]
    board.requests.clear()
    c.moveToObjectiveThread(1 if done == 4 else 0)
    assert c._lastMoveError is None and {"A": 0 if done == 4 else 29000} in board.moves()


@pytest.mark.parametrize("done", [1, 2, 3, 4])
def test_a_stop_for_another_axis_does_not_end_the_change(done):
    c, stage, board = make(slot=1, z=F20)
    change_with(c, stage, lambda: stage.forceStop("X"), done, "over")
    assert board.moves() == STEPS and c._currentObjective == 0 and c._lastFocusError is None


@pytest.mark.parametrize("enabled", [True, False])
def test_a_refused_step_ends_the_change_and_not_the_controller(enabled):
    c, stage, board = make(slot=1, z=F20, enabled=enabled, limitXenabled=True, minX=-100, maxX=100)
    change_with(c, stage, lambda: None, 0, "over")
    assert board.moves() == STEPS[:1 if enabled else 0]
    assert c._currentObjective == 1 and "Objective not changed" in c._lastMoveError and not c._isMovingObjective


def test_without_protection_a_stop_ends_the_change_too():
    """On a stage that cannot move both at once: first Z, then the turret."""
    c, stage, board = make(slot=1, enabled=False)
    type(stage).combinedAxes, both = property(lambda self: ["XY"]), type(stage).combinedAxes
    try:
        change_with(c, stage, stage.stopAll, 3, "over")       # Z has arrived
    finally:
        type(stage).combinedAxes = both
    assert board.moves() == [{"X": 500}, {"Y": 300}, {"Z": F4}]
    assert c._currentObjective == 1 and "it was stopped" in c._lastMoveError


def test_without_protection_z_and_the_turret_move_together():
    c, stage, board = make(enabled=False)
    c.moveToObjectiveThread(0)
    assert board.moves() == [{"Z": F4, "A": 29000}]


def test_a_turret_that_was_stopped_on_its_way_is_at_no_slot():
    c, stage, board = make(slot=1, enabled=False)
    start = board._start
    stopped_at(board, "A", 12000)
    c.moveToObjectiveThread(0)
    assert board.moves() == [{"Z": F4, "A": 29000}]         # and not the turret once more
    assert c._currentObjective is None and c._lastMoveError
    board._start = start
    c.moveToObjectiveThread(1)
    assert board.moves()[-1] == {"A": 0} and c._currentObjective == 1


def test_a_turret_that_is_moved_past_the_controller_brings_another_lens():
    c, stage, board = make(slot=0, z=F4, enabled=False)
    remembered, applied = [], []
    c._rememberCameraSettings, c._applyCameraSettings = remembered.append, applied.append

    def turret_to(a):               # the stage's own buttons, or homing
        stage.move(value=a, axis="A", is_absolute=True, is_blocking=True)
        c._onStageMoved({})

    turret_to(28500)                # centred a little: still the 4x
    turret_to(12000)                # between the two
    assert c._currentObjective == 0 and applied == []
    turret_to(0)
    assert c._currentObjective == 1 and remembered == [0] and applied == [1]
    c._isMovingObjective = True     # a lens change says so itself when it has arrived
    turret_to(29000)
    assert c._currentObjective == 1
    c._isMovingObjective, c._currentObjective = False, None         # homed on purpose: the next change moves it
    c._onStageMoved({})
    assert c._currentObjective is None


def test_a_turret_that_was_not_homed_does_not_move():
    c, stage, board = make(slot=0, z=F4, enabled=False, homeSpeedA=1000, homeTimeoutA=100)
    assert c._homeToFirstSlot() == 0 and not c._isHomed     # no end switch: slot 0 is only assumed
    assert c._turretUnknown() and not board.moves()
    board.axes[0].switches = [board.at("A"), 1000000]
    assert c._homeToFirstSlot() == 0 and c._isHomed
    assert not c._turretUnknown() and board.moves() == [{"A": 29000}]


def by_hand(z=F20):
    """A stand on which nothing turns the turret: another lens is put in by hand."""
    c, stage, board = make(z=z)
    c._hasMotor, c._positioner, c._currentObjective = False, None, 0
    c._initObjectiveGuard()
    return c, stage, board


def test_a_lens_changed_by_hand_is_the_only_one_that_counts():
    c, stage, board = by_hand(z=F4)
    s = c.getObjectiveGuard()
    assert not s["hasTurret"] and s["slot"] == 0 and s["limit"]["name"] == "4x" and s["parkedDistance"] == 0
    c.moveToObjectiveThread(1)
    assert board.moves() == [{"Z": F20}] and c._currentObjective == 1 and c._lastMoveError is None
    assert c.getObjectiveGuard()["limit"]["name"] == "20x"
    c.moveToObjectiveThread(0)          # back before the other one is put in
    assert board.moves()[1:] == [{"Z": F20 - 1000}, {"Z": F4}]
    assert c.saveCurrentZPosition()["zPosition"] == F4


def test_homing_the_turret_retracts_first_and_homes_an_unknown_z():
    c, stage, board = make()
    c.calibrateObjective(isBlocking=True)
    assert board.moves() == [{"Z": F20 - 1000}] and homed(board) == "A"
    c, stage, board = make()
    board.axes[3].homed = False
    c.calibrateObjective(isBlocking=True)
    assert homed(board) == "ZA"


def test_a_stop_while_the_lens_goes_back_keeps_the_turret_from_homing():
    c, stage, board = make()
    retract = stage.guardRetract
    stage.guardRetract = lambda: (retract(), stage.stopAll())
    c.calibrateObjective(isBlocking=True)
    assert board.moves() == [{"Z": F20 - 1000}] and not homed(board)
    assert c._currentObjective == 1


def test_retract():
    c, stage, _ = make()
    assert c.retractObjective() == {"moved": True, "z": F20 - 1000}
    assert c.retractObjective()["moved"] is False
    c.setObjectiveGuardEnabled(False)
    with pytest.raises(HTTPException):
        c.retractObjective()


def test_the_sample_surface():
    c, stage, board = make(slot=0, z=F4 + 250)
    s = c.addObjectiveGuardPoint(api.SurfacePointRequest(glassUm=0))
    assert s["surface"]["kind"] == "offset" and s["surface"]["here"] == 250
    assert s["surface"]["points"] == [{"x": 0, "y": 0, "z": F4 + 250, "slot": 0}]
    assert s["limit"]["z"] == F20 + 250 + 500                       # the 20x beside the 4x
    assert s["lenses"][1]["focusHere"] == F20 + 250
    board.put(X=20000)
    assert len(c.addObjectiveGuardPoint(api.SurfacePointRequest(glassUm=0))["surface"]["points"]) == 2
    s = c.addObjectiveGuardPoint(api.SurfacePointRequest())         # the same place again
    assert len(s["surface"]["points"]) == 2 and s["surface"]["glassUm"] is None
    assert c.clearObjectiveGuardSurface()["surface"]["kind"] == "none"
    board.put(Z=F4 + 5000)
    with pytest.raises(HTTPException, match="store its focus again"):
        c.addObjectiveGuardPoint(api.SurfacePointRequest())


def test_what_autofocus_finds_lowers_the_limit_and_the_refusal_says_so():
    c, stage, board = make(slot=0, z=F4 - 300)
    assert c.sampleInFocus(F4 - 300) == "" and c.states[-1]["surface"]["found"] == 1
    s = c.getObjectiveGuard()
    assert s["surface"]["points"] == [] and s["surface"]["here"] == -300 and s["limit"]["z"] == F20 - 300 + 500
    with pytest.raises(StageLimitError, match="An autofocus found the sample 300 µm nearer .* that another sample is in"):
        stage.move(F20 + 300, "Z", is_absolute=True)
    assert "store its focus again" in c.sampleInFocus(F4 + 5000)
    assert c.sampleInFocus(F4 + 100, at=(30000, 0)) == "" and len(stage.sample.points) == 2
    # the other lens' focus does not follow what an autofocus found: that may have been something else
    c.saveCurrentZPosition(0)
    assert [lens.focusZ for lens in c._lenses] == [F4 - 300, F20] and not stage.sample.points
    c._guardStage = None
    assert "no stage" in c.sampleInFocus(F4)


def test_storing_a_focus_on_a_measured_sample_moves_the_other_one_along():
    c, stage, _ = make(slot=0, z=F4 + 250)
    c.addObjectiveGuardPoint(api.SurfacePointRequest(glassUm=0))
    before = c.getObjectiveGuard()["limit"]["z"]
    c.setPositions(z0=F4 + 250)
    assert [lens.focusZ for lens in c._lenses] == [F4 + 250, F20 + 250]
    s = c.getObjectiveGuard()
    assert s["surface"]["here"] == 0 and s["limit"]["z"] == before
    c.addObjectiveGuardPoint(api.SurfacePointRequest(glassUm=0))
    c.setPositions(z1=7000)             # typed in: it says nothing about this sample
    assert [lens.focusZ for lens in c._lenses] == [F4 + 250, 7000]
    assert c.getObjectiveGuard()["surface"]["kind"] == "none"
    c.setPositions(z0=1000, z1=2000)
    assert c.getObjectiveGuard()["lenses"][1]["limit"] == 2500


def test_the_holder_is_taught_from_the_stage():
    c, stage, board = make(z=5000)
    s = c.setObjectiveGuardSettings(api.ObjectiveGuardSettings(
        holder=dict(enabled=True, windowMm=[100, 60])))
    assert s["problem"]["code"] == "holder" and s["active"]
    s = c.teachHolderEdge("centre")
    assert s["holder"]["openings"] == [[-50000, -30000, 50000, 30000]] and s["problem"] is None
    board.put(Y=26000)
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


def test_the_sample_is_forgotten_with_its_glass():
    c, stage, _ = make(slot=0, z=F4)
    c._configManager.info.glassUm = 1000        # the setup's, for every sample
    assert c.getObjectiveGuard()["surface"]["glassUm"] == 1000
    assert c.addObjectiveGuardPoint(api.SurfacePointRequest(glassUm=170))["surface"]["glassUm"] == 170
    told = len(c.states)
    c.forgetSample()
    assert c.states[told:] and c.getObjectiveGuard()["surface"]["glassUm"] == 1000 and not stage.sample.points
    c.forgetSample()                            # nothing was known: nothing to tell
    assert len(c.states) == told + 1


def test_the_focus_maps_are_forgotten_with_the_sample():
    """FRAME, 2026-12-31: the same scan again after "another sample is in" took the heights of the one before."""
    c, stage, _ = make()
    maps = FocusMapManager(logger=c._logger)
    c._master._controllersRegistry["Experiment"] = types.SimpleNamespace(focus_map_manager=maps)
    maps.get_or_create("area_0").made_for(1, None)
    maps.get_or_create("from a file")
    c.clearObjectiveGuardSurface()
    assert list(maps.get_all()) == ["from a file"]


def web_app_states():
    """What the web app's tests of the lens protection are fed with."""
    fresh, holder = make(z=4000, wd=(None, None))[0], make(z=F20 + 100)[0]
    fresh._lenses[1].focusZ = None
    holder.addObjectiveGuardPoint(api.SurfacePointRequest(glassUm=170))
    states = {
        "on": make(z=F20 - 1500)[0].getObjectiveGuard(), "off": make(enabled=False)[0].getObjectiveGuard(),
        "fresh": fresh.getObjectiveGuard(),
        "holder": holder.setObjectiveGuardSettings(api.ObjectiveGuardSettings(
            holder=dict(enabled=True, windowMm=[148, 65], openings=[[-74000, -32500, 74000, 32500]]))),
        "map": holder.getObjectiveGuardMap(nx=6, ny=4)}
    return json.loads(json.dumps(states), parse_float=lambda text: round(float(text), 3))


@pytest.mark.skipif(not WEB_APP.exists(), reason="the web app is not beside the package")
def test_the_web_app_is_tested_with_these_states():
    """After a change of the state write its file anew:
    python -m imswitch.imcontrol._test.unit.test_objective_guard_api"""
    assert json.loads(WEB_APP.read_text("utf-8")) == web_app_states()


def test_autofocus_stays_inside_the_limit():
    from imswitch.imcontrol.controller.controllers.AutofocusController import AutofocusController
    c, stage, _ = make(slot=1, z=F20)
    af = AutofocusController.__new__(AutofocusController)
    af.stages, af._minZ, af._maxZ = stage, 0.0, 21000.0
    assert af._zBounds() == (0.0, F20 + 500)
    c.setObjectiveGuardEnabled(False)
    assert af._zBounds() == (0.0, 21000.0)


if __name__ == "__main__":
    WEB_APP.write_text(json.dumps(web_app_states(), indent=2, ensure_ascii=False) + "\n", "utf-8")

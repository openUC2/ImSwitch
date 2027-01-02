"""Switching objectives moves the turret (A) and Z by the stored focus difference.

Where the stage can, both go in one ZA move and arrive together (FRAME,
2026-11-30: "move A and Z for objective switching simultaneously"); else Z,
then A. The move is blocking, and a refused Z still switches the turret and is
reported. (FRAME, 2026-11-30: stored foci 6820 / 17201 µm, 2.1 mm more than the
8255 µm measured on one slide, so each 4x -> 20x switch missed the focus.)
"""
import logging
import threading
import types

from imswitch.imcontrol.controller.controllers.ObjectiveController import ObjectiveController
from imswitch.imcontrol.model.managers.ObjectiveManager import ObjectiveManager
from imswitch.imcontrol.model.SetupInfo import ObjectiveInfo
from imswitch.imcontrol.model.stage_limits import Objective


class _Stage:
    def __init__(self, combined=True, refuse_z=False, z=7000.0):
        self.combinedAxes = ["XY", "XYZ", "ZA"] if combined else ["XY"]
        self.speed = {"Z": 10000, "A": 20000}
        self.moves = []
        self.refuse_z = refuse_z
        self.z = z

    def getPosition(self):
        return {"Z": self.z, "A": 0.0}

    def move(self, value, axis, is_absolute=False, is_blocking=False, speed=None):
        if "Z" in axis and self.refuse_z:
            raise RuntimeError("409: Z beyond the travel limit")
        self.moves.append((axis, value, is_absolute, is_blocking))


class _Stages(dict):
    def getAllDeviceNames(self):
        return list(self)


def _controller(stage, zs=(6820.0, 17200.0)):
    c = ObjectiveController.__new__(ObjectiveController)
    c._logger = logging.getLogger("test")
    c._currentObjective = 0
    c._positioner = stage
    c._hasMotor = c._isHomed = True
    c._lastFocusError = None
    c._configManager = ObjectiveManager(ObjectiveInfo(slots=[
        Objective(name="4x", magnification=4, turretA=29000, focusZ=zs[0]),
        Objective(name="20x", magnification=20, turretA=0, focusZ=zs[1])]))
    c._rememberCameraSettings = lambda slot: None
    c._arriveAt = lambda slot: setattr(c, "_currentObjective", slot)
    c._moveStateLock = threading.Lock()
    c._pendingMoveRequestId = c._pendingTargetSlot = None
    c._isMovingObjective = False
    return c


def test_turret_and_focus_go_in_one_move():
    stage = _Stage()
    c = _controller(stage)
    c.moveToObjectiveThread(1)                          # 4x -> 20x: Z +10380 µm
    assert stage.moves == [("ZA", (7000.0 + 10380.0, 0), True, True)]
    assert c._currentObjective == 1 and c._lastFocusError is None


def test_without_a_combined_axis_z_then_the_turret():
    stage = _Stage(combined=False)
    c = _controller(stage)
    c._currentObjective = 1
    c.moveToObjectiveThread(0)                          # 20x -> 4x: Z -10380 µm
    assert [m[0] for m in stage.moves] == ["Z", "A"]
    assert stage.moves[0] == ("Z", -10380.0, False, True)


def test_a_focus_that_was_never_stored_moves_nothing():
    stage = _Stage()
    c = _controller(stage, zs=(6820.0, None))
    c.moveToObjectiveThread(1)
    assert [m[0] for m in stage.moves] == ["A"] and c._currentObjective == 1


def test_a_refused_focus_move_still_switches_and_is_reported():
    stage = _Stage(refuse_z=True)
    c = _controller(stage)
    c.moveToObjectiveThread(1)
    assert [m[0] for m in stage.moves] == ["A"]         # the turret alone
    assert c._currentObjective == 1
    assert "travel limit" in c._lastFocusError


def test_without_z_leveling_only_the_turret_moves():
    stage = _Stage()
    c = _controller(stage)
    c.moveToObjectiveThread(1, skipZ=True)
    assert [m[0] for m in stage.moves] == ["A"]


def test_an_unhomed_turret_is_homed_before_its_slot_is_trusted():
    """After a board restart A reads 0 - the 20x's slot - wherever the turret is."""
    calls = []

    def start(homed):
        stage = _Stage()
        stage.isAxisHomed = lambda axis: homed
        c = _controller(stage)
        c.calibrateObjective = lambda isBlocking=False: calls.append("home")
        c._moveMotorToSlot = lambda slot: calls.append(f"slot {slot}")
        return c._slotAtStart()

    assert start(True) == 1 and calls == []             # homed: A = 0 is the 20x
    assert start(None) == 1 and calls == []             # the board does not say: as before
    assert start(False) == 0 and calls == ["home", "slot 0"]


def test_while_homing_is_locked_the_turret_stays_where_it_is():
    """SLM/DMD active: nothing is homed at start. The slot is assumed, and a turret whose
    position means nothing does not move until it was homed."""
    stage, homed = _Stage(), {"A": False}
    stage.homingLock, stage.isAxisHomed = "the DMD is active.", homed.get
    c = _controller(stage)
    c._currentObjective = c._slotAtStart()              # A reads 0, but that is not the 20x
    assert c._currentObjective == 0 and stage.moves == []
    answer = c.moveToObjective(1)
    assert not answer["accepted"] and answer["reason"] == "turret_not_homed"
    assert "Home turret" in answer["message"] and stage.moves == []
    homed["A"] = True                                   # by the user, once the vat was out
    assert not c._turretUnknown() and c._currentObjective is None   # so the next move moves
    # homed, but between the slots (29000 and 0): the nearest one
    stage.getPosition = lambda: {"A": 20000.0}
    assert c._slotAtStart() == 0 and not c._turretUnknown() and stage.moves == []


def test_a_stage_without_an_a_axis_has_no_turret():
    """miniFRAME: nothing is homed or driven, the objective is changed by hand."""
    def turret(axes, active=True, name="ESP32Stage"):
        c = _controller(None)
        stage = types.SimpleNamespace(axes=axes)
        c._configManager.info.active = active
        c._master = types.SimpleNamespace(positionersManager=_Stages({name: stage}))
        return c._turretStage() is stage

    assert turret(["X", "Y", "Z", "A"])
    assert not turret(["X", "Y", "Z"])
    assert not turret(["X", "Y", "Z", "A"], active=False)
    assert not turret(["X", "Y", "Z", "A"], name="ASIStage")

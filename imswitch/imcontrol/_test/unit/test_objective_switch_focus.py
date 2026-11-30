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


def _controller(stage, zs=(6820.0, 17200.0)):
    c = ObjectiveController.__new__(ObjectiveController)
    c._logger = logging.getLogger("test")
    c._currentObjective = 0
    c._isSlotConfigured = [True, True]
    c._objectiveNames = ["4x", "20x"]
    c._objectivePositions = [29000, 0]
    c._zPositions = list(zs)
    c._positioner = stage
    c._hasMotor = True
    c._lastFocusError = None
    c._configManager = types.SimpleNamespace(moveSpeed=20000)
    c._setupInfo = types.SimpleNamespace(objective=types.SimpleNamespace(xyOffsets=None))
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

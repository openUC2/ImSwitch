"""Switching objectives moves Z by the stored focus difference, safely ordered.

Z moves away from the sample before the turret turns and towards it only
after, so the incoming objective never sweeps in closer to the sample than its
own focus; the Z move is blocking, and a refused one is reported.
(FRAME, 2026-11-30: stored foci 6820 / 17201 µm, i.e. 2.1 mm more than the
8255 µm measured on one slide, so each 4x -> 20x switch missed the focus.)
"""
import logging
import threading
import types

from imswitch.imcontrol.controller.controllers.ObjectiveController import ObjectiveController


class _Stage:
    def __init__(self, home_direction_z=-1, refuse_z=False):
        self.homeParams = {"Z": {"direction": home_direction_z}}
        self.moves = []
        self.refuse_z = refuse_z

    def move(self, value, axis, is_absolute=False, is_blocking=False, speed=None):
        if axis == "Z" and self.refuse_z:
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


def test_towards_the_sample_the_turret_turns_first():
    stage = _Stage(home_direction_z=-1)           # FRAME: homes to -Z, +Z to the slide
    c = _controller(stage)
    c.moveToObjectiveThread(1)                     # 4x -> 20x: +10380 µm, towards the slide
    assert [m[0] for m in stage.moves] == ["A", "Z"]
    assert stage.moves[1] == ("Z", 10380.0, False, True)   # relative and blocking


def test_away_from_the_sample_z_moves_first():
    stage = _Stage(home_direction_z=-1)
    c = _controller(stage)
    c._currentObjective = 1
    c.moveToObjectiveThread(0)                     # 20x -> 4x: -10380 µm, away from it
    assert [m[0] for m in stage.moves] == ["Z", "A"]


def test_a_stage_homing_to_plus_z_has_the_sample_at_minus_z():
    stage = _Stage(home_direction_z=1)
    c = _controller(stage, zs=(-4000.0, -9000.0))
    c.moveToObjectiveThread(1)                     # -5000 µm is towards the sample here
    assert [m[0] for m in stage.moves] == ["A", "Z"]


def test_a_refused_focus_move_is_reported_not_swallowed():
    stage = _Stage(refuse_z=True)
    c = _controller(stage)
    c.moveToObjectiveThread(1)
    assert c._currentObjective == 1                # the turret did switch
    assert "travel limit" in c._lastFocusError


def test_without_z_leveling_only_the_turret_moves():
    stage = _Stage()
    c = _controller(stage)
    c.moveToObjectiveThread(1, skipZ=True)
    assert [m[0] for m in stage.moves] == ["A"]

"""Moves from the stage map (double-click, arrow keys) run at the map's own speed."""
import logging
import types

from imswitch.imcontrol.controller.controllers.StageMapController import (
    StageMapController, StageMapParams, applyStrobeSettings, strobeSettings)


def _controller(**params):
    c = StageMapController.__new__(StageMapController)
    c._logger = logging.getLogger("test")
    c.params = StageMapParams(**params)
    c.moves = []
    c._stage = types.SimpleNamespace(move=lambda *a, **kw: c.moves.append((a, kw)))
    return c


def test_map_moves_default_to_20000():
    c = _controller()
    assert c.gotoStagePosition(100.0, 200.0, isAbsolute=True)
    (_, kw), = c.moves
    assert kw["speed"] == (20000.0, 20000.0) and kw["is_absolute"]


def test_map_move_speed_is_a_setting_and_a_call_can_override_it():
    c = _controller(moveSpeed=5000.0)
    c.gotoStagePosition(1.0, 2.0, False, True)
    c.gotoStagePosition(1.0, 2.0, False, True, speed=40000.0)
    assert [kw["speed"] for _, kw in c.moves] == [(5000.0, 5000.0), (40000.0, 40000.0)]


def test_map_move_speed_survives_a_restart():
    saved = strobeSettings(StageMapParams(moveSpeed=12000.0))
    assert applyStrobeSettings(StageMapParams(), saved).moveSpeed == 12000.0


def test_a_prescan_keeps_its_lens_when_the_turret_refuses():
    """No waiting for a turret that does not move, and nothing to switch back afterwards."""
    c = _controller()
    c._stage = types.SimpleNamespace(getPosition=lambda: {"X": 1, "Y": 2, "Z": 3})
    waited = []
    c._waitForObjective = waited.append
    turret = types.SimpleNamespace(
        getCurrentObjective=lambda: (0, "4x"),
        moveToObjective=lambda slot, skipZ: {"accepted": False, "reason": "turret_not_homed"})
    c._objectiveController = lambda: turret
    assert c._enterPrescanOptics(1) == {"xyz": (1.0, 2.0, 3.0), "slot": None}
    assert waited == []

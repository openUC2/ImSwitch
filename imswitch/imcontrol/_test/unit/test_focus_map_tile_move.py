"""A focus-map tile is reached in one XYZ move: its Z travels during the XY move.

Sent after the XY move, the focus map's Z cost a blocking round trip of ~0.1 s
per tile on the FRAME (20x, 2026-11-28), 15 % of the tile time.
"""
import logging
import types

from imswitch.imcontrol.controller.controllers.ExperimentController import ExperimentController
from imswitch.imcontrol.controller.controllers.experiment_controller.experiment_normal_mode import (
    ExperimentNormalMode)
from imswitch.imcontrol.controller.controllers.experiment_controller.hardware_api import (
    HardwareMixin)


def _mode():
    controller = types.SimpleNamespace(move_stage_xy=lambda **kw: None,
                                       move_stage_xyz=lambda **kw: None,
                                       wait_time=lambda **kw: None,
                                       _focus_map_settle_ms=0)
    mode = ExperimentNormalMode.__new__(ExperimentNormalMode)
    mode.controller = controller
    return mode, controller


def test_a_tile_without_focus_map_is_an_xy_move():
    mode, ctrl = _mode()
    step = mode._move_to_tile_step("Move to point 3", 7, {"x": 1.0, "y": 2.0}, None)
    assert step.main_func is ctrl.move_stage_xy
    assert step.main_params == {"posX": 1.0, "posY": 2.0, "relative": False}


def test_a_focus_map_tile_moves_xyz_at_once_and_still_counts_as_an_xy_move():
    mode, ctrl = _mode()
    step = mode._move_to_tile_step("Move to point 3", 7, {"x": 1.0, "y": 2.0}, 15400.5)
    assert step.main_func is ctrl.move_stage_xyz
    assert step.main_params == {"posX": 1.0, "posY": 2.0, "posZ": 15400.5}
    assert ExperimentController._categorize_step(step.name) == "Move XY"


class _Stage:
    def __init__(self, combined):
        self.combinedAxes = combined
        self.moves = []

    def move(self, **kw):
        self.moves.append((kw["axis"], kw["value"]))


def _hardware(combined):
    h = types.SimpleNamespace(_logger=logging.getLogger("test"), SPEED_X=20000, SPEED_Y=20000,
                              SPEED_Z=10000, ACCELERATION=500000, ACCELERATION_Z=1000000,
                              _experiment_af_offsets={}, mStage=_Stage(combined))
    for name in ("move_stage_xyz", "move_stage_xy", "move_stage_z"):
        setattr(h, name, types.MethodType(getattr(HardwareMixin, name), h))
    return h


def test_one_command_where_the_stage_moves_xyz_together():
    h = _hardware(["XY", "XYZ"])
    h.move_stage_xyz(10.0, 20.0, 15400.0)
    assert h.mStage.moves == [("XYZ", (10.0, 20.0, 15400.0))]


def test_xy_then_z_where_it_cannot():
    h = _hardware(["XY"])
    h.move_stage_xyz(10.0, 20.0, 15400.0)
    assert h.mStage.moves == [("XY", (10.0, 20.0)), ("Z", 15400.0)]

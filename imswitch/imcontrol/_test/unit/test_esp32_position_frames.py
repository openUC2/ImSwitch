"""Displayed stage positions of ESP32StageManager: user frame = device - offset, on uc2rest's
simulated board (no hardware).

Jumps seen on a FRAME: after ImSwitch started, the first push of one axis showed every other
axis at 0 - offset (uc2rest had not heard from them); a new offset left the cache in the old
frame until the next push; blind homing called the user position 0 while the board was at 0.
"""
import pytest

from imswitch.imcontrol._test.unit.simulated_stage import Board, make_stage, wait_for
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError

OFFSETS = {"X": 60000.0, "Y": 40000.0}


def frame_stage(board=None, **props):
    board = board or Board()
    for axis, position in ((0, 0), (1, 63909), (2, 42025), (3, 5000)):
        board.axes[axis].position = position
    return make_stage(board=board, offsets=OFFSETS, **props)


def test_the_first_positions_are_those_of_the_board():
    stage, _ = frame_stage()
    assert stage.position == {"X": 3909, "Y": 2025, "Z": 5000, "A": 0} == stage.getPosition()
    assert stage.getDevicePositionAxis("X") == 63909


def test_a_push_of_one_axis_keeps_the_others():
    stage, board = frame_stage()
    board.put(Z=5100)
    wait_for(lambda: stage.ui.positions)
    assert stage.ui.positions[-1]["ESP32Stage"] == {"X": 3909, "Y": 2025, "Z": 5100, "A": 0}     # X was -60000


def test_an_axis_the_board_never_reported_is_not_shown_as_its_offset():
    board = Board()
    board.nodes[11] = None
    stage, _ = frame_stage(board)
    assert stage.position["X"] == 0 and stage.position["Y"] == 2025


def test_a_new_offset_moves_the_cached_position_and_the_screen():
    stage, board = frame_stage()
    stage.setStageOffsetAxis(knownOffset=63000, axis="X")
    assert stage.position["X"] == 909 and stage.ui.positions[-1]["ESP32Stage"]["X"] == 909
    stage.move(100, "X")                               # relative: device 64009
    assert stage.position["X"] == 1009 and board.moves() == [{"X": 64009}]
    stage.resetStageOffsetAxis("X")
    assert stage.position["X"] == 64009
    stage.setStageOffsetAxis(knownPosition=9, axis="X")
    assert stage.position["X"] == 9 and stage.getStageOffsetAxis("X") == 64000


def test_the_travel_limit_check_after_a_new_offset_uses_one_frame():
    stage, _ = frame_stage(minX=0, maxX=64200, limitXenabled=True)
    stage.setStageOffsetAxis(knownOffset=0, axis="X")   # user = device now
    with pytest.raises(StageLimitError):
        stage.move(400, "X")                        # device 64309 (old frame: 4309, let through)
    stage.move(200, "X")                                # device 64109: inside
    assert stage.position["X"] == 64109

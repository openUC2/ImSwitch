"""Displayed stage positions of ESP32StageManager: user frame = device - offset, against the
real uc2rest Motor and a fake serial link (no hardware).

Jumps seen on a FRAME: after ImSwitch started, the first push of one axis showed every other
axis at 0 - offset (uc2rest had not heard from them); a new offset left the cache in the old
frame until the next push; blind homing called the user position 0 while the board was at 0.
"""
import pytest

from imswitch.imcontrol._test.unit.test_esp32_stage_axes import make_stage
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError

BOARD = {0: 0, 1: 63909, 2: 42025, 3: 5000}         # firmware steps = µm (step size 1)


def _uc2rest_knows_reported_positions() -> bool:
    """The fix of these jumps needs uc2rest's Motor.positionKnown (UC2-REST c3eaabb, branch
    feat/collision-cap-encoder-events). ESP32StageManager falls back to the old behaviour with
    an older uc2rest, e.g. uc2-rest 0.2.0.49 from PyPI that CI installs; these tests then
    describe a fix that is not there. Raise the uc2-rest pin in pyproject.toml once the fix
    is released, and this skip goes away by itself."""
    stage, _, _ = make_stage(["X"])
    return hasattr(stage._motor, "positionKnown")


needs_known_positions = pytest.mark.skipif(
    not _uc2rest_knows_reported_positions(),
    reason="installed uc2rest has no Motor.positionKnown (UC2-REST c3eaabb not released yet)")
OFFSETS = {"X": 60000.0, "Y": 40000.0}


def frame_stage(**props):
    stage, parent, emitted = make_stage(["X", "Y", "Z", "A"], **props)
    parent.positions.update(BOARD)
    stage.stageOffsetPositions.update(OFFSETS)
    stage._position = stage.getPosition()            # as at start-up, with the board answering
    return stage, parent, emitted


def push(parent, stepperid, position):
    parent.motor._callback_motor_status({"steppers": [{"stepperid": stepperid, "position": position,
                                                       "isDone": 1}], "qid": 5})


@needs_known_positions
def test_a_push_of_one_axis_keeps_the_others():
    stage, parent, emitted = frame_stage()
    push(parent, 3, 5100)                             # Z moved
    shown = emitted[-1]["ESP32Stage"]
    assert shown["X"] == 3909 and shown["Y"] == 2025 and shown["Z"] == 5100   # X was -60000


@needs_known_positions
def test_an_axis_the_board_never_reported_is_not_shown_as_zero():
    stage, parent, emitted = make_stage(["X", "Y", "Z", "A"])   # the board did not answer the read
    stage.stageOffsetPositions.update(OFFSETS)
    stage._position.update({"X": 3909.0, "Y": 2025.0})        # last known
    push(parent, 3, 5100)
    shown = emitted[-1]["ESP32Stage"]
    assert (shown["X"], shown["Y"], shown["Z"]) == (3909, 2025, 5100)


def test_a_new_offset_moves_the_cached_position_and_the_screen():
    stage, parent, emitted = frame_stage()
    stage.setStageOffsetAxis(knownOffset=63000, axis="X")
    assert stage.position["X"] == 909 and emitted[-1]["ESP32Stage"]["X"] == 909
    n = len([p for p in parent.sent if "motor" in p])
    stage.move(100, "X")                               # relative: device 64009
    assert stage.position["X"] == 1009
    sent = [p for p in parent.sent if "motor" in p][n:]
    assert sent[-1]["motor"]["steppers"][0]["position"] == 100
    stage.resetStageOffsetAxis("X")
    assert stage.position["X"] == 64009


def test_the_travel_limit_check_after_a_new_offset_uses_one_frame():
    stage, _, _ = frame_stage(minX=0, maxX=64200, limitXenabled=True)
    stage.setStageOffsetAxis(knownOffset=0, axis="X")   # user = device now
    with pytest.raises(StageLimitError):
        stage.move(400, "X")                        # device 64309 (old frame: 4309, let through)
    stage.move(200, "X")                                # device 64109: inside
    assert stage.position["X"] == 64109


@needs_known_positions
def test_blind_homing_puts_the_user_position_one_offset_below_zero():
    stage, parent, emitted = frame_stage(homeStepsX=-1000, homeEndposReleaseX=0)
    stage.doHome("X")
    assert stage.position["X"] == -60000               # device 0
    push(parent, 2, 42000)                              # the next push of Y keeps X there
    assert emitted[-1]["ESP32Stage"]["X"] == -60000


def test_an_axis_given_the_position_of_another_is_read_again():
    """FRAME, 2026-12-17: 5 of 170 replies had the turret's steps as X or Y."""
    stage, _, _ = frame_stage()
    right = stage._motor.get_position

    def board(*a, **kw):
        out = right(*a, **kw)
        if board.wrong:
            board.wrong -= 1
            out[2] = out[1]
        return out
    board.wrong = 1
    stage._motor.get_position = board
    assert stage.getPosition() == {"X": 3909, "Y": 2025, "Z": 5000, "A": 0}
    board.wrong = 99                                    # it stays so: then it is true
    assert stage.getPosition()["Y"] == 63909 - 40000

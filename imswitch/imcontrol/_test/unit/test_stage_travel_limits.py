"""
Travel limits (no-go area) of ESP32StageManager in the device frame, jogs that end there and
the FRAME-calibration travel probe, on uc2rest's simulated board (no hardware).
"""
from types import SimpleNamespace

import pytest

from imswitch.imcontrol.controller.controllers import frame_calibration_tools as fct
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError
from imswitch.imcontrol._test.unit.simulated_stage import Board, make_stage, wait_for

LIMITS = dict(minX=0, maxX=10000, limitXenabled=True)


def test_absolute_move_is_checked_in_the_device_frame():
    stage, board = make_stage(offsets={"X": 3000}, **LIMITS)        # user 0 = device 3000
    stage.move(6000, "X", is_absolute=True)          # device 9000: inside
    assert stage.position["X"] == 6000
    with pytest.raises(StageLimitError, match="X 8000 µm is past the end of its travel at 7000 µm"):
        stage.move(8000, "X", is_absolute=True)      # device 11000: user-frame check would pass
    assert board.moves() == [{"X": 9000}]            # nothing sent
    assert (stage.ui.refused[-1]["reason"], stage.ui.refused[-1]["axis"]) == ("travelLimit", "X")
    with pytest.raises(StageLimitError):
        stage.move(-3500, "X", is_absolute=True)     # device -500
    stage.move(-3000, "X", is_absolute=True)         # device 0: on the limit is allowed


def test_relative_and_combined_moves_are_refused():
    stage, _ = make_stage(**LIMITS, minY=0, maxY=5000, limitYenabled=True)
    stage.move(9000, "X")
    with pytest.raises(StageLimitError):
        stage.move(2000, "X")                        # 11000
    with pytest.raises(StageLimitError):
        stage.move((100, 6000), "XY", is_absolute=True)
    assert stage.position["X"] == 9000


def test_a_relative_move_is_checked_from_where_the_axis_really_is():
    stage, board = make_stage(**LIMITS)
    board.put(X=9500)
    with pytest.raises(StageLimitError):
        stage.move(1000, "X")


def test_disabled_limits_do_not_refuse():
    stage, _ = make_stage(minX=0, maxX=10000)
    stage.move(50000, "X", is_absolute=True)
    assert stage.position["X"] == 50000


def test_jog_becomes_an_absolute_move_to_the_limit_and_stops():
    stage, board = make_stage(offsets={"X": 2000}, **LIMITS)
    stage.move(1000, "X", is_absolute=True)          # device 3000
    stage.moveForever(speed=(0, 5000, 0, 0))
    assert board.moves()[-1] == {"X": 10000} and not board.jogs()
    stage.moveForever(speed=(0, 0, 0, 0), is_stop=True)
    assert "X" in board.stops()[-1] and not board.axes[1].motion

    stage.moveForever(speed=(0, -5000, 0, 0))        # towards min: device 0
    assert board.moves()[-1] == {"X": 0}
    board.put(X=0)                                   # on the min limit
    wait_for(lambda: stage.position["X"] == -2000)
    n = len(board.moves())
    stage.moveForeverByAxis(speed=-5000, axis="X")
    assert len(board.moves()) == n and "Jog refused" in stage.ui.refused[-1]["message"]


def test_a_move_that_follows_a_jog_to_the_limit_counts_from_where_it_is():
    """The jog was sent as a move to the limit, but nobody means to get there."""
    stage, board = make_stage(**LIMITS)
    stage.moveForeverByAxis(speed=1000, axis="X")
    stage.move(100, "X")
    assert board.at("X") < 1000


def test_unlimited_axis_still_jogs_forever():
    stage, board = make_stage(**LIMITS)
    stage.moveForeverByAxis(speed=3000, axis="Y")
    assert board.jogs() == [{"Y": 3000}]


def test_an_open_side_of_a_limited_axis_can_be_stopped():
    """It was sent as an endless jog, but its stop was swallowed."""
    stage, board = make_stage(minX=0, limitXenabled=True)
    stage.moveForeverByAxis(speed=5000, axis="X")
    assert board.jogs() == [{"X": 5000}]
    stage.moveForeverByAxis(speed=0, axis="X")
    assert board.stops() == ["X"]


def test_nothing_moves_at_start():
    _, board = make_stage(**LIMITS)
    assert not board.moves() and not board.jogs() and not board.sent("home")


def test_probe_reports_where_the_end_switch_stopped_the_axis():
    stage, board = make_stage(board=Board(homed=True), homeDirectionX=-1, **LIMITS)     # the old limits may be wrong
    board.axes[1].switches[1] = 120000
    assert stage.probeTravelEnd("X", 200000, backoffUm=500) == (0, 120000)
    assert board.moves() == [{"X": 200000}, {"X": 119500}] and board.at("X") == 119500

    board.axes[1].switches[1] = 1000000              # ran the full distance: no switch
    board.put(X=0)
    assert stage.probeTravelEnd("X", 200000) == (0, None)

    stage._setHardLimits("X", False)
    with pytest.raises(RuntimeError, match="hard limits"):
        stage.probeTravelEnd("X", 200000)


def test_the_probe_goes_away_from_the_home_switch_of_an_axis_that_is_turned_round():
    stage, board = make_stage(board=Board(homed=True), homeDirectionX=-1, stepsizeX=-0.5)
    board.axes[1].switches[1] = 120000
    assert stage.probeTravelEnd("X", 100000, backoffUm=500) == (0, -60000)


def test_travel_limits_from_a_probe():
    assert fct.travel_limits(0, 120000, 500) == (0, 119500)
    assert fct.travel_limits(1000, -80000, 500) == (-79500, 1000)   # home at +, far end at -
    assert fct.travel_limits(0, None, 500) == (None, None)
    assert fct.travel_limits(0, 300, 500) == (None, None)           # switch still pressed


def test_frame_calibration_travel_step_stores_device_frame_limits():
    from imswitch.imcontrol.controller.controllers.FrameCalibrationController import (
        DEFAULT_SETTINGS, FrameCalibrationController)
    stage, _ = make_stage(minZ=-100, maxZ=5000, limitZenabled=True)
    ends = {"X": (0, 120000), "Y": (0, None)}       # Y: no end switch found
    stage.probeTravelEnd = lambda ax, maxUm, backoffUm: ends[ax]
    props, warnings, saved = {}, [], []
    fake = SimpleNamespace(
        _stageManager=lambda: stage, _checkAbort=lambda: None, _warn=warnings.append,
        _saveSetup=lambda: saved.append(True), _ctx={},
        _setupInfo=SimpleNamespace(
            positioners={stage.name: SimpleNamespace(managerProperties=props)}))
    detail = FrameCalibrationController._step_travel(fake, dict(DEFAULT_SETTINGS))
    assert props == {"minX": 0, "maxX": 119500, "limitXenabled": True}
    assert stage.limitEnabled["X"] and stage.maxPos["X"] == 119500 and not stage.limitEnabled["Y"]
    assert saved and len(warnings) == 1 and "Y" in warnings[0]
    assert "X 0 .. 119500" in detail and "Z from the config: -100 .. 5000" in detail
    with pytest.raises(StageLimitError):
        stage.move(119600, "X", is_absolute=True)


def test_limits_reported_in_the_user_frame():
    import types
    from imswitch.imcontrol.model.managers.positioners.PositionerManager import INF, PositionerManager
    p = types.SimpleNamespace(minPos={"X": 0.0, "Z": -INF}, maxPos={"X": 90000.0, "Z": INF},
                              limitEnabled={"X": True, "Z": False}, stageOffsetPositions={"X": 1000})
    limits = PositionerManager.getTravelLimitsUser(p)
    assert limits["X"] == {"min": -1000.0, "max": 89000.0, "enabled": True}
    assert limits["Z"] == {"min": None, "max": None, "enabled": False}


def test_the_transport_position_is_kept_in_motor_positions():
    # "Save current" stored stage µm, while the move there and the frame homing drive motor
    # positions, so the stage went one stage offset away (2026-12-01: 0.7 mm in X and 1.2 mm in
    # Y on a FRAME). It is kept in motor positions now, like the loading position.
    stage, board = make_stage(offsets={"X": -725.0, "Y": 1156.0})
    board.put(X=275, Y=3156)
    here = stage.getPosition()
    assert (here["X"], here["Y"]) == pytest.approx((1000, 2000))  # stage µm
    saved = stage.setTransportPositions(None)
    assert (saved["X"], saved["Y"]) == pytest.approx((275, 3156))
    board.put(X=0, Y=0)
    stage.moveToTransportPosition(override_endstop_z=False)
    assert (board.at("X"), board.at("Y")) == (275, 3156)
    # typed values are motor positions too
    assert stage.setTransportPositions({"X": 500.0})["X"] == 500.0


def test_the_smallest_step_of_every_motor_is_known():
    from imswitch.imcontrol.controller.controllers.PositionerController import PositionerController
    stage, _ = make_stage(stepsizeX=-0.3125, stepsizeZ=0.05)
    other = SimpleNamespace(axes=["X"])                 # says nothing about its steps
    devices = {"stage": stage, "other": other}
    controller = SimpleNamespace(_master=SimpleNamespace(positionersManager=SimpleNamespace(
        execOnAll=lambda f: {name: f(p) for name, p in devices.items()})))
    steps = PositionerController.getPositionerMotorSteps(controller)
    assert steps["stage"]["X"] == 0.3125 and steps["stage"]["Z"] == 0.05
    assert steps["other"] == {}


def test_a_move_that_failed_is_sent_only_once():
    """The second try left out ``is_absolute``: it would have gone the absolute target as a distance."""
    from imswitch.imcontrol.controller.controllers.PositionerController import PositionerController
    sent = []

    class Stage:
        name = "stage"

        def move(self, **command):
            sent.append(command)
            raise RuntimeError("the board does not answer")

    class Stages(dict):
        def getAllDeviceNames(self):
            return list(self)

    controller = PositionerController.__new__(PositionerController)
    controller._master = SimpleNamespace(positionersManager=Stages(stage=Stage()))
    with pytest.raises(RuntimeError):
        controller.movePositioner("stage", "Z", 9746, isAbsolute=True)
    assert [(c["value"], c["is_absolute"]) for c in sent] == [(9746, True)]

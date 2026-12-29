"""
ESP32StageManager on uc2rest's simulated board (no hardware): axis letters and stepperids, moves,
jogs and stops, homing, and the positions it shows.
"""
import threading

import pytest

from imswitch.imcontrol._test.unit.simulated_stage import Board, make_stage, wait_for
from imswitch.imcontrol.model.managers.positioners.PositionerManager import (PositionerManager,
                                                                             StageLimitError)


# ------------------------------------------------------------------------------ axes and motors

def test_legacy_xyza_stage_keeps_its_ids():
    stage, board = make_stage(stepsizeX=0.5)
    assert stage.move(100, "X") == "reached"
    assert board.moves() == [{"X": 200}] and stage.position["X"] == 100
    stage.move((10, 20), "XY")
    assert board.moves()[-1] == {"X": 220, "Y": 20}


def test_dual_axis_z_moves_jogs_and_stops_both_motors():
    stage, board = make_stage(["X", "Y", "Z"], isDualaxis=True)
    stage.move(50, "Z")
    assert board.moves() == [{"Z": 50, "A": 50}]
    stage.moveForeverByAxis(speed=1000, axis="Z")
    assert board.jogs() == [{"Z": 1000, "A": 1000}]
    stage.forceStop("Z")
    assert board.stops() == ["ZA"] and board.at("Z") == board.at("A")
    stage.moveToTransportPosition()         # A is not sent to a place of its own
    assert board.moves()[-1] == {"X": 65000, "Y": 40000, "Z": 0, "A": 0}


def test_corexy_turns_both_belts():
    stage, board = make_stage(["X", "Y"], isCoreXY=True, offsets={"X": 500})
    stage.move((1000, 200), "XY", is_absolute=True)
    assert board.moves() == [{"X": 1202, "Y": 919}]
    assert stage.position == pytest.approx({"X": 1000, "Y": 200}, abs=1)
    stage.move(100, "Y")                    # X stays, though both motors turn
    assert stage.position == pytest.approx({"X": 1000, "Y": 300}, abs=1)
    stage.moveForeverByAxis(speed=1000, axis="Y")
    assert board.jogs() == [{"X": 707, "Y": -707}]
    stage.forceStop("Y")
    assert board.stops() == ["XY"]


def test_satellite_stage_shares_the_board():
    board = Board(axes=range(8))
    main, _ = make_stage(["X", "Y", "Z", "A"], board=board)
    sat, _ = make_stage(["B", "C", "D", "E"], name="Satellite", board=board, stepsizeC=0.5, homeBenabled=True, homeSpeedB=4000)
    sat.move(10, "C")
    assert board.moves() == [{"C": 20}]
    board.put(C=40)
    wait_for(lambda: sat.ui.positions and sat.ui.positions[-1]["Satellite"]["C"] == 20)
    assert set(main.ui.positions[-1]) == {"ESP32Stage"}

    sat.doHome("B")
    assert board.sent("home")[0][0]["stepperid"] == 4 and board.sent("home")[0][0]["speed"] == 4000
    sat.stopAll()
    assert board.stops() == ["BCDE"]
    assert list(sat.getMotorSettings()["axes"]) == ["B", "C", "D", "E"]
    assert sat.getMotorSettingsForAxis("C")["stepperId"] == 5


def test_custom_letters_need_an_id():
    with pytest.raises(ValueError):
        make_stage(["Q"])
    stage, board = make_stage(["Q"], board=Board(axes=range(10)), axisIds={"Q": 8})
    stage.move(5, "Q")
    assert board.sent()[-1][0]["stepperid"] == 8


def test_a_setting_the_board_refuses_does_not_cost_the_stage():
    board = Board()
    board.answers["/tmc_act"] = lambda request: {"ok": 0, "error": "unreachable", "message": "node 11 does not answer"}
    stage, _ = make_stage(board=board, mstepsX=16, joystickInvertedX=True, speedMultiplierY=3)
    assert board.sent("joystickdir") and board.sent("speedmult")
    stage.move(100, "X")
    assert stage.getTMCSettingsForAxis("X")["settings"]["msteps"] == 16
    assert not stage.setTMCSettingsForAxis("X", {"msteps": 32})["success"]
    assert stage.getTMCSettingsForAxis("X")["settings"]["msteps"] == 16


# --------------------------------------------------------------------------------------- moves

def test_a_relative_move_counts_from_the_goal_of_the_one_under_way():
    stage, board = make_stage()
    stage.move(1000, "Z", is_blocking=False, speed=5000)
    stage.move(1000, "Z")
    assert board.moves() == [{"Z": 1000}, {"Z": 2000}] and stage.position["Z"] == 2000


def test_after_a_stop_a_relative_move_counts_from_where_the_axis_stands():
    stage, board = make_stage()
    stage.move(100000, "Z", is_blocking=False, speed=1000)
    stage.stopAll()
    here = board.at("Z")
    stage.move(500, "Z")
    assert here < 1000 and board.at("Z") == here + 500


def test_after_the_gamepad_a_relative_move_counts_from_where_the_axis_stands():
    stage, board = make_stage()
    stage.move(1000, "Z")
    board.put(Z=3000)
    stage.move(100, "Z")
    assert board.at("Z") == 3100 and stage.position["Z"] == 3100


def test_a_move_says_how_it_ended():
    stage, board = make_stage()
    board.axes[1].switches[1] = 4000
    assert stage.move(9000, "X", is_absolute=True) == "limit" and stage.position["X"] == 4000
    threading.Timer(0.1, stage.stopAll).start()
    assert stage.move(90000, "Y", speed=1000) == "stopped" and 0 < stage.position["Y"] < 1000
    assert stage.move(50, "Z", is_blocking=False) is None
    assert stage.move(0, "Z") == "reached"
    with pytest.raises(TimeoutError):
        stage.move(90000, "Y", speed=1000, timeout=0.05)


def test_what_the_board_refuses_is_told():
    stage, board = make_stage()
    board.axes[1].switches[1] = 4000
    stage.move(9000, "X", is_absolute=True)
    with pytest.raises(StageLimitError) as refused:
        stage.move(100, "X")
    assert refused.value.reason == "limit" and stage.ui.refused[-1]["axis"] == "X"
    stage.move(-100, "X")                   # away from the switch
    board.estop = True
    with pytest.raises(StageLimitError, match="emergency stop"):
        stage.move(100, "Y")
    assert stage.ui.refused[-1]["reason"] == "estop" and stage.position["Y"] == 0


def test_an_axis_the_board_knows_nothing_of():
    """The motor board of Y is off. Its position is not 0, it is not known."""
    board = Board()
    board.nodes[12] = None
    stage, _ = make_stage(board=board)
    with pytest.raises(StageLimitError, match="Y does not say") as refused:
        stage.move(100, "Y")
    assert refused.value.reason == "unreachable"
    with pytest.raises(StageLimitError, match="Y does not say"):
        stage.setStageOffsetAxis(knownPosition=0, axis="Y")
    stage.move(100, "X")
    assert board.moves() == [{"X": 100}] and stage.isAxisHomed("Y") is None


def test_a_board_that_does_not_answer():
    stage, board = make_stage()
    stage.move(1000, "X")
    board.silent = True
    with pytest.raises(StageLimitError, match="does not say") as refused:
        stage.move(100, "X")
    assert refused.value.reason == "unreachable"
    assert stage.getPosition()["X"] == 1000             # the last known
    with pytest.raises(StageLimitError, match="knows whether X moves"):
        stage.move(0, "X", is_absolute=True)
    with pytest.raises(StageLimitError, match="Stop of X was not confirmed"):
        stage.forceStop("X")
    board.silent = False
    assert stage.move(100, "X") == "reached" and board.at("X") == 1100


# ------------------------------------------------------------------------------ jogs and stops

def test_releasing_one_jog_leaves_the_other_axes_alone():
    """The web app sends the speeds of all four axes, 0 for those that are not meant."""
    stage, board = make_stage()
    stage.move(50000, "Z", is_blocking=False, speed=1000)
    stage.moveForever(speed=(0, 3000, 0, 0))
    stage.moveForever(speed=(0, 3000, -2000, 0))
    stage.moveForever(speed=(0, 0, -2000, 0))
    assert board.jogs() == [{"X": 3000}, {"X": 3000}, {"Y": -2000}, {"Y": -2000}] and board.stops() == ["X"]
    stage.moveForever(speed=(0, 0, 0, 0))
    assert board.stops() == ["X", "Y"] and board.axes[3].motion
    stage.moveForever(speed=(0, 0, 0, 0), is_stop=True)         # that means all of them
    assert not any(axis.motion for axis in board.axes.values())


def test_a_jog_that_another_motion_took_over_is_not_ended_by_its_release():
    stage, board = make_stage()
    stage.moveForeverByAxis(speed=3000, axis="X")
    stage.move(50000, "X", is_absolute=True, is_blocking=False, speed=1000)
    stage.moveForeverByAxis(speed=0, axis="X")
    assert not board.stops() and board.axes[1].motion


@pytest.mark.parametrize("act", [lambda stage: stage.move(5000, "X"), lambda stage: stage.move(5000, "X", is_blocking=False),
                                 lambda stage: stage._homeAxis("X"), lambda stage: stage.start_stage_scanning(nx=2, ny=1)])
def test_a_stop_calls_off_what_is_not_sent_yet(act):
    stage, board = make_stage(homeXenabled=True)
    before, send = len(board.requests), stage._send

    def stopped_first(*args, **kwargs):
        stage.stopAll()
        return send(*args, **kwargs)
    stage._send = stopped_first
    with pytest.raises(StageLimitError, match="stopped before") as refused:
        act(stage)
    assert refused.value.reason == "stopped" and not stage.ui.refused       # no message: it was meant
    assert not [r for r in list(board.requests)[before:] if r["task"] != "/motor_get" and "isStop" not in str(r)]


def test_stops_from_another_thread_always_end_the_move():
    stage, board = make_stage()
    ask, stops = stage.guardAsk, []

    def pressed_soon():
        asked = ask()
        stops.append(threading.Timer(len(stops) * 0.001, stage.stopAll))
        stops[-1].start()
        return asked
    stage.guardAsk = pressed_soon
    for _ in range(30):
        try:
            assert stage.move(3000, "X", speed=1000) == "stopped"
        except StageLimitError as e:
            assert e.reason == "stopped"
        stops[-1].join()
        assert not board.axes[1].motion


# ----------------------------------------------------------------------------------- positions

def test_positions_are_shown_while_an_axis_moves():
    stage, board = make_stage()
    stage.move(9000, "X", speed=10000)
    wait_for(lambda: stage.ui.positions[-1]["ESP32Stage"]["X"] == 9000)
    shown = [positions["ESP32Stage"]["X"] for positions in stage.ui.positions]
    assert len(shown) >= 4 and shown == sorted(shown)


# -------------------------------------------------------------------------------------- homing

HOMING = {f"home{axis}enabled": 1 for axis in "XYZA"}


def test_no_axis_is_homed_while_homing_is_locked(monkeypatch):
    """SLM/DMD active: not at start, whatever the setup says, and not on request."""
    monkeypatch.setattr(PositionerManager, "homingLock", "a vat is in the way.")
    stage, board = make_stage(homeOnStartZ=1, homeOnStartA=1, frameHomeOnStart=1, **HOMING)
    assert not board.sent("home") and not stage.isFrameHomingActive()
    for home in (lambda: stage.doHome("Z"), stage.home_a, stage.frameHomingProcedure,
                 stage.zStageSyncProcedure):
        with pytest.raises(StageLimitError, match="a vat is in the way") as refused:
            home()
        assert refused.value.reason == "homingLocked"
    assert not board.sent("home") and not stage.isFrameHomingActive()
    monkeypatch.setattr(PositionerManager, "homingLock", "")
    stage.doHome("Z")
    assert len(board.sent("home")) == 1


def test_at_start_z_is_homed_before_the_others():
    """X and Y run to their switches with the lens back, and not at all when that failed."""
    at_start = {"homeOnStartX": 1, "homeOnStartZ": 1}
    stage, board = make_stage(**at_start, **HOMING)
    assert [stage.isAxisHomed(axis) for axis in "ZX"] == [True, True]
    assert [home["stepperid"] for request in board.sent("home") for home in request] == [3, 1]
    stage, board = make_stage(homeTimeoutZ=100, homeSpeedZ=1000, **at_start, **HOMING)
    assert [home["stepperid"] for request in board.sent("home") for home in request] == [3]


def test_homing_says_how_it_ended():
    stage, board = make_stage(homeEndposReleaseY=300, homeDirectionY=-1, homeTimeoutX=100, homeSpeedX=1000, **HOMING)
    homed = []
    stage.register_homing_callback(lambda: homed.append(True))
    assert stage.home_x(isBlocking=True) == "timeout" and not stage.isAxisHomed("X")
    assert stage.home_y(isBlocking=True) == "reached" and stage.isAxisHomed("Y")
    wait_for(lambda: homed)
    assert homed == [True] and board.sent("home")[-1][0]["endoffset"] == 300
    assert stage.doHome("X") is None and stage.doHome("Q") is None


def test_homing_has_the_time_for_the_whole_travel_range():
    stage, board = make_stage(minX=0, maxX=126466.9, stepsizeX=0.3125, homeSpeedX=20000, homeTimeoutX=20000,
                              homeTimeoutY=20000, **HOMING)
    assert [stage.home_x(isBlocking=True), stage.home_y(isBlocking=True)] == ["reached", "reached"]
    x, y = (request[0]["timeout"] / 1000 for request in board.sent("home"))
    assert x > 1.15 * 126466.9 / 0.3125 / 20000 and y == 20      # the travel range of Y is not known here


def test_a_release_that_points_into_the_switch_is_left_out():
    """Setups of FRAMEs have homeEndposReleaseZ -10000 with a switch on the minus side. The old
    firmware ignored it, the new one refuses it."""
    stage, board = make_stage(homeEndposReleaseZ=-10000, homeDirectionZ=-1, **HOMING)
    assert stage.home_z(isBlocking=True) == "reached" and board.sent("home")[-1][0]["endoffset"] == 0


def test_blind_homing_calls_the_stop_zero():
    stage, board = make_stage(board=Board(role="motor"), offsets={"X": 60000}, homeStepsX=-8000, homeEndposReleaseX=100)
    board.put(X=5000)
    stage.doHome("X")
    assert board.moves() == [{"X": -3000}, {"X": -2900}] and board.at("X") == 0
    assert stage.position["X"] == -60000


def test_a_blind_homing_that_is_stopped_sets_no_zero():
    """It drives into the mechanical stop. Stopped on the way, that is not where X is 0."""
    stage, board = make_stage(board=Board(role="motor"), homeStepsX=-8000, homeSpeedX=1000)
    threading.Timer(0.1, stage.stopAll).start()
    with pytest.raises(StageLimitError, match="Homing X ended with 'stopped'"):
        stage.doHome("X")
    assert not board.sent("setpos") and board.at("X") < 0


def frame_homing(stage):
    stage.frameHomingProcedure(is_blocking=True)
    return stage.getFrameHomingState()


def test_frame_homing():
    stage, board = make_stage(board=Board(homed=True), transportPositionX=65000, transportPositionY=40000, **HOMING)
    board.put(X=2000, Y=3000, Z=7000)
    assert frame_homing(stage)["phase"] == "done"
    assert [steppers[0]["stepperid"] for steppers in board.sent("home")] == [3, 1, 2]
    assert board.moves() == [{"Z": 3000}, {"X": 1000}, {"Y": 1000}, {"X": 65000, "Y": 40000}, {"Z": 7000}]
    assert set(stage.ui.homing) >= {"homing_z", "lifting_z", "homing_x", "homing_y", "restoring_z", "done"}


def test_frame_homing_does_not_go_back_to_a_height_it_did_not_know():
    """Z counts from 0 again after its motor board started, wherever the lens is."""
    stage, board = make_stage(**HOMING)
    board.put(Z=9000)
    assert frame_homing(stage)["phase"] == "done"
    assert board.at("Z") == 3000


def test_frame_homing_ends_at_a_homing_that_fails():
    """X and Y crossed the sample although Z had not found its switch."""
    stage, board = make_stage(homeTimeoutZ=100, **{**HOMING, "homeSpeedZ": 1000})
    state = frame_homing(stage)
    assert state["phase"] == "error" and "Homing Z ended with 'timeout'" in state["message"] and not state["active"]
    assert not board.moves() and len(board.sent("home")) == 1

    stage, board = make_stage(**{**HOMING, "homeZenabled": 0})
    assert frame_homing(stage)["phase"] == "error" and not board.moves()


@pytest.mark.parametrize("stop", ["cancelFrameHoming", "stopAll"])
def test_frame_homing_can_be_cancelled(stop):
    stage, board = make_stage(**{**HOMING, "homeSpeedZ": 10000})
    stage.frameHomingProcedure()
    wait_for(lambda: board.axes[3].motion)
    getattr(stage, stop)()
    stage._frameHomingThread.join(3)
    state = stage.getFrameHomingState()
    assert state["phase"] == "cancelled" and state["cancelled"] and not state["active"]
    assert not board.moves() and not board.axes[3].motion


def test_z_sync():
    stage, board = make_stage(board=Board(homed=True), zSyncSteps=4000, **HOMING)
    board.put(Z=1000)
    stage.zStageSyncProcedure()
    stage._zSyncThread.join(3)
    assert stage.getZStageSyncState()["phase"] == "done"
    assert board.moves() == [{"Z": -3000}, {"Z": -1000}, {"Z": 1000}] and len(board.sent("home")) == 1
    switches = [steppers[0]["enabled"] for steppers in board.sent("hardlimits") if steppers[0]["stepperid"] == 3]
    assert switches == [1, 0, 1] and stage.hardLimitsEnabled["Z"]


def test_z_sync_that_is_cancelled_leaves_the_end_switches_on():
    stage, board = make_stage(**{**HOMING, "homeSpeedZ": 1000})
    stage.zStageSyncProcedure()
    wait_for(lambda: board.axes[3].motion)
    stage.cancelZStageSync()
    stage._zSyncThread.join(3)
    assert stage.getZStageSyncState()["phase"] == "cancelled" and board.axes[3].guarded
    assert not board.sent("home")


# --------------------------------------------------------------------------------- stage scans

def test_a_stage_scan():
    stage, board = make_stage(offsets={"X": 500}, limitXenabled=True, minX=0, maxX=5000)
    stage.move((1000, 2000), "XY", is_absolute=True)
    scan = {"xstep": 100, "nx": 3, "ystep": 50, "ny": 2, "tsettle": 0, "tExposure": 0, "speed": 1e9}
    running = stage.start_stage_scanning(**scan)      # from here
    assert running.wait() == "reached" and running.result["frames"] == 6
    assert (stage.getPosition()["X"], stage.getPosition()["Y"]) == (1000, 2050)
    sent = [r["stagescan"] for r in board.requests if "stagescan" in r][-1]
    assert (sent["xStart"], sent["yStart"], "zStart" in sent) == (1500, 2000, False)
    # the places of move(), 0 is one of them
    assert stage.start_stage_scanning(xstart=0, ystart=0, **scan).wait() == "reached"
    assert (stage.getPosition()["X"], stage.getPosition()["Y"]) == (0, 50)
    with pytest.raises(StageLimitError, match="X 4600 µm is past the end of its travel at 4500 µm"):
        stage.start_stage_scanning(xstart=4400, ystart=0, **scan)       # its last column


def test_a_scan_tells_of_every_picture():
    stage, board = make_stage()
    first, second = [], []
    scan = {"xstep": 100, "nx": 3, "ystep": 50, "ny": 2, "tsettle": 5, "tExposure": 5, "speed": 1e9}
    running = stage.start_stage_scanning(on_frame=first.append, **scan)
    with pytest.raises(StageLimitError):        # busy, and the first one goes on hearing of its pictures
        stage.start_stage_scanning(on_frame=second.append, **scan)
    assert running.wait() == "reached" and running.result["frames"] == 6
    wait_for(lambda: len(first) == 6)
    assert second == []
    stage.start_stage_scanning(on_frame=second.append, **scan)
    wait_for(lambda: len(second) == 6)
    assert first == second == [0, 1, 2, 3, 4, 5]


def test_a_scan_makes_whole_motor_steps():
    stage, board = make_stage(stepsizeX=0.3125, limitXenabled=True, minX=0, maxX=9900)
    assert stage.scanStep("X", 100.1) == 100 and stage.scanStep("X", -100.3) == -100.3125
    # its last column is the one the stage gets to: 99 steps of 100.1 µm would be outside
    assert stage.start_stage_scanning(xstep=100.1, nx=100, ny=1, tsettle=0, tExposure=0, speed=1e9).wait() == "reached"
    assert stage.getPosition()["X"] == 9900


def test_while_a_scan_runs_nothing_else_moves_and_a_stop_ends_it():
    stage, board = make_stage()
    scan = {"xstep": 100, "nx": 50, "ystep": 50, "ny": 50, "tsettle": 5, "tExposure": 5}
    for stop in (stage.stop_stage_scanning, stage.stopAll):
        running = stage.start_stage_scanning(**scan)
        for other in (lambda: stage.move(100, "Z"), lambda: stage.start_stage_scanning(**scan)):
            with pytest.raises(StageLimitError) as refused:
                other()
            assert refused.value.reason == "busy"
        stop()
        assert running.wait(3) == "stopped"
        stage.move(100, "Z")


def test_a_scan_the_motors_of_this_stage_cannot_do():
    for props in ({"isCoreXY": True}, {"axisOrder": [0, 2, 1, 3]}):
        stage, _ = make_stage(["X", "Y", "Z"], **props)
        with pytest.raises(ValueError, match="scans with the motors"):
            stage.start_stage_scanning(nx=2, ny=2)
    stage, _ = make_stage(["X", "Y", "Z"], isDualaxis=True)
    stage.start_stage_scanning(nx=2, ny=2, tsettle=0, tExposure=0).wait()
    with pytest.raises(ValueError):         # it would drive one of the two Z motors
        stage.start_stage_scanning(nx=2, ny=2, nz=2, zstep=1)

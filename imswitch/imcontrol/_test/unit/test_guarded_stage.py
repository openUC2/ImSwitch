"""The stage and its limits (positioners/GuardedStage.py), on uc2rest's simulated board (no hardware).
The rules themselves are tested in test_stage_limits.py.

The stand in these tests is a FRAME: +Z leads towards the sample, slot 0 a 4x/0.10 with 17.3 mm
of working distance in focus at Z 4156, slot 1 a 20x/0.75 with 1 mm in focus at Z 7166.
"""
import threading
import time

import pytest
from uc2rest import NoAnswer

from imswitch.imcontrol._test.unit.simulated_stage import AT_ONCE, Board, make_stage, wait_for
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError
from imswitch.imcontrol.model.SetupInfo import ObjectiveInfo
from imswitch.imcontrol.model.stage_limits import Above, FocusPoint, Objective, Window

F4, F20 = 4156.0, 7166.0
TURRET = (29000, 0)
WINDOW = Window([(-74000, -32500, 74000, 32500)], 2800.0)


def lenses():
    return [Objective(0, "4x", 4, 0.10, turretA=TURRET[0], focusZ=F4, workingDistanceMm=17.3, noseDiameterMm=16),
            Objective(1, "20x", 20, 0.75, turretA=TURRET[1], focusZ=F20, workingDistanceMm=1.0, noseDiameterMm=22)]


def protected(slot=1, z=0, turret=True, holder=None, protect=True, offsets=None, **props):
    """(stage, board): a stage that was homed, its lens at ``z``, with the protection on. Without a
    ``turret`` the lens was put in by hand."""
    board = Board(homed=True)
    board.axes[3].position = z
    board.axes[0].position = TURRET[slot] if turret else 0
    stage, _ = make_stage(board=board, offsets=offsets,
                          **{"zTowardSample": "positive", "homeDirectionZ": -1, "homeZenabled": True, **props})
    stage.objectives, stage.inBeam = ObjectiveInfo(slots=lenses(), protect=protect), None if turret else slot
    stage.holder = holder or Above()
    return stage, board


def in_the_holder(z=F20, **props):
    """A 20x in the window of a holder, without a turret."""
    return protected(z=z, holder=WINDOW, turret=False, **props)


def between_check_and_start(stage, act):
    """``act()`` comes in from another thread when the next motion was checked and is not sent yet.
    Returns the thread."""
    send, thread = stage._send, threading.Thread(target=act)

    def meanwhile(*args, **kwargs):
        stage._send = send
        thread.start()
        thread.join(0.2)        # it may have to wait for this one
        return send(*args, **kwargs)
    stage._send = meanwhile
    return thread


def refused_as(reason, act):
    with pytest.raises(StageLimitError) as refused:
        act()
    assert refused.value.reason == reason, refused.value


def test_moves_past_the_limit_are_refused_and_nothing_is_sent():
    stage, board = protected(z=7000)
    stage.move(F20 + 400, "Z", is_absolute=True)
    with pytest.raises(StageLimitError, match="20x would come too close") as e:
        stage.move(200, "Z")
    assert e.value.reason == "objectiveGuard" and stage.ui.refused[-1]["reason"] == "objectiveGuard"
    assert board.moves() == [{"Z": F20 + 400}]
    stage.move(-3000, "Z")                          # back is always allowed


@pytest.mark.parametrize("why", ["switched off", "no focus stored", "direction not known", "no lenses"])
def test_without_a_limit_nothing_is_refused(why):
    stage, board = protected(protect=why != "switched off", **{"zTowardSample": None} if why == "direction not known" else {})
    if why == "no focus stored":
        for lens in stage.objectives.slots:
            lens.focusZ = None
    elif why == "no lenses":
        stage.objectives = None
    stage.move(15000, "Z", is_absolute=True)
    stage.move(29000, "A", is_absolute=True)
    stage.moveForeverByAxis(speed=1000, axis="Z")
    assert board.jogs() == [{"Z": 1000}] and stage.zLimit() is None and stage.guardRetract() is False


def test_the_travel_ranges_count_with_and_without_the_protection():
    for protect in (True, False):
        stage, board = protected(protect=protect, minX=0, maxX=1000, limitXenabled=True)
        refused_as("travelLimit", lambda: stage.move(1001, "X", is_absolute=True))
        refused_as("travelLimit", lambda: stage.move((-1, 0), "XY", is_absolute=True))
        assert "X -1 µm is past the end of its travel at 0 µm" in stage.ui.refused[-1]["message"] and not board.moves()
        stage.moveForeverByAxis(speed=-100, axis="X")
        assert "X is at the end of its travel" in stage.ui.refused[-1]["message"] and not board.moves()


def test_a_move_under_way_when_it_is_switched_on_counts():
    stage, board = in_the_holder(protect=False)
    stage.move(40000, "Y", is_absolute=True, is_blocking=False, speed=10000)
    stage.objectives.protect = True
    with pytest.raises(StageLimitError, match="under the sample holder"):
        stage.move(1, "Z")
    stage.stopAll()
    stage.move(1, "Z")                              # still in the window


def test_a_lens_past_its_limit_must_go_back_before_xy_moves():
    stage, board = protected(z=7000)
    board.put(Z=9000)                               # with the gamepad, ImSwitch has not asked since
    with pytest.raises(StageLimitError, match="Retract Z first"):
        stage.move(100, "X")
    stage.move(8500, "Z", is_absolute=True)         # still too far, but it leads back
    stage.move(7000, "Z", is_absolute=True)
    stage.move(100, "X")


def test_an_axis_on_the_gamepad_may_go_anywhere():
    stage, board = in_the_holder(z=5000)
    board.drive(2, 30000, speed=10000)
    with pytest.raises(StageLimitError, match="Y is driven with the gamepad"):
        stage.move(F20, "Z", is_absolute=True)
    stage.move(4000, "Z", is_absolute=True)         # back is always allowed
    board.drive(3, 6000, speed=1000)
    with pytest.raises(StageLimitError, match="Y/Z is driven with the gamepad"):
        stage.move(100, "X")
    stage.stopAll()
    stage.move((100, 0), "XY", is_absolute=True)
    stage.move(F20, "Z", is_absolute=True)


def test_nothing_moves_while_a_motor_board_says_nothing():
    stage, board = protected(z=5000)
    board.nodes[13] = None
    refused_as("unreachable", lambda: stage.move(100, "X"))
    refused_as("unreachable", stage.guardRetract)
    stage.moveForeverByAxis(speed=1000, axis="X")
    assert not board.moves() and not board.jogs() and stage.ui.refused[-1]["reason"] == "unreachable"
    board.nodes[13] = 3
    stage.move(100, "X")


def test_a_z_jog_ends_at_the_limit():
    stage, board = protected(z=5000)
    stage.moveForever(speed=(0, 0, 0, 5000))
    assert board.moves() == [{"Z": F20 + 500}] and not board.jogs()
    stage.moveForever(speed=(0, 0, 0, 0))
    assert board.stops() == ["Z"]
    board.put(Z=F20 + 500)
    stage.moveForever(speed=(0, 0, 0, 5000))
    assert len(board.moves()) == 1 and "too close" in stage.ui.refused[-1]["message"]
    stage.moveForever(speed=(0, 0, 0, -5000))       # away: free, and its stop is sent
    stage.moveForever(speed=(0, 0, 0, 0))
    assert board.jogs() == [{"Z": -5000}] and board.stops() == ["Z", "Z"]


def test_the_nearer_of_travel_limit_and_lens_ends_a_jog():
    stage, board = protected(z=5000, minZ=0, maxZ=6000, limitZenabled=True)
    stage.moveForeverByAxis(speed=5000, axis="Z")
    assert board.moves() == [{"Z": 6000}]


def test_xy_jogs_stop_before_the_holder():
    stage, board = in_the_holder()
    stage.moveForeverByAxis(speed=5000, axis="Y")
    assert not board.jogs() and 21490 <= board.moves()[0]["Y"] <= 21500
    stage.stopAll()
    stage.move(3000, "Z", is_absolute=True)         # below the rim: anywhere
    stage.moveForeverByAxis(speed=5000, axis="Y")
    assert board.jogs() == [{"Y": 5000}]


@pytest.mark.parametrize("axis, end", [("Z", F20 + 500), ("Y", 21500)])
def test_a_jog_takes_another_speed_on_its_way(axis, end):
    """The on-screen joystick sends its speed again and again while the stage moves."""
    stage, board = in_the_holder(z=7000)
    for speed in (1000, 2000, 3000):
        stage.moveForeverByAxis(speed=speed, axis=axis)
    sent = [steppers[0] for steppers in board.sent()]
    assert [s["speed"] for s in sent] == [1000, 2000, 3000] and not stage.ui.refused
    assert all(end - 10 <= s["position"] <= end for s in sent)
    board.put(**{axis: end})
    stage.moveForeverByAxis(speed=1000, axis=axis)      # it stands at the limit by now
    assert stage.ui.refused and len(board.moves()) == 3


def test_z_waits_for_an_xy_move_that_is_still_running():
    stage, board = in_the_holder(z=3000)
    stage.move(40000, "Y", is_absolute=True)        # beside the window
    stage.move(0, "Y", is_absolute=True, is_blocking=False, speed=100000)
    with pytest.raises(StageLimitError, match="under the sample holder"):
        stage.move(F20, "Z", is_absolute=True)
    wait_for(lambda: not board.axes[2].motion)
    stage.move(F20, "Z", is_absolute=True)


def test_xyz_goes_in_two_steps_where_one_would_cut_the_corner():
    stage, board = in_the_holder(z=3000)
    board.put(Y=40000)
    stage.move((500, 0, F20), "XYZ", is_absolute=True)              # in: XY first, then up
    assert board.moves() == [{"X": 500, "Y": 0}, {"Z": F20}]
    stage.move((0, 40000, 3000), "XYZ", is_absolute=True)           # out: back first
    assert board.moves()[2:] == [{"Z": 3000}, {"X": 0, "Y": 40000}]
    with pytest.raises(StageLimitError):
        stage.move((0, 40000, F20), "XYZ", is_absolute=True)


@pytest.mark.parametrize("what", ["a Stop", "an end switch", "another move"])
def test_a_lens_that_does_not_get_back_keeps_xy_where_it_is(what):
    stage, board = in_the_holder()
    slow = (AT_ONCE, AT_ONCE, 20000)
    if what == "a Stop":
        threading.Timer(0.05, stage.forceStop, "Z").start()
    elif what == "an end switch":
        board.axes[3].switches[0] = 6000
    else:
        threading.Timer(0.05, lambda: stage.move(F20, "Z", is_absolute=True)).start()
    with pytest.raises(StageLimitError, match="had to go first"):
        stage.move((0, 40000, 3000), "XYZ", is_absolute=True, speed=slow)       # out of the window: back first
    assert {"X": 0, "Y": 40000} not in board.moves() and board.at("Y") == 0
    assert stage.ui.refused[-1]["reason"] == "objectiveGuard"


def test_a_stop_between_the_two_parts_of_a_move_calls_off_the_second():
    stage, board = in_the_holder()
    ended = stage._ended

    def then_stop(*args):
        word = ended(*args)
        stage.forceStop("Z")        # it stands already
        return word
    stage._ended = then_stop
    with pytest.raises(StageLimitError, match="had to go first"):
        stage.move((0, 40000, 1000), "XYZ", is_absolute=True)
    assert board.moves() == [{"Z": 1000}]


def test_the_second_part_of_a_move_knows_what_was_moved_since():
    """The lens is back, and before XY starts someone jogs Z up again."""
    stage, board = in_the_holder()
    ended = stage._ended

    def then_a_jog(*args):
        word = ended(*args)
        stage.moveForeverByAxis(speed=1000, axis="Z")
        return word
    stage._ended = then_a_jog
    refused_as("objectiveGuard", lambda: stage.move((0, 40000, 1000), "XYZ", is_absolute=True))
    assert board.at("Y") == 0


def test_a_command_is_checked_against_the_one_before_even_when_that_is_not_sent_yet():
    """Two at once (each HTTP request has its own thread): both alone are fine."""
    stage, board = in_the_holder(z=1000)
    jog = between_check_and_start(stage, lambda: stage.moveForeverByAxis(speed=5000, axis="Z"))
    stage.move(40000, "Y", is_absolute=True, is_blocking=False, speed=10000)
    jog.join()
    assert board.moves() == [{"Y": 40000}, {"Z": F20 + 1000 - 3100}]        # the rim: Y is on its way there


def test_what_the_board_did_not_take_does_not_count():
    stage, board = in_the_holder(z=1000)
    board.answers["/motor_act"] = lambda request: {"ok": 0, "error": "busy", "message": "too many requests wait"}
    refused_as("busy", lambda: stage.move(40000, "Y", is_absolute=True))
    del board.answers["/motor_act"]
    stage.move(F20, "Z", is_absolute=True)


def test_a_move_without_an_answer_counts_until_the_board_says_that_nothing_moves():
    stage, board = in_the_holder(z=1000)
    send = stage._motor.move

    def lost(*args, **kwargs):
        send(*args, **kwargs)
        raise NoAnswer("no answer")
    stage._motor.move = lost
    refused_as("unreachable", lambda: stage.move(40000, "Y", is_absolute=True, speed=100000))
    stage._motor.move = send
    refused_as("objectiveGuard", lambda: stage.move(F20, "Z", is_absolute=True))
    wait_for(lambda: not board.axes[2].motion)
    refused_as("objectiveGuard", lambda: stage.move(F20, "Z", is_absolute=True))        # Y got there
    stage.move(0, "Y", is_absolute=True)
    stage.move(F20, "Z", is_absolute=True)


LET_GO = {"stop": lambda stage: stage.stopAll(), "stop Z": lambda stage: stage.forceStop("Z"),
          "let go": lambda stage: stage.moveForeverByAxis(speed=0, axis="Z", is_stop=True),
          "joystick": lambda stage: stage.moveForever(speed=(0, 500, 0, 0))}       # Z back at 0, X still on


@pytest.mark.parametrize("speed", [5000, -5000])        # to the limit, and endless
@pytest.mark.parametrize("how", LET_GO)
def test_a_jog_that_is_let_go_while_it_is_checked_does_not_start(how, speed):
    """The start of a jog and its end are two requests, and the check asks the board: a jog that
    starts after its end runs on to the limit."""
    stage, board = protected(z=5000)
    release = between_check_and_start(stage, lambda: LET_GO[how](stage))
    stage.moveForeverByAxis(speed=speed, axis="Z")
    release.join()
    assert not board.axes[3].motion and board.at("Z") == 5000 and not stage.ui.refused
    stage.moveForeverByAxis(speed=speed, axis="Z")      # the next one does
    assert board.axes[3].motion


def test_the_newest_jog_command_counts():
    stage, board = protected(z=5000)
    newer = between_check_and_start(stage, lambda: stage.moveForeverByAxis(speed=-300, axis="Z"))
    stage.moveForeverByAxis(speed=5000, axis="Z")
    newer.join()
    assert board.sent()[-1][0]["speed"] == -300
    look = stage._guardLook

    def an_older_one_waits():       # the newer one comes first, both wait for the mutex
        stage._guardLook = look
        stage.moveForeverByAxis(speed=-400, axis="Z")
        look()
    stage._guardLook = an_older_one_waits
    stage.moveForeverByAxis(speed=5000, axis="X")
    assert board.sent()[-1][0]["speed"] == 5000


def test_the_stops_of_a_joystick_call_do_not_wait_for_its_jogs():
    stage, board = protected(z=1000)
    stage.moveForever(speed={"X": 1000, "Y": 1000})
    end, seen = stage.guardJogEnd, []

    def check(axis, direction):         # asks the board
        seen.append((axis, board.stops()))
        return end(axis, direction)
    stage.guardJogEnd = check
    stage.moveForever(speed=(0, 0, 1000, 0))        # A, X, Y, Z: only Y goes on
    assert seen == [("Y", ["X"])]


def test_the_board_scans_within_the_limits_too():
    stage, board = in_the_holder()
    scan = {"xstep": 500, "nx": 3, "ystep": 500, "tsettle": 0, "tExposure": 0, "speed": AT_ONCE}
    stage.start_stage_scanning(ny=20, **scan).wait()
    with pytest.raises(StageLimitError, match="holder"):
        stage.start_stage_scanning(ystart=0, ny=60, **scan)
    with pytest.raises(StageLimitError, match="holder"):
        stage.start_stage_scanning(ny=60, **scan)       # from here
    with pytest.raises(StageLimitError, match="too close"):
        stage.start_stage_scanning(nx=1, ny=1, zstep=50, nz=20)
    assert not stage.startStrobeSweep(axis="Y", target=30000)
    assert stage.startStrobeSweep(axis="Y", target=10000, speed=AT_ONCE)


def test_the_turret_turns_only_with_the_lens_back():
    stage, board = protected(z=F20, homeAenabled=True, homeDirectionA=-1)
    stage.move(300, "A")                            # centring the lens is fine
    with pytest.raises(StageLimitError, match="only be changed with Z at 6166 µm or further back"):
        stage.move(29000, "A", is_absolute=True)
    with pytest.raises(StageLimitError, match="has to be retracted"):
        stage.home_a(isBlocking=True)
    assert stage.guardRetract() is True
    assert stage.position["Z"] == F20 - 1000
    stage.move(29000, "A", is_absolute=True)
    assert stage.guardSlot() == 0 and stage.guardRetract() is False


def test_a_retract_that_is_stopped_is_an_error():
    stage, board = protected(z=F20, speedZ=20000)
    threading.Timer(0.02, stage.stopAll).start()
    with pytest.raises(StageLimitError, match="stopped on its way back"):
        stage.guardRetract()
    with pytest.raises(StageLimitError, match="further back"):
        stage.move(29000, "A", is_absolute=True)
    assert stage.guardRetract() is True


def test_a_turret_stopped_between_two_lenses_keeps_them_low():
    stage, board = protected(z=1000)
    stage.move(29000, "A", is_absolute=True, is_blocking=False, speed=10000)
    time.sleep(0.3)
    stage.stopAll()
    assert stage.zLimit().z == F20 - 1000 and stage.guardSlot() is None
    with pytest.raises(StageLimitError, match="choose one first"):
        stage.move(F20, "Z", is_absolute=True)
    stage.move(29000, "A", is_absolute=True)        # to a lens: free again
    stage.move(F4, "Z", is_absolute=True)


def test_homing_x_brings_the_lens_back_first():
    stage, board = protected(z=F20, homeXenabled=True, homeDirectionX=-1)
    assert stage.home_x(isBlocking=True) == "reached"
    assert board.moves() == [{"Z": F20 - 1000}]
    stage.move(F20, "Z", is_absolute=True, speed=20000, is_blocking=False)
    stage.home_x(isBlocking=True)                   # Z was on its way up
    assert board.at("Z") == F20 - 1000 and len(board.sent("home")) == 2


def test_an_axis_is_not_homed_when_the_lens_did_not_get_back():
    stage, board = protected(z=F20, homeXenabled=True, homeDirectionX=-1, speedZ=20000)
    threading.Timer(0.02, stage.stopAll).start()
    with pytest.raises(StageLimitError, match="stopped on its way back"):
        stage.home_x()
    assert not board.sent("home")


def test_the_turret_is_not_homed_under_the_sample():
    stage, board = protected(z=F20, homeAenabled=True, homeDirectionA=-1, homeSpeedZ=20000)
    with pytest.raises(StageLimitError, match="Homing A refused"):
        stage.home_a()
    threading.Timer(0.03, stage.stopAll).start()
    assert stage.home_z(isBlocking=True) == "stopped"
    stage.home_z()                                  # it may still be up there
    with pytest.raises(StageLimitError, match="Homing A refused"):
        stage.home_a()
    stage.home_z(isBlocking=True)
    assert stage.home_a(isBlocking=True) == "reached"


def test_z_does_not_leave_its_end_switch_farther_than_is_safe():
    stage, board = protected(homeEndposReleaseZ=6500)
    stage.home_z(isBlocking=True)
    assert board.sent("home")[0][0]["endoffset"] == F20 - 1000


def test_z_is_not_homed_towards_the_sample():
    stage, board = protected(homeDirectionZ=1)
    with pytest.raises(StageLimitError, match="towards the sample"):
        stage.home_z()
    assert not board.sent("home")


def test_after_a_restart_of_the_motor_board_the_height_is_not_known():
    """The counter starts at 0 again, wherever the lens is."""
    stage, board = protected(z=5000)
    board.restart()
    wait_for(lambda: stage._lost("Z"))
    with pytest.raises(StageLimitError, match="Home Z first"):
        stage.move(100, "Z")
    stage.move(-100, "Z")
    stage.move(100, "X")
    with pytest.raises(StageLimitError, match="Home Z first"):
        stage.move(29000, "A")
    with pytest.raises(StageLimitError, match="Home Z first"):
        stage.guardRetract()
    stage.holder = WINDOW
    with pytest.raises(StageLimitError, match="Home Z first"):
        stage.move(100, "X")
    stage.home_z(isBlocking=True)
    stage.move(100, "X")
    stage.move(29000, "A")


def test_after_a_restart_of_their_motor_boards_x_and_y_may_be_anywhere():
    stage, board = protected(z=1000, homeXenabled=True, homeDirectionX=-1)
    for x, z in ((0, F20 - 400), (30000, F20 - 100), (0, F20 - 400)):       # a tilt, 10 µm per mm
        stage.sample.add(FocusPoint(x, 20000.0 * len(stage.sample.points), z, 1))
    assert stage.zLimit().z == pytest.approx(F20 - 400 + 500)
    board.axes[1].homed = False
    with pytest.raises(StageLimitError, match="counts for the whole stage until X is homed"):
        stage.move(F20 - 400, "Z", is_absolute=True)
    stage.home_x(isBlocking=True)
    stage.move(F20 - 400, "Z", is_absolute=True)


def test_everything_is_homed_after_a_power_cycle_with_a_tilted_sample_in_place():
    homing = {f"home{ax}enabled": True for ax in "XYZ"} | {f"homeDirection{ax}": -1 for ax in "XYZ"}
    stage, board = protected(z=F20 - 400, minX=0, maxX=126000, limitXenabled=True, minY=0, maxY=88000, limitYenabled=True, **homing)
    for x, y in ((0, 0), (30000, 0), (0, 20000)):       # 30 µm per mm along X
        stage.sample.add(FocusPoint(x, y, F20 - 0.03 * x, 1))
    for axis in board.axes.values():
        axis.homed = False
    stage.frameHomingProcedure(is_blocking=True)
    assert stage.ui.homing[-1] == "done" and "".join("AXYZ"[s[0]["stepperid"]] for s in board.sent("home")) == "ZXY"
    assert not any("Z" in move for move in board.moves())       # its end switch is the farthest from the sample


def test_z_that_homes_towards_the_sample_goes_back_before_x_and_y_are_homed():
    homing = {f"home{ax}enabled": True for ax in "XYZ"} | {f"homeDirection{ax}": -1 for ax in "XYZ"}
    stage, board = make_stage(zTowardSample="negative", **homing)
    stage.frameHomingProcedure(is_blocking=True)
    assert stage.ui.homing[-1] == "done" and board.moves()[0] == {"Z": 3000}


def test_while_nobody_knows_which_lens_is_in_the_beam_each_of_them_may_be():
    """The turret counts from 0 again after a restart, which is the slot of the 20x on a FRAME."""
    stage, board = protected(z=1000, homeAenabled=True, homeDirectionA=-1)
    for x, y in ((0, 0), (30000, 0), (0, 20000)):
        stage.sample.add(FocusPoint(x, y, F20 + 0.01 * x - 400, 1))
    assert stage.guardSlot() == 1 and stage.zLimit().z == pytest.approx(F20 - 400 + 500)
    board.axes[0].homed = False
    stage.getPosition()
    assert stage.guardSlot() is None and stage.zLimit().z == pytest.approx(F20 - 400 - 290 + 500)     # 29 mm beside
    stage.move(F4, "Z", is_absolute=True)
    stage.home_a(isBlocking=True)
    assert stage.guardSlot() == 1


def test_a_z_without_an_end_switch_is_trusted():
    stage, board = protected(z=5000, homeZenabled=False)
    board.axes[3].homed = False
    stage.move(F20, "Z", is_absolute=True)
    refused_as("objectiveGuard", lambda: stage.move(F20 + 501, "Z", is_absolute=True))


@pytest.mark.parametrize("homes", [True, False])
def test_the_lens_goes_back_no_farther_than_to_the_end_switch(homes):
    stage, board = protected(z=500, homeZenabled=homes)
    board.axes[3].switches[0] = 0 if homes else -20000
    for lens in stage.objectives.slots:
        lens.focusZ -= F20 - 500            # 20x: in focus at 500, retracted at -500
    assert stage.retractZ().z == (0 if homes else -500)
    assert stage.guardRetract() and board.at("Z") == (0 if homes else -500)
    stage.move(29000, "A", is_absolute=True)


def test_the_limits_count_from_the_end_switches_whatever_the_user_counts_from():
    stage, board = protected(z=5000, offsets={"Z": 100, "A": 50})
    assert stage.zLimit().z == F20 + 100 + 500       # the foci are user positions
    stage.move(F20 + 500, "Z", is_absolute=True)
    with pytest.raises(StageLimitError, match="the limit here is Z 7666 µm"):
        stage.move(1, "Z")


def test_transport_position_past_the_limit_needs_the_sample_out():
    stage, board = protected(transportPositionZ=20000)
    with pytest.raises(StageLimitError):
        stage.moveToTransportPosition()
    assert not board.moves() and stage.hardLimitsEnabled["Z"] and board.axes[3].guarded
    stage.moveToTransportPosition(sampleRemoved=True)
    assert board.at("Z") == 20000

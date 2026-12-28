"""Lens protection: the geometry (model/objective_guard.py) and what the stage makes of it
(positioners/GuardedStage.py), on uc2rest's simulated board (no hardware).

The stand in these tests is a FRAME: +Z leads towards the sample, slot 0 a 4x/0.10 with 17.3 mm
of working distance in focus at Z 4156, slot 1 a 20x/0.75 with 1 mm in focus at Z 7166.
"""
import io
import struct
import threading
import time

import numpy as np
import pytest
from uc2rest import NoAnswer

from imswitch.imcontrol._test.unit.simulated_stage import AT_ONCE, Board, make_stage, wait_for
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError
from imswitch.imcontrol.model.objective_guard import (HolderMap, Lens, ObjectiveGuard, depth_of_field_um,
                                                      fit_surface, suggest_lens)

F4, F20 = 4156.0, 7166.0
WINDOW = {"enabled": True, "openings": [[-74000, -32500, 74000, 32500]], "rimDepthUm": 2800.0}


def lenses(**twenty):
    return [Lens(0, "4x", focus=F4, workingDistance=17300, noseDiameter=16000),
            Lens(1, "20x", **{"focus": F20, "workingDistance": 1000, "noseDiameter": 22000, **twenty})]


def make_guard(slot=1, config=None, lens=None, **kwargs):
    guard = ObjectiveGuard({"enabled": True, **(config or {})}, lens or lenses(), **kwargs)
    guard.slotSource = lambda: slot
    return guard


# --------------------------------------------------------------------------------- geometry

def test_a_lens_may_use_half_its_working_distance():
    guard = make_guard()
    assert guard.limitAt(0, 0).z == F20 + 500
    assert make_guard(lens=lenses(mode="custom", margin=200)).limitAt(0, 0).z == F20 + 200
    # a range set by hand never reaches the glass
    assert make_guard(lens=lenses(mode="custom", margin=5000)).limitAt(0, 0).z == F20 + 900
    assert make_guard(lens=lenses(mode="off"), config={"parkedLens": False}).limitAt(0, 0) is None


def test_the_other_way_round_and_with_an_offset():
    guard = make_guard(sign=-1, zOffset=100)
    assert guard.limitAt(0, 0).z == F20 + 100 - 500
    assert guard.passes(F20 + 100, guard.limitAt(0, 0))
    assert not guard.passes(F20 - 500, guard.limitAt(0, 0))


def test_the_20x_beside_the_beam_limits_the_4x():
    guard = make_guard(slot=0)
    alone = guard.limitAt(0, 0)
    assert alone.slot == 0 and alone.z == F4 + 8650
    both = guard.limitAt(0, 0, parkedDistance=29000)
    assert both.slot == 1 and both.z == F20 + 500
    guard.configure({"enabled": True, "parkedLens": False})
    assert guard.limitAt(0, 0, parkedDistance=29000).slot == 0
    # a tight range set for work with the 4x does not hold the 20x back
    guard = make_guard(slot=1, lens=[Lens(0, "4x", F4, 17300, 16000, "custom", 300), lenses()[1]])
    assert guard.limitAt(0, 0, parkedDistance=29000).z == F20 + 500


def test_the_lens_beside_the_beam_counts_where_it_stands():
    """On a tilted slide the parked 20x, 29 mm to the side, may have less room than in the beam."""
    tilt = [{"x": x, "y": y, "dz": 0.03 * x} for x in (-40000, 40000) for y in (0, 20000)]
    guard = make_guard(slot=0, config={"surface": tilt, "glassUm": 0})
    assert guard.limitAt(0, 0, parkedDistance=29000).z == pytest.approx(F20 - 870 + 500)
    assert make_guard(slot=1, config={"surface": tilt, "glassUm": 0}).limitAt(0, 0, parkedDistance=29000).z == F20 + 500


def test_an_unknown_lens_counts_as_the_strictest():
    assert make_guard(slot=None).limitAt(0, 0).z == F20 + 500


def test_the_limit_follows_the_sample():
    # the slide lies 300 µm lower than when the foci were stored
    guard = make_guard(config={"surface": [{"x": 0, "y": 0, "dz": -300}]})
    assert guard.limitAt(0, 0).z == F20 - 300 + 500
    # 200 µm higher, glass not known: it could be the glass that lifts the focus
    guard = make_guard(config={"surface": [{"x": 0, "y": 0, "dz": 200}]})
    assert guard.limitAt(0, 0).z == F20 + 200 + 400
    # the sample faces the lens: the whole working distance is there
    guard = make_guard(config={"surface": [{"x": 0, "y": 0, "dz": 200}], "glassUm": 0})
    assert guard.limitAt(0, 0).z == F20 + 200 + 500


@pytest.mark.parametrize("glass", [None, 1000])
def test_a_sample_behind_its_slide_leaves_less_room(glass):
    """Tissue on the far side of a 1 mm slide focuses 658 µm further on: the lens is then 340 to
    450 µm from the glass, not 1000."""
    rise = 1000 / 1.52
    guard = make_guard(config={"surface": [{"x": 0, "y": 0, "dz": rise}], "glassUm": glass})
    touches = F20 + 1000 + 112      # near face of the slide: 170 µm of the glass are in the WD
    assert F20 + rise < guard.limitAt(0, 0).z < touches - 150


def test_three_points_give_the_tilt():
    tilt = [{"x": x, "y": y, "dz": 0.002 * x - 0.001 * y + 50} for x in (0, 40000) for y in (0, 20000)]
    a, b, c, kind, warning, highest = fit_surface(tilt)
    assert (round(a, 6), round(b, 6), round(c, 3), kind, warning, highest) == (0.002, -0.001, 50, "plane", "", 130)
    guard = make_guard(config={"surface": tilt, "glassUm": 0})
    low, high = guard.limitAt(0, 0).z, guard.limitAt(40000, 0).z
    assert high - low == pytest.approx(80)
    assert guard.limit((0, 0, 40000, 0)).z == pytest.approx(low)      # the lowest on the way


def test_a_plane_never_lies_beyond_a_measured_point():
    points = [{"x": x, "y": y, "dz": 0} for x in (0, 40000) for y in (0, 20000)] + [{"x": 20000, "y": 10000, "dz": -90}]
    guard = make_guard(config={"surface": points})
    assert guard.rise(20000, 10000) == pytest.approx(-90)


def test_the_limit_never_rises_past_the_highest_point_measured():
    # a slide as it lay in the FRAME (2026-12-23): 34 µm per mm. Three points 5 mm apart say
    # little about the other end of the slide: there it stays as high as the highest of them
    points = [{"x": x, "y": y, "dz": 0.034 * x} for x, y in ((0, 0), (5000, 0), (0, 5000))]
    guard = make_guard(config={"surface": points, "glassUm": 0})
    assert guard.surface["kind"] == "plane"
    assert guard.limitAt(5000, 0).z - guard.limitAt(0, 0).z == pytest.approx(170)
    assert guard.limitAt(40000, 0).z == pytest.approx(F20 + 170 + 500)
    assert guard.limitAt(-10000, 0).z == pytest.approx(F20 - 340 + 500)
    assert guard.limit((0, 0, 40000, 0)).z == pytest.approx(F20 + 500)


def test_points_that_say_nothing_about_a_tilt_give_the_nearest():
    close = [{"x": x, "y": 0, "dz": dz} for x, dz in ((0, 10), (200, -5), (400, 30))]
    assert fit_surface(close)[2:] == (-5, "offset", "pointsTooClose", -5)
    steep = [{"x": x, "y": y, "dz": 0.06 * x} for x in (0, 20000) for y in (0, 20000)]
    assert fit_surface(steep)[2:] == (0, "offset", "tooSteep", 0)


def test_under_the_rim_of_the_holder_the_lens_stays_below_it():
    guard = make_guard(config={"holder": WINDOW})
    assert guard.limitAt(0, 0).why == "focus"
    assert guard.limitAt(0, 21000).why == "focus"          # 11 mm nose, 11.5 mm to the edge
    rim = guard.limitAt(0, 23000)
    assert rim.why == "holder" and rim.z == F20 + 1000 - 2800 - 300
    assert guard.limit((0, 0, 0, 23000)).z == rim.z
    # the 20x beside the 4x reaches the rim when the 4x is 35 mm off the middle
    guard = make_guard(slot=0, config={"holder": WINDOW})
    assert guard.limitAt(30000, 0, parkedDistance=29000).why == "focus"
    assert guard.limitAt(36000, 0, parkedDistance=29000).why == "holder"


def test_the_clear_height_counts_the_lens_beside_the_beam():
    tilt = [{"x": x, "y": y, "dz": 0.03 * x} for x in (-40000, 40000) for y in (0, 20000)]
    guard = make_guard(config={"surface": tilt, "glassUm": 0})
    assert guard.clearZ((0, 0, 0, 0), 29000).z == pytest.approx(F20 - 870 + 1000 - 2000)


def test_clear_height():
    assert make_guard().clearZ().z == F20 + 1000 - 2000
    assert make_guard(config={"holder": WINDOW}).clearZ().z == F20 + 1000 - 3100
    assert make_guard(config={"turretClearanceUm": 0}).clearZ().z == F20 + 500


def test_what_is_missing():
    guard = make_guard(lens=[Lens(0, "4x", focus=0), Lens(1, "20x", mode="off"),
                             Lens(2, "x", focus=5, workingDistance=1, mode="custom")])
    assert [m["what"] for m in guard.missing()] == [["focus", "workingDistance"], ["margin"]]


def test_library():
    assert suggest_lens(20, 0.75)["workingDistanceMm"] == 1.0
    assert suggest_lens(4, 0.1)["workingDistanceMm"] == 17.3
    assert suggest_lens(20, 0.1) is None and suggest_lens(None, 0.1) is None
    assert depth_of_field_um(0.1) == pytest.approx(55)


# --------------------------------------------------------------------------- holder from a model

def box(x0, y0, z0, x1, y1, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return [v[[a, b, c]] for q in faces for a, b, c in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]


def stl(triangles):
    out = io.BytesIO()
    out.write(b"\0" * 80 + struct.pack("<I", len(triangles)))
    for t in triangles:
        out.write(struct.pack("<12fH", 0, 0, 0, *np.ravel(t), 0))
    return out.getvalue()


def test_holder_map_from_an_stl():
    # a frame 100 x 60 mm, 10 mm wide, its underside at z 0; one corner block 1 mm deeper
    frame = box(0, 0, 0, 100, 10, 5) + box(0, 50, 0, 100, 60, 5) + box(0, 0, 0, 10, 60, 5) \
        + box(90, 0, 0, 100, 60, 5) + box(0, 0, -1, 10, 10, 0)
    found = HolderMap.fromStl(stl(frame), (50000, 30000), rimDepthUm=3800)
    assert (found.x0, found.y0, found.step, found.depth.shape) == (0, 0, 1000, (60, 100))
    assert found.deepest((20000, 20000, 80000, 40000)) == 0
    assert found.deepest((20000, 9500, 80000, 40000)) == 2800
    assert found.deepest((5000, 5000, 5000, 5000)) == 3800
    assert found.deepest((95000, 5000, 95000, 5000)) == 2800
    assert found.deepest((-1, 5000, 5000, 5000)) == 3800          # outside: the deepest counts
    mirrored = HolderMap.fromStl(stl(frame), (50000, 30000), rimDepthUm=3800, mirrorX=True)
    assert mirrored.deepest((95000, 5000, 95000, 5000)) == 3800
    guard = make_guard(config={"holder": {**WINDOW, "openings": []}})
    guard.map = found
    assert guard.limitAt(50000, 30000).why == "focus"             # 40 mm window, 22 mm nose: ±9 mm
    assert guard.limitAt(50000, 38000).why == "focus"
    assert guard.limitAt(50000, 41000).why == "holder"
    assert guard.limitAt(50000, 41000).z == F20 + 1000 - 2800 - 300


def test_holder_map_is_kept(tmp_path):
    HolderMap(1, 2, 500, [[0, 5], [7, 0]]).save(tmp_path / "h.npz")
    again = HolderMap.load(tmp_path / "h.npz")
    assert (again.x0, again.y0, again.step, again.max) == (1, 2, 500, 7)
    with pytest.raises(ValueError, match="STL"):
        HolderMap.fromStl(b"no model", (0, 0), 1)
    with pytest.raises(ValueError, match="in mm"):
        HolderMap.fromStl(stl(box(0, 0, 0, .1, .1, .1)), (0, 0), 1)


# ------------------------------------------------------------------------------------ the stage

def protected(slot=1, config=None, lens=None, z=0, turret=(29000, 0), **props):
    """(stage, board): a stage that was homed, its lens at ``z``, with the protection on."""
    board = Board(homed=True)
    board.axes[3].position = z
    board.axes[0].position = turret[slot] if turret and slot is not None else 0
    stage, _ = make_stage(board=board, **{"zTowardSample": "positive", "homeDirectionZ": -1, "homeZenabled": True, **props})
    stage.attachObjectiveGuard(make_guard(slot, config, lens), turret)
    return stage, board


def in_the_holder(z=F20, **props):
    """A 20x in the window of a holder, without a turret."""
    return protected(z=z, config={"holder": WINDOW}, turret=None, **props)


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


def test_switched_off_or_suspended_nothing_is_refused():
    stage, board = protected(config={"enabled": False})
    stage.move(15000, "Z", is_absolute=True)
    stage, board = protected()
    stage.objectiveGuard.suspended = "calibration"
    stage.move(15000, "Z", is_absolute=True)
    stage.moveForeverByAxis(speed=1000, axis="Z")
    assert board.jogs() == [{"Z": 1000}]


def test_a_move_under_way_when_it_is_switched_on_counts():
    stage, board = protected(z=F20, config={"enabled": False, "holder": WINDOW}, turret=None)
    stage.move(40000, "Y", is_absolute=True, is_blocking=False, speed=10000)
    stage.objectiveGuard.configure({"enabled": True, "holder": WINDOW})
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


def test_the_turret_turns_only_below_the_clear_height():
    stage, board = protected(z=F20, homeAenabled=True, homeDirectionA=-1)
    stage.move(300, "A")                            # centring the lens is fine
    with pytest.raises(StageLimitError, match="only be changed with the lens retracted"):
        stage.move(29000, "A", is_absolute=True)
    with pytest.raises(StageLimitError, match="has to be retracted"):
        stage.home_a(isBlocking=True)
    assert stage.guardRetract() is True
    assert stage.position["Z"] == F20 - 1000
    stage.move(29000, "A", is_absolute=True)
    assert stage.guardSlot() is None                # the controller says 20x: strictest
    assert stage.guardRetract() is False


def test_a_retract_that_is_stopped_is_an_error():
    stage, board = protected(z=F20, speedZ=20000)
    threading.Timer(0.02, stage.stopAll).start()
    with pytest.raises(StageLimitError, match="stopped on its way back"):
        stage.guardRetract()
    with pytest.raises(StageLimitError, match="retracted"):
        stage.move(29000, "A", is_absolute=True)
    assert stage.guardRetract() is True


def test_a_turret_stopped_between_two_lenses_keeps_them_low():
    stage, board = protected(z=1000)
    stage.move(29000, "A", is_absolute=True, is_blocking=False, speed=10000)
    time.sleep(0.3)
    stage.stopAll()
    assert stage.guardLimit().z == F20 - 1000
    with pytest.raises(StageLimitError, match="choose one first"):
        stage.move(F20, "Z", is_absolute=True)
    stage.move(29000, "A", is_absolute=True)        # to a lens: free again
    stage.move(F4, "Z", is_absolute=True)


def test_single_axis_homing_needs_the_lens_retracted():
    stage, board = protected(z=F20, homeXenabled=True, homeDirectionX=-1, homeSpeedZ=20000)
    with pytest.raises(StageLimitError, match="Homing X refused"):
        stage.home_x()
    threading.Timer(0.03, stage.stopAll).start()
    assert stage.home_z(isBlocking=True) == "stopped"
    with pytest.raises(StageLimitError, match="Homing X refused"):
        stage.home_x()
    stage.home_z()                                  # it may still be up there
    with pytest.raises(StageLimitError, match="Homing X refused"):
        stage.home_x()
    stage.home_z(isBlocking=True)
    assert stage.home_x(isBlocking=True) == "reached"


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
    wait_for(lambda: stage._zLost())
    with pytest.raises(StageLimitError, match="Home Z first"):
        stage.move(100, "Z")
    stage.move(-100, "Z")
    stage.move(100, "X")
    with pytest.raises(StageLimitError, match="Home Z first"):
        stage.move(29000, "A")
    with pytest.raises(StageLimitError, match="Home Z first"):
        stage.guardRetract()
    stage.objectiveGuard.configure({"enabled": True, "holder": WINDOW})
    with pytest.raises(StageLimitError, match="Home Z first"):
        stage.move(100, "X")
    stage.home_z(isBlocking=True)
    stage.move(100, "X")
    stage.move(29000, "A")


def test_transport_position_past_the_limit_needs_the_sample_out():
    stage, board = protected(transportPositionZ=20000)
    with pytest.raises(StageLimitError):
        stage.moveToTransportPosition()
    assert not board.moves() and stage.hardLimitsEnabled["Z"] and board.axes[3].guarded
    stage.moveToTransportPosition(sampleRemoved=True)
    assert board.at("Z") == 20000

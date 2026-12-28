"""Lens protection: the geometry (model/objective_guard.py) and what the stage makes of it
(positioners/GuardedStage.py), against uc2rest with a fake serial link (no hardware).

The stand in these tests is a FRAME: +Z leads towards the sample, slot 0 a 4x/0.10 with 17.3 mm
of working distance in focus at Z 4156, slot 1 a 20x/0.75 with 1 mm in focus at Z 7166.
"""
import io
import itertools
import struct
import threading
import time

import numpy as np
import pytest

from imswitch.imcontrol._test.unit.test_esp32_stage_axes import make_stage
from imswitch.imcontrol._test.unit.test_stage_travel_limits import last_x, sent_moves, stage_with_signal
from imswitch.imcontrol.model.managers.positioners import GuardedStage
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError
from imswitch.imcontrol.model.objective_guard import (HolderMap, Lens, ObjectiveGuard, depth_of_field_um,
                                                      fit_surface, suggest_lens)

F4, F20 = 4156.0, 7166.0
NO_ANSWER = "qid_done timeout: 7"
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

def gets_there_at_once(parent, position):
    """The board: each move gets there at once, and it says so. ``position(stepperid)``: from where."""
    send = parent.post_json

    def post_json(path, payload, **kwargs):
        ends = {s["stepperid"]: s["position"] + (0 if s["isabs"] else position(s["stepperid"]))
                for s in payload.get("motor", {}).get("steppers", []) if "position" in s and path == "/motor_act"}
        parent.positions.update(ends)
        answer = send(path, payload, **kwargs)
        if ends:
            parent.motor._callback_motor_status({"steppers": [{"stepperid": i, "position": v, "isDone": 1}
                                                              for i, v in ends.items()]})
        return answer
    parent.post_json = post_json


def protected(slot=1, config=None, lens=None, z=0.0, turret=(29000, 0), **props):
    stage, parent, refused = stage_with_signal(zTowardSample="positive", homeDirectionZ=-1, homeZenabled=True, **props)
    guard = make_guard(slot, config, lens)
    stage.attachObjectiveGuard(guard, turret)
    stage._position.update(X=0, Y=0, Z=z, A=turret[slot] if turret and slot is not None else 0)
    parent.positions = {0: stage._position["A"], 1: 0, 2: 0, 3: z}
    gets_there_at_once(parent, parent.positions.get)
    stage.guardStart()
    parent.sent.clear()
    return stage, parent, refused


def last_z(parent):
    return next(s for p in reversed(parent.sent) if "motor" in p for s in p["motor"]["steppers"]
                if s["stepperid"] == 3 and len(s) > 1)


def z_moves(parent):
    return [s["position"] for p in sent_moves(parent) for s in p["motor"]["steppers"] if s["stepperid"] == 3]


def z_commands(parent):
    """What Z was told, in this order: "stop", or its speed."""
    return ["stop" if s.get("isstop") or s.get("isforever") == 0 else s["speed"] for p in parent.sent if "motor" in p
            for s in p["motor"]["steppers"] if s["stepperid"] == 3 and len(s) > 1]


def scan_ends(stage):
    stage._motor._callback_stagescan_complete({"stagescan": True, "aborted": 1, "success": 0})


def scan_commands(parent):
    return ["stop" if p["stagescan"].get("stopped") else p["stagescan"]["nX"] for p in parent.sent if "stagescan" in p]


def known(parent):
    """The board has reported where the axes stand."""
    parent.motor._callback_motor_status({"steppers": [{"stepperid": i, "position": v} for i, v in parent.positions.items()]})


def on_its_way(stage, axis, start, step):
    """The board reports ``axis`` a bit further each time it is asked (until del stage._guardRead)."""
    read, way = stage._guardRead, itertools.count(start, step)
    stage._guardRead = lambda: {**read(), axis: float(next(way))}


def before_it_starts(stage, act):
    """``act()`` comes in from another thread after the next move was checked and before it starts."""
    begin = stage._guardBegin

    def meanwhile(*args, **kwargs):
        stage._guardBegin = begin
        act()
        return begin(*args, **kwargs)
    stage._guardBegin = meanwhile


def before_it_is_sent(parent, act):
    """``act()`` comes in when the next move has begun, and gets to the board before it."""
    send = parent.post_json

    def meanwhile(path, payload, **kwargs):
        if any("position" in s or s.get("isforever") for s in payload.get("motor", {}).get("steppers", [])) \
                or "nX" in payload.get("stagescan", {}):
            parent.post_json = send
            act()
        return send(path, payload, **kwargs)
    parent.post_json = meanwhile


def test_moves_past_the_limit_are_refused_and_nothing_is_sent():
    stage, parent, refused = protected(z=7000)
    stage.move(F20 + 400, "Z", is_absolute=True)
    with pytest.raises(StageLimitError, match="20x would come too close") as e:
        stage.move(200, "Z")
    assert e.value.reason == "objectiveGuard" and refused[-1]["reason"] == "objectiveGuard"
    assert z_moves(parent) == [F20 + 400]
    stage.move(-3000, "Z")                          # back is always allowed


def test_switched_off_or_suspended_nothing_changes():
    stage, parent, _ = protected(config={"enabled": False})
    stage.move(15000, "Z", is_absolute=True)
    stage, parent, _ = protected()
    stage.objectiveGuard.suspended = "calibration"
    stage.move(15000, "Z", is_absolute=True)
    stage.moveForeverByAxis(speed=1000, axis="Z")
    assert parent.last("motor")[0]["isforever"] == 1


def test_when_it_is_switched_on_the_board_is_asked_where_the_axes_stand():
    """Without the protection nobody made sure that the last move got to its target."""
    config = {"enabled": False, "holder": WINDOW}
    stage, parent, _ = protected(z=F20, config=config, turret=None)
    parent.post_json, send = lambda *args, **kwargs: 7, parent.post_json    # nothing arrives, nothing is heard
    stage.move(1000, "Z", is_absolute=True)
    assert stage.position["Z"] == 1000
    parent.post_json = send
    stage.objectiveGuard.configure({**config, "enabled": True})
    with pytest.raises(StageLimitError, match="under the sample holder"):
        stage.move(40000, "Y", is_absolute=True)
    assert stage.position["Z"] == F20


def test_a_position_that_got_lost_at_the_start_is_asked_for():
    """The stage takes an axis the board says nothing about for 0: far from the sample."""
    stage, parent, _ = protected(z=F20, config={"holder": WINDOW}, turret=None)
    stage._position["Z"] = 0
    stage.attachObjectiveGuard(stage.objectiveGuard)
    with pytest.raises(StageLimitError, match="under the sample holder"):
        stage.move(40000, "Y", is_absolute=True)
    assert stage.position["Z"] == F20
    parent.post_json = lambda *args, **kwargs: NO_ANSWER        # and while it says nothing
    stage.attachObjectiveGuard(stage.objectiveGuard)
    with pytest.raises(StageLimitError):
        stage.move(100, "Y")


def test_a_move_under_way_when_it_is_switched_on_is_followed_to_its_end():
    stage, parent, _ = protected(z=1000, config={"enabled": False}, turret=None)
    stage.move(9000, "X", is_absolute=True, is_blocking=False)
    parent.positions[1] = 2000
    on_its_way(stage, "X", 2000, 50)
    stage.objectiveGuard.configure({"enabled": True})
    stage.guardStart()
    lo, hi = stage._guardRange("X")
    assert lo < 2000 and hi > 9000 and set(stage._spans) == {"X"}
    del stage._guardRead
    parent.positions[1] = 9000
    stage._guardSettle()
    assert stage.position["X"] == 9000 and not stage._spans


def test_a_lens_past_its_limit_must_go_back_before_xy_moves():
    stage, _, refused = protected(z=9000)           # e.g. driven there with the gamepad
    with pytest.raises(StageLimitError, match="Retract Z first"):
        stage.move(100, "X")
    stage.move(8500, "Z", is_absolute=True)         # still too far, but it leads back
    stage.move(7000, "Z", is_absolute=True)
    stage.move(100, "X")


def test_a_z_jog_ends_at_the_limit():
    stage, parent, refused = protected(z=5000)
    stage.moveForever(speed=(0, 0, 0, 5000))
    z = last_z(parent)
    assert z["position"] == F20 + 500 and z["isabs"] and not z.get("isforever")
    stage.moveForever(speed=(0, 0, 0, 0), is_stop=True)
    assert last_z(parent).get("isstop")
    stage._position["Z"] = F20 + 500
    parent.positions = {1: 0, 2: 0, 3: F20 + 500, 0: 1}
    n = len(sent_moves(parent))
    stage.moveForever(speed=(0, 0, 0, 5000))
    assert len(sent_moves(parent)) == n and "too close" in refused[-1]["message"]
    stage.moveForever(speed=(0, 0, 0, -5000))       # away: free, and its stop is sent
    assert last_z(parent)["isforever"] == 1


def test_the_nearer_of_travel_limit_and_lens_ends_a_jog():
    stage, parent, _ = protected(z=5000, minZ=0, maxZ=6000, limitZenabled=True)
    stage.moveForeverByAxis(speed=5000, axis="Z")
    assert parent.last("motor")[0]["position"] == 6000


def test_an_open_side_of_a_limited_axis_can_be_stopped():
    """It was sent as an endless jog, but its stop was swallowed."""
    stage, parent, _ = stage_with_signal(minX=0, limitXenabled=True)
    stage.moveForeverByAxis(speed=5000, axis="X")
    assert last_x(parent)["isforever"] == 1
    stage.moveForeverByAxis(speed=0, axis="X", is_stop=True)
    assert last_x(parent).get("isstop")


def test_xy_jogs_stop_before_the_holder():
    stage, parent, refused = protected(z=F20, config={"holder": WINDOW}, turret=None)
    stage.moveForeverByAxis(speed=5000, axis="Y")
    y = parent.last("motor")[0]
    assert y["stepperid"] == 2 and y["isabs"] and 21490 <= y["position"] <= 21500
    stage._spans.clear()
    stage._position["Z"] = 5000                     # below the rim: anywhere
    stage.moveForeverByAxis(speed=5000, axis="Y")
    assert parent.last("motor")[0]["isforever"] == 1


def test_z_waits_for_an_xy_move_that_is_still_running():
    stage, parent, _ = protected(z=5000, config={"holder": WINDOW}, turret=None)
    stage.move(40000, "Y", is_absolute=True, is_blocking=True)      # beside the window
    stage.move(0, "Y", is_absolute=True, is_blocking=False)
    on_its_way(stage, "Y", 30000, -500)
    with pytest.raises(StageLimitError, match="under the sample holder"):
        stage.move(F20, "Z", is_absolute=True)
    del stage._guardRead                                            # arrived
    stage.move(F20, "Z", is_absolute=True)


def test_xyz_goes_in_two_steps_where_one_would_cut_the_corner():
    stage, parent, _ = protected(z=5000, config={"holder": WINDOW}, turret=None)
    stage._position["Y"] = 40000
    stage.move((500, 0, F20), "XYZ", is_absolute=True)              # in: XY first, then up
    order = [sorted(s["stepperid"] for s in p["motor"]["steppers"]) for p in sent_moves(parent)]
    assert order == [[1, 2], [3]] and stage.position["Z"] == F20
    parent.sent.clear()
    stage.move((0, 40000, 5000), "XYZ", is_absolute=True)           # out: back first
    order = [sorted(s["stepperid"] for s in p["motor"]["steppers"]) for p in sent_moves(parent)]
    assert order == [[3], [1, 2]]
    with pytest.raises(StageLimitError):
        stage.move((0, 40000, F20), "XYZ", is_absolute=True)


def stop_on_the_way(stage, parent, z, reply):
    """From now on Z ends at ``z`` on its way (Stop button, end switch, stall): the board says
    nothing (``reply`` is uc2rest's text), reports where it stands, or only that it is done."""
    send = parent.post_json

    def post_json(path, payload, **kwargs):
        answer = send(path, payload, **kwargs)
        if path != "/motor_act" or not any(s["stepperid"] == 3 and "position" in s
                                           for s in payload.get("motor", {}).get("steppers", [])):
            return answer
        parent.positions[3] = z
        if reply == "reported":
            parent.motor._callback_motor_status({"steppers": [{"stepperid": 3, "position": z, "isDone": 1}]})
        return reply if reply == NO_ANSWER else [{"qid": 7, "state": "done"}]
    parent.post_json = post_json


@pytest.mark.parametrize("reply", [NO_ANSWER, "reported", "done"])
def test_a_lens_stopped_on_its_way_back_keeps_xy_where_it_is(reply):
    stage, parent, refused = protected(z=F20, config={"holder": WINDOW}, turret=None)
    stop_on_the_way(stage, parent, F20 - 100, reply)
    with pytest.raises(StageLimitError, match="had to go first"):
        stage.move((0, 40000, 5000), "XYZ", is_absolute=True)       # out of the window: back first
    order = [sorted(s["stepperid"] for s in p["motor"]["steppers"]) for p in sent_moves(parent)]
    assert order == [[3]] and refused[-1]["reason"] == "objectiveGuard"


@pytest.mark.parametrize("reply", [NO_ANSWER, "reported"])
def test_a_lens_stopped_on_its_way_back_keeps_the_turret_where_it_is(reply):
    stage, parent, _ = protected(z=F20)
    stop_on_the_way(stage, parent, F20 - 100, reply)
    stage.move(5000, "Z", is_absolute=True)         # ends like any other move
    with pytest.raises(StageLimitError, match="retracted"):
        stage.move(29000, "A", is_absolute=True)
    with pytest.raises(StageLimitError, match="stopped on its way back"):
        stage.guardRetract()


def test_after_a_stop_the_board_is_asked_even_when_it_says_done():
    stage, parent, _ = protected(z=F20)
    stop_on_the_way(stage, parent, F20 - 100, "done")
    send = parent.post_json

    def post_json(path, payload, **kwargs):         # Stop is pressed while the move is waited for
        answer = send(path, payload, **kwargs)
        if any("position" in s for s in payload.get("motor", {}).get("steppers", [])):
            stage.stopAll()
        return answer
    parent.post_json = post_json
    stage.move(5000, "Z", is_absolute=True)
    assert stage.position["Z"] == F20 - 100
    with pytest.raises(StageLimitError, match="retracted"):
        stage.move(29000, "A", is_absolute=True)


def test_a_stop_between_the_two_parts_of_a_move_calls_off_the_second():
    stage, parent, _ = protected(z=F20, config={"holder": WINDOW}, turret=None)
    drive = stage._moveDevice

    def then_stop(*args, **kwargs):
        arrived = drive(*args, **kwargs)
        stage.stopAll()
        return arrived
    stage._moveDevice = then_stop
    with pytest.raises(StageLimitError, match="had to go first"):
        stage.move((0, 40000, 1000), "XYZ", is_absolute=True)
    assert z_moves(parent) == [1000] and parent.positions[2] == 0


def test_a_retract_after_a_stop_is_sent_again_and_a_lost_message_is_no_stop():
    stage, parent, _ = protected(z=F20)
    parent.motor._callback_motor_status({"steppers": [{"stepperid": 3, "position": F20}]})
    board = parent.post_json
    stop_on_the_way(stage, parent, F20 - 100, NO_ANSWER)
    with pytest.raises(StageLimitError, match="stopped on its way back"):
        stage.guardRetract()
    parent.post_json = board
    stop_on_the_way(stage, parent, F20 - 1000, NO_ANSWER)   # it gets there, only the confirmation is lost
    assert stage.guardRetract() is True
    assert z_moves(parent) == [F20 - 1000, F20 - 1000]      # uc2rest did not skip the second one
    stage.move(29000, "A", is_absolute=True)


def test_a_jog_during_the_first_part_of_a_move_knows_the_second(monkeypatch):
    """XYZ out of the window goes in two steps. The lens is back, Y has not started yet when
    someone jogs Z up again: only as far as Y's way allows."""
    monkeypatch.setattr(GuardedStage, "AT_REST_S", -1.0)        # as if it had taken a while
    stage, parent, _ = protected(z=F20, config={"holder": WINDOW}, turret=None)
    parent.positions = {0: 0, 1: 0, 2: 0, 3: 1000}
    ends, drive = [], stage._moveDevice

    def then_a_jog(targets, *args, **kwargs):
        arrived = drive(targets, *args, **kwargs)
        if list(targets) == ["Z"]:
            stage._position["Z"] = 1000
            ends.append(stage.guardJogEnd("Z", 5000))
        return arrived
    stage._moveDevice = then_a_jog
    stage.move((0, 40000, 1000), "XYZ", is_absolute=True)
    assert ends == [F20 + 1000 - 3100] and not stage._spans


def test_a_relative_move_counts_from_everywhere_the_axis_may_be():
    """The board adds it to where the axis is when the command arrives, not to where ImSwitch
    last sent it."""
    stage, parent, _ = protected(z=5000)
    stage.move(1000, "Z", is_absolute=True, is_blocking=False)
    on_its_way(stage, "Z", 4000, -50)
    with pytest.raises(StageLimitError, match="at Z 8000 µm"):
        stage.move(3000, "Z")
    stage.move(2000, "Z", is_blocking=False)
    lo, hi = stage._guardRange("Z")
    assert lo <= 1000 and hi == 7000


def test_an_axis_reported_somewhere_else_may_be_at_either_place():
    """Now and then the board gives one axis' position as another's. Taken at its word, the lens
    would be back at 0 and XY free."""
    stage, parent, _ = protected(z=F20, config={"holder": WINDOW}, turret=None)
    parent.positions = {0: 0, 1: 0, 2: 0, 3: F20}
    stage._motor.positionKnown[:] = True
    stage.setPositionFromDevice(np.zeros(10))
    with pytest.raises(StageLimitError, match="holder"):
        stage.move(40000, "Y", is_absolute=True)
    assert stage.position["Z"] == F20 and not stage._spans.get("Z")
    answers = iter([0, 0, F20])                         # two wrong answers in a row are not believed
    stage._readDevicePositions = lambda: np.array([0, 0, 0, next(answers, F20)] + [0] * 6, dtype=float)
    stage.setPositionFromDevice(np.zeros(10))
    with pytest.raises(StageLimitError, match="holder"):
        stage.move(40000, "Y", is_absolute=True)
    stage._readDevicePositions = lambda: np.zeros(10)   # but the gamepad may have moved it there
    stage._spans["Z"] = stage._spans["Z"]._replace(since=0.0)
    stage.move(40000, "Y", is_absolute=True)


def test_other_axes_of_the_stage_keep_their_positions():
    stage, parent, _ = make_stage(["X", "Y", "Z", "A", "B"], zTowardSample="positive")
    stage.attachObjectiveGuard(make_guard(), (29000, 0))
    stage.move(300, "B")
    stage.move(200, "B")
    assert stage.position["B"] == 500


def test_a_move_that_fails_leaves_nothing_behind():
    stage, parent, _ = protected(z=F20, config={"holder": WINDOW}, turret=None)
    drive = stage._moveDevice
    stage._moveDevice = lambda *args, **kwargs: 1 / 0
    with pytest.raises(ZeroDivisionError):
        stage.move((0, 40000, 1000), "XYZ", is_absolute=True)
    stage._moveDevice = drive
    parent.positions = {0: 0, 1: 0, 2: 0, 3: F20}
    stage.move(F20 + 400, "Z", is_absolute=True)    # in the window again
    assert not stage._spans


def test_the_way_counts_from_the_moment_it_was_allowed():
    """Two commands at once (each HTTP request has its own thread): the second is checked
    against the first even before that one was sent."""
    stage, parent, _ = protected(z=1000, config={"holder": WINDOW}, turret=None)
    ways = []
    stage._moveDevice = lambda targets, *args, **kwargs: ways.append(dict(stage._spans))
    stage.move(40000, "Y", is_absolute=True, is_blocking=False)
    stage.moveForeverByAxis(speed=5000, axis="Z")
    assert ways[0]["Y"].hi == 40000
    assert ways[1]["Z"].hi == F20 + 1000 - 3100     # the rim: Y is on its way there


def test_nothing_starts_that_the_others_did_not_know_of():
    """A Z jog is allowed, but before it starts another command moves Z, so that the way of the
    jog is forgotten, and Y goes under the rim of the holder: the jog has to ask again."""
    stage, parent, refused = protected(z=1000, config={"holder": WINDOW}, turret=None)
    before_it_starts(stage, lambda: (stage.move(900, "Z", is_absolute=True), stage.move(40000, "Y", is_absolute=True)))
    stage.moveForeverByAxis(speed=5000, axis="Z")
    assert parent.positions[2] == 40000 and z_moves(parent) == [900]
    assert refused[-1]["reason"] == "objectiveGuard"


def test_a_failed_move_does_not_call_off_that_of_another():
    stage, _, _ = protected()
    one, another = stage.guardAsk(), stage.guardAsk()
    stage.guardTake({"Y": 5000, "Z": 1000}, one)
    stage.guardTake({"X": 5000, "Z": 2000}, another)
    stage._guardGiveUp(one)
    assert stage._guardOwns({"X": 5000, "Z": 2000}, another) and not stage._guardOwns({"Y": 5000}, one)


LET_GO = {"stop": lambda stage: stage.stopAll(), "stop Z": lambda stage: stage.forceStop("Z"),
          "let go": lambda stage: stage.moveForeverByAxis(speed=0, axis="Z", is_stop=True),
          "joystick": lambda stage: stage.moveForever(speed=(0, 500, 0, 0))}       # Z back at 0, X still on


@pytest.mark.parametrize("speed", [5000, -5000])        # to the limit, and endless
@pytest.mark.parametrize("how", LET_GO)
def test_a_jog_that_is_let_go_while_it_is_checked_does_not_start(how, speed):
    """The start of a jog and its end are two requests, and the check may wait for the board: a
    jog that starts after its end runs on to the limit."""
    stage, parent, refused = protected(z=5000)
    before_it_starts(stage, lambda: LET_GO[how](stage))
    stage.moveForeverByAxis(speed=speed, axis="Z")
    assert speed not in z_commands(parent) and not refused
    stage.moveForeverByAxis(speed=speed, axis="Z")      # the next one does
    assert z_commands(parent)[-1] == speed


@pytest.mark.parametrize("speed", [5000, -5000])
@pytest.mark.parametrize("how", ["stop", "stop Z", "let go"])
def test_a_jog_whose_end_is_sent_first_is_stopped_again(how, speed):
    stage, parent, _ = protected(z=5000)
    before_it_is_sent(parent, lambda: LET_GO[how](stage))
    stage.moveForeverByAxis(speed=speed, axis="Z")
    assert speed in z_commands(parent) and z_commands(parent)[-1] == "stop"


def test_the_newest_jog_command_counts():
    stage, parent, _ = protected(z=5000)
    before_it_starts(stage, lambda: stage.moveForeverByAxis(speed=-300, axis="Z"))
    stage.moveForeverByAxis(speed=5000, axis="Z")
    assert z_commands(parent) == [-300]


@pytest.mark.parametrize("axis, end", [("Z", F20 + 500), ("Y", 21500)])
def test_a_jog_takes_another_speed_on_its_way(axis, end):
    """The on-screen joystick sends its speed again and again while the stage moves."""
    stage, parent, refused = protected(z=7000, config={"holder": WINDOW}, turret=None)
    known(parent)
    for speed in (1000, 2000, 3000):
        stage.moveForeverByAxis(speed=speed, axis=axis)
    sent = [p["motor"]["steppers"][0] for p in sent_moves(parent)]
    assert [s["speed"] for s in sent] == [1000, 2000, 3000] and not refused
    assert all(end - 10 <= s["position"] <= end for s in sent)
    stage.moveForeverByAxis(speed=0, axis=axis, is_stop=True)
    stage.moveForeverByAxis(speed=1000, axis=axis)      # it stands at the limit by now, and says so
    assert refused and len(sent_moves(parent)) == 3


@pytest.mark.parametrize("blocking", [True, False])
def test_a_stop_calls_off_a_move_that_is_still_checked(blocking):
    stage, parent, refused = protected(z=1000)
    before_it_starts(stage, stage.stopAll)
    with pytest.raises(StageLimitError, match="stopped before the move began"):
        stage.move(6000, "Z", is_absolute=True, is_blocking=blocking)
    assert not z_moves(parent) and not refused          # no message on the screen: it was meant
    stage.move(6000, "Z", is_absolute=True)
    stage.objectiveGuard.configure({"enabled": False})      # switched off everything is as it was
    before_it_starts(stage, stage.stopAll)
    stage.move(7000, "Z", is_absolute=True)
    assert z_moves(parent) == [6000, 7000]


def test_a_stop_that_overtakes_a_move_is_sent_again():
    """Nobody can look after a move while it is waited for: the Stop is sent twice."""
    stage, parent, _ = protected(z=1000)
    button = threading.Thread(target=stage.stopAll)

    def press():
        button.start()
        time.sleep(0.02)
    before_it_is_sent(parent, press)
    stage.move(6000, "Z", is_absolute=True, speed=800)
    button.join()
    assert z_commands(parent) == ["stop", 800, "stop"]
    time.sleep(GuardedStage.IN_TRANSIT_S)
    stage.stopAll()
    assert z_commands(parent)[3:] == ["stop"]


@pytest.mark.parametrize("ended", ["stopped", "by itself"])
@pytest.mark.parametrize("blocking", [True, False])
def test_the_same_target_again_is_sent_again(ended, blocking):
    """Z ends early on its way back and the board's message about that is lost: uc2rest thinks it
    is there, skips the next move to the same target and answers that it is done."""
    stage, parent, _ = protected(z=7000, config={"holder": WINDOW}, turret=None)
    known(parent)
    stage.move(1000, "Z", is_absolute=True, is_blocking=False)
    parent.positions[3] = 6000
    if ended == "stopped":
        stage.stopAll()
    else:
        with pytest.raises(StageLimitError, match="holder"):
            stage.move(40000, "Y", is_absolute=True)        # the board is asked: it stands at 6000
        assert not stage._spans
    stage.move(1000, "Z", is_absolute=True, is_blocking=blocking)
    assert z_moves(parent) == [1000, 1000] and parent.positions[3] == 1000


@pytest.mark.parametrize("positions", [(1200, 1200.3), (1200, 1200, 1200, 1200.3)])
def test_a_slow_axis_is_not_taken_for_one_that_stands(positions, monkeypatch):
    monkeypatch.setattr(GuardedStage, "AT_REST_S", 0.2)
    stage, parent, _ = protected(z=1000, config={"holder": WINDOW}, turret=None)
    stage.move(F20, "Z", is_absolute=True, is_blocking=False, speed=1)
    way = itertools.chain(positions, itertools.count(1201))
    stage._guardRead = lambda: {"X": 0.0, "Y": 0.0, "Z": float(next(way)), "A": 0.0}
    stage._guardSettle()
    assert stage._guardRange("Z")[1] == F20


def test_a_command_may_arrive_after_the_stop():
    """The Z move and the Stop come from two threads: the move may be written last."""
    stage, parent, _ = protected(z=1000, config={"holder": WINDOW}, turret=None)
    stage.move(F20, "Z", is_absolute=True, is_blocking=False)
    stage.stopAll()
    starts = time.monotonic() + 0.1
    stage._readDevicePositions = lambda: np.array([0, 0, 0, F20 if time.monotonic() > starts else 1000] + [0] * 6, float)
    with pytest.raises(StageLimitError, match="holder"):
        stage.move(40000, "Y", is_absolute=True)
    assert stage.position["Z"] == F20


def test_steps_that_are_rounded_do_not_add_up():
    """1 µm is 3.2 motor steps: the board goes 3. After 200 of them the books still say where Z is."""
    stage, parent, _ = protected(z=1000, turret=None, stepsizeZ=0.3125)
    parent.positions[3] = 3200
    for _ in range(200):
        stage.move(1, "Z")
    assert parent.positions[3] == 3800 and stage.position["Z"] == pytest.approx(3800 * 0.3125)
    assert not stage._spans


def test_a_move_whose_end_was_not_reported_is_asked_for():
    """uc2rest takes the target for the position as soon as it has sent the move."""
    stage, parent, _ = protected(z=1000, turret=None)
    known(parent)
    send, told = parent.post_json, parent.motor._callback_motor_status

    def post_json(path, payload, **kwargs):     # an end switch, and the message of it gets lost
        parent.motor._callback_motor_status = lambda data: None
        answer = send(path, payload, **kwargs)
        parent.motor._callback_motor_status = told
        if any("position" in s for s in payload.get("motor", {}).get("steppers", [])):
            parent.positions[1] = 4000
        return answer
    parent.post_json = post_json
    stage.move(9000, "X", is_absolute=True)
    assert stage.position["X"] == 4000


def test_a_move_that_was_reported_elsewhere_is_asked_for():
    """It ended early. uc2rest looks once more, and takes the target when that answer gets lost."""
    stage, parent, _ = protected(z=1000, turret=None)
    known(parent)
    send, asked = parent.post_json, []
    parent.serial.is_connected = True

    def post_json(path, payload, **kwargs):
        if path == "/motor_get":
            asked.append(path)
            return NO_ANSWER if len(asked) == 1 else send(path, payload, **kwargs)
        if any("position" in s for s in payload.get("motor", {}).get("steppers", [])):
            parent.positions[1] = 4000
            parent.motor._callback_motor_status({"steppers": [{"stepperid": 1, "position": 4000, "isDone": 1}]})
        return [{"qid": 7, "state": "done"}]
    parent.post_json = post_json
    stage.move(9000, "X", is_absolute=True)
    assert stage.position["X"] == 4000


def test_a_move_to_where_an_axis_stands_is_not_sent():
    """The firmware would never say that it is done."""
    stage, parent, _ = protected(z=1000, turret=None)
    known(parent)
    stage.move((3000, 0), "XY", is_absolute=True)
    stage.move((3000, 500), "XY", is_absolute=True)
    stage.move((3000, 500), "XY", is_absolute=True)
    order = [[(s["stepperid"], s["position"]) for s in p["motor"]["steppers"]] for p in sent_moves(parent)]
    assert order == [[(1, 3000)], [(2, 500)]] and not stage._spans


def test_a_stop_that_gets_out_late_and_hits_the_next_move():
    """It was asked for before that move began. Of the end only the "done" gets through."""
    stage, parent, _ = protected(z=1000, turret=None)
    known(parent)
    send, stop = parent.post_json, stage._motor.stop

    def is_hit(path, payload, **kwargs):
        if path == "/motor_get":
            return send(path, payload, **kwargs)
        parent.positions[1] = 300
        return [{"qid": 7, "state": "done"}]

    def late(*args, **kwargs):
        stage._motor.stop, parent.post_json = stop, is_hit
        stage.move(9000, "X", is_absolute=True)
        parent.post_json = send
        return stop(*args, **kwargs)
    stage._motor.stop = late
    stage.stopAll()
    assert stage.position["X"] == 300


@pytest.mark.parametrize("where, asked", [(0, True), (400, False)])
def test_an_end_that_may_be_the_position_of_another_axis_is_asked_for(where, asked):
    """X ends early, the board takes the turret (at 0) for it, and just there X was sent."""
    stage, parent, _ = protected(z=1000, turret=None)
    stage.move(5000, "X", is_absolute=True)
    parent.sent.clear()
    if asked:
        send, told = parent.post_json, parent.motor._callback_motor_status

        def post_json(path, payload, **kwargs):
            parent.motor._callback_motor_status = lambda data: told({"steppers": [{"stepperid": 1, "position": 0}]})
            answer = send(path, payload, **kwargs)
            parent.motor._callback_motor_status = told
            if path == "/motor_act":
                parent.positions[1] = 2500
            return answer
        parent.post_json = post_json
    stage.move(where, "X", is_absolute=True)
    assert stage.position["X"] == (2500 if asked else where)
    assert asked == any(p["task"] == "/motor_get" for p in parent.sent)     # else a move costs no question


def test_the_second_stop_leaves_alone_what_was_sent_since():
    stage, parent, _ = protected(z=1000, turret=None)
    stops, stop = [], stage._motor.stop

    def then_another_move(axis, **kwargs):
        stops.append(sorted(np.atleast_1d(axis)))
        if len(stops) == 1:
            stage.move(5000, "X", is_absolute=True, is_blocking=False)
        return stop(axis=axis, **kwargs)
    stage._motor.stop = then_another_move
    stage.move((9000, 9000), "XY", is_absolute=True, is_blocking=False)     # just begun: stopped twice
    stage.stopAll()
    assert stops[0] == [0, 1, 2, 3] and 1 not in stops[1] and 2 in stops[1]


def test_the_stops_of_a_joystick_call_do_not_wait_for_its_jogs():
    stage, parent, _ = protected(z=1000)
    stage.moveForever(speed={"X": 1000, "Y": 1000})
    parent.sent.clear()
    end, seen = stage.guardJogEnd, []

    def check(axis, direction):         # may have to wait for the board
        seen.append((axis, {s["stepperid"] for p in parent.sent if "motor" in p for s in p["motor"]["steppers"]
                            if s.get("speed") == 0}))
        return end(axis, direction)
    stage.guardJogEnd = check
    stage.moveForever(speed=(0, 0, 1000, 0))        # A, X, Y, Z: only Y goes on
    assert seen == [("Y", {0, 1, 3})]


def test_two_commands_for_one_axis_may_overtake_each_other(monkeypatch):
    stage, parent, _ = protected(z=1000, turret=None)
    stage.move(6000, "Z", is_absolute=True, is_blocking=False)
    stage._readDevicePositions = lambda: np.array([0, 0, 0, 6000] + [0] * 6, float)     # the first came last
    stage.move(2000, "Z", is_absolute=True)
    assert stage._guardRange("Z")[1] == 6000
    # a relative one counts from where it finds the axis: what follows waits until it got there
    monkeypatch.setattr(GuardedStage, "IN_TRANSIT_S", 0.4)
    stage.move(-3000, "Z", is_blocking=False)
    sent = time.monotonic()
    stage.moveForeverByAxis(speed=5000, axis="Z")
    assert time.monotonic() - sent > 0.35


def test_where_an_axis_was_seen_standing_counts_more_than_where_it_was_sent():
    stage, parent, _ = protected(z=1000, turret=None)
    drive = stage._moveDevice

    def stopped_at_once(*args, **kwargs):
        drive(*args, **kwargs)
        parent.positions[1] = 1234
        stage.stopAll()
        stage._guardSettle()
    stage._moveDevice = stopped_at_once
    stage.move(9000, "X", is_absolute=True, is_blocking=False)
    assert stage.position["X"] == 1234 and not stage._spans


def test_a_scan_of_the_board_goes_on_until_it_says_so(monkeypatch):
    """The motor board runs a scan on its own: it stands still at every picture, and neither a
    Stop nor another move ends it."""
    monkeypatch.setattr(GuardedStage, "IN_TRANSIT_S", 0.0)
    monkeypatch.setattr(GuardedStage, "AT_REST_S", 0.0)
    stage, parent, _ = protected(z=1000, config={"holder": WINDOW}, turret=None)

    def scan():
        stage.start_stage_scanning(xstart=1, xstep=100, nx=3, ystart=1, ystep=20000, ny=3)
        stage.move(0, "Y", is_absolute=True)

    def it_ends():
        scan_ends(stage)

    def goes_on():
        stage.stopAll()
        with pytest.raises(StageLimitError, match="holder"):
            stage.move(F20, "Z", is_absolute=True)

    def is_over():
        stage.move(F20, "Z", is_absolute=True)
        stage.move(1000, "Z", is_absolute=True)

    scan(), goes_on(), it_ends(), is_over()
    scan(), stage.stop_stage_scanning(), goes_on(), it_ends(), is_over()
    monkeypatch.setattr(GuardedStage, "SCAN_ENDS_S", 0.0)
    scan(), stage.stop_stage_scanning(), is_over()          # the board's message got lost


def start_scan(stage, nx, done=None):
    try:
        stage.start_stage_scanning(xstart=1, xstep=100, nx=nx, ystart=1, ystep=100, ny=2)
    except StageLimitError as e:
        done.append(str(e))


def test_a_new_scan_starts_when_the_last_one_has_ended(monkeypatch):
    """The board runs one at a time, and would change the steps of the one under way."""
    stage, parent, _ = protected(z=1000)
    start_scan(stage, 3)
    second = threading.Thread(target=start_scan, args=(stage, 4))
    second.start()
    second.join(0.2)
    assert second.is_alive() and scan_commands(parent) == [3]
    scan_ends(stage)
    second.join(2)
    assert scan_commands(parent) == [3, 4] and len(stage._scans) == 1
    monkeypatch.setattr(GuardedStage, "SCAN_ENDS_S", 0.1)
    stage.stop_stage_scanning()
    start_scan(stage, 5)                # the message of the second one gets lost
    assert scan_commands(parent) == [3, 4, "stop", 5] and len(stage._scans) == 1


@pytest.mark.parametrize("stop", ["stop_stage_scanning", "stopAll"])
def test_a_scan_that_is_stopped_while_it_waits_does_not_start(stop):
    stage, parent, _ = protected(z=1000)
    start_scan(stage, 3)
    refused = []
    second = threading.Thread(target=start_scan, args=(stage, 4, refused))
    second.start()
    second.join(0.2)
    getattr(stage, stop)()
    scan_ends(stage)
    second.join(2)
    assert 4 not in scan_commands(parent) and "stopped before" in refused[0]


def test_a_stop_that_overtakes_the_start_of_a_scan_is_sent_again():
    stage, parent, _ = protected(z=1000)
    before_it_is_sent(parent, stage.stop_stage_scanning)
    start_scan(stage, 3)
    assert scan_commands(parent) == ["stop", 3, "stop"]


def test_without_the_protection_scans_start_as_before():
    stage, parent, _ = protected(z=1000, config={"enabled": False})
    before_it_is_sent(parent, stage.stop_stage_scanning)
    start_scan(stage, 3)
    start_scan(stage, 4)
    assert scan_commands(parent) == ["stop", 3, 4]


def test_a_scan_from_here_counts_from_where_the_stage_may_be():
    """A start of 0 (or less than a step) is where the stage is when the command arrives."""
    stage, parent, _ = protected(z=F20, config={"holder": WINDOW}, turret=None)
    on_its_way(stage, "Y", 2000, 50)
    stage.move(15000, "Y", is_absolute=True, is_blocking=False)
    with pytest.raises(StageLimitError, match="holder"):
        stage.start_stage_scanning(xstep=500, nx=5, ystart=0.1, ystep=500, ny=21)       # 10 mm on from 15 mm
    del stage._guardRead
    parent.positions[2] = 5000.0        # it was stopped there
    stage.stopAll()
    stage.start_stage_scanning(xstep=500, nx=5, ystart=0.1, ystep=500, ny=21)
    assert stage._scans[0].area["Y"] == (5000, 15000)


def test_the_turret_turns_only_below_the_clear_height():
    stage, parent, _ = protected(z=F20, homeAenabled=True, homeDirectionA=-1)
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


def test_a_turret_stopped_between_two_lenses_keeps_them_low():
    stage, parent, _ = protected(z=1000)
    stage._position["A"] = 14000                    # stopped there, nothing moves any more
    assert stage.guardLimit().z == F20 - 1000
    with pytest.raises(StageLimitError, match="choose one first"):
        stage.move(F20, "Z", is_absolute=True)
    stage.move(29000, "A", is_absolute=True)        # to a lens: free again
    stage.move(F4, "Z", is_absolute=True)


def test_single_axis_homing_needs_the_lens_retracted():
    stage, parent, _ = protected(z=F20, homeXenabled=True, homeDirectionX=-1)
    with pytest.raises(StageLimitError, match="Homing X refused"):
        stage.home_x()
    parent.positions = {0: 0, 1: 0, 2: 0, 3: 6500}      # Z was stopped on its way home
    stage.home_z(isBlocking=True)
    with pytest.raises(StageLimitError, match="Homing X refused"):
        stage.home_x()
    parent.positions[3] = 0
    stage.home_z(isBlocking=True)
    stage.home_x(isBlocking=True)
    assert parent.last("home")[0]["stepperid"] == 1


def test_a_homing_without_an_end_switch_that_is_stopped_sets_no_zero():
    """It drives into the mechanical stop. Stopped on the way, that is not where Z is 0."""
    stage, parent, _ = protected(z=5000, homeStepsZ=-9000)
    before_it_is_sent(parent, stage.stopAll)
    with pytest.raises(StageLimitError, match="stopped"):
        stage.home_z(isBlocking=True)
    assert len(z_moves(parent)) == 1 and stage.position["Z"] != 0


def test_z_is_not_homed_towards_the_sample():
    stage, _, _ = stage_with_signal(zTowardSample="positive", homeDirectionZ=1, homeZenabled=True)
    stage.attachObjectiveGuard(make_guard(), (29000, 0))
    with pytest.raises(StageLimitError, match="towards the sample"):
        stage.home_z()


def test_an_unhomed_board_allows_no_way_towards_the_sample():
    stage, parent, _ = protected(z=0)
    stage._motor.homed = {3: False}
    with pytest.raises(StageLimitError, match="Home Z first"):
        stage.move(100, "Z")
    stage.move(-100, "Z")
    stage.move(100, "X")


def test_an_unhomed_board_does_not_turn_the_turret_or_go_under_the_holder():
    stage, parent, _ = protected(z=0)       # the counter starts at 0 again, wherever the lens is
    stage._motor.homed = {3: False}
    with pytest.raises(StageLimitError, match="Home Z first"):
        stage.move(29000, "A")
    with pytest.raises(StageLimitError, match="Home Z first"):
        stage.guardRetract()
    stage.objectiveGuard.configure({"enabled": True, "holder": WINDOW})
    with pytest.raises(StageLimitError, match="Home Z first"):
        stage.move(100, "X")
    assert not sent_moves(parent)
    stage._motor.homed = {3: True}
    stage.move(100, "X")
    stage.move(29000, "A")


def test_transport_position_past_the_limit_needs_the_sample_out():
    stage, parent, _ = protected(transportPositionZ=20000)
    with pytest.raises(StageLimitError):
        stage.moveToTransportPosition()
    assert not sent_moves(parent) and stage.hardLimitsEnabled["Z"] == stage.hardLimitsEnabled["X"]
    stage.moveToTransportPosition(sampleRemoved=True)
    assert 20000 in z_moves(parent)


def test_raster_scans_are_checked_as_a_whole():
    stage, parent, _ = protected(z=F20, config={"holder": WINDOW}, turret=None)
    stage.start_stage_scanning(xstep=500, nx=20, ystep=500, ny=20, nz=1)
    scan_ends(stage)
    with pytest.raises(StageLimitError, match="holder"):
        stage.start_stage_scanning(xstep=500, nx=20, ystep=500, ny=60, nz=1)
    with pytest.raises(StageLimitError, match="too close"):
        stage.start_stage_scanning(xstep=0, nx=1, ystep=0, ny=1, zstep=50, nz=20)
    assert not stage.startStrobeSweep(axis="Y", target=30000)

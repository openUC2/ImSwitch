"""Lens protection: the geometry (model/objective_guard.py) and what the stage makes of it
(positioners/GuardedStage.py), against uc2rest with a fake serial link (no hardware).

The stand in these tests is a FRAME: +Z leads towards the sample, slot 0 a 4x/0.10 with 17.3 mm
of working distance in focus at Z 4156, slot 1 a 20x/0.75 with 1 mm in focus at Z 7166.
"""
import io
import struct

import numpy as np
import pytest

from imswitch.imcontrol._test.unit.test_stage_travel_limits import last_x, sent_moves, stage_with_signal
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

def protected(slot=1, config=None, lens=None, z=0.0, turret=(29000, 0), **props):
    stage, parent, refused = stage_with_signal(zTowardSample="positive", homeDirectionZ=-1, homeZenabled=True, **props)
    guard = make_guard(slot, config, lens)
    stage.attachObjectiveGuard(guard, turret)
    stage._position.update(X=0, Y=0, Z=z, A=turret[slot] if turret and slot is not None else 0)
    parent.sent.clear()
    return stage, parent, refused


def last_z(parent):
    return next(s for p in reversed(parent.sent) if "motor" in p for s in p["motor"]["steppers"]
                if s["stepperid"] == 3 and len(s) > 1)


def z_moves(parent):
    return [s["position"] for p in sent_moves(parent) for s in p["motor"]["steppers"] if s["stepperid"] == 3]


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
    parent.positions = {1: 0, 2: 30000, 3: 5000, 0: 0}              # on its way
    with pytest.raises(StageLimitError, match="under the sample holder"):
        stage.move(F20, "Z", is_absolute=True)
    parent.positions[2] = 0                                         # arrived
    stage.move(F20, "Z", is_absolute=True)


def test_xyz_goes_in_two_steps_where_one_would_cut_the_corner():
    stage, parent, _ = protected(z=5000, config={"holder": WINDOW}, turret=None)
    stage._position["Y"] = 40000
    stage.move((0, 0, F20), "XYZ", is_absolute=True)                # in: XY first, then up
    order = [sorted(s["stepperid"] for s in p["motor"]["steppers"]) for p in sent_moves(parent)]
    assert order == [[1, 2], [3]] and stage.position["Z"] == F20
    parent.sent.clear()
    stage.move((0, 40000, 5000), "XYZ", is_absolute=True)           # out: back first
    order = [sorted(s["stepperid"] for s in p["motor"]["steppers"]) for p in sent_moves(parent)]
    assert order == [[3], [1, 2]]
    with pytest.raises(StageLimitError):
        stage.move((0, 40000, F20), "XYZ", is_absolute=True)


def test_the_turret_turns_only_below_the_clear_height():
    stage, parent, _ = protected(z=F20)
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


def test_single_axis_homing_needs_the_lens_retracted():
    stage, parent, _ = protected(z=F20, homeXenabled=True, homeDirectionX=-1)
    with pytest.raises(StageLimitError, match="Homing X refused"):
        stage.home_x()
    stage.home_z(isBlocking=True)
    stage._position["Z"] = 0
    stage.home_x(isBlocking=True)
    assert parent.last("home")[0]["stepperid"] == 1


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
    stage._spans.clear()
    with pytest.raises(StageLimitError, match="holder"):
        stage.start_stage_scanning(xstep=500, nx=20, ystep=500, ny=60, nz=1)
    with pytest.raises(StageLimitError, match="too close"):
        stage.start_stage_scanning(xstep=0, nx=1, ystep=0, ny=1, zstep=50, nz=20)
    assert not stage.startStrobeSweep(axis="Y", target=30000)

"""The limits of the stand (model/stage_limits.py): the rules and examples of
docs/LIMITS_AND_OBJECTIVE_MODEL.md, without hardware.

Most tests use a FRAME with a 4x/0.20 (20 mm working distance, in focus at 5000) and a 20x/0.75
(1 mm, at 5600), 38 mm apart on the turret, +Z towards the sample.
"""
import io
import json
import struct
from dataclasses import dataclass, field
from typing import List

import numpy as np
import pytest
from dataclasses_json import dataclass_json

from imswitch.imcontrol.model.stage_limits import (FocusPoint, HolderMap, Limits, Objective, Plane, SampleInHolder,
                                                   SampleInPlace, Window, depth_of_field_um, fit_plane, plane_through, suggest_lens)

SPOT = (60000, 40000, 60000, 40000)
HERE = {"X": (60000, 60000), "Y": (40000, 40000), "Z": (5000, 5000), "A": (0, 0)}


def frame(**kwargs):
    x4 = Objective(0, "4x", 4, 0.20, turretA=0, focusZ=5000, workingDistanceMm=20.0, noseDiameterMm=26,
                   cameras={"cam": [[0.86, 0.0, 0.0], [0.0, -0.86, 0.0]]})
    x20 = Objective(1, "20x", 20, 0.75, turretA=38000, focusZ=5600, workingDistanceMm=1.0, noseDiameterMm=22)
    return Limits(**{"travel": {"X": (0, 120000), "Y": (0, 80000), "Z": (0, 12000)}, "towards": 1,
                     "lenses": [x4, x20], **kwargs})


def text(refusal):
    return refusal.text() if refusal else ""


# ------------------------------------------------------------------------------- the one Z limit

@pytest.mark.parametrize("slot", [0, 1, None])
def test_the_lens_that_would_touch_first_sets_the_limit(slot):
    stand = frame()
    bound = stand.zLimit(SPOT, slot)
    assert (bound.z, bound.lens.name, bound.why) == (5600 + 500, "20x", "sample")
    assert stand.refusal(HERE, {"Z": 6100}) is None
    assert "the 20x would come too close to the sample: the limit here is Z 6100 µm" == text(stand.refusal(HERE, {"Z": 6101}))


def test_the_other_way_round():
    stand = frame(towards=-1)
    assert stand.zLimit(SPOT, 1).z == 5600 - 500
    assert stand.refusal(HERE | {"Z": (7000, 7000)}, {"Z": 5100}) is None
    assert text(stand.refusal(HERE | {"Z": (7000, 7000)}, {"Z": 5099}))
    assert stand.refusal(HERE | {"Z": (5000, 5000)}, {"Z": 9000}) is None      # back is always allowed
    assert stand.retractZ(SPOT).z == 5600 - 1000 + 2000


def test_a_pair_that_cannot_work_together_is_named():
    assert frame().unreachable() == []
    x40 = Objective(0, "40x", 40, 0.95, turretA=0, focusZ=5600, workingDistanceMm=0.18)
    x10 = Objective(1, "10x", 10, 0.45, turretA=38000, focusZ=5800, workingDistanceMm=4.0)
    assert Limits({}, 1, [x40, x10]).unreachable() == [x10]     # at its focus the 40x beside it would touch
    assert Limits({}, 1, [x40, x10], inBeam=1).unreachable() == []      # changed by hand: the 40x is not there


def test_the_limit_follows_the_height_of_the_sample():
    # 400 µm higher: the glass may be that much thicker, so half of it is given
    assert frame(above=Plane(c=400, highest=400)).zLimit(SPOT, 1).z == 5600 + 400 + 300
    assert frame(above=Plane(c=400, highest=400), glassUm=0).zLimit(SPOT, 1).z == 5600 + 400 + 500
    # with the glass known (a 1 mm slide) the gap is known too
    assert round(frame(glassUm=1000).zLimit(SPOT, 1).z) == round(5600 + (1000 - 830 / 1.52) / 2)
    assert frame(above=Plane(c=-300, highest=-300)).zLimit(SPOT, 1).z == 5600 - 300 + 500


@pytest.mark.parametrize("glass", [None, 1000])
def test_a_sample_behind_its_slide_leaves_less_room(glass):
    """Tissue on the far side of a 1 mm slide focuses 658 µm further on: the lens is then 340 to
    450 µm from the glass, not 1000."""
    rise = 1000 / 1.52
    touches = 5600 + 1000 + 112     # near face of the slide: 170 µm of the glass are in the working distance
    limit = frame(above=Plane(c=rise, highest=rise), glassUm=glass).zLimit(SPOT, 1).z
    assert 5600 + rise < limit < touches - 150


def test_on_a_tilted_slide_a_lens_is_limited_where_it_stands():
    stand = frame(above=Plane(a=0.01, c=-600, highest=400))     # 10 µm per mm along X
    assert stand.zLimit(SPOT, 1).z == 6100                      # in the beam, level with the reference
    assert stand.zLimit(SPOT, 0).z == 5600 - 380 + 500          # 38 mm to the side it lies 380 µm lower
    assert stand.zLimit((50000, 40000, 60000, 40000), 1).z == 6000      # the lowest on the way


def test_a_lens_that_is_not_fully_known():
    unknown = Objective(0, "?", focusZ=5000)
    assert Limits({}, 1, [unknown]).zLimit(SPOT, 0).z == 5300   # 300 µm, the old focus ceiling
    assert unknown.missing() == ["workingDistanceMm", "cameras"]
    # it follows a lower sample, but never a higher one: how much of that is glass, nobody knows
    assert Limits({}, 1, [unknown], Plane(c=-200, highest=-200)).zLimit(SPOT, 0).z == 5100
    assert Limits({}, 1, [unknown], Plane(c=200, highest=200)).zLimit(SPOT, 0).z == 5300
    # under the frame of the holder it stays as low as if it touched at its focus
    assert Limits({}, 1, [unknown], Window(depthUm=2800)).zLimit(SPOT, 0).z == 5000 - 2800 - 300


def test_without_a_focus_or_a_direction_there_is_no_limit():
    stand = frame()
    for lens in stand.lenses:
        lens.focusZ = None
    assert stand.zLimit(SPOT, 0) is None and stand.retractZ(SPOT) is None and stand.unreachable() == []
    assert stand.refusal(HERE, {"Z": 12000, "A": 38000}) is None
    stand = frame(towards=0)
    assert stand.zLimit(SPOT, 0) is None and stand.refusal(HERE, {"Z": 12000}) is None
    # a focus at 0 is a focus
    stand = frame()
    stand.lenses[1].focusZ = 0.0
    assert stand.zLimit(SPOT, 0).z == 500 and stand.lenses[1].missing() == ["cameras"]


def test_switched_off_only_the_travel_counts():
    stand = frame(protect=False)
    assert stand.refusal(HERE, {"Z": 12000, "A": 38000}) is None
    assert text(stand.refusal(HERE, {"Z": 12001})) == "Z 12001 µm is past the end of its travel at 12000 µm"
    assert stand.zLimit(SPOT, 0).z == 6100      # the page still shows it


# --------------------------------------------------------------------------------- the way there

def test_outside_the_travel():
    stand = frame()
    assert text(stand.refusal(HERE, {"X": 120001})) == "X 120001 µm is past the end of its travel at 120000 µm"
    assert text(stand.refusal(HERE, {"X": 1000, "Y": -1})) == "Y -1 µm is past the end of its travel at 0 µm"
    assert stand.refusal(HERE, {"X": -0.004, "Y": (79000, 80000.01)}) is None       # its ends, rounded
    assert stand.refusal(HERE, {"X": (0, 120000)}) is None and stand.refusal(HERE, {"X": (0, 120001)}).axis == "X"
    del stand.travel["X"]
    assert stand.refusal(HERE, {"X": 1e9}) is None


def test_the_turret_turns_only_with_the_lens_back():
    stand = frame()
    assert stand.retractZ(SPOT).z == 5600 + 1000 - 2000        # 2 mm below where the 20x would touch
    assert text(stand.refusal(HERE, {"A": 38000})) == \
        "the objective can only be changed with Z at 4600 µm or further back (Z is at 5000 µm)"
    assert stand.refusal(HERE, {"A": 900}) is None              # centres the lens in the beam
    back = dict(HERE, Z=(4600, 4600))
    assert stand.refusal(back, {"A": 38000}) is None
    turning = dict(back, A=(0, 38000))                          # between the slots Z stays back
    assert "no objective stands in the beam" in text(stand.refusal(turning, {"Z": 5000}))
    assert stand.refusal(turning, {"Z": 1000}) is None and stand.refusal(turning, {"X": 0}) is None
    assert "no objective stands in the beam" in text(stand.refusal(dict(HERE, A=(9000, 9000)), {"X": 61000}))


def test_the_retract_height_is_as_far_back_as_z_goes():
    assert frame(travel={"Z": (5000, 12000)}).retractZ(SPOT).z == 5000
    assert frame(travel={"Z": (0, 12000)}, retractUm=9000).retractZ(SPOT).z == 0
    # behind its home switch it cannot go either, whichever way it homes
    assert frame(travel={}, zEnd=0.0, retractUm=9000).retractZ(SPOT).z == 0
    assert frame(travel={}, zEnd=12000.0, retractUm=9000, towards=-1).retractZ(SPOT).z == 12000


def test_while_z_was_not_homed_it_only_goes_back():
    stand = frame(homed=False)
    why = "Z was not homed since its motor board started, so the distance to the sample is not known. Home Z first"
    assert text(stand.refusal(HERE, {"Z": 5001})) == why == text(stand.refusal(HERE, {"A": 38000}))
    assert stand.refusal(HERE, {"Z": 100}) is None and stand.refusal(HERE, {"X": 100}) is None
    stand.above = Window([(20000, 10000, 100000, 70000)], 2800.0)
    assert text(stand.refusal(HERE, {"X": 60100})) == why           # it may be in the holder's window


def test_a_turret_at_a_place_that_is_not_known():
    """It was not homed: each lens may be in the beam, and beside it on either side."""
    stand = frame(above=Plane(a=0.01, c=-600, highest=400))         # 10 µm per mm along X
    here = {ax: HERE[ax] for ax in "XYZ"}
    assert stand.limitAt(HERE).z == stand.limitAt(here).z == 5600 - 380 + 500
    assert stand.limitAt(dict(HERE, A=(38000, 38000))).z == 6100    # the 20x is in the beam
    assert "only be changed with Z at" in text(stand.refusal(here, {"A": 38000}))
    assert stand.refusal(dict(here, Z=(1000, 1000)), {"A": 38000}) is None


def test_the_limit_where_the_axes_are():
    stand = frame()
    assert stand.protects and stand.limitAt(HERE).z == 6100
    turning = dict(HERE, A=(0, 38000))
    assert (stand.limitAt(turning).z, stand.limitAt(turning).why) == (4600, "turret")
    assert not frame(protect=False).protects and not frame(towards=0).protects and not frame(lenses=[]).protects


def test_the_loading_position_may_lie_outside_the_travel():
    stand = frame()
    assert stand.refusal(HERE, {"X": -500}).why == "travel" and stand.refusal(HERE, {"X": -500}, travel=False) is None
    assert stand.refusal(HERE, {"X": -500, "Z": 20000}, travel=False).why == "sample"


def test_an_axis_that_is_still_on_its_way_counts_with_every_place_it_may_be_at():
    stand = frame()
    assert stand.refusal(dict(HERE, Z=(5000, 6100)), {"X": 61000}) is None
    late = stand.refusal(dict(HERE, Z=(5000, 6200)), {"X": 61000})      # it may be past the limit already
    assert text(late) == "the 20x would come too close to the sample: the limit there is Z 6100 µm (Z is at 6200 µm)"
    assert late.text(offset=200).endswith("Z 5900 µm (Z is at 6000 µm)")    # as the user counts


def test_a_lens_changed_by_hand_is_alone():
    stand = frame(inBeam=0)
    assert stand.zLimit(SPOT, stand.slotAt(None)).lens.name == "4x" and stand.besideUm == 0
    assert stand.refusal({ax: HERE[ax] for ax in "XYZ"}, {"Z": 12000}) is None


# --------------------------------------------------------------------------------- the holder

def test_under_the_frame_of_the_holder_the_lens_stays_below_it():
    stand = frame(above=Window([(20000, 10000, 100000, 70000)], 2800.0))
    assert stand.zLimit(SPOT, 1).z == 6100                      # the 4x beside the beam is under the frame, far below it
    edge = stand.zLimit((95000, 40000, 95000, 40000), 1)        # the 20x's front reaches under the frame
    assert (edge.z, edge.why) == (5600 + 1000 - 2800 - 300, "holder")
    assert text(stand.refusal(HERE, {"X": 95000})) == \
        "the 20x would reach under the sample holder: the limit there is Z 3500 µm (Z is at 5000 µm)"
    assert stand.retractZ(SPOT).z == 5600 + 1000 - 3100
    stand.above = SampleInHolder(Plane(c=100, highest=100), stand.above)
    assert stand.zLimit(SPOT, 1).z == 5600 + 100 + 450 and stand.zLimit((0, 0, 0, 0), 1).why == "holder"


def test_the_map_shows_the_limit_from_above():
    stand = frame(above=Window([(20000, 10000, 100000, 70000)], 2800.0))
    seen = stand.map((0, 0, 120000, 80000), 3, 3, 1)
    assert seen["x"] == [0, 60000, 120000] and seen["y"] == [0, 40000, 80000]
    assert seen["z"] == [[3500] * 3, [3500, 6100, 3500], [3500] * 3]


# ------------------------------------------------------------------ the sample from focus points

def test_three_points_give_the_tilt():
    plane = plane_through([(x, y, 0.002 * x - 0.001 * y + 50) for x in (0, 40000) for y in (0, 20000)])
    assert (round(plane.a, 6), round(plane.b, 6), round(plane.c, 3), plane.kind, plane.highest) == (0.002, -0.001, 50, "plane", 130)
    assert plane.lowest((0, 0, 40000, 0)) == pytest.approx(50)


def test_a_plane_never_lies_beyond_a_measured_point():
    points = [(x, y, 0) for x in (0, 40000) for y in (0, 20000)] + [(20000, 10000, -90)]
    assert plane_through(points).at(20000, 10000) == pytest.approx(-90)


def test_the_sample_is_nowhere_higher_than_the_highest_point():
    # a slide as it lay in the FRAME (2026-12-23): 34 µm per mm. Three points 5 mm apart say little
    # about the other end of the slide: there it counts as high as the highest of them
    plane = plane_through([(x, y, 0.034 * x) for x, y in ((0, 0), (5000, 0), (0, 5000))])
    assert plane.at(5000, 0) == pytest.approx(170) == plane.at(40000, 0)
    assert plane.at(-10000, 0) == pytest.approx(-340)


def test_points_that_say_nothing_about_a_tilt_give_the_nearest():
    assert plane_through([]).kind == "none"
    assert plane_through([(0, 0, 30), (40000, 0, 10)]) == Plane(0, 0, 10, 10, "offset")
    assert plane_through([(0, 0, 10), (200, 0, -5), (400, 0, 30)]) == Plane(0, 0, -5, -5, "offset", "pointsTooClose")
    steep = [(x, y, 0.06 * x + 7) for x in (0, 20000) for y in (0, 20000)]
    assert plane_through(steep).c == pytest.approx(7) and plane_through(steep).warning == "tooSteep"


def test_a_few_autofocus_results_can_only_lower_the_limit():
    assert plane_through([(0, 0, 300)]).c == 300                    # the operator said so
    assert plane_through([(0, 0, 300)], sure=False).c == 0
    assert plane_through([(0, 0, -300)], sure=False).c == -300
    tilted = [(0, 0, 100), (40000, 0, 200), (0, 20000, 100)]        # three of them agree on a plane
    assert plane_through(tilted, sure=False).at(40000, 0) == pytest.approx(200)


def test_the_sample_in_place_is_known_from_where_it_was_in_focus():
    lenses, sample = frame().lenses, SampleInPlace()
    assert sample.plane(lenses, 1).kind == "none" and not sample.forget()
    sample.add(FocusPoint(0, 0, 5000 + 100, 0))
    sample.add(FocusPoint(40000, 0, 5600 + 500, 1))             # each against the focus of its lens
    sample.add(FocusPoint(0, 20000, 5000 + 100, 0))
    plane = sample.plane(lenses, 1)
    assert plane.kind == "plane" and plane.at(20000, 0) == pytest.approx(300)
    assert sample.plane(lenses, -1).at(20000, 0) == pytest.approx(-300)     # there it is the other way
    sample.add(FocusPoint(40500, 500, 5600 + 100, 1))           # measured again, at the same place
    assert len(sample.points) == 3 and sample.plane(lenses, 1).at(20000, 0) == pytest.approx(100)
    lenses[1].focusZ = None                                     # its point says nothing any more
    assert sample.plane(lenses, 1).kind == "offset"
    sample.glassUm = 1000
    assert sample.forget() and not sample.points and sample.glassUm is None


def found(sample, x, y, z, slot=0):
    sample.add(FocusPoint(x, y, z, slot, sure=False), frame().lenses, 1)
    return sample.plane(frame().lenses, 1)


def test_autofocus_results_in_one_corner_do_not_lift_the_limit():
    sample = SampleInPlace()
    assert found(sample, 0, 0, 5300).at(0, 0) == 0
    sample.add(FocusPoint(0, 0, 5300, 0))                       # the operator says so
    assert sample.plane(frame().lenses, 1).at(0, 0) == 300
    assert found(sample, 100, 0, 5290).at(0, 0) == 290          # does not take the operator's point away
    assert [p.sure for p in sample.points] == [True, False]
    assert sample.plane(frame().lenses, 1, told=True).at(0, 0) == 300


def test_an_autofocus_result_that_does_not_fit_starts_anew():
    sample = SampleInPlace()
    for x, y in ((0, 0), (20000, 0), (0, 20000), (20000, 20000)):       # a slide, tilted by 34 µm per mm
        surface = found(sample, x, y, 5000 + 0.034 * x)
    assert surface.kind == "plane" and surface.at(20000, 0) == pytest.approx(680)
    assert found(sample, 40000, 0, 5000 + 1360 - 150).kind == "plane" and len(sample.points) == 5
    assert found(sample, 30000, 5000, 5000) == Plane()          # another slide: level, and lower there
    assert len(sample.points) == 1
    # before there is a plane, a slide may be tilted: only what no slide can be starts anew
    assert found(sample, 32000, 5000, 4800).at(0, 0) == -200 and len(sample.points) == 2
    assert found(sample, 34000, 5000, 5150).at(0, 0) == 0 and len(sample.points) == 1
    assert found(SampleInPlace(), 0, 0, 5000, slot=7).kind == "none"    # a lens nothing is known about


def test_only_the_last_autofocus_results_are_kept():
    sample = SampleInPlace()
    sample.add(FocusPoint(0, 0, 5000, 0))
    for i in range(150):
        found(sample, 2000 * (i + 1), 0, 5000)
    assert len(sample.points) == 102 and sample.points[0].sure and sample.points[-1].x == 300000


def test_one_plane_fit():
    a, b, c = fit_plane([(x, y, 0.002 * x - 0.001 * y + 50) for x in (60000, 100000) for y in (0, 20000)])
    assert (a, b, c) == (pytest.approx(0.002), pytest.approx(-0.001), pytest.approx(50))


# --------------------------------------------------------------------------------- the lens record

@dataclass_json
@dataclass
class _Slots:
    slots: List[Objective] = field(default_factory=list)


def test_a_record_goes_through_the_setup_file():
    x4 = frame().lenses[0]
    assert round(x4.pixelSizeUm("cam"), 2) == 0.86 and x4.pixelSizeUm("overview") is None and x4.configured
    kept = _Slots([x4, Objective(1)]).to_json()
    assert "slot" not in json.loads(kept)["slots"][0]       # it is the place in the list
    back = _Slots.from_json(kept).slots
    assert back[0] == x4 and not back[1].configured and back[1].focusZ is None
    sparse = _Slots.from_json('{"slots": [{"name": "4x", "magnification": 4}]}', infer_missing=True).slots[0]
    assert sparse.xyOffset == [0, 0] and sparse.cameras == {} and sparse.workingDistanceMm is None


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
    model = box(0, 0, 0, 100, 10, 5) + box(0, 50, 0, 100, 60, 5) + box(0, 0, 0, 10, 60, 5) \
        + box(90, 0, 0, 100, 60, 5) + box(0, 0, -1, 10, 10, 0)
    found = HolderMap.fromStl(stl(model), (50000, 30000), rimDepthUm=3800)
    assert (found.x0, found.y0, found.step, found.depth.shape) == (0, 0, 1000, (60, 100))
    assert found.rim((20000, 20000, 80000, 40000)) == 0
    assert found.rim((20000, 9500, 80000, 40000)) == 2800
    assert found.rim((5000, 5000, 5000, 5000)) == 3800
    assert found.rim((95000, 5000, 95000, 5000)) == 2800
    assert found.rim((-1, 5000, 5000, 5000)) == 3800          # outside: the deepest counts
    mirrored = HolderMap.fromStl(stl(model), (50000, 30000), rimDepthUm=3800, mirrorX=True)
    assert mirrored.rim((95000, 5000, 95000, 5000)) == 3800
    stand = frame(above=found)
    why = lambda y: stand.zLimit((50000, y, 50000, y), 1).why
    assert [why(y) for y in (30000, 38000, 41000)] == ["sample", "sample", "holder"]    # 40 mm window, 22 mm nose: ±9 mm
    assert stand.zLimit((50000, 41000, 50000, 41000), 1).z == 5600 + 1000 - 2800 - 300


def test_holder_map_is_kept(tmp_path):
    HolderMap(1, 2, 500, [[0, 5], [7, 0]]).save(tmp_path / "h.npz")
    again = HolderMap.load(tmp_path / "h.npz")
    assert (again.x0, again.y0, again.step, again.max) == (1, 2, 500, 7)
    with pytest.raises(ValueError, match="STL"):
        HolderMap.fromStl(b"no model", (0, 0), 1)
    with pytest.raises(ValueError, match="in mm"):
        HolderMap.fromStl(stl(box(0, 0, 0, .1, .1, .1)), (0, 0), 1)

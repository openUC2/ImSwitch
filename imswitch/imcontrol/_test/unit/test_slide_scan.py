"""Slide scanner plan: found sections -> a run the experiment engine accepts."""
from dataclasses import replace

import pytest

from imswitch.imcontrol.model import slide_scan as ss
from imswitch.imcontrol.controller.controllers.experiment_controller.models import Experiment

FOV = (600.0, 450.0)
INST = ss.Instrument(fov=FOV, pixel_um=0.12, magnification=20, z=15400.0,
                     sources=["LED", "Laser488"], rgb=True, seconds_per_field=0.5)


def _request(**profile):
    tiles = [{"x": 48000.0 + 540 * i, "y": 30000.0, "iX": i, "iY": 0} for i in range(3)]
    return ss.PlanRequest(
        slides=[
            ss.SlideToScan(slot=2, name="K-0412 HE", blank={"x": 52000.0, "y": 60000.0}, sections=[
                ss.Section(id="tissue1", tiles=tiles, focusPoints=[{"x": 48500, "y": 30000}],
                           areaMm2=1.2),
                ss.Section(id="manual1", bounds={"minX": 49000, "maxX": 50000,
                                                 "minY": 40000, "maxY": 40400}),
            ]),
            ss.SlideToScan(slot=3, sections=[ss.Section(id="tissue1", tiles=tiles[:1])]),
        ],
        profile=ss.ScanProfile(objectiveSlot=1, light="LED", intensity=600, **profile))


def test_the_plan_is_an_experiment_with_one_area_per_section():
    plan = ss.build_plan(_request(), INST, stamp="T1")
    exp = Experiment(**plan["experiment"])                  # what the engine validates
    names = [a.areaName for a in exp.scanAreas]
    assert names == ["K-0412 HE A", "K-0412 HE B", "Slide 3"]
    assert len({a.areaId for a in exp.scanAreas}) == 3     # ids unique, and new per stamp
    assert all(a.areaId.endswith("-T1") for a in exp.scanAreas)
    assert [len(a.positions) for a in exp.scanAreas][0] == 3
    assert exp.scanAreas[0].centerPosition.z == INST.z
    assert plan["total"]["sections"] == 3


def test_light_shading_and_output_come_from_the_profile():
    pv = Experiment(**ss.build_plan(_request(), INST, "T")["experiment"]).parameterValue
    assert pv.illumination == ["LED", "Laser488"] and pv.illuIntensities == [600, 0]
    assert pv.exposureTimes == [None, None]                 # the objective's own exposure
    assert (pv.flatField, pv.flatFieldX, pv.flatFieldY) == (True, 52000.0, 60000.0)
    assert pv.ome_write_zarr and pv.ome_write_stitched_tiff and pv.ome_pyramid
    assert pv.autoFocus is False and pv.speed == 0.0


def test_a_strobed_scan_is_the_strobed_performance_mode():
    for strobed in (False, True):
        pv = ss.build_plan(_request(strobed=strobed), INST, stamp="T1")["experiment"]["parameterValue"]
        assert pv["performanceMode"] is pv["performanceStrobe"] is strobed


def test_the_focus_map_measures_each_sections_own_points():
    exp = Experiment(**ss.build_plan(_request(), INST, "T")["experiment"])
    by_area = {}
    for pt in exp.focusMap.grid_points:
        by_area.setdefault(pt["group_id"], []).append(pt)
    assert exp.focusMap.enabled and exp.focusMap.fit_by_region
    assert set(by_area) == {a.areaId for a in exp.scanAreas}   # a drawn area gets its centre
    assert by_area[exp.scanAreas[0].areaId] == [{"x": 48500, "y": 30000,
                                                 "group_id": exp.scanAreas[0].areaId}]


@pytest.mark.parametrize("w, h, columns, rows", [
    (1000, 400, 1, 1),            # a small area: its centre
    (9000, 5000, 3, 2),
    (25000, 55000, 3, 5),         # a whole slide: never more than 15 points
])
def test_an_area_without_tissue_points_gets_a_focus_grid(w, h, columns, rows):
    points = ss.focus_grid({"minX": 100.0, "maxX": 100.0 + w, "minY": 0.0, "maxY": float(h)})
    xs, ys = sorted({p["x"] for p in points}), sorted({p["y"] for p in points})
    assert (len(xs), len(ys), len(points)) == (columns, rows, columns * rows)
    # half a step from the edges, so no point lies on the border of the area
    assert xs[0] == pytest.approx(100 + w / columns / 2)
    assert ys[-1] == pytest.approx(h - h / rows / 2)


def test_no_focus_map_and_no_shading_when_switched_off():
    plan = ss.build_plan(_request(focus="none", shading=False), INST, "T")
    exp = Experiment(**plan["experiment"])
    assert exp.focusMap is None and exp.parameterValue.flatField is False
    assert all(s["focusPoints"] == 0 for slide in plan["slides"] for s in slide["sections"])


def test_estimates_add_up():
    plan = ss.build_plan(_request(), INST, "T")
    a, b = plan["slides"][0]["sections"]
    assert a["fields"] == 3 and a["seconds"] == pytest.approx(3 * 0.5 + ss.SECONDS_PER_FOCUS_POINT)
    assert plan["total"]["fields"] == 3 + b["fields"] + 1
    assert plan["total"]["bytes"] > 0


def test_a_drawn_area_is_tiled_to_cover_its_bounds():
    b = {"minX": 0.0, "maxX": 2000.0, "minY": 0.0, "maxY": 1000.0}
    tiles = ss.grid_tiles(b, FOV, 0.1)
    xs, ys = [t["x"] for t in tiles], [t["y"] for t in tiles]
    assert min(xs) - FOV[0] / 2 <= 0 and max(xs) + FOV[0] / 2 >= 2000
    assert min(ys) - FOV[1] / 2 <= 0 and max(ys) + FOV[1] / 2 >= 1000
    assert [t["iX"] for t in tiles if t["iY"] == 1] == sorted(
        (t["iX"] for t in tiles if t["iY"] == 1), reverse=True)   # serpentine


def _focused(slot2_focus, inst=INST, **profile):
    request = _request(**profile)
    request.slides[0].focus = ss.SlideFocus(**slot2_focus)
    return Experiment(**ss.build_plan(request, inst, "T")["experiment"])


def test_a_slide_focused_on_its_own_starts_there_and_the_others_at_the_current_z():
    inst = replace(INST, slot=1, focus_z={0: 5500.0, 1: 15400.0})
    exp = _focused({"z": 15480.0, "objectiveSlot": 1}, inst)
    a, b, other = exp.scanAreas
    assert exp.focusMap.start_z == {a.areaId: 15480.0, b.areaId: 15480.0}
    assert (a.centerPosition.z, other.centerPosition.z) == (15480.0, INST.z)
    # without a focus map its own focus is the Z it is scanned at
    exp = _focused({"z": 15480.0, "objectiveSlot": 1}, inst, focus="none")
    assert exp.focusMap is None and exp.scanAreas[0].centerPosition.z == 15480.0


def test_a_focus_measured_with_the_other_objective_moves_by_their_difference():
    inst = replace(INST, slot=1, focus_z={0: 5500.0, 1: 15400.0})
    exp = _focused({"z": 5520.0, "objectiveSlot": 0}, inst)     # 20 µm above the 4x's stored focus
    assert exp.scanAreas[0].centerPosition.z == 15420.0


def test_a_focus_from_before_z_was_reset_is_refused():
    with pytest.raises(ValueError, match="slot 2 .* Focus that slide again"):
        _focused({"z": 5520.0, "objectiveSlot": 0}, replace(INST, z=0.0))


def test_nothing_to_scan_is_refused():
    with pytest.raises(ValueError):
        ss.build_plan(ss.PlanRequest(slides=[ss.SlideToScan(slot=1)],
                                     profile=ss.ScanProfile(objectiveSlot=0)), INST, "T")

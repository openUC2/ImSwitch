"""Aufgaben plates land where the plate map and the plate placement put the wells.

useq runs a plate's rows towards -Y; ImSwitch's stage frame (the plate map, the FRAME) runs
them towards +Y. Read with useq's own convention every well but A1 landed mirrored, and no
rotation of the plan could fix that (2026-12-01).
"""
import pytest
import useq

from imswitch.imcontrol.model import aufgaben as A
from imswitch.imcontrol.model.aufgaben.engine import Run
from imswitch.imcontrol.model.aufgaben.plates import image_position_shifts, plan_well_xy, \
    well_centres
from imswitch.imcontrol.model.aufgaben.simulated import SimulatedMicroscope

SOURCES = ("LED",)
CAP = {"kind": "capture", "channels": [{"config": "LED", "intensity": 10, "exposure": 5}]}


def _plan(**kw):
    return useq.WellPlatePlan(**{"plate": "96-well", "a1_center_xy": (1000.0, 2000.0),
                                 "selected_wells": ([0, 1, 2], [0, 2, 0]), **kw})


def _snap_xy(hw):
    return [(round(c[2]["X"], 3), round(c[2]["Y"], 3)) for c in hw.calls if c[0] == "snap"]


def test_rows_run_along_plus_y_and_the_plate_turns_about_a1():
    plan = _plan()
    assert plan_well_xy(plan, 0, 0) == (1000.0, 2000.0)
    assert plan_well_xy(plan, 1, 2) == pytest.approx((1000 + 18000, 2000 + 9000))   # B3
    turned = _plan(rotation=180)
    assert plan_well_xy(turned, 1, 2) == pytest.approx((1000 - 18000, 2000 - 9000))
    quarter = _plan(rotation=90)   # columns along +Y, rows along -X
    assert plan_well_xy(quarter, 1, 2) == pytest.approx((1000 - 9000, 2000 + 18000))


def test_the_microscopes_placement_wins_unless_the_plan_is_asked_for():
    placed = {"A1": (5.0, 6.0), "B3": (7.0, 8.0), "C1": (9.0, 10.0)}
    known = {"96-well": placed}.get
    wells, source = well_centres(_plan(), "stage", known)
    assert source == "stage" and [(w["x"], w["y"]) for w in wells] == list(placed.values())
    assert [(w["name"], w["row"], w["col"]) for w in wells] == \
        [("A1", 0, 0), ("B3", 1, 2), ("C1", 2, 0)]
    wells, source = well_centres(_plan(), "plan", lambda name: placed)
    assert source == "plan" and (wells[1]["x"], wells[1]["y"]) == pytest.approx((19000, 11000))
    wells, source = well_centres(_plan(), "stage", lambda name: None)   # unknown plate type
    assert source == "plan"


def test_a_well_loop_visits_the_placed_wells():
    placed = {"A1": (100.0, 200.0), "B3": (18100.0, 9200.0), "C1": (100.0, 18200.0)}
    hw = SimulatedMicroscope(sources=SOURCES, plates={"96-well": placed})
    job = A.Job.model_validate({"name": "t", "resources": {
        "plate": {"kind": "well_plate", "plan": _plan().model_dump(mode="json"),
                  "labels": {"B3": "drug"}},
        "cap": CAP}, "tasks": [
        {"id": "wells", "task": "loop_wells", "params": {"plate": "@plate"}, "body": [
            {"id": "snap", "task": "capture", "params": {"channels": "@cap"}}]},
        {"id": "drug", "task": "loop_wells", "params": {"plate": "@plate", "label": "drug"},
         "body": [{"id": "snap2", "task": "capture", "params": {"channels": "@cap"}}]}]})
    run = Run(job, hw)
    run.run(confirmed=True)
    assert run.state == "finished", run.message
    assert _snap_xy(hw) == [(100, 200), (18100, 9200), (100, 18200), (18100, 9200)]


def test_a_plan_placement_reads_a1_and_the_rotation_in_the_stage_frame():
    hw = SimulatedMicroscope(sources=SOURCES, plates={"96-well": {"A1": (0.0, 0.0)}})
    job = A.Job.model_validate({"name": "t", "resources": {
        "plate": {"kind": "well_plate", "placement": "plan",
                  "plan": _plan(rotation=180).model_dump(mode="json")},
        "cap": CAP}, "tasks": [
        {"id": "wells", "task": "loop_wells", "params": {"plate": "@plate"}, "body": [
            {"id": "snap", "task": "capture", "params": {"channels": "@cap"}}]}]})
    run = Run(job, hw)
    run.run(confirmed=True)
    assert run.state == "finished", run.message
    assert _snap_xy(hw) == [(1000, 2000), (-17000, -7000), (1000, -16000)]


def test_an_imported_useq_plate_sequence_is_not_mirrored():
    seq = useq.MDASequence(stage_positions=_plan(well_points_plan=useq.GridRowsColumns(
        rows=1, columns=2, fov_width=100, fov_height=100)),
        channels=[{"config": "LED", "exposure": 5}])
    useq_rows = [round(p.y) for p in seq.stage_positions.selected_well_positions]
    assert useq_rows == [2000, -7000, -16000]   # useq: rows along -Y
    shifts = image_position_shifts(seq.stage_positions)
    assert len(shifts) == 6 and shifts[2] == pytest.approx((0, 18000))   # B3: -7000 -> 11000
    hw = SimulatedMicroscope(sources=SOURCES)
    job = A.Job.model_validate({"name": "t", "tasks": [
        {"id": "mda", "task": "mda", "params": {"sequence": seq.model_dump(mode="json")}}]})
    run = Run(job, hw)
    run.run(confirmed=True)
    assert run.state == "finished", run.message
    ys = sorted({y for _, y in _snap_xy(hw)})
    assert ys == [2000, 11000, 20000]   # rows A, B, C along +Y; the two fields per well kept
    assert len(_snap_xy(hw)) == 6


def test_focus_points_on_a_plate_use_the_placement():
    placed = {"A1": (10.0, 20.0), "B3": (30.0, 40.0), "C1": (50.0, 60.0)}
    hw = SimulatedMicroscope(sources=SOURCES, plates={"96-well": placed})
    af = {"kind": "autofocus", "channel": "LED", "intensity": 50, "range_um": 4, "step_um": 2}
    job = A.Job.model_validate({"name": "t", "resources": {
        "plate": {"kind": "well_plate", "plan": _plan().model_dump(mode="json")},
        "af": af, "fm": {"kind": "focus_map", "method": "constant"}}, "tasks": [
        {"id": "map", "task": "create_focus_map",
         "params": {"focus_map": "@fm", "autofocus": "@af", "plate": "@plate"}}]})
    run = Run(job, hw)
    run.run(confirmed=True)
    assert run.state == "finished", run.message
    moves = [c[1] for c in hw.calls if c[0] == "move" and "X" in c[1]]
    assert [(m["X"], m["Y"]) for m in moves][:3] == list(placed.values())

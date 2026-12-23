"""The list of past runs: what the UI opens as "the result", and how fast the next one will be.

A stitched OME-TIFF lies in its area's own folder. The list looked in the run's folder only, so a
run saved as TIFF had "no image", and nothing to open when it was done.
"""
import json
import types

import pytest

from imswitch.imcommon.model import dirtools
from imswitch.imcontrol.controller.controllers.ExperimentController import ExperimentController
from imswitch.imcontrol.model.slide_scan import scan_pace

RUN = "20261222_095855"


@pytest.fixture
def controller(tmp_path, monkeypatch):
    monkeypatch.setattr(dirtools.UserFileDirs, "getValidatedDataPath", staticmethod(lambda: str(tmp_path)))
    c = ExperimentController.__new__(ExperimentController)
    c.workflow_manager = types.SimpleNamespace(get_status=lambda: {"status": "idle"})
    c._logger = types.SimpleNamespace(info=lambda *a: None, warning=lambda *a: None)
    return c


def _run(tmp_path, run=RUN, name="slidescan", areas=("Slide-2",), zarr=True, tiff=True, times=1):
    folder = tmp_path / "ExperimentController" / run
    folder.mkdir(parents=True)
    (folder / f"{run}_{name}_protocol.json").write_text(json.dumps({"experiment_name": name}))
    for t in range(times):
        for i, area in enumerate(areas):
            stem = f"{run}_{name}{i}_{t}_{name}_{i}_{area}"
            (folder / stem).mkdir()
            if tiff:
                (folder / stem / "stitched.ome.tif").write_bytes(b"II")
            if zarr:
                (folder / f"{stem}.ome.zarr").mkdir()
    return folder


def _timings(frames, wall_s=None, move_s=0.2, exposure_ms=None, **categories):
    parts = {"Move XY": {"n": frames, "sum_s": move_s * frames}, "Acquire": {"n": frames, "sum_s": 0.1 * frames},
             **{k: {"n": 1, "sum_s": v} for k, v in categories.items()}}
    return {"categories": parts, "summary": {"wall_s": wall_s or 0.5 * frames, "frames": frames,
                                             "exposure_ms": exposure_ms}}


def test_a_stitched_tiff_in_its_areas_folder_is_an_image_of_the_run(controller, tmp_path):
    folder = _run(tmp_path, areas=("Slide-2", "Area_1_left"), zarr=False)
    (folder / "flatfield_LED").mkdir()                              # no picture of the sample
    (folder / "flatfield_LED" / "flatfield.ome.tif").write_bytes(b"II")
    images = controller.getExperimentRuns()["runs"][0]["images"]
    assert [(i["area"], i["kind"]) for i in images] == [("Slide-2", "tiff"), ("Area_1_left", "tiff")]
    path = f"/ExperimentController/{RUN}/{RUN}_slidescan0_0_slidescan_0_Slide-2/stitched.ome.tif"
    assert images[0]["path"] == path and (tmp_path / path[1:]).is_file()


def test_the_zarr_of_an_area_comes_first_and_time_points_are_told_apart(controller, tmp_path):
    _run(tmp_path, times=2)
    images = controller.getExperimentRuns()["runs"][0]["images"]
    assert [(i["area"], i["kind"]) for i in images] == [
        ("Slide-2", "zarr"), ("Slide-2 t1", "zarr"), ("Slide-2", "tiff"), ("Slide-2 t1", "tiff")]


def test_an_image_still_being_written_is_not_offered(controller, tmp_path):
    folder = _run(tmp_path, zarr=False, tiff=False)
    (folder / f"{RUN}_slidescan0_0_slidescan_0_Slide-2" / "stitched.ome.tif.part").write_bytes(b"II")
    (folder / f"{RUN}_slidescan0_0_slidescan_0_Slide-2" / ".canvas.ome.zarr").mkdir()
    assert controller.getExperimentRuns()["runs"][0]["images"] == []


def test_the_pace_comes_from_the_newest_run_with_enough_images(controller, tmp_path):
    for day, timings in (("20261220_100000", _timings(400, move_s=0.9)),
                         ("20261221_100000", _timings(300, move_s=0.3)),
                         ("20261222_100000", _timings(15, move_s=2.0)),        # mostly start and end
                         ("20261223_100000", {"categories": {"Illumination": {"n": 1, "sum_s": 1}},
                                              "summary": {"wall_s": 114, "frames": 0}})):  # performance mode
        (_run(tmp_path, day) / "step_timings.json").write_text(json.dumps(timings))
    assert controller.getExperimentRuns(limit=1)["pace"]["moveS"] == pytest.approx(0.3)


def test_a_short_run_is_better_than_none_and_no_run_gives_no_pace(controller, tmp_path):
    assert controller.getExperimentRuns() == {"runs": [], "pace": None}
    (_run(tmp_path) / "step_timings.json").write_text(json.dumps(_timings(15, move_s=2.0)))
    assert controller.getExperimentRuns()["pace"]["images"] == 15


def test_the_pace_leaves_out_what_is_not_part_of_every_field():
    """12-23: 1118 fields at 20x in 524 s, 0.47 s each."""
    pace = scan_pace(_timings(1118, wall_s=523.7, move_s=0.179, exposure_ms=20.0))
    assert pace["moveS"] + pace["imageS"] == pytest.approx(0.468, abs=0.001)
    assert pace["exposureMs"] == 20.0
    # 12-22: the scan stood still for 232 s while its image was written
    busy = scan_pace(_timings(315, wall_s=431.8, move_s=0.175, Save=232.5, Autofocus=20.0, Wait=10.0))
    assert busy["moveS"] + busy["imageS"] == pytest.approx((431.8 - 262.5) / 315, abs=0.001)


def test_a_run_saves_its_own_timings(controller, tmp_path):
    """The next run may start while the image of this one is written; it has its own list."""
    controller._step_timings = [{"name": "Acquire frame", "main_time": 9.0}]     # the next run's
    own = [{"name": "Move to point 0", "main_time": 0.2}, {"name": "Acquire frame", "main_time": 0.1},
           {"name": "Move to point 1", "main_time": 0.4}, {"name": "Acquire frame", "main_time": 0.1}]
    controller._export_step_timings_json(str(tmp_path), own, 1.0, [20.0, None])
    data = json.loads((tmp_path / "step_timings.json").read_text())
    assert data["steps"] == own and data["summary"]["wall_s"] == 1.0
    assert data["summary"]["exposure_ms"] == 20.0
    assert scan_pace(data) == {"images": 2, "moveS": pytest.approx(0.3), "imageS": pytest.approx(0.2),
                               "exposureMs": 20.0}

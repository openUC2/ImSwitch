#!/usr/bin/env python3
"""WP-05 — one region model, one region identifier.

build_scan_regions replaced generate_snake_tiles, whose `centerIndex` was
written three different ways: the area's string id, an integer index, and a
literal 0. Acquisition then resolved the focus map with
`centerIndex or areaName or wellId or "default"` — and 0 is falsy in Python, so
the first region always fell through to the server-global "manual" map, which
outlives the experiment and the sample. That is the out-of-focus scan.

Runs standalone: `.venv/bin/python <this file>`.
"""

import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../.."))

from imswitch.imcontrol.controller.controllers.experiment_controller import scan_plan  # noqa: E402
from imswitch.imcontrol.controller.controllers.experiment_controller.models import (  # noqa: E402
    CenterPosition,
    Experiment,
    NeighborPoint,
    ParameterValue,
    Point,
    ScanArea,
    ScanBounds,
    ScanPosition,
)
from imswitch.imcontrol.model.aufgaben.focus_map import FocusMap  # noqa: E402

PARAMS = ParameterValue(
    timeLapsePeriod=0.0, numberOfImages=1, autoFocus=False,
    autoFocusMin=-1.0, autoFocusMax=1.0, autoFocusStepSize=1.0,
    zStack=False, zStackMin=0.0, zStackMax=0.0,
)


def _builder():
    """build_scan_regions + helpers with a stub logger and stage position."""
    log = types.SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    return types.SimpleNamespace(
        build_scan_regions=lambda exp: scan_plan.build_scan_regions(
            exp, lambda: {"X": 7.0, "Y": 8.0, "Z": 9.0}, log),
        _region_fovs=scan_plan.region_fovs,
        regions_to_areas=scan_plan.regions_to_areas,
    )


def _area(area_id, n=3, z=None):
    return ScanArea(
        areaId=area_id,
        areaName=f"Name {area_id}",
        centerPosition=CenterPosition(x=0.0, y=0.0, z=z),
        bounds=ScanBounds(minX=0, maxX=n, minY=0, maxY=n, width=n, height=n),
        positions=[
            ScanPosition(index=i, x=float(i), y=0.0, z=z, iX=i, iY=0) for i in range(n)
        ],
    )


def test_region_id_is_the_area_id_on_every_fov():
    regions, meta = _builder().build_scan_regions(
        Experiment(name="e", parameterValue=PARAMS, scanAreas=[_area("area_0"), _area("area_1")])
    )
    assert [fov["region_id"] for region in regions for fov in region] == (
        ["area_0"] * 3 + ["area_1"] * 3
    )
    assert set(meta) == {"area_0", "area_1"}
    assert meta["area_0"]["areaName"] == "Name area_0"


def test_region_id_is_always_a_string_and_never_falsy():
    """The literal 0 in the old fallback branch is what broke the lookup."""
    experiment = Experiment(
        name="e", parameterValue=PARAMS,
        pointList=[Point(name="p0", x=0.0, y=0.0), Point(name="p1", x=1.0, y=1.0)],
    )
    regions, _ = _builder().build_scan_regions(experiment)
    ids = [region[0]["region_id"] for region in regions]
    assert ids == ["area_0", "area_1"]
    assert all(isinstance(i, str) and i for i in ids)

    # ... and for the no-coordinates fallback, which used to emit 0.
    regions, meta = _builder().build_scan_regions(
        Experiment(name="e", parameterValue=PARAMS)
    )
    assert regions[0][0]["region_id"] == "current"
    assert (regions[0][0]["x"], regions[0][0]["y"]) == (7.0, 8.0)
    assert meta["current"]["areaName"] == "Current Position"


def test_region_metadata_is_not_copied_onto_every_fov():
    regions, _ = _builder().build_scan_regions(
        Experiment(name="e", parameterValue=PARAMS, scanAreas=[_area("area_0")])
    )
    assert set(regions[0][0]) == {"iterator", "region_id", "iX", "iY", "x", "y", "z"}


def test_z_is_homogeneous_across_a_region():
    """A region has Z on every FOV or on none."""
    stub = _builder()

    with_z = stub.build_scan_regions(
        Experiment(name="e", parameterValue=PARAMS, scanAreas=[_area("a", z=12.5)])
    )[0][0]
    assert [fov["z"] for fov in with_z] == [12.5, 12.5, 12.5]

    without_z = stub.build_scan_regions(
        Experiment(name="e", parameterValue=PARAMS, scanAreas=[_area("a")])
    )[0][0]
    assert all(fov["z"] is None for fov in without_z)

    # One FOV missing Z demotes the whole region rather than mixing the two.
    mixed = _area("a", z=3.0)
    mixed.positions[1].z = None
    mixed.centerPosition.z = None
    partial = stub.build_scan_regions(
        Experiment(name="e", parameterValue=PARAMS, scanAreas=[mixed])
    )[0][0]
    assert all(fov["z"] is None for fov in partial)


def test_z_equals_zero_is_a_real_z():
    """The old code treated z == 0.0 as 'not given'."""
    regions, _ = _builder().build_scan_regions(
        Experiment(name="e", parameterValue=PARAMS, scanAreas=[_area("a", z=0.0)])
    )
    assert [fov["z"] for fov in regions[0]] == [0.0, 0.0, 0.0]


def test_empty_region_raises_naming_itself():
    stub = _builder()
    try:
        stub._region_fovs("area_3", [])
    except ValueError as err:
        assert "area_3" in str(err)
    else:
        raise AssertionError("an empty region must be rejected, not accepted")


def test_bad_coordinate_raises_before_anything_is_stored():
    stub = _builder()
    try:
        stub._region_fovs("area_9", [{"x": 1.0, "y": 2.0}, {"x": None, "y": 2.0}])
    except ValueError as err:
        assert "area_9" in str(err) and "1" in str(err)  # names region and index
    else:
        raise AssertionError("a malformed coordinate must be rejected")


def test_regions_to_areas_matches_the_region_ids():
    """The focus map is stored under these ids and looked up by region_id."""
    stub = _builder()
    experiment = Experiment(
        name="e", parameterValue=PARAMS, scanAreas=[_area("area_0"), _area("area_1")]
    )
    regions, meta = stub.build_scan_regions(experiment)
    areas = stub.regions_to_areas(regions, meta)

    assert [a["areaId"] for a in areas] == ["area_0", "area_1"]
    assert {a["areaId"] for a in areas} == {r[0]["region_id"] for r in regions}
    assert areas[0]["bounds"] == {"minX": 0.0, "maxX": 2.0, "minY": 0.0, "maxY": 0.0}
    assert [(p["x"], p["iX"]) for p in areas[0]["positions"]] == [(0.0, 0), (1.0, 1), (2.0, 2)]


def _raster(keep, dx=0.0):
    """7 x 7 raster of 1 mm fields; ``keep`` says which ones are scanned."""
    return [{"x": dx + 1000.0 * ix, "y": 1000.0 * iy, "iX": ix, "iY": iy}
            for iy in range(7) for ix in range(7) if keep(ix, iy)]


def test_focus_points_stay_on_the_scanned_fields():
    """A grid over a hand-drawn area's bounding box measured bare glass at its corners.
    The plate map previews the same points (plannedFocusGrid.test.js, same example)."""
    bounds = {"minX": 0, "maxX": 6000, "minY": 0, "maxY": 6000}
    grid = FocusMap.generate_grid(bounds, 3, 3)
    round_area = _raster(lambda x, y: (x - 3) ** 2 + (y - 3) ** 2 <= 10)
    assert FocusMap.generate_grid(bounds, 3, 3, fields=[round_area]) == [
        (2000.0, 1000.0), (3000.0, 1000.0), (4000.0, 1000.0),
        (1000.0, 3000.0), (3000.0, 3000.0), (5000.0, 3000.0),
        (1000.0, 4000.0), (3000.0, 5000.0), (5000.0, 4000.0)]
    # a filled rectangle keeps its grid, as does an area without known fields
    assert FocusMap.generate_grid(bounds, 3, 3, fields=[_raster(lambda x, y: True)]) == grid
    assert FocusMap.generate_grid(bounds, 3, 3, fields=[None]) == grid
    # a strip one field wide uses its own fields, each once
    assert FocusMap.generate_grid(bounds, 3, 3, fields=[_raster(lambda x, y: x == y)]) == [
        (0.0, 0.0), (1000.0, 1000.0), (3000.0, 3000.0), (4000.0, 4000.0), (6000.0, 6000.0)]


def test_a_global_focus_grid_misses_the_glass_between_two_areas():
    areas = [_raster(lambda x, y: True, dx=dx) for dx in (0.0, 20000.0)]
    grid = FocusMap.generate_grid({"minX": 0, "maxX": 26000, "minY": 0, "maxY": 6000}, 3, 3,
                                  fields=areas)
    assert len(grid) == 9
    assert all(x <= 6000 or x >= 20000 for x, _ in grid)


def test_neighbour_points_become_one_region_per_center():
    experiment = Experiment(
        name="e", parameterValue=PARAMS,
        pointList=[Point(
            name="p0", x=0.0, y=0.0,
            neighborPointList=[
                NeighborPoint(x=0.0, y=0.0, iX=0, iY=0),
                NeighborPoint(x=1.0, y=0.0, iX=1, iY=0),
            ],
        )],
    )
    regions, meta = _builder().build_scan_regions(experiment)
    assert len(regions) == 1 and len(regions[0]) == 2
    assert all(fov["region_id"] == "area_0" for fov in regions[0])
    assert meta["area_0"]["areaName"] == "p0"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all passed")

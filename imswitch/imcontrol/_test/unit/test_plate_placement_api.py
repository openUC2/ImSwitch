"""Plate placement endpoints of ExperimentController (labware_api.LabwareMixin)."""
import logging
import math
import types

import pytest
from fastapi import HTTPException

from imswitch.imcontrol.controller.controllers.experiment_controller.labware_api import (
    LabwareMixin,
)
from imswitch.imcontrol.controller.controllers.experiment_controller.models import (
    PlatePlacementRequest,
)
from imswitch.imcontrol.model.labware import LabwareManager

PLATE = "corning_384_wellplate_112ul_flat"
LABWARE = LabwareManager()


class Harness(LabwareMixin):
    """The mixin on a bare object; the setup file is never written."""

    def __init__(self, sila_origins=None):
        self._logger = logging.getLogger("test")
        self.labware_manager = LABWARE
        self._setupInfo = types.SimpleNamespace(
            experiment=None, sila2=types.SimpleNamespace(plateOrigins=sila_origins or {}))
        self.saved = []

    def _saveSetupFile(self, what):
        self.saved.append(what)


def well(layout, wid):
    w = next(w for w in layout["wells"] if w["id"] == wid)
    return (w["x"], w["y"])


def close(a, b, tol=1e-6):
    return math.dist(a, b) < tol


def test_default_layout_follows_the_map_rotation():
    c = Harness()
    lay = c.getPlateLayout(PLATE)
    assert lay["width"] == 127760 and lay["firstWell"] == "A1"
    assert close(well(lay, "A1"), (12130, 8990)) and not lay["placement"]["calibrated"]
    assert c.setPlateMapRotation(180) == {"degrees": 180.0} and c.saved
    lay = c.getPlateLayout(PLATE)
    assert close(well(lay, "A1"), (127760 - 12130, 76490))
    assert close(well(lay, "A2"), (127760 - 12130 - 4500, 76490))
    with pytest.raises(HTTPException) as e:
        c.setPlateMapRotation(90)
    assert e.value.status_code == 422


def test_measured_wells_place_the_plate_and_are_kept():
    c = Harness()
    c.setPlateMapRotation(180)
    one = c.setPlatePlacement(PlatePlacementRequest(load_name=PLATE, wells={"a1": [110000, 70000]}))
    assert one["calibrated"] and one["angle_deg"] == 180 and one["method"] == "wells"
    assert close(well(c.getPlateLayout(PLATE), "A24"), (110000 - 23 * 4500, 70000))
    # A second, distant well measures the angle; the stored placement is what the map gets
    p24 = (110000 - 23 * 4500 * math.cos(math.radians(0.3)), 70000 - 15 * 4500)
    two = c.setPlatePlacement(PlatePlacementRequest(
        load_name=PLATE, wells={"A1": [110000, 70000], "P24": list(p24)}))
    assert abs(abs(two["angle_deg"]) - 180) < 1.0 and two["residual_um"] < 30
    assert PLATE in c._setupInfo.experiment.platePlacements
    assert c.getPlatePlacement(PLATE)["a1"] == two["a1"]
    # A single well later keeps the measured angle
    again = c.setPlatePlacement(PlatePlacementRequest(load_name=PLATE, wells={"A1": [110100, 70000]}))
    assert again["angle_deg"] == two["angle_deg"]
    back = c.resetPlatePlacement(PLATE)
    assert not back["calibrated"] and close(tuple(back["a1"]), (127760 - 12130, 76490))


def test_three_rim_points_place_the_first_well():
    c = Harness()
    r = 1650.0
    rim = [[50000 + r * math.cos(a), 40000 + r * math.sin(a)] for a in (0.2, 2.2, 4.4)]
    out = c.setPlatePlacement(PlatePlacementRequest(load_name=PLATE, rim_well="A1", rim_points=rim))
    assert out["method"] == "rim" and close(tuple(out["a1"]), (50000, 40000), tol=1e-3)
    assert abs(out["rimDiameterUm"] - 3300) < 1e-3
    with pytest.raises(HTTPException) as e:
        c.setPlatePlacement(PlatePlacementRequest(load_name=PLATE, rim_well="A1",
                                                  rim_points=[[0, 0], [1, 1], [2, 2]]))
    assert e.value.status_code == 422


def test_typed_wells_resolve_to_stage_positions():
    c = Harness()
    out = c.getPlateWells(PLATE, "A1:A3, P, 24")
    ids = [w["id"] for w in out["wells"]]
    assert out["count"] == len(set(ids)) == 3 + 24 + 16 - 1
    assert ids[:3] == ["A1", "A2", "A3"]
    a3 = next(w for w in out["wells"] if w["id"] == "A3")
    assert close((a3["x"], a3["y"]), (12130 + 9000, 8990))
    with pytest.raises(HTTPException):
        c.getPlateWells(PLATE, "Q99")


def test_a_sila_origin_from_before_is_read_as_the_first_well():
    c = Harness(sila_origins={PLATE: [1000.0, -500.0]})
    pl = c.getPlatePlacement(PLATE)
    assert pl["calibrated"] and pl["method"] == "sila-origin"
    assert close(tuple(pl["a1"]), (12130 + 1000, 76490 - 500))


def test_unknown_plates_are_404():
    with pytest.raises(HTTPException) as e:
        Harness().getPlateLayout("no_such_plate")
    assert e.value.status_code == 404


@pytest.mark.parametrize("name, radius", [
    ("petri_dish_35mm", 17000), ("petri_dish_35mm_window_14mm", 7000),
    ("petri_dish_35mm_window_21mm", 10500)])
def test_a_petri_dish_is_one_round_well_placed_by_its_rim(name, radius):
    c = Harness()
    lay = c.getPlateLayout(name)                          # unmeasured: the middle of the insert
    assert len(lay["wells"]) == 1 and lay["wells"][0]["radius"] == radius
    assert close(well(lay, "A1"), (63880, 42740))
    x, y = 61234.0, 40111.0                               # the dish stands a little off
    rim = [[x + radius * math.cos(a), y + radius * math.sin(a)] for a in (0.2, 2.1, 4.4)]
    c.setPlatePlacement(PlatePlacementRequest(load_name=name, rim_well="A1", rim_points=rim))
    assert close(well(c.getPlateLayout(name), "A1"), (x, y), 1e-3)

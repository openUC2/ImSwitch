"""Plate placement: labware wells -> stage µm, measured from centred wells."""
import math

import pytest

from imswitch.imcontrol.model.labware import LabwareManager
from imswitch.imcontrol.model.labware.placement import (
    PlatePlacement,
    circle_through,
    default_placement,
    fit_placement,
    stage_wells,
    to_stage,
)

PLATE = "corning_384_wellplate_112ul_flat"     # A1 at (12.13, 76.49) mm, pitch 4.5 mm


@pytest.fixture(scope="module")
def lab():
    return LabwareManager().get(PLATE)


def close(a, b, tol=1e-6):
    return math.dist(a, b) < tol


def test_default_placement_puts_a1_at_the_stage_origin_corner(lab):
    pl = default_placement(lab)
    assert close(pl.a1, (12130, 85480 - 76490))
    assert close(to_stage(lab, pl, "A2"), (12130 + 4500, 8990))      # columns along +X
    assert close(to_stage(lab, pl, "B1"), (12130, 8990 + 4500))      # rows along +Y
    assert not pl.calibrated


def test_map_turned_round_turns_the_default_plate(lab):
    pl = default_placement(lab, 180)
    assert close(pl.a1, (127760 - 12130, 76490))
    assert close(to_stage(lab, pl, "A2"), (127760 - 12130 - 4500, 76490))
    assert close(to_stage(lab, pl, "B1"), (127760 - 12130, 76490 - 4500))
    assert close(to_stage(lab, pl, "P24"), (12130, 8990), tol=1e-3)


def test_one_measured_well_takes_the_angle_of_the_map(lab):
    pl = fit_placement(lab, {"A1": (100000.0, 70000.0)}, map_rotation_deg=180)
    assert pl.calibrated and pl.angle_deg == 180
    assert close(to_stage(lab, pl, "A24"), (100000 - 23 * 4500, 70000), tol=1e-6)
    assert pl.residual_um is None


def test_a_measured_well_other_than_a1_still_gives_a1(lab):
    pl = fit_placement(lab, {"C5": (50000.0, 40000.0)})
    assert close(pl.a1, (50000 - 4 * 4500, 40000 - 2 * 4500))


def test_two_wells_measure_the_rotation(lab):
    truth = PlatePlacement(a1=(115000.0, 76000.0), angle_deg=179.4)
    measured = {w: to_stage(lab, truth, w) for w in ("A1", "P24")}
    measured["P24"] = (measured["P24"][0] + 2.0, measured["P24"][1] - 1.0)   # centring error
    pl = fit_placement(lab, measured, map_rotation_deg=0)          # the map angle is ignored
    assert abs(pl.angle_deg - 179.4) < 0.01
    assert math.dist(pl.a1, truth.a1) < 2.0
    assert pl.residual_um < 2.0 and abs(pl.spacing_scale - 1) < 1e-3
    far = stage_wells(lab, pl)["P1"]
    assert math.dist(far, to_stage(lab, truth, "P1")) < 3.0


def test_a_misnamed_second_well_is_refused(lab):
    measured = {"A1": (12130.0, 8990.0), "A24": (12130.0 + 11 * 4500, 8990.0)}   # it was A12
    with pytest.raises(ValueError, match="far apart"):
        fit_placement(lab, measured)
    with pytest.raises(ValueError, match="Unknown wells"):
        fit_placement(lab, {"Z99": (0.0, 0.0)})


def test_three_rim_points_give_the_well_centre():
    centre, r = (1000.0, -2000.0), 1650.0
    rim = [(centre[0] + r * math.cos(a), centre[1] + r * math.sin(a)) for a in (0.3, 2.0, 4.1)]
    c, radius = circle_through(*rim)
    assert close(c, centre, tol=1e-6) and abs(radius - r) < 1e-6
    with pytest.raises(ValueError, match="line"):
        circle_through((0, 0), (1, 1), (2, 2))


def test_placement_survives_the_setup_file(lab):
    pl = fit_placement(lab, {"A1": (1.5, 2.5), "A24": (1.5 + 103500, 2.5)})
    back = PlatePlacement.from_dict(pl.to_dict())
    assert back == pl

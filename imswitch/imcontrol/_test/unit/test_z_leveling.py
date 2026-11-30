"""Focus-plane tilt read as the height difference of the FRAME's two Z lifts."""
import pytest

from imswitch.imcontrol.model.z_leveling import fit_plane, lift_leveling


def _grid(slope_x_um_per_mm, slope_y_um_per_mm, z0=7000.0, noise=None):
    pts = []
    for i, x in enumerate((-20000, 0, 20000)):
        for j, y in enumerate((-12000, 0, 12000)):
            z = z0 + slope_x_um_per_mm * x / 1000 + slope_y_um_per_mm * y / 1000
            if noise:
                z += noise[(3 * i + j) % len(noise)]
            pts.append({"x": x, "y": y, "z": z})
    return pts


def test_the_tilt_measured_on_the_frame_is_a_lift_desync():
    # 2026-11-29 focus map: ~8.6 µm of focus per mm of Y
    r = lift_leveling(_grid(0.2, 8.6))
    assert r["slopeYUmPerMm"] == pytest.approx(8.6)
    assert r["liftDifferenceUm"] == pytest.approx(8.6 * 178, rel=1e-3)   # ~1.5 mm
    assert r["higherLift"] == "+Y"
    assert "re-sync" in r["advice"]


def test_a_small_tilt_is_a_hand_adjustment_with_turns():
    r = lift_leveling(_grid(0.0, -0.2, noise=[0.3, -0.2, 0.1]))
    assert r["liftDifferenceUm"] == pytest.approx(-35.6, abs=3.0)   # the noise moves the fit
    assert r["higherLift"] == "-Y"
    assert r["adjustTurns"] == pytest.approx(abs(r["liftDifferenceUm"]) / (500 * 1.04), abs=0.01)
    assert "lower the -Y lift" in r["advice"]


def test_level_lifts_and_bad_point_sets():
    assert lift_leveling(_grid(1.0, 0.01))["advice"].startswith("level")
    assert lift_leveling([{"x": 0, "y": 0, "z": 1}, {"x": 1, "y": 1, "z": 2}])["status"] == "error"
    collinear = [{"x": 0, "y": y, "z": y * 0.001} for y in (0, 1000, 2000)]
    assert fit_plane(collinear) is None

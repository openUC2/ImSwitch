#!/usr/bin/env python3
"""WP-11 — the focus map must not claim more than its points support.

Two points do not define a plane, nor do three on a line: infinitely many
planes contain them and lstsq quietly returns the minimum-norm one. The fit
then reported "plane, MAE 0.000" — a confident green badge exactly when the
surface was least trustworthy, because the residuals were measured against the
very points that had been fitted.

Runs standalone: `.venv/bin/python <this file>`.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../.."))

from imswitch.imcontrol.model.aufgaben.focus_map import FocusMap, fit_quality_text  # noqa: E402


def _fit(points, method="spline", **kwargs):
    fm = FocusMap(group_id="t", method=method)
    for x, y, z in points:
        fm.add_point(x, y, z)
    return fm, fm.fit(**kwargs)


def test_two_points_do_not_make_a_plane():
    fm, stats = _fit([(0, 0, 10.0), (100, 0, 12.0)])
    assert stats.method == "constant"
    assert stats.fallback_used and "cannot define a tilted plane" in stats.fallback_reason
    # Constant Z everywhere, not a ramp extrapolated off the end of the line.
    assert fm.interpolate(0, 0) == fm.interpolate(5000, 5000) == 11.0


def test_three_collinear_points_do_not_make_a_plane():
    _, stats = _fit([(0, 0, 10.0), (50, 0, 11.0), (100, 0, 12.0)])
    assert stats.method == "constant"
    assert "one line" in stats.fallback_reason


def test_many_collinear_points_do_not_make_a_surface():
    _, stats = _fit([(x, 0.0, 10.0 + x / 100) for x in range(0, 101, 20)])
    assert stats.method == "constant"
    assert "one line" in stats.fallback_reason


def test_three_spread_points_make_a_plane_and_say_what_is_missing():
    fm, stats = _fit([(0, 0, 10.0), (100, 0, 12.0), (0, 100, 14.0)])
    assert stats.method == "plane"
    assert "needs 4" in stats.fallback_reason
    # Exact interpolating plane through the three points.
    assert abs(fm.interpolate(100, 100) - 16.0) < 1e-6


def test_no_error_number_is_reported_below_four_points():
    for points in ([(0, 0, 1.0)],
                   [(0, 0, 1.0), (1, 0, 2.0)],
                   [(0, 0, 1.0), (100, 0, 2.0), (0, 100, 3.0)]):
        _, stats = _fit(points)
        assert stats.mean_abs_error is None, stats
        assert stats.r_squared is None
        assert "not enough points to validate" in fit_quality_text(stats)


def test_error_is_cross_validated_so_an_interpolating_fit_cannot_claim_zero():
    rng = np.random.default_rng(0)
    points = [(x, y, 10 + 0.01 * x + 0.02 * y + rng.normal(0, 0.5))
              for x in range(0, 101, 25) for y in range(0, 101, 25)]

    _, honest = _fit(points)
    _, in_sample = _fit(points, cross_validate=False)

    assert honest.error_is_cross_validated
    assert not in_sample.error_is_cross_validated
    # The spline passes through every point it was given, so the in-sample
    # number is ~0 however wrong the surface is between the points.
    assert in_sample.mean_abs_error < 0.01
    assert honest.mean_abs_error > 0.1
    assert "cross-validated" in fit_quality_text(honest)


def test_constant_method_is_honoured_and_reports_a_real_error():
    _, stats = _fit([(0, 0, 10.0), (100, 0, 12.0), (0, 100, 14.0), (100, 100, 16.0)],
                    method="constant")
    assert stats.method == "constant"
    assert stats.mean_abs_error > 0


def test_z_offset_travels_with_the_fit():
    fm = FocusMap(group_id="t", method="spline", z_offset=5.0)
    for x, y, z in [(0, 0, 10.0), (100, 0, 12.0), (0, 100, 14.0)]:
        fm.add_point(x, y, z)
    stats = fm.fit()
    assert stats.z_offset == 5.0
    assert abs(fm.interpolate(0, 0) - 15.0) < 1e-6


def test_a_map_is_measured_again_for_another_lens_or_another_area():
    """An area is called "area_0" in every experiment. FRAME rig test 2026-12-28 (simulated): the map
    of the 4x was used for the 20x, 2.7 mm out of focus."""
    from types import SimpleNamespace
    from imswitch.imcontrol.controller.controllers.experiment_controller import FocusMapConfig, FocusMapFromPointsRequest
    from imswitch.imcontrol.controller.controllers.experiment_controller.focus_map_api import FocusMapMixin
    from imswitch.imcontrol.model.aufgaben.focus_map import FocusMapManager

    m, turret, measured = FocusMapMixin.__new__(FocusMapMixin), SimpleNamespace(slot=0), []
    silent = SimpleNamespace(**{level: lambda *a: None for level in ("debug", "info", "warning", "error")})
    turret.getCurrentObjective = lambda: (turret.slot, "")
    m._logger, m.focus_map_manager = silent, FocusMapManager(logger=silent)
    m._master = SimpleNamespace(getController={"Objective": turret}.get)
    m.mStage = SimpleNamespace(getPosition=lambda: {"Z": 7000.0})
    m.move_stage_xy = m.move_stage_z = lambda *a, **k: None
    m._autofocus_following_edge = lambda *a: measured.append(turret.slot) or 7000.0 + 2700 * turret.slot

    def scan(x=0, size=100, **config):
        measured.clear()
        area = {"areaId": "area_0", "areaName": "", "bounds": {"minX": x, "maxX": x + size, "minY": 0, "maxY": 100}}
        m._run_focus_map_phase([area], FocusMapConfig(enabled=True, rows=1, cols=2, store_debug_artifacts=False, **config), {})
        return len(measured), round(m.apply_focus_map_z(x, 0, "area_0"))

    assert scan() == (2, 7000)
    assert scan() == (0, 7000)                  # the same again: what was measured is used
    turret.slot = 1
    assert scan() == (2, 9700)
    assert scan(x=5000) == (2, 9700)            # the first area of another experiment
    assert scan(x=5000, size=300) == (2, 9700)  # or a larger one
    assert scan(x=5020, size=100) == (0, 9700)
    turret.slot, kept = 0, [{"x": p.x, "y": p.y, "z": p.z} for p in m.focus_map_manager.get("area_0").points[:1]]
    m.computeFocusMapFromPoints(FocusMapFromPointsRequest(points=kept, group_id="area_0"))
    turret.slot = 1                             # the web app: a point deleted, the rest is still the 20x's
    assert scan(x=5000, size=300) == (0, 9700)
    m.focus_map_manager.clear("area_0")
    m._measure_focus_map_from_points([{"x": 0, "y": 0, "z": 9650}], FocusMapConfig())
    assert scan(use_manual_map=True) == (0, 9650)
    turret.slot = 0                             # the operator's points are those of the lens as well
    assert scan(use_manual_map=True) == (2, 7000)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all passed")


def test_focus_point_search_starts_from_what_the_points_found_not_from_the_last_one():
    """Each point's autofocus window is centred on the median Z found so far.

    FRAME 2026-11-26: every search started where the previous one left the
    stage - after a rejected point that is the edge of its window - and a wrong
    plane (dust/ink on another glass face) walked the next windows off the tissue.
    """
    from imswitch.imcontrol.controller.controllers.experiment_controller.focus_map_api import FocusMapMixin

    m = FocusMapMixin.__new__(FocusMapMixin)
    m._fm_anchor_z, m._fm_found_z = 7456.0, []
    assert m._focus_point_reference_z([]) == 7456.0            # nothing found yet: the operator's focus
    m._fm_found_z = [7300.0, 7400.0, 7350.0]
    assert m._focus_point_reference_z([]) == 7350.0            # new region: what the earlier ones found
    assert m._focus_point_reference_z([7517.0, 7298.0, 7310.0]) == 7310.0   # one outlier cannot drag it
    # a slide focused on its own starts there, not at another slide's focus
    assert m._focus_point_reference_z([], start_z=7520.0) == 7520.0
    assert m._focus_point_reference_z([7510.0], start_z=7520.0) == 7510.0

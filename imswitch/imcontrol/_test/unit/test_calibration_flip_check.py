"""One camera, one flip: objectives whose calibrations disagree are reported.

On the FRAME (2026-11-28) the hand-clicked 20x calibration had a negative Y
scale, the 4x grid calibration none, so every 20x frame was turned upside down
and the stitched scans looked as if their rows were in the wrong order.
"""
from imswitch.imcontrol.controller.controllers.PixelCalibrationController import (
    flip_disagreements)
from imswitch.imcontrol.model.stage_limits import Objective


def _affine(sx, sy):
    return [[sx, 0.0, 0.0], [0.0, sy, 0.0]]


def _lenses(*cameras):
    return [Objective(slot=slot, cameras=known) for slot, known in enumerate(cameras)]


def test_the_frame_case_is_reported():
    warnings = flip_disagreements(_lenses({"WidefieldCamera": _affine(0.598, 0.594)},
                                          {"WidefieldCamera": _affine(0.134, -0.132)}))
    assert len(warnings) == 1
    assert "objective 0 no flip" in warnings[0] and "objective 1 flips Y" in warnings[0]


def test_agreeing_or_single_calibrations_are_fine():
    assert flip_disagreements(_lenses({"Cam": _affine(-1, -1)}, {"Cam": _affine(-0.5, -0.5)})) == []
    assert flip_disagreements(_lenses({"Cam": _affine(1, -1)}, {})) == []
    # a pixel size that was typed in says nothing about the flip
    assert flip_disagreements(_lenses({"Cam": _affine(1, -1)}, {"Cam": 0.32})) == []


def test_each_camera_on_its_own():
    warnings = flip_disagreements(_lenses({"A": _affine(1, 1), "B": _affine(1, 1)},
                                          {"A": _affine(1, 1), "B": _affine(-1, 1)}))
    assert len(warnings) == 1 and warnings[0].startswith("B:")
    assert "objective 1 flips X" in warnings[0]


# --- the signs a calibration stores -------------------------------------------------
import math  # noqa: E402

import numpy as np  # noqa: E402

from imswitch.imcontrol.controller.controllers.PixelCalibrationController import (  # noqa: E402
    PixelCalibrationController)
from imswitch.imcontrol.controller.controllers.camera_stage_mapping.affine_stage_calibration import (  # noqa: E402,E501
    compute_affine_matrix, signed_scales)


def _rot(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s], [s, c]])


def _automatic(A_store):
    """calibrateStageAffine's fit on a 3x3 grid for a camera whose stored matrix is A_store."""
    stage = np.array([[x, y] for x in (-200, 0, 200) for y in (-200, 0, 200)], float)
    registering = np.linalg.solve(A_store, stage.T).T
    return compute_affine_matrix(registering, stage)


def test_a_camera_turned_round_against_the_stage_flips_both_axes():
    # The FRAME after its home corner was swapped (2026-12-01): stage X and Y both reversed.
    # The pixel size alone has no sign, so the image kept its old orientation.
    _, _, m = _automatic(-0.6 * _rot(1.0))
    assert m["scale_x_um_per_pixel"] < 0 and m["scale_y_um_per_pixel"] < 0
    assert math.isclose(abs(m["scale_x_um_per_pixel"]), 0.6, rel_tol=1e-9)
    assert math.isclose(m["rotation_deg"], 1.0, abs_tol=1e-6)
    _, _, m = _automatic(0.6 * _rot(-2.0))
    assert m["scale_x_um_per_pixel"] > 0 and m["scale_y_um_per_pixel"] > 0
    assert math.isclose(m["rotation_deg"], -2.0, abs_tol=1e-6)


def test_a_mirror_flips_one_axis():
    m = signed_scales(np.diag([0.6, -0.59]))
    assert m["scale_x_um_per_pixel"] == 0.6 and m["scale_y_um_per_pixel"] == -0.59
    assert m["rotation_deg"] == 0.0


def test_manual_and_automatic_calibrations_store_the_same_matrix():
    # Clicking a feature gives its displacement in the image; the automatic fit uses the
    # shift that registers the images back (minus that). Both must store one matrix.
    A_store = -0.6 * _rot(1.0)
    content = {ax: -np.linalg.solve(A_store, d) for ax, d in (("x", [100.0, 0]), ("y", [0, 100.0]))}
    seen = {}
    pc = PixelCalibrationController.__new__(PixelCalibrationController)
    pc._defaultDetectorName = lambda: "Cam"
    pc._resolveObjectiveId = lambda objective: "0"
    pc.setCalibrationData = lambda **kw: seen.update(kw) or kw
    PixelCalibrationController.manualFourPointCalibration(
        pc, pointA1X=500, pointA1Y=400, pointA2X=500 + content["x"][0],
        pointA2Y=400 + content["x"][1], movementDistanceXUm=100, pointB1X=500, pointB1Y=400,
        pointB2X=500 + content["y"][0], pointB2Y=400 + content["y"][1], movementDistanceYUm=100)
    np.testing.assert_allclose(np.array(seen["affineMatrix"])[:, :2], A_store, atol=1e-9)
    auto, _, m = _automatic(A_store)
    np.testing.assert_allclose(auto[:, :2], A_store, atol=1e-9)
    assert seen["metrics"]["scale_x_um_per_pixel"] < 0 and m["scale_x_um_per_pixel"] < 0

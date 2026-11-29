"""One camera, one flip: objectives whose calibrations disagree are reported.

On the FRAME (2026-11-28) the hand-clicked 20x calibration had a negative Y
scale, the 4x grid calibration none, so every 20x frame was turned upside down
and the stitched scans looked as if their rows were in the wrong order.
"""
from imswitch.imcontrol.controller.controllers.PixelCalibrationController import (
    flip_disagreements)


def _calib(sx, sy):
    return {"metrics": {"scale_x_um_per_pixel": sx, "scale_y_um_per_pixel": sy}}


def test_the_frame_case_is_reported():
    warnings = flip_disagreements({
        "WidefieldCamera::0": _calib(0.598, 0.594),
        "WidefieldCamera::1": _calib(0.134, -0.132),
    })
    assert len(warnings) == 1
    assert "objective 0 no flip" in warnings[0] and "objective 1 flips Y" in warnings[0]


def test_agreeing_or_single_calibrations_are_fine():
    assert flip_disagreements({"Cam::0": _calib(-1, -1), "Cam::1": _calib(-0.5, -0.5)}) == []
    assert flip_disagreements({"Cam::0": _calib(1, -1)}) == []
    assert flip_disagreements({}) == []


def test_each_camera_on_its_own():
    warnings = flip_disagreements({
        "A::0": _calib(1, 1), "A::1": _calib(1, 1),
        "B::0": _calib(1, 1), "B": _calib(-1, 1),
    })
    assert len(warnings) == 1 and warnings[0].startswith("B:")
    assert "objective default flips X" in warnings[0]

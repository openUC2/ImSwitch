"""White balance on the picture: the white of what is in view (HIK colour camera, no hardware).

FRAME, 2026-12-22: the camera's own Once left the LED at R 197, G 188, B 115 (blue gain 1.39
where 2.29 was needed); the gains themselves do reach the frames."""
import numpy as np
import pytest

from imswitch.imcontrol.model.interfaces.hikcamera import WhiteError, white_of


def test_the_white_of_a_glass_field_is_its_colour():
    frame = np.zeros((400, 600, 3), np.uint8)
    frame[:] = (126, 188, 82)
    frame[150:250, 200:300] = (60, 90, 40)          # a bit of tissue
    r, g, b = white_of(frame)
    assert (round(r), round(g), round(b)) == (126, 188, 82)


def test_the_light_through_a_pinhole_on_black_is_found():
    frame = np.full((400, 600, 3), 8, np.uint8)
    yy, xx = np.mgrid[:400, :600]
    disc = (yy - 200) ** 2 + (xx - 300) ** 2 < 70 ** 2     # ~6 % of the picture
    frame[disc] = (126, 188, 82)
    r, g, b = white_of(frame)
    assert abs(g / r - 188 / 126) < 0.02 and abs(g / b - 188 / 82) < 0.03


def test_clipped_or_dark_pictures_are_refused_with_the_reason():
    clipped = np.zeros((400, 600, 3), np.uint8)
    clipped[:] = (255, 255, 199)                     # the 4x scans of 2026-12-21
    with pytest.raises(WhiteError, match="clipped"):
        white_of(clipped)
    with pytest.raises(WhiteError, match="dark"):
        white_of(np.full((400, 600, 3), 5, np.uint8))

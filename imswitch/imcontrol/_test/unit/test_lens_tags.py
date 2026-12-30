"""The stickers on the lenses: read in a drawn picture of the observation camera, and matched to the
lens list and the turret's slots."""
import logging
import types

import cv2
import numpy as np
import pytest
from fastapi import HTTPException

from imswitch.imcontrol.controller.controllers.ObjectiveController import ObjectiveController
from imswitch.imcontrol.model import lens_tags
from imswitch.imcontrol.model.stage_limits import LENS_LIBRARY, Objective

PX_PER_MM = 14.5        # of the FRAME's camera at the lenses
AXIS = (588, 470)       # the pixel of the optical axis there
OTHER = 235 - AXIS[0]   # the next lens is seen that much further in x: nearer than its 29 mm, it lies deeper


def picture(*stickers):
    """A grey picture, as blurred and noisy as the camera's, with stickers (number, x, y of the centre)."""
    image = np.full((800, 1280), 60, np.uint8)
    side = round(lens_tags.TAG_MM * PX_PER_MM)
    for number, x, y in stickers:
        tag = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(lens_tags.DICTIONARY), number, side)
        tag = cv2.copyMakeBorder(tag, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255) // 2 + 50
        top, left = round(y - tag.shape[0] / 2), round(x - tag.shape[1] / 2)
        image[top:top + tag.shape[0], left:left + tag.shape[1]] = tag
    noise = np.random.default_rng(1).normal(0, 3, image.shape)
    return np.clip(cv2.GaussianBlur(image, (0, 0), 1.8) + noise, 0, 255).astype(np.uint8)


def beside(number, lens_x):
    """The two stickers of a lens, left and right of the glass: the hard case, the inner one of the next lens
    is as near to the axis as half the way."""
    return [(number, AXIS[0] + lens_x + d * PX_PER_MM, AXIS[1]) for d in (-10, 10)]


def controller(image, axis=(AXIS, (AXIS[0] + 16, AXIS[1])), slot=1):
    c = ObjectiveController.__new__(ObjectiveController)
    c._logger = logging.getLogger("test")
    c._configManager = types.SimpleNamespace(slots=[Objective(turretA=29000), Objective(turretA=0)])
    c._currentObjective = slot
    scanner = types.SimpleNamespace(lookAtLenses=lambda: (image, axis))
    c._master = types.SimpleNamespace(getController=lambda name: scanner if name == "SlideScanner" else None)
    return c


def test_every_lens_of_the_list_has_a_number_of_its_own_and_all_values():
    numbers = [lens["tag"] for lens in LENS_LIBRARY]
    assert len(set(numbers)) == len(numbers) and set(numbers) <= set(range(1, 50))
    assert len({lens["id"] for lens in LENS_LIBRARY}) == len(numbers)
    for lens in LENS_LIBRARY:
        assert lens["name"] and lens["immersion"], lens
        assert min(lens[key] for key in ("magnification", "NA", "workingDistanceMm", "noseDiameterMm")) > 0, lens


def test_something_like_a_sticker_without_its_black_frame_is_not_one():
    image, cell = picture((7, 300, 200)), lens_tags.TAG_MM * PX_PER_MM / 6
    assert [tag["tag"] for tag in lens_tags.read_tags(image)] == [7]
    left, top = 300 - 3 * cell, 200 - 3 * cell
    for column in (1, 3):               # two cells of the frame's upper edge are not black
        image[round(top + cell * .3):round(top + cell), round(left + column * cell):round(left + (column + 1) * cell)] = 177
    assert lens_tags.read_tags(image) == []


def test_a_colour_picture_says_number_place_and_size():
    grey = picture((7, 300, 200))
    tag, = lens_tags.read_tags(np.dstack([grey] * 3))
    assert tag["tag"] == 7 and tag["side"] == pytest.approx(5 * PX_PER_MM, abs=2)
    assert (tag["x"], tag["y"]) == pytest.approx((300, 200), abs=1)
    assert lens_tags.read_tags((grey.astype(np.uint16) * 16))[0]["tag"] == 7       # 12 bit
    assert lens_tags.read_tags(picture()) == []


@pytest.mark.parametrize("slot", [0, 1])
def test_both_lenses_are_found_in_their_slots(slot):
    c = controller(picture(*beside(7, 0), *beside(2, OTHER)), slot=slot)
    seen = {tag["slot"]: tag["lens"]["name"] for tag in c.readLensTags()}
    assert seen == {slot: "Nikon Plan Apo λ 20x/0.75", 1 - slot: "Soptop 4x/0.10"}


@pytest.mark.parametrize("seen, there", [
    ([(7, 528, 300, 68), (7, 650, 355, 65), (2, 282, 263, 57)], {7: True, 2: False}),
    ([(7, 955, 307, 70), (7, 1074, 362, 59), (2, 498, 230, 57), (2, 660, 267, 56)], {7: False, 2: True}),
    ([(2, 498, 230, 57)], {2: True}), ([(7, 955, 307, 70)], {7: False})])
def test_the_lens_in_the_beam_is_seen_far_from_the_axis(seen, there):
    """As the camera of the FRAME saw them, 2026-12-30: with the 20x in the beam, then with the 4x."""
    tags = [dict(zip(("tag", "x", "y", "side"), tag)) for tag in seen]
    assert lens_tags.in_beam(tags, ((587.9, 470.5), (604.2, 470.7)), 29) == there


def test_the_light_may_hide_the_lens_in_the_beam():
    seen, = controller(picture(*beside(2, OTHER))).readLensTags()
    assert (seen["tag"], seen["slot"]) == (2, 0)


def test_what_is_not_known_is_left_open():
    image = picture(*beside(7, 0), (49, AXIS[0] + OTHER, AXIS[1]))
    assert {(t["tag"], t["slot"], t["lens"] is None) for t in controller(image).readLensTags()} == {
        (7, 1, False), (49, 0, True)}
    for c in (controller(image, axis=None), controller(image, slot=None)):
        assert {(t["tag"], t["slot"]) for t in c.readLensTags()} == {(7, None), (49, None)}
    c = controller(image)
    c._master = types.SimpleNamespace(getController=lambda name: None)
    with pytest.raises(HTTPException) as e:
        c.readLensTags()
    assert e.value.status_code == 409

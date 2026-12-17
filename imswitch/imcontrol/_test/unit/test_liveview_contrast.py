"""JPEG preview of 16-bit cameras: a dim image is visible with auto contrast."""
import types

import numpy as np

from imswitch.imcontrol.controller.controllers.LiveViewController import JPEGStreamWorker, StreamParams


def _convert(frames, **params):
    worker = JPEGStreamWorker(types.SimpleNamespace(name="cam"), 50, StreamParams(**params))
    return [worker._u16_to_u8_no_alloc(f).copy() for f in frames]


def _dim_frame(level=52):
    frame = np.random.default_rng(0).normal(level, 4.5, (300, 300)).astype(np.uint16)
    frame[100:120, 100:120] += 60
    return frame


def test_a_dim_image_needs_auto_contrast():
    frame = _dim_frame()
    assert np.ptp(_convert([frame])[0]) < 10
    shown = _convert([frame], auto_contrast=True)[0]
    assert shown.min() == 0 and shown.max() == 255
    assert shown[105:115, 105:115].mean() > 3 * shown[:90].mean()


def test_auto_contrast_follows_a_change_of_the_light_at_once():
    shown = _convert([_dim_frame(), _dim_frame(5000)], auto_contrast=True)[1]
    assert shown[:90].mean() < 120 and shown.max() == 255


def test_auto_contrast_survives_a_flat_image():
    assert _convert([np.full((50, 50), 7, np.uint16)], auto_contrast=True)[0].max() == 0

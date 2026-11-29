"""The plate map learns each acquired tile (centre and size, stage µm) while a run goes on."""
import types

import numpy as np

from imswitch.imcontrol.controller.controllers.experiment_controller.frame_saving import (
    FrameSavingMixin)


def _mixin():
    m = types.SimpleNamespace(emitted=[],
                              _last_experiment_dir="/data/ExperimentController/20261128_1200")
    m.sigExperimentTileAcquired = types.SimpleNamespace(emit=m.emitted.append)
    m._announceTileAcquired = types.MethodType(FrameSavingMixin._announceTileAcquired, m)
    return m


def test_a_tile_is_announced_once_with_its_size():
    m = _mixin()
    img = np.zeros((2048, 3072), np.uint8)
    base = {"posX": 100.0, "posY": 200.0, "pixel_size": 0.5, "time_index": 0}
    m._announceTileAcquired(img, dict(base, channel_index=0, z_index=0))
    m._announceTileAcquired(img, dict(base, channel_index=1, z_index=0))   # second channel
    m._announceTileAcquired(img, dict(base, channel_index=0, z_index=3))   # another plane

    assert m.emitted == [{"x": 100.0, "y": 200.0, "w": 1536.0, "h": 1024.0, "t": 0,
                          "run": "20261128_1200"}]

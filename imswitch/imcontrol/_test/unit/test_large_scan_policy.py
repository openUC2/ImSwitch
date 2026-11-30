#!/usr/bin/env python3
"""A scan whose canvas does not fit keeps its tiles and drops the canvas.

Franzi's 2026-09-08 run: 5,726 tiles into one OME-Zarr canvas, then a 130 GiB
pyramid request at the end. The policy lives in OMEWriter.__init__ so every
caller — normal, performance, fast-scan — gets it. Without
IMSWITCH_MAX_CANVAS_GIB the canvas is kept while it fits in half the free disk
space (a fixed 16 GiB dropped every 20x histology canvas). Runs standalone.
"""

import contextlib
import os
import sys
import tempfile
import types
from collections import namedtuple
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../.."))

from imswitch.imcontrol.model.io.ome_writers.ome_writer import (  # noqa: E402
    OMEFileStorePaths, OMEWriter, OMEWriterConfig,
)

TILE = (2048, 2048)
GIB = 1024 ** 3
_Usage = namedtuple("usage", "total used free")


@contextlib.contextmanager
def _disk(free_gib, cap_gib=None):
    """The data disk has ``free_gib`` free; ``cap_gib`` sets IMSWITCH_MAX_CANVAS_GIB."""
    env = {"IMSWITCH_MAX_CANVAS_GIB": str(cap_gib)} if cap_gib is not None else {}
    usage = _Usage(4096 * GIB, 0, int(free_gib * GIB))
    with mock.patch.dict(os.environ, env, clear=False), \
            mock.patch("imswitch.imcontrol.model.io.ome_writers.ome_writer.shutil.disk_usage",
                       return_value=usage):
        if cap_gib is None:
            os.environ.pop("IMSWITCH_MAX_CANVAS_GIB", None)
        yield


def _writer(nx, ny, is_rgb=False, **flags):
    log = []
    logger = types.SimpleNamespace(warning=log.append, info=lambda *a, **k: None,
                                   error=log.append, debug=lambda *a, **k: None)
    cfg = OMEWriterConfig(write_zarr=True, write_stitched_tiff=True, write_tiff=True,
                          write_individual_tiffs=False, **flags)
    paths = OMEFileStorePaths(os.path.join(tempfile.mkdtemp(), "run"))
    w = OMEWriter(paths, TILE, (nx, ny), (0, 0, 2048, 2048), cfg,
                  logger=logger, isRGB=is_rgb)
    return w, log


def test_small_scan_keeps_every_requested_output():
    with _disk(free_gib=200):
        w, _ = _writer(3, 3)                  # 9 tiles, ~75 MB
    assert not w.large_scan
    assert w.config.write_zarr and w.config.write_stitched_tiff
    assert w.config.write_tiff                # exported from the canvas, nothing held in RAM
    assert not w.config.write_individual_tiffs
    w.finalize()


def test_large_scan_drops_every_canvas_and_keeps_tiles():
    with _disk(free_gib=200, cap_gib=16):     # a Pi capped at 16 GiB
        w, log = _writer(60, 40, is_rgb=True)  # 2400 tiles x 12 MB = 29 GiB
    assert w.large_scan
    assert not w.config.write_zarr
    assert not w.config.write_stitched_tiff
    assert not w.config.write_tiff and not w.config.wants_tiff
    assert w.config.write_individual_tiffs   # the one output that scales
    assert w.canvas is None and w.zarr_image is None
    assert any("Large scan" in m and "GiB" in m for m in log)
    w.finalize()


def test_medium_scan_keeps_the_tiff_it_no_longer_holds_in_ram():
    with _disk(free_gib=200):
        w, _ = _writer(12, 12)                # 144 tiles x 8 MB = 1.1 GiB
    assert not w.large_scan
    assert w.config.write_zarr and w.config.write_stitched_tiff and w.config.write_tiff
    w.finalize()


def test_a_20x_slide_canvas_is_kept_when_the_disk_has_room():
    # The FRAME's 2026-11-29 run: 40 x 109 RGB tiles, a 76.6 GiB canvas,
    # 223 GB free. The user asked for OME-Zarr and got only single TIFFs.
    with _disk(free_gib=208):
        w, log = _writer(40, 109, is_rgb=True)
    assert not w.large_scan and w.config.write_zarr and not log
    assert w.zarr_image is not None           # (not finalized: an empty 77 GiB pyramid pass)


def test_a_canvas_that_does_not_fit_on_the_disk_is_dropped():
    with _disk(free_gib=50):                  # 25 GiB budget for a 29 GiB canvas
        w, log = _writer(60, 40, is_rgb=True)
    assert w.large_scan and not w.config.write_zarr and w.config.write_individual_tiffs
    assert any("25.0 GiB" in m for m in log)
    w.finalize()


def test_canvas_bytes_counts_every_dimension():
    w, _ = _writer(2, 2, n_time_points=3, n_channels=2, n_z_planes=5)
    assert w.canvas_bytes() == 3 * 2 * 5 * 2 * 2048 * 2 * 2048 * 2
    w.finalize()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all passed")


def test_pyramid_can_be_left_out_of_the_finalize():
    # "Finalize OME writer ... 99 %" took long on a 20x slide: the pyramid is optional.
    with _disk(free_gib=200):
        w, _ = _writer(2, 2, pyramid=False)
        w.finalize()
    assert w.zarr_image.levels == 1
    with _disk(free_gib=200):
        w, _ = _writer(2, 2)
        w.finalize()
    assert w.zarr_image.levels > 1

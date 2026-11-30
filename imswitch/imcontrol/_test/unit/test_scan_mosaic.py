"""The running scan's picture on the plate map: tiles painted into coarse blocks,
composed into one image only when asked."""
import numpy as np

from imswitch.imcontrol.model.scan_mosaic import ScanMosaic


def test_a_tile_lands_at_its_place_and_the_picture_covers_only_it():
    m = ScanMosaic(block_um=2000, um_per_px=10)
    tile = np.full((2048, 3072, 3), 200, np.uint8)        # 4x tile: 0.6 µm/px, 1.84 x 1.23 mm
    assert m.paint(tile, x_um=1000, y_um=1000, pixel_um=0.6) == 1
    img, (x0, y0, x1, y1) = m.compose(1600)
    assert img.shape[:2] == (123, 184) and img.min() == 200
    assert abs((x0 + x1) / 2 - 1000) <= 10 and abs((y0 + y1) / 2 - 1000) <= 10


def test_tiles_across_block_edges_compose_without_seams():
    m = ScanMosaic(block_um=2000, um_per_px=10)
    for i in range(4):                     # 4 x 1.84 mm in a row, across x = 2000 and 4000
        m.paint(np.full((2048, 3072), 100 + 30 * i, np.uint8), 1000 + 1840 * i, 500, 0.6)
    img, bbox = m.compose(1600)
    assert img.ndim == 2 and img.min() >= 100 and img.shape[1] == 4 * 184
    small, same = m.compose(200)                           # scaled down: long side 200
    # the outermost pixel may blend with the unpainted rest of its block
    assert small.shape[1] == 200 and same == bbox and small[1:-1, 1:-1].min() >= 100


def test_memory_is_capped_and_the_cap_is_reported():
    m = ScanMosaic(block_um=2000, um_per_px=10, max_blocks=2)
    one = np.zeros((1000, 1000), np.uint8)
    assert m.paint(one, 1000, 1000, 1.0) == 1
    assert m.paint(one, 3000, 1000, 1.0) == 1
    assert m.paint(one, 5000, 1000, 1.0) == 0 and m.full
    assert len(m.blocks) == 2


def test_sixteen_bit_tiles_share_one_scale_and_clear_resets():
    m = ScanMosaic()
    rng = np.random.default_rng(0)
    m.paint(rng.integers(1000, 3000, (512, 512)).astype(np.uint16), 0, 0, 1.0)
    m.paint(np.full((512, 512), 6000, np.uint16), 5000, 0, 1.0)   # brighter than the first
    img, _ = m.compose(4096)
    assert img.max() == 255                                       # clipped at the run's range
    m.clear()
    assert m.compose() is None and m.bbox_um() is None

"""The running scan's picture on the plate map: tiles painted into 2 mm blocks."""
import numpy as np

from imswitch.imcontrol.model.scan_mosaic import ScanMosaic


def test_a_tile_lands_in_its_block_at_its_place():
    m = ScanMosaic(block_um=2000, um_per_px=4)
    tile = np.full((2048, 2048), 200, np.uint8)          # 20x tile: 246 µm at 0.12 µm/px
    assert m.paint(tile, x_um=1000, y_um=1000, pixel_um=0.12) == 1
    (block,) = m.take_dirty()
    assert block["key"] == (0, 0) and block["x"] == 1000 and block["widthUm"] == 2000
    img = block["image"]
    assert img.shape == (500, 500)
    painted = np.argwhere(img > 0)
    # 246 µm = ~61 px around the block centre (250, 250)
    assert abs(painted[:, 0].mean() - 250) < 2 and abs(painted[:, 1].mean() - 250) < 2
    assert 58 <= np.ptp(painted[:, 0]) + 1 <= 64
    assert m.take_dirty() == []                          # sent once


def test_a_tile_on_a_block_edge_is_split_and_colour_is_kept():
    m = ScanMosaic(block_um=2000, um_per_px=4)
    rgb = np.zeros((300, 400, 3), np.uint8)
    rgb[..., 0] = 255
    m.paint(rgb, x_um=2000, y_um=-100, pixel_um=1.0)     # straddles x = 2000 and y = 0
    keys = sorted(b["key"] for b in m.take_dirty())
    assert keys == [(0, -1), (0, 0), (1, -1), (1, 0)]
    assert m.blocks[(1, 0)].shape == (500, 500, 3) and m.blocks[(1, 0)][..., 0].max() == 255


def test_sixteen_bit_tiles_share_one_scale():
    m = ScanMosaic()
    rng = np.random.default_rng(0)
    m.paint(rng.integers(1000, 3000, (512, 512)).astype(np.uint16), 0, 0, 1.0)
    m.paint(np.full((512, 512), 6000, np.uint16), 5000, 0, 1.0)   # brighter than the first
    assert m.blocks[(2, -1)].max() == 255                         # clipped at the run's range
    m.clear()
    assert m.blocks == {} and m.take_dirty() == []

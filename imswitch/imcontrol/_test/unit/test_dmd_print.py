"""DMD printing geometry: STL loading, layers, laying the model on the print and the
even-odd fill. No ImSwitch, no hardware."""
import struct

import numpy as np
import pytest

from imswitch.imcontrol.model.dmd_print import (layer_heights, load_stl, orient_model, raft_shape,
                                                slice_layer, tile_shifts)


def box(x0, x1, y0, y1, z0, z1, inward=False):
    """A closed box as 12 triangles."""
    v = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    t = np.array([(q[0], q[1], q[2]) for q in quads] + [(q[0], q[2], q[3]) for q in quads])
    return v[t[:, ::-1] if inward else t]


def binary_stl(tris, header=b"x" * 80):
    body = b"".join(struct.pack("<12fH", 0, 0, 1, *t.ravel(), 0)
                    for t in np.asarray(tris, np.float32))
    return header.ljust(80, b" ") + struct.pack("<I", len(tris)) + body


def ascii_stl(tris):
    facets = "".join("facet normal 0 0 1\n outer loop\n" +
                     "".join(f"  vertex {x:g} {y:g} {z:g}\n" for x, y, z in t) +
                     " endloop\nendfacet\n" for t in tris)
    return f"solid test\n{facets}endsolid test\n".encode()


CUBE_WITH_HOLE = np.concatenate([box(0, 10, 0, 10, 0, 10), box(3, 7, 3, 7, 0, 10, inward=True)])


def test_binary_and_ascii_stl_load_the_same_triangles():
    assert np.allclose(load_stl(binary_stl(CUBE_WITH_HOLE)), CUBE_WITH_HOLE)
    assert np.allclose(load_stl(ascii_stl(CUBE_WITH_HOLE)), CUBE_WITH_HOLE)
    # a binary file whose header starts with "solid" is still binary
    assert np.allclose(load_stl(binary_stl(CUBE_WITH_HOLE, b"solid made by a CAD tool")),
                       CUBE_WITH_HOLE)


def test_layers_sit_in_the_middle_of_each_slab():
    assert np.allclose(layer_heights(0, 10, 1), np.arange(10) + 0.5)
    assert len(layer_heights(0, 10, 3)) == 4  # the last layer is partly empty, not dropped
    assert len(layer_heights(0, np.float32(0.003) * 1000, 1)) == 3  # float32 STL height


def test_cross_section_fills_the_body_and_leaves_the_hole():
    to_px = np.array([[1.0, 0, 15], [0, -1.0, 10]])  # x = y = 0 at pixel (15, 10)
    cube = orient_model(CUBE_WITH_HOLE)
    img = slice_layer(cube, 5.0, to_px, (30, 20))
    assert np.count_nonzero(img) == 100 - 16  # 10x10 px minus the 4x4 hole
    assert img[10, 15] == 0 and img[6, 11] == 255
    assert not slice_layer(cube, 10.5, to_px, (30, 20)).any()  # above the model


def test_model_y_is_up_and_rotation_and_mirror_turn_the_footprint():
    bar = box(0, 8, 0, 2, 0, 1)  # long in x
    um_to_px = np.array([[1.0, 0, 20], [0, -1.0, 20]])
    flat = slice_layer(orient_model(bar), 0.5, um_to_px, (40, 40))
    turned = slice_layer(orient_model(bar, z_deg=90), 0.5, um_to_px, (40, 40))
    rows, cols = np.nonzero(flat)
    assert np.ptp(cols) == 7 and np.ptp(rows) == 1
    rows, cols = np.nonzero(turned)
    assert np.ptp(cols) == 1 and np.ptp(rows) == 7
    # an L: the foot points to +x; mirrored it points to -x, and +y is up in the image
    ell = np.concatenate([box(0, 2, 0, 6, 0, 1), box(2, 6, 0, 2, 0, 1)])
    img = slice_layer(orient_model(ell), 0.5, um_to_px, (40, 40))
    mir = slice_layer(orient_model(ell, mirror=True), 0.5, um_to_px, (40, 40))
    assert img[18, 17] and not img[18, 21] and mir[18, 21] and not mir[18, 17]
    assert img[22, 22] and not img[17, 22]  # the foot (y = 0..2) is at the bottom: +y is up


def test_tiles_put_together_are_the_layer_on_one_large_display():
    cube = orient_model(CUBE_WITH_HOLE * 9)  # 90 x 90 px, on a display of 40 x 30 px
    to_px = np.array([[1.0, 0, 20.3], [0, -1.0, 14.6]])
    x0, y0, x1, y1 = area = (2, 3, 38, 30)   # of which this part prints
    shifts = tile_shifts((20.3 - 45, 14.6 - 45), (20.3 + 45, 14.6 + 45), area, overlap=6)
    assert len(shifts) == 3 * 4 and shifts[2:4] == [(shifts[2][0], y) for _, y in shifts[2:4]]
    large = slice_layer(cube, 5.0, to_px + [[0, 0, 100], [0, 0, 100]], (250, 250))
    covered = np.zeros_like(large)
    for dx, dy in shifts:
        tile = slice_layer(cube, 5.0, to_px - [[0, 0, dx], [0, 0, dy]], (40, 30))
        there = np.s_[100 + dy + y0:100 + dy + y1, 100 + dx + x0:100 + dx + x1]
        assert np.array_equal(tile[y0:y1, x0:x1], large[there])
        covered[there] += 1
    assert covered[large > 0].min() == 1  # nothing is left out
    assert np.all(np.diff(sorted({dx for dx, _ in shifts})) == 36 - 6)  # 6 px in common
    # inside the window nothing moves; a small part beside it is one tile there
    assert tile_shifts((5, 5), (20, 20), area) == [(0, 0)]
    assert tile_shifts((60, 5), (70, 20), area) == [(46, 0)]
    with pytest.raises(ValueError, match="too many"):
        tile_shifts((0, 0), (1e9, 1e9), area)


def test_model_is_turned_about_x_then_y_then_z_and_set_down():
    brick = box(5, 15, 5, 25, 5, 35)  # 10 x 20 x 30, somewhere off the origin

    def size(*deg):
        return np.ptp(orient_model(brick, *deg), axis=(0, 1)).round(6).tolist()
    assert size() == [10, 20, 30] and size(90) == [10, 30, 20] and size(0, 90) == [30, 20, 10]
    assert size(90, 90) == [20, 30, 10]  # x first; y first would give 30 x 10 x 20
    assert size(90, 0, 90) == [30, 10, 20]
    v = orient_model(brick, 30, 40, 50).reshape(-1, 3)
    lo, hi = v.min(axis=0), v.max(axis=0)
    assert np.allclose([lo[2], *(lo + hi)[:2]], 0)  # stands on z = 0, centred in x and y
    # the sense of a turn: +90 about x tips what points to +y up to +z
    spike = np.array([[[-1, 0, 0], [1, 0, 0], [0, 9, 0]]], float)
    assert np.allclose(orient_model(spike, 90)[0, 2], [0, 0, 9])


def test_a_raft_is_wider_than_the_part_and_closed():
    ring = np.zeros((60, 80), np.uint8)
    ring[20:40, 30:50] = 200
    ring[25:35, 35:45] = 0      # a hole
    raft = raft_shape(ring, 4)
    assert raft[30, 40] == 200 and set(np.unique(raft)) == {0, 200}  # closed, as bright as the layer
    rows, cols = np.nonzero(raft)
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (16, 43, 26, 53)
    assert raft[16, 40] and not raft[16, 26]    # round corners
    assert np.count_nonzero(raft_shape(ring, 0)) == 20 * 20          # only closed
    assert not raft_shape(np.zeros((8, 8), np.uint8), 3).any()       # nothing to stand on

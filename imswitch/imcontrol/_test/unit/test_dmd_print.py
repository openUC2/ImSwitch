"""DMD printing geometry: STL loading, layers, the model->display mapping and the
even-odd fill. No ImSwitch, no hardware."""
import struct

import numpy as np

from imswitch.imcontrol.model.dmd_print import (layer_heights, load_stl, model_to_px,
                                                slice_layer)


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
    to_px = model_to_px(CUBE_WITH_HOLE, 0, False, np.array([[1.0, 0, 15], [0, -1.0, 10]]))
    img = slice_layer(CUBE_WITH_HOLE, 5.0, to_px, (30, 20))
    assert np.count_nonzero(img) == 100 - 16  # 10x10 px minus the 4x4 hole
    assert img[10, 15] == 0 and img[6, 11] == 255
    assert not slice_layer(CUBE_WITH_HOLE, 10.5, to_px, (30, 20)).any()  # above the model


def test_model_y_is_up_and_rotation_and_mirror_turn_the_footprint():
    bar = box(0, 8, 0, 2, 0, 1)  # long in x
    um_to_px = np.array([[1.0, 0, 20], [0, -1.0, 20]])
    flat = slice_layer(bar, 0.5, model_to_px(bar, 0, False, um_to_px), (40, 40))
    turned = slice_layer(bar, 0.5, model_to_px(bar, 90, False, um_to_px), (40, 40))
    rows, cols = np.nonzero(flat)
    assert np.ptp(cols) == 7 and np.ptp(rows) == 1
    rows, cols = np.nonzero(turned)
    assert np.ptp(cols) == 1 and np.ptp(rows) == 7
    # an L: the foot points to +x; mirrored it points to -x, and +y is up in the image
    ell = np.concatenate([box(0, 2, 0, 6, 0, 1), box(2, 6, 0, 2, 0, 1)])
    img = slice_layer(ell, 0.5, model_to_px(ell, 0, False, um_to_px), (40, 40))
    mir = slice_layer(ell, 0.5, model_to_px(ell, 0, True, um_to_px), (40, 40))
    assert img[18, 17] and not img[18, 21] and mir[18, 21] and not mir[18, 17]
    assert img[22, 22] and not img[17, 22]  # the foot (y = 0..2) is at the bottom: +y is up

"""Micro 3D printing with a DMD (projection micro-stereolithography): an STL model is cut
into layers, and the DMD projects them one after another while the stage steps Z by the
layer thickness, an inverse z-stack. ``SLMController`` runs the print; this module does
the geometry only and has no ImSwitch imports.

Units: an STL file carries none; the caller scales it to µm (one unit = 1000 µm for mm
files). Layer i (0 = the base, printed at the zero layer) is the cross-section at
z = zmin + (i + 0.5) * dz. ``to_px`` is a 2x3 matrix from model µm to display pixels
(pixel centres at integers, like the camera->display affine). Filling is even-odd along
each pixel row, so holes and several bodies need no closed contours; an open (not
watertight) mesh shows as streaks.
"""
import re
import struct
from typing import Tuple

import numpy as np

_STL_RECORD = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])


def load_stl(data: bytes) -> np.ndarray:
    """Triangles (n, 3, 3) as float64 from a binary or ASCII STL file."""
    n = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else -1
    ascii_like = data[:5].lower() == b"solid" and b"facet" in data[:1024]
    if n > 0 and (len(data) == 84 + 50 * n or not ascii_like and len(data) >= 84 + 50 * n):
        return np.frombuffer(data, _STL_RECORD, count=n, offset=84)["v"].astype(np.float64)
    nums = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)
    if not nums or len(nums) % 3:
        raise ValueError("not an STL file (binary or ASCII) or no triangles in it")
    return np.array(nums, dtype=np.float64).reshape(-1, 3, 3)


def layer_heights(zmin: float, zmax: float, dz: float) -> np.ndarray:
    """Slice heights, one per layer, in the middle of each layer. A rest thinner than
    0.1 % of a layer is no layer (STL stores float32: 0.003 mm reads 3.00000003 µm)."""
    n = max(1, int(np.ceil((zmax - zmin) / dz - 1e-3)))
    return zmin + (np.arange(n) + 0.5) * dz


def model_to_px(tris_um: np.ndarray, rotation_deg: float, mirror: bool,
                um_to_px: np.ndarray) -> np.ndarray:
    """2x3 model µm -> display px: the centre of the model's footprint goes where
    ``um_to_px`` puts (0, 0); turned by ``rotation_deg`` (counter-clockwise seen from +z)
    and mirrored in x first if asked."""
    xy = tris_um[..., :2].reshape(-1, 2)
    centre = (xy.min(axis=0) + xy.max(axis=0)) / 2
    t = np.deg2rad(rotation_deg)
    turn = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    lin = um_to_px[:, :2] @ turn @ np.diag([-1.0 if mirror else 1.0, 1.0])
    return np.hstack([lin, (um_to_px[:, 2] - lin @ centre)[:, None]])


def slice_layer(tris: np.ndarray, z: float, to_px: np.ndarray, size: Tuple[int, int],
                value: int = 255) -> np.ndarray:
    """The cross-section at height ``z`` (unit of ``tris``) as a uint8 frame, ``size`` =
    (width, height) of the display."""
    w, h = size
    below = tris[:, :, 2] <= z
    tri = tris[below.any(axis=1) & ~below.all(axis=1)]  # each has exactly two crossing edges
    if len(tri) == 0:
        return np.zeros((h, w), np.uint8)
    b = tri[:, :, 2] <= z
    a, c = tri, np.roll(tri, -1, axis=1)  # edges 0-1, 1-2, 2-0
    cross = b != np.roll(b, -1, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):  # flat edges: masked out below
        f = (z - a[:, :, 2]) / (c[:, :, 2] - a[:, :, 2])
        pts = a[:, :, :2] + f[:, :, None] * (c[:, :, :2] - a[:, :, :2])
    pts = pts[cross].reshape(-1, 2, 2)
    pts = pts @ to_px[:, :2].T + to_px[:, 2]
    (u0, v0), (u1, v1) = pts[:, 0].T, pts[:, 1].T
    # every pixel row r with min(v) <= r < max(v) meets the segment once
    lo = np.clip(np.ceil(np.minimum(v0, v1)), 0, h).astype(np.int64)
    n = np.clip(np.ceil(np.maximum(v0, v1)), 0, h).astype(np.int64) - lo
    seg = np.repeat(np.arange(len(n)), np.maximum(n, 0))
    if len(seg) == 0:
        return np.zeros((h, w), np.uint8)
    row = lo[seg] + np.arange(len(seg)) - np.repeat(np.cumsum(n) - n, np.maximum(n, 0))
    x = u0[seg] + (row - v0[seg]) * (u1[seg] - u0[seg]) / (v1[seg] - v0[seg])
    col = np.clip(np.ceil(x), 0, w).astype(np.int64)  # first pixel centre right of it
    flips = np.bincount(row * (w + 1) + col, minlength=h * (w + 1)).reshape(h, w + 1)
    inside = np.cumsum(flips[:, :w], axis=1) & 1
    return (inside * int(value)).astype(np.uint8)


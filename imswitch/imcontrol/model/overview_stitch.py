"""Overview camera -> one picture of the slide tray in stage coordinates.

The overview camera is fixed to the stand and the slides move with the stage.
One homography ``H_ref``, fitted from clicked points while the stage stood at
``S_ref``, maps a camera pixel to the stage coordinate of the sample point the
pixel sees. With the stage at ``S`` the same pixel sees ``S - S_ref`` further:

    s = H_ref(p) + (S - S_ref)

So one calibration places every snapshot, and snapshots taken at several stage
positions stitch into one picture in the same micrometres the scan plan uses.
No ImSwitch imports; tested in ``_test/unit/test_overview_stitch.py``.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

MAX_SIDE_PX = 6000      # a picture this large means a bad calibration, not a big tray


def apply(H: np.ndarray, points) -> np.ndarray:
    """Points (N, 2) through the homography ``H``."""
    pts = np.asarray(points, np.float64).reshape(1, -1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, np.float64))[0]


def fit_homography(pixels, stage) -> Tuple[np.ndarray, float]:
    """``H`` (pixel -> stage µm) from at least 4 point pairs, and the RMS error in µm."""
    src = np.asarray(pixels, np.float64).reshape(-1, 2)
    dst = np.asarray(stage, np.float64).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("Need at least 4 points, each with its pixel and its stage position.")
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12:
        raise ValueError("These points do not fix the camera (three of them on one line?).")
    H = H / H[2, 2]
    rms = float(np.sqrt(np.mean(np.sum((apply(H, src) - dst) ** 2, axis=1))))
    return H, rms


def at_stage(H_ref: np.ndarray, stage_ref: Sequence[float], stage: Sequence[float]) -> np.ndarray:
    """The pixel -> stage homography of a snapshot taken with the stage at ``stage``."""
    shift = np.array([[1.0, 0.0, stage[0] - stage_ref[0]],
                      [0.0, 1.0, stage[1] - stage_ref[1]],
                      [0.0, 0.0, 1.0]])
    return shift @ np.asarray(H_ref, np.float64)


def footprint(H: np.ndarray, width: int, height: int) -> np.ndarray:
    """What a snapshot shows: its 4 corners in stage µm (TL, TR, BR, BL of the image)."""
    return apply(H, [[0, 0], [width, 0], [width, height], [0, height]])


def _inner_box(corners: np.ndarray) -> Tuple[float, float, float, float]:
    """An axis-parallel box inside a near-rectangular quad: (minX, maxX, minY, maxY)."""
    xs, ys = np.sort(corners[:, 0]), np.sort(corners[:, 1])
    return float(xs[1]), float(xs[2]), float(ys[1]), float(ys[2])


def capture_positions(H_ref: np.ndarray, stage_ref: Sequence[float], width: int, height: int,
                      area: Dict[str, float], stage_now: Sequence[float],
                      overlap: float = 0.15) -> List[Tuple[float, float]]:
    """Stage positions whose snapshots cover ``area`` (minX, maxX, minY, maxY in µm).

    ``[stage_now]`` when the camera already sees all of it: nothing moves then.
    """
    now = footprint(at_stage(H_ref, stage_ref, stage_now), width, height)
    x0, x1, y0, y1 = _inner_box(now)
    return tile(area, (x0 - stage_now[0], x1 - stage_now[0], y0 - stage_now[1], y1 - stage_now[1]),
                stage_now, overlap)


def tile(area: Dict[str, float], box: Sequence[float], stage_now: Sequence[float],
         overlap: float = 0.15) -> List[Tuple[float, float]]:
    """Stage positions at which ``box`` covers ``area`` (minX, maxX, minY, maxY in µm), in a
    serpentine. ``box`` = (x0, x1, y0, y1): what the camera sees, relative to the stage
    position. ``[stage_now]`` when the box already covers the area there."""
    x0, x1, y0, y1 = (float(v) for v in box)
    sx, sy = float(stage_now[0]), float(stage_now[1])
    if sx + x0 <= area["minX"] and sx + x1 >= area["maxX"] and \
            sy + y0 <= area["minY"] and sy + y1 >= area["maxY"]:
        return [(sx, sy)]
    if x1 <= x0 or y1 <= y0:
        raise ValueError("The calibrated camera field is not a usable rectangle.")
    step_x, step_y = (x1 - x0) * (1 - overlap), (y1 - y0) * (1 - overlap)
    span_x, span_y = area["maxX"] - area["minX"], area["maxY"] - area["minY"]
    nx = max(1, int(np.ceil(max(0.0, span_x - (x1 - x0)) / step_x)) + 1)
    ny = max(1, int(np.ceil(max(0.0, span_y - (y1 - y0)) / step_y)) + 1)
    # first box centre half a box inside the area's corner, the rest a step apart
    cx0 = area["minX"] + (x1 - x0) / 2 if nx > 1 else (area["minX"] + area["maxX"]) / 2
    cy0 = area["minY"] + (y1 - y0) / 2 if ny > 1 else (area["minY"] + area["maxY"]) / 2
    pitch_x = (span_x - (x1 - x0)) / (nx - 1) if nx > 1 else 0.0
    pitch_y = (span_y - (y1 - y0)) / (ny - 1) if ny > 1 else 0.0
    box_cx, box_cy = (x0 + x1) / 2, (y0 + y1) / 2
    positions = []
    for j in range(ny):                                  # serpentine: short stage moves
        cols = range(nx) if j % 2 == 0 else range(nx - 1, -1, -1)
        for i in cols:
            cx, cy = cx0 + i * pitch_x, cy0 + j * pitch_y
            positions.append((float(cx - box_cx), float(cy - box_cy)))
    return positions


def _weight(height: int, width: int) -> np.ndarray:
    """1 at the centre falling to 0 at the border: overlaps fade instead of leaving seams."""
    wy = 1.0 - np.abs(np.linspace(-1.0, 1.0, height, dtype=np.float32))
    wx = 1.0 - np.abs(np.linspace(-1.0, 1.0, width, dtype=np.float32))
    return np.outer(wy, wx) + 1e-3


def stitch(shots: Sequence[Tuple[np.ndarray, Sequence[float]]], H_ref: np.ndarray,
           stage_ref: Sequence[float], upp: float = 50.0,
           bounds: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, Dict[str, float]]:
    """Snapshots ``[(image, (stageX, stageY))]`` -> (uint8 picture, its bounds in µm).

    Pixel (row, col) of the picture covers stage ``minX + col*upp``,
    ``minY + row*upp`` (the prescan overview's convention). ``bounds`` crops to
    a stage rectangle; default: everything any snapshot shows. Parts no snapshot
    shows stay black.
    """
    if not shots:
        raise ValueError("No snapshots to stitch.")
    homographies = [at_stage(H_ref, stage_ref, pos) for _, pos in shots]
    if bounds is None:
        corners = np.vstack([footprint(H, img.shape[1], img.shape[0])
                             for (img, _), H in zip(shots, homographies)])
        bounds = {"minX": float(corners[:, 0].min()), "maxX": float(corners[:, 0].max()),
                  "minY": float(corners[:, 1].min()), "maxY": float(corners[:, 1].max())}
    width, height = canvas_size(bounds, upp)
    to_canvas = np.array([[1.0 / upp, 0.0, -bounds["minX"] / upp],
                          [0.0, 1.0 / upp, -bounds["minY"] / upp],
                          [0.0, 0.0, 1.0]])

    def warp(i, frame, weight):
        M = to_canvas @ homographies[i]
        return (cv2.warpPerspective(frame, M, (width, height), flags=cv2.INTER_LINEAR, borderValue=0),
                cv2.warpPerspective(weight, M, (width, height), flags=cv2.INTER_LINEAR, borderValue=0))

    return compose([img for img, _ in shots], (height, width), warp), dict(bounds)


def canvas_size(bounds: Dict[str, float], upp: float) -> Tuple[int, int]:
    """(width, height) in px of a picture of ``bounds`` at ``upp`` µm/px; refuses a huge one."""
    width = int(np.ceil((bounds["maxX"] - bounds["minX"]) / upp))
    height = int(np.ceil((bounds["maxY"] - bounds["minY"]) / upp))
    if not 0 < width <= MAX_SIDE_PX or not 0 < height <= MAX_SIDE_PX:
        raise ValueError(f"The picture would be {width} x {height} px at {upp} µm/px: "
                         "check the overview camera calibration.")
    return width, height


def compose(images: Sequence[np.ndarray], shape: Tuple[int, int], warp,
            usable: Optional[np.ndarray] = None) -> np.ndarray:
    """Images feathered into one uint8 picture of ``shape`` (rows, cols). ``warp(i, frame,
    weight)`` puts image i (float32, channels last) and its weight on the canvas.
    ``usable`` (camera pixels, bool) leaves the other pixels out of every image."""
    height, width = shape
    colour = any(img.ndim == 3 and img.shape[2] >= 3 for img in images)
    total = np.zeros((height, width, 3 if colour else 1), np.float32)
    weights = np.zeros((height, width, 1), np.float32)
    is8bit = all(img.dtype == np.uint8 for img in images)
    if usable is not None:          # full weight 60 px inside the usable area, none at its edge
        inside = cv2.copyMakeBorder(usable.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        fade = np.minimum(cv2.distanceTransform(inside, cv2.DIST_L2, 5)[1:-1, 1:-1] / 60.0, 1.0).astype(np.float32)
    for i, img in enumerate(images):
        frame = img[..., :3] if img.ndim == 3 else img[..., None]
        if colour and frame.shape[2] == 1:
            frame = np.repeat(frame, 3, axis=2)
        frame = frame.astype(np.float32)
        weight = _weight(*frame.shape[:2]) if usable is None else fade
        warped, w = warp(i, frame, weight)
        total += warped.reshape(total.shape) * w[..., None]
        weights += w[..., None]
    seen = weights[..., 0] > 1e-6
    picture = np.divide(total, weights, out=np.zeros_like(total), where=weights > 1e-6)
    if not is8bit and seen.any():                         # 12/16 bit: one stretch for all
        top = float(np.percentile(picture[seen], 99.8)) or 1.0
        picture = picture * (255.0 / top)
    picture = np.clip(picture, 0, 255).astype(np.uint8)
    return picture if colour else picture[..., 0]

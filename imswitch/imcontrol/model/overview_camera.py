"""Overview camera model: lens distortion and the camera-to-stage mapping, fitted together.

The camera is fixed to the stand, the slides move with the stage. A pixel ``p``, as
the camera delivers it, sees the sample point

    s = S + o,    o = H⁻¹(undistort(p))          (µm; S = the stage position)

- ``undistort``: radial, ``k1`` and ``k2``, about the image centre, the radius in
  units of half the image diagonal;
- ``H``: offset o -> undistorted pixel (homogeneous, ``H[2, 2] = 1``). ``H(0)`` is the
  pixel of the sample point under the objective. The FRAME calibration stores its
  ``H`` this way (``frameCalibration.result.overview.H``); with ``k = 0`` the model is
  that ``H`` alone.

The fit takes pairs (pixel, offset) of one mark that the stage moves across the
field (the stage is the ruler) and fits ``H``, ``k1`` and ``k2`` together with a robust
loss; errors are reported at the slide, in µm. Masks say which camera pixels show a
slide at all, and the capture plans its positions and stitches with them
(docs/OVERVIEW_CAMERA.md §5.1, §5.2). No ImSwitch imports; tests in
``_test/unit/test_overview_camera.py``.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import overview_stitch as ovs


@dataclass
class CameraModel:
    H: np.ndarray                          # offset µm -> undistorted pixel
    size: Tuple[int, int]                  # (width, height) of the frames it was fitted for
    k: Tuple[float, float] = (0.0, 0.0)    # radial distortion
    center: Optional[Tuple[float, float]] = None   # px; default the image centre

    def __post_init__(self):
        H = np.asarray(self.H, np.float64)
        self.H = H / H[2, 2]
        self.size = (int(self.size[0]), int(self.size[1]))
        self.k = (float(self.k[0]), float(self.k[1]))
        if self.center is None:
            self.center = ((self.size[0] - 1) / 2.0, (self.size[1] - 1) / 2.0)

    @property
    def scale(self) -> float:
        """The radius unit of the distortion: half the image diagonal, in px."""
        return 0.5 * float(np.hypot(*self.size))

    @classmethod
    def from_pixel_to_offset(cls, M, size) -> "CameraModel":
        """The model of a plain homography ``M`` (pixel -> offset), as clicked calibrations store it."""
        return cls(np.linalg.inv(np.asarray(M, np.float64)), size)

    @classmethod
    def from_dict(cls, d: Dict) -> "CameraModel":
        return cls(np.asarray(d["H"], np.float64), tuple(d["size"]), tuple(d.get("k") or (0.0, 0.0)),
                   tuple(d["center"]) if d.get("center") else None)

    def to_dict(self) -> Dict:
        return {"H": self.H.tolist(), "k": list(self.k), "center": list(self.center),
                "size": list(self.size)}

    # -- pixels and offsets ----------------------------------------------------------------
    def _radial(self, r2):
        return 1.0 + self.k[0] * r2 + self.k[1] * r2 * r2

    def distort(self, q) -> np.ndarray:
        """Undistorted pixels -> pixels as the camera delivers them."""
        q = np.asarray(q, np.float64).reshape(-1, 2)
        if not any(self.k):
            return q.copy()
        c = np.asarray(self.center)
        x = (q - c) / self.scale
        return c + self.scale * x * self._radial(np.sum(x * x, axis=1, keepdims=True))

    def undistort(self, p) -> np.ndarray:
        """Pixels as the camera delivers them -> undistorted pixels (Newton on the radius)."""
        p = np.asarray(p, np.float64).reshape(-1, 2)
        if not any(self.k):
            return p.copy()
        c = np.asarray(self.center)
        xd = (p - c) / self.scale
        rd = np.linalg.norm(xd, axis=1)
        k1, k2 = self.k
        r = rd.copy()
        for _ in range(12):
            g = r * (1 + k1 * r ** 2 + k2 * r ** 4) - rd
            dg = 1 + 3 * k1 * r ** 2 + 5 * k2 * r ** 4
            r = r - g / np.where(np.abs(dg) > 1e-9, dg, 1e-9)
        ratio = np.divide(r, rd, out=np.ones_like(rd), where=rd > 1e-12)
        return c + self.scale * xd * ratio[:, None]

    def to_pixel(self, offsets) -> np.ndarray:
        """Offsets (sample point - stage position, µm) -> the pixels that see them."""
        o = np.asarray(offsets, np.float64).reshape(1, -1, 2)
        return self.distort(cv2.perspectiveTransform(o, self.H)[0])

    def to_offset(self, pixels) -> np.ndarray:
        """Pixels -> the offsets (µm) of the sample points they see."""
        q = self.undistort(pixels).reshape(1, -1, 2)
        return cv2.perspectiveTransform(q, np.linalg.inv(self.H))[0]

    def monotonic(self) -> bool:
        """The distortion keeps its order out to the image corners (it does not fold)."""
        r = np.linspace(0.0, 1.0, 101)
        return bool(np.all(1 + 3 * self.k[0] * r ** 2 + 5 * self.k[1] * r ** 4 > 0))

    def border(self, n: int = 16) -> np.ndarray:
        """Pixels along the image border (TL -> TR -> BR -> BL): the field's outline,
        sampled because distortion bends the edges."""
        w, h = self.size
        t = np.linspace(0.0, 1.0, n, endpoint=False)
        return np.vstack([np.c_[t * w, np.zeros(n)], np.c_[np.full(n, w), t * h],
                          np.c_[(1 - t) * w, np.full(n, h)], np.c_[np.zeros(n), (1 - t) * h]])


# -- fit --------------------------------------------------------------------------------------
def _normaliser(points) -> np.ndarray:
    """Similarity that takes points to zero mean and unit rms radius."""
    pts = np.asarray(points, np.float64)
    c = pts.mean(axis=0)
    s = float(np.sqrt(np.mean(np.sum((pts - c) ** 2, axis=1)))) or 1.0
    return np.array([[1 / s, 0, -c[0] / s], [0, 1 / s, -c[1] / s], [0, 0, 1]])


def fit(pixels, offsets, size, distortion: bool = True, f_scale_px: float = 1.0,
        outlier_px: float = 3.0) -> Tuple[CameraModel, Dict]:
    """The camera model from pairs (pixel, offset µm) of one mark moved across the field.

    ``H``, ``k1`` and ``k2`` are fitted together (least squares in pixels, soft-L1 loss
    with ``f_scale_px``); points more than ``outlier_px`` off are left out and the
    rest fitted again. Returns the model and its report: points, inliers, rms / max
    error in px and at the slide in µm, the error vector (µm) of every point.
    """
    from scipy.optimize import least_squares

    p = np.asarray(pixels, np.float64).reshape(-1, 2)
    o = np.asarray(offsets, np.float64).reshape(-1, 2)
    need = 6 if distortion else 4
    if len(p) != len(o) or len(p) < need:
        raise ValueError(f"Need at least {need} points, each with its pixel and its offset.")
    H0, _ = cv2.findHomography(o, p, cv2.RANSAC, max(outlier_px, 3.0))
    if H0 is None or not np.all(np.isfinite(H0)):
        raise ValueError("These points do not fix the camera (all on one line?).")
    # the homography's parameters between normalised offsets and normalised pixels
    To, Tp = _normaliser(o), _normaliser(p)
    Tp_inv = np.linalg.inv(Tp)
    Hn0 = Tp @ H0 @ np.linalg.inv(To)
    Hn0 = Hn0 / Hn0[2, 2]

    def model_of(x) -> CameraModel:
        Hn = np.append(x[:8], 1.0).reshape(3, 3)
        k = (x[8], x[9]) if distortion else (0.0, 0.0)
        return CameraModel(Tp_inv @ Hn @ To, size, k)

    def residuals(x, idx):
        r = (model_of(x).to_pixel(o[idx]) - p[idx]).ravel()
        return np.concatenate([r, x[8:10]]) if distortion else r   # k stays small unless the data say so

    x = np.concatenate([Hn0.ravel()[:8], [0.0, 0.0] if distortion else []])
    every = np.arange(len(p))
    x = least_squares(residuals, x, args=(every,), loss="soft_l1", f_scale=f_scale_px,
                      x_scale="jac").x
    err_px = np.linalg.norm(model_of(x).to_pixel(o) - p, axis=1)
    inliers = err_px <= outlier_px
    if need <= inliers.sum() < len(p):
        x = least_squares(residuals, x, args=(np.flatnonzero(inliers),), x_scale="jac").x
        err_px = np.linalg.norm(model_of(x).to_pixel(o) - p, axis=1)
        inliers = err_px <= outlier_px
    model = model_of(x)
    if not model.monotonic():
        raise ValueError(f"The fitted lens distortion folds over (k = {model.k}): "
                         "the points do not reach far enough into the field.")
    err_um = model.to_offset(p) - o
    norm_um = np.linalg.norm(err_um, axis=1)

    def rms(v):
        return float(np.sqrt(np.mean(v ** 2))) if len(v) else None

    return model, {"nPoints": int(len(p)), "nInliers": int(inliers.sum()),
                   "rmsPx": rms(err_px[inliers]), "maxPx": float(err_px[inliers].max()) if inliers.any() else None,
                   "rmsUm": rms(norm_um[inliers]),
                   "maxUm": float(norm_um[inliers].max()) if inliers.any() else None,
                   "k": list(model.k), "errorUm": err_um.tolist(), "inliers": inliers.tolist()}


def pixel_size_um(model: CameraModel, pixel) -> Tuple[float, float]:
    """µm per pixel along the image's x and y at ``pixel`` (1 px steps mapped to the slide)."""
    u, v = float(pixel[0]), float(pixel[1])
    o = model.to_offset([[u, v], [u + 1, v], [u, v + 1]])
    return float(np.linalg.norm(o[1] - o[0])), float(np.linalg.norm(o[2] - o[0]))


# -- masks ------------------------------------------------------------------------------------
def masks_from_sweep(frames: Sequence[np.ndarray], saturated: float = 250.0, glare_share: float = 0.25,
                     still: float = 8.0) -> Dict[str, np.ndarray]:
    """Masks from overview frames taken while the stage moves an empty slot through the
    field (M2): per pixel min / max / mean, and
    - ``glare``: saturated in at least ``glare_share`` of the frames (the lamp mirrored in
      the glass, or the module's LEDs: it stays put while the slide moves);
    - ``blocked``: never changes by more than ``still`` grey levels although the stage
      moved: the stand in front of the slide (the diffuser, the lamp head, objective
      barrels);
    - ``usable``: neither.
    8-bit grey levels (colour frames are averaged); thresholds to be set from M2's frames."""
    stack = np.stack([np.asarray(f, np.float32).mean(axis=2) if np.ndim(f) == 3 else np.asarray(f, np.float32)
                      for f in frames])
    lo, hi = stack.min(axis=0), stack.max(axis=0)
    glare = (stack >= saturated).mean(axis=0) >= glare_share
    blocked = ((hi - lo) <= still) & ~glare
    kernel = np.ones((5, 5), np.uint8)
    usable = (~glare & ~blocked).astype(np.uint8)
    usable = cv2.morphologyEx(cv2.morphologyEx(usable, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
    return {"min": lo, "max": hi, "mean": stack.mean(axis=0), "glare": glare, "blocked": blocked,
            "usable": usable.astype(bool)}


# -- coverage and stitching -------------------------------------------------------------------
def footprint(model: CameraModel, usable: Optional[np.ndarray] = None) -> np.ndarray:
    """Offsets (µm) of the field's outline; with ``usable``, of the usable pixels' bounding box."""
    if usable is None:
        return model.to_offset(model.border())
    rows, cols = np.nonzero(usable)
    if not len(rows):
        raise ValueError("No usable overview pixels.")
    w, h = cols.max() + 1 - cols.min(), rows.max() + 1 - rows.min()
    pts = model.border()
    pts[:, 0] = cols.min() + pts[:, 0] * w / model.size[0]
    pts[:, 1] = rows.min() + pts[:, 1] * h / model.size[1]
    return model.to_offset(pts)


def usable_box(model: CameraModel, usable: Optional[np.ndarray] = None,
               step_um: float = 250.0) -> Tuple[float, float, float, float]:
    """The largest axis-parallel rectangle (x0, x1, y0, y1; offsets in µm) whose every
    point the camera sees on a usable pixel: what one frame contributes for sure."""
    outline = footprint(model, usable)
    xs = np.arange(outline[:, 0].min(), outline[:, 0].max() + step_um, step_um)
    ys = np.arange(outline[:, 1].min(), outline[:, 1].max() + step_um, step_um)
    gx, gy = np.meshgrid(xs, ys)
    px = model.to_pixel(np.c_[gx.ravel(), gy.ravel()])
    w, h = model.size
    inside = (px[:, 0] >= 0) & (px[:, 0] <= w - 1) & (px[:, 1] >= 0) & (px[:, 1] <= h - 1)
    ok = inside.copy()
    if usable is not None:
        c = np.clip(np.round(px[:, 0]).astype(int), 0, w - 1)
        r = np.clip(np.round(px[:, 1]).astype(int), 0, h - 1)
        ok &= np.asarray(usable, bool)[r, c]
    i0, i1, j0, j1 = _largest_rectangle(ok.reshape(gx.shape))
    if i1 < i0:
        raise ValueError("No usable rectangle in the overview camera's field.")
    return float(xs[j0]), float(xs[j1]), float(ys[i0]), float(ys[i1])


def _largest_rectangle(grid: np.ndarray) -> Tuple[int, int, int, int]:
    """(row0, row1, col0, col1), inclusive, of the largest all-True rectangle; (0, -1, 0, -1)
    when there is none."""
    rows, cols = grid.shape
    heights = np.zeros(cols, int)
    best, out = 0, (0, -1, 0, -1)
    for r in range(rows):
        heights = np.where(grid[r], heights + 1, 0)
        stack: List[int] = []
        for c in range(cols + 1):
            hgt = heights[c] if c < cols else 0
            while stack and heights[stack[-1]] >= hgt:
                top = stack.pop()
                left = stack[-1] + 1 if stack else 0
                area = heights[top] * (c - left)
                if area > best:
                    best, out = area, (r - heights[top] + 1, r, left, c - 1)
            stack.append(c)
    return out


def capture_positions(model: CameraModel, area: Dict[str, float], stage_now: Sequence[float],
                      overlap: float = 0.15, usable: Optional[np.ndarray] = None) -> List[Tuple[float, float]]:
    """Stage positions at which every point of ``area`` (minX, maxX, minY, maxY in µm) falls
    on a usable pixel at least once; ``[stage_now]`` when one frame shows it all."""
    return ovs.tile(area, usable_box(model, usable), stage_now, overlap)


def stitch(shots: Sequence[Tuple[np.ndarray, Sequence[float]]], model: CameraModel, upp: float = 50.0,
           bounds: Optional[Dict[str, float]] = None,
           usable: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, float]]:
    """Frames ``[(image, (stageX, stageY))]`` -> (uint8 picture, its bounds in µm), every
    canvas pixel looked up through the full model (one interpolation). Only ``usable``
    pixels count; parts no frame shows stay black. Pixel (row, col) covers stage
    ``minX + col*upp``, ``minY + row*upp``, as in overview_stitch.stitch."""
    if not shots:
        raise ValueError("No snapshots to stitch.")
    outline = footprint(model, usable)
    if bounds is None:
        allx = np.concatenate([outline[:, 0] + pos[0] for _, pos in shots])
        ally = np.concatenate([outline[:, 1] + pos[1] for _, pos in shots])
        bounds = {"minX": float(allx.min()), "maxX": float(allx.max()),
                  "minY": float(ally.min()), "maxY": float(ally.max())}
    width, height = ovs.canvas_size(bounds, upp)

    def warp(i, frame, weight):
        sx, sy = shots[i][1]
        # the canvas pixels this frame can reach
        c0 = int(np.clip(np.floor((outline[:, 0].min() + sx - bounds["minX"]) / upp) - 1, 0, width))
        c1 = int(np.clip(np.ceil((outline[:, 0].max() + sx - bounds["minX"]) / upp) + 2, 0, width))
        r0 = int(np.clip(np.floor((outline[:, 1].min() + sy - bounds["minY"]) / upp) - 1, 0, height))
        r1 = int(np.clip(np.ceil((outline[:, 1].max() + sy - bounds["minY"]) / upp) + 2, 0, height))
        out_f = np.zeros((height, width) + frame.shape[2:], np.float32)
        out_w = np.zeros((height, width), np.float32)
        if c1 <= c0 or r1 <= r0:
            return out_f, out_w
        cols, rows = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
        offsets = np.c_[(bounds["minX"] + cols.ravel() * upp) - sx, (bounds["minY"] + rows.ravel() * upp) - sy]
        px = model.to_pixel(offsets).astype(np.float32)
        mx, my = px[:, 0].reshape(cols.shape), px[:, 1].reshape(cols.shape)
        out_f[r0:r1, c0:c1] = cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                        borderValue=0).reshape(out_f[r0:r1, c0:c1].shape)
        out_w[r0:r1, c0:c1] = cv2.remap(weight, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                        borderValue=0)
        return out_f, out_w

    return ovs.compose([img for img, _ in shots], (height, width), warp, usable), dict(bounds)

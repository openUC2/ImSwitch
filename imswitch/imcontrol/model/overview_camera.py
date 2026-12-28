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


WHITE = 215.0      # grey level of clear glass in a picture divided by its white reference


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

    def shifted(self, dx: float, dy: float) -> "CameraModel":
        """The same camera with every offset moved by (dx, dy) µm: how a known point puts
        the pixel under the objective where it belongs."""
        back = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy], [0.0, 0.0, 1.0]])
        return CameraModel(self.H @ back, self.size, self.k, self.center)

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


# -- calibration from stage motion ------------------------------------------------------------
class StageMotion:
    """Frames taken at known stage positions -> pairs of pixels that see the same detail.

    Any detail on the slides serves as the mark (tissue, labels, print, edges): SIFT finds
    it again in the frames around, and the stage steps between them are the ruler. Keeps
    only the features, not the frames."""

    def __init__(self, features: int = 1500):
        self._sift = cv2.SIFT_create(features, contrastThreshold=0.02)
        self._clahe = cv2.createCLAHE(3.0, (8, 8))
        self._views = []
        self.size = None

    def add(self, frame: np.ndarray, stage: Sequence[float]) -> int:
        """Keep the details of one 8-bit frame taken at ``stage`` (µm); their number."""
        grey = frame[..., 1] if frame.ndim == 3 else frame        # green: sharp, rarely saturated
        self.size = (grey.shape[1], grey.shape[0])
        points, words = self._sift.detectAndCompute(self._clahe.apply(np.ascontiguousarray(grey)), None)
        self._views.append((np.array([p.pt for p in points], np.float32).reshape(-1, 2), words,
                            np.asarray(stage, np.float64)))
        return len(points)

    def pairs(self, reach_um: float = 34e3, neighbours: int = 10,
              still_px: float = 25.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(pixels in one frame, pixels in the other, stage step µm) of the details found in
        two frames up to ``reach_um`` apart. What stays within ``still_px`` is left out: the
        stand behind the slides (objectives, background) does not move with the stage."""
        stages = np.array([v[2] for v in self._views]).reshape(-1, 2)
        matcher, p, q, d = cv2.BFMatcher(), [], [], []
        for i, (pi, wi, si) in enumerate(self._views):
            far = np.linalg.norm(stages[i + 1:] - si, axis=1)
            near = i + 1 + np.flatnonzero(far <= reach_um)
            # close frames share most, far ones hold the scale: spread over the distances
            near = near[np.argsort(far[near - i - 1], kind="stable")]
            if len(near) > neighbours:
                near = near[np.unique(np.linspace(0, len(near) - 1, neighbours).astype(int))]
            for j in near:
                pj, wj, sj = self._views[j]
                if wi is None or wj is None or len(wi) < 2 or len(wj) < 2:
                    continue
                for m in matcher.knnMatch(wi, wj, k=2):
                    if len(m) == 2 and m[0].distance < 0.75 * m[1].distance:
                        a, b = pi[m[0].queryIdx], pj[m[0].trainIdx]
                        if np.hypot(*(b - a)) > still_px:
                            p.append(a), q.append(b), d.append(sj - si)
        return (np.array(p, np.float64).reshape(-1, 2), np.array(q, np.float64).reshape(-1, 2),
                np.array(d, np.float64).reshape(-1, 2))


def fit_from_motion(pixels, pixels_after, steps, size, um_per_px: float = 60.0,
                    inlier_um: float = 200.0, seed: int = 0) -> Tuple[CameraModel, Dict]:
    """The camera model from details seen in two frames, the stage ``steps`` (µm) apart.

    A detail at s is seen from S at the offset s - S, so for every pair
    ``offset(p) - offset(q) = step``: scale, tilt and distortion follow without knowing
    where the detail lies. What this cannot tell is which pixel lies under the objective:
    the model returned has offset 0 at the image centre, see ``CameraModel.shifted``.
    Wrong matches are many (repeating print, reflections), so the fit starts coarse and
    narrows; every part of the image weighs the same. Offsets in mm inside. """
    from scipy.optimize import least_squares

    p, q = (np.asarray(v, np.float64).reshape(-1, 2) for v in (pixels, pixels_after))
    d = np.asarray(steps, np.float64).reshape(-1, 2) / 1000.0
    if len(p) < 50:
        raise ValueError(f"Only {len(p)} details found again after a stage move: is the light on, "
                         "and are there slides with something on them in the tray?")
    size = (int(size[0]), int(size[1]))
    c, half = np.array([(size[0] - 1) / 2.0, (size[1] - 1) / 2.0]), 0.5 * float(np.hypot(*size))

    def offset(u, t):          # t = A (2 x 2), v (2), k1, k2;  x undistorted, o = A x / (1 + v x)
        x = (u - c) / half
        rd = np.linalg.norm(x, axis=1)
        r = rd.copy()
        for _ in range(8):
            r = r - (r * (1 + t[6] * r ** 2 + t[7] * r ** 4) - rd) / (1 + 3 * t[6] * r ** 2 + 5 * t[7] * r ** 4)
        x = x * np.divide(r, rd, out=np.ones_like(rd), where=rd > 1e-12)[:, None]
        return (x @ t[:4].reshape(2, 2).T) / (1 + x @ t[4:6])[:, None]

    def error(t, i):
        return offset(p[i], t) - offset(q[i], t) - d[i]

    every, a = np.arange(len(p)), um_per_px * half / 1000.0
    starts = [np.array([a * f * sx, 0, 0, a * f * sy, 0, 0, 0, 0])
              for f in (0.7, 0.85, 1.0, 1.2, 1.45) for sx in (1, -1) for sy in (1, -1)]
    t = max(starts, key=lambda t0: (np.linalg.norm(error(t0, every), axis=1) < 2.0).sum())
    rng, inlier = np.random.default_rng(seed), inlier_um / 1000.0
    cell = (p[:, 0] // (size[0] / 16)).astype(int) * 100 + (p[:, 1] // (size[1] / 10)).astype(int)
    for limit in (3.0, 1.5, 4 * inlier, 2 * inlier, inlier, inlier, inlier):
        good = rng.permutation(np.flatnonzero(np.linalg.norm(error(t, every), axis=1) < limit))
        if len(good) < 50:
            raise ValueError("The details found do not move with the stage.")
        good = np.concatenate([good[cell[good] == v][:100] for v in np.unique(cell[good])])
        t = least_squares(lambda t: error(t, good).ravel(), t, loss="soft_l1", f_scale=0.05,
                          x_scale=[a, a, a, a, 1, 1, 0.1, 0.1]).x
    A = np.vstack([np.c_[t[:4].reshape(2, 2) * 1000.0, [0, 0]], [t[4], t[5], 1.0]])   # x -> offset µm
    to_x = np.array([[1 / half, 0, -c[0] / half], [0, 1 / half, -c[1] / half], [0, 0, 1]])
    model = CameraModel(np.linalg.inv(A @ to_x), size, (t[6], t[7]))
    if not model.monotonic():
        raise ValueError(f"The fitted lens distortion folds over (k = {model.k}).")
    e = np.linalg.norm(error(t, every), axis=1) * 1000.0
    e = e[e < inlier_um]
    return model, {"nPairs": int(len(p)), "nInliers": int(len(e)), "pairRmsUm": float(np.sqrt(np.mean(e ** 2))),
                   "rmsUm": float(np.sqrt(np.mean(e ** 2) / 2)),      # of one view: both carry the error
                   "cells": int(len(np.unique(cell[good]))), "k": list(model.k)}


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


def _main_white(mask: np.ndarray, level: np.ndarray, share: float = 0.15) -> np.ndarray:
    """The largest area of ``mask``, and the others at least ``share`` of its size and lit
    alike (a seam may cut the sheet in two); the rest are highlights on the stand."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    if n < 2:
        return mask
    sizes = stats[1:, cv2.CC_STAT_AREA]
    levels = np.array([np.median(level[labels == k + 1]) for k in range(n - 1)])
    main = int(np.argmax(sizes))
    keep = (sizes >= share * sizes[main]) & (levels >= 0.7 * levels[main])
    return np.isin(labels, 1 + np.flatnonzero(keep)).astype(np.uint8)


def _fill_gaps(mask: np.ndarray, bright: np.ndarray, most: float = 0.03) -> np.ndarray:
    """``mask`` with its small gaps (up to ``most`` of the picture) closed where they are ``bright``."""
    _, label, stats, _ = cv2.connectedComponentsWithStats((mask == 0).astype(np.uint8))
    out = mask.copy()
    for i in range(1, len(stats)):
        gap = label == i
        if stats[i, cv2.CC_STAT_AREA] <= most * mask.size and bright[gap].mean() > 0.6:
            out[gap] = 1
    return out


def white_reference(frames: Sequence[np.ndarray], stages: Sequence[Sequence[float]], model: CameraModel,
                    area: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
    """The lit white background as the camera sees it through clear glass, and the pixels
    that have it behind them: (white (h, w, 3) float32, usable (h, w) bool).

    From frames of a sweep over loaded slides: per pixel a high percentile over the frames
    in which it looks into ``area`` (minX .. maxY, stage µm), where most is clear glass.
    Usable is the white sheet: the largest bright area and what matches it in brightness,
    without seams and without bright metal such as an objective's barrel. A sweep of 30
    frames leaves labels and tape in front of some pixels most of the time: such gaps in the
    sheet are closed where two frames show it bright (what stands in front of the sheet
    itself is dark in all), with the white level of the pixels around them."""
    w, h = model.size
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    o = model.to_offset(np.c_[cols.ravel(), rows.ravel()]).reshape(h, w, 2).astype(np.float32)
    S = np.asarray(stages, np.float32).reshape(-1, 2)
    white, best = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    for r in range(0, h, 20):                       # in stripes: the Pi has little memory
        x = S[:, 0, None, None] + o[None, r:r + 20, :, 0]
        y = S[:, 1, None, None] + o[None, r:r + 20, :, 1]
        seen = (x > area["minX"]) & (x < area["maxX"]) & (y > area["minY"]) & (y < area["maxY"])
        stack = np.stack([np.atleast_3d(f[r:r + 20])[..., :3] for f in frames]).astype(np.float32)
        stack = np.where(seen[..., None], stack, np.inf)
        stack.sort(axis=0)
        n = seen.sum(axis=0)
        i = np.clip(np.round(0.8 * (n - 1)), 0, None).astype(int)
        level = np.take_along_axis(stack, np.broadcast_to(i[None, ..., None], (1,) + stack.shape[1:]), 0)[0]
        white[r:r + 20] = np.where((n >= 4)[..., None], level, 0)
        second = np.clip(n - 2, 0, None)                # not the brightest: an edge may flash once
        best[r:r + 20] = np.where(n >= 4, np.take_along_axis(stack[..., 1], second[None], 0)[0], 0)
    def median(values):
        return cv2.medianBlur(np.clip(values, 0, 255).astype(np.uint8), 9).astype(np.float32)

    green = median(white[..., 1])
    around = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((61, 61), np.uint8))
    clear = ((green > 0.5 * np.percentile(green, 90)) & (green > 0.85 * around)).astype(np.uint8)
    clear = cv2.morphologyEx(clear, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8))
    clear = _main_white(cv2.erode(clear, np.ones((13, 13), np.uint8), borderValue=1), green)
    mask = _fill_gaps(clear, median(best) > 0.85 * around)
    mask[:6], mask[-6:], mask[:, :6], mask[:, -6:] = 0, 0, 0, 0
    smooth, known = np.zeros_like(white), np.zeros((h, w), bool)
    for size in (41, 121, 361):                      # the closest clear pixels that there are
        share = cv2.blur(clear.astype(np.float32), (size, size))
        new = ~known & (share > 0.05)
        for c in range(3):
            smooth[..., c][new] = (cv2.blur(white[..., c] * clear, (size, size)) / np.maximum(share, 1e-3))[new]
        known |= new
    mask[~known] = 0
    return np.where(mask[..., None] > 0, smooth, white).astype(np.float32), mask.astype(bool)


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


def capture_positions(model: CameraModel, areas, stage_now: Sequence[float], usable: Optional[np.ndarray] = None,
                      limits: Optional[Sequence[float]] = None, rim_px: int = 12, cell_um: float = 2000.0,
                      step_um: float = 4000.0) -> Tuple[List[Tuple[float, float]], float]:
    """The fewest stage positions (a good guess at them) at which every point of ``areas``
    falls on a usable pixel at least once, in driving order, and the share of the areas
    they show: 1.0 unless the travel ``limits`` (x0, x1, y0, y1; user frame) or the
    background keep some of it out of reach.

    ``areas``: rectangles (minX .. maxY, stage µm), e.g. the slides. The usable pixels
    count in their true shape, whatever stands in front of the background. ``rim_px``
    from their edge is left for blending. ``[stage_now]`` when one frame shows it all."""
    areas = [areas] if isinstance(areas, dict) else list(areas)
    w, h = model.size
    mask = np.ones((h, w), np.uint8) if usable is None else np.asarray(usable, np.uint8)
    if rim_px:
        kernel = np.ones((2 * rim_px + 1, 2 * rim_px + 1), np.uint8)
        mask = cv2.erode(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), kernel,
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)[1:-1, 1:-1]
    if not mask.any():
        raise ValueError("No usable overview pixels.")

    # points to see, a cell apart, the rectangles' edges included
    def ticks(lo, hi):
        return np.linspace(lo, hi, max(2, int(np.ceil((hi - lo) / cell_um)) + 1))
    points = np.vstack([np.stack(np.meshgrid(ticks(r["minX"], r["maxX"]), ticks(r["minY"], r["maxY"])),
                                 -1).reshape(-1, 2) for r in areas])

    def seen(stage):
        px = np.round(model.to_pixel(points - np.asarray(stage, np.float64))).astype(int)
        inside = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        out = np.zeros(len(points), bool)
        out[inside] = mask[px[inside, 1], px[inside, 0]] > 0
        return out

    if seen(stage_now).all():
        return [(float(stage_now[0]), float(stage_now[1]))], 1.0
    outline = footprint(model, mask)
    lo, hi = points.min(axis=0) - outline.max(axis=0), points.max(axis=0) - outline.min(axis=0)
    if limits is not None:
        lo = np.maximum(lo, [limits[0], limits[2]])
        hi = np.minimum(hi, [limits[1], limits[3]])
    if np.any(hi < lo):
        raise ValueError("The stage cannot bring these slides into the overview camera's view.")
    found, share = None, 0.0
    for step in (step_um, 0.75 * step_um):         # another grid sometimes does with one less
        xs, ys = (np.linspace(lo[i], hi[i], max(2, int(np.ceil((hi[i] - lo[i]) / step)) + 1)) for i in (0, 1))
        stages = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
        sees = np.stack([seen(s) for s in stages])
        reachable = sees.any(axis=0)
        if not reachable.any():
            continue
        chosen = stages[_fewest(sees[:, reachable])]
        if found is None or (-reachable.mean(), len(chosen)) < (-share, len(found)):
            found, share = chosen, float(reachable.mean())
    if found is None:
        raise ValueError("The stage cannot bring these slides onto the lit background.")
    return _shortest_way(found, stage_now), share


def _fewest(sees: np.ndarray) -> List[int]:
    """Rows of ``sees`` (candidates x points, bool) that together see every point, few of
    them: greedily with several first picks, then one left out where the rest can be
    rearranged to do without it. Exact minimum is not guaranteed (set cover)."""
    weight = sees.astype(np.float32)

    def greedy(start):
        picks, open_ = list(start), ~np.any(sees[list(start)], axis=0) if len(start) else np.ones(sees.shape[1], bool)
        while open_.any():
            gain = weight @ open_.astype(np.float32)
            picks.append(int(np.argmax(gain)))
            open_ &= ~sees[picks[-1]]
        for i in sorted(picks, key=lambda i: int(sees[i].sum())):          # later picks may cover an early one
            rest = [j for j in picks if j != i]
            if rest and sees[rest].any(axis=0).all():
                picks = rest
        return picks

    # points seen from few places leave little choice: start from the places that see them
    hardest = np.argsort(sees.sum(axis=0), kind="stable")[:1]
    size = sees.sum(axis=1)
    first = [i for p in hardest for i in np.flatnonzero(sees[:, p])]
    first = sorted(set(first), key=lambda i: -size[i])[:60] + list(np.argsort(-size)[:20])
    best = min((greedy([i]) for i in first), key=len)
    improved = True
    while improved and len(best) > 1:
        improved = False
        for a in range(len(best)):
            for b in range(a):
                again = greedy([best[i] for i in range(len(best)) if i not in (a, b)])
                if len(again) < len(best):
                    best, improved = again, True
                    break
            if improved:
                break
    return best


def _shortest_way(stages: np.ndarray, start: Sequence[float]) -> List[Tuple[float, float]]:
    """The positions in an order that drives little from ``start`` and back; X and Y run at
    the same time, so a move costs its longer axis."""
    def cost(a, b):
        return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))

    def length(way):
        stops = [start, *(stages[i] for i in way), start]
        return sum(cost(a, b) for a, b in zip(stops, stops[1:]))

    left, way, here = list(range(len(stages))), [], start
    while left:
        way.append(min(left, key=lambda i: cost(here, stages[i])))
        left.remove(way[-1])
        here = stages[way[-1]]
    improved = True
    while improved:                                     # 2-opt
        improved = False
        for i in range(len(way) - 1):
            for j in range(i + 1, len(way)):
                other = way[:i] + way[i:j + 1][::-1] + way[j + 1:]
                if length(other) < length(way) - 1e-6:
                    way, improved = other, True
    return [(float(stages[i][0]), float(stages[i][1])) for i in way]


def light_on_white(img: np.ndarray, white: np.ndarray, usable: np.ndarray, step: int = 4, columns: int = 9,
                   reach: int = 90) -> np.ndarray:
    """How bright the white background is in this frame against its reference: (h, w, 3), 1.0
    where nothing changed. The slide holder shades the sheet differently at every stage
    position, its edges as bands along the picture's rows. So: per row and for ``columns``
    places along it, the level that clear glass reaches within ``reach`` px of ``step``;
    labels (yellower than the sheet), tape and stained tissue do not count as glass, and
    places without any take the level of those around them."""
    h, w = usable.shape
    size = (w // step, h // step)
    ratio = cv2.resize(np.atleast_3d(img)[..., :3], size, interpolation=cv2.INTER_AREA).astype(np.float32) / \
        np.maximum(cv2.resize(white, size, interpolation=cv2.INTER_AREA), 8.0)
    seen = cv2.resize(np.asarray(usable, np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    glass = seen & (ratio.min(axis=2) > 0.5) & (ratio.max(axis=2) < 1.6) & (ratio[..., 2] > 0.93 * ratio[..., 0])
    rows = np.flatnonzero(seen.any(axis=1))
    if not len(rows):
        return np.ones((h, w, 3), np.float32)
    level = np.zeros((len(rows), columns, 3), np.float32)
    known = np.zeros((len(rows), columns), np.float32)
    for k, c in enumerate(np.linspace(0, size[0] - 1, columns).astype(int)):
        span = slice(max(0, c - reach), c + reach + 1)
        for i, r in enumerate(rows):
            here = slice(max(rows[0], r - 1), r + 2)
            g = glass[here, span]
            if g.sum() > 0.08 * g.size:
                level[i, k], known[i, k] = np.quantile(ratio[here, span][g], 0.75, axis=0), 1.0
    if known.mean() < 0.05:
        return np.ones((h, w, 3), np.float32)
    out, left = np.ones_like(level), np.ones(known.shape, bool)
    for along, across in ((1.0, 0.4), (3.0, 1.0), (10.0, 4.0), (80.0, 20.0)):     # rows, places
        weight = cv2.GaussianBlur(known, (0, 0), sigmaX=across, sigmaY=along)
        new = left & (weight > (0.3 if along < 80 else 1e-6))
        out[new] = cv2.GaussianBlur(level * known[..., None], (0, 0), sigmaX=across, sigmaY=along)[new] / \
            weight[new][:, None]
        left &= ~new
    full = np.empty((size[1], columns, 3), np.float32)
    full[rows[0]:rows[-1] + 1] = out[np.searchsorted(rows, np.arange(rows[0], rows[-1] + 1))]
    full[:rows[0]], full[rows[-1] + 1:] = out[0], out[-1]
    return np.clip(cv2.resize(full, (w, h), interpolation=cv2.INTER_LINEAR), 0.5, 1.5)


def stitch(shots: Sequence[Tuple[np.ndarray, Sequence[float]]], model: CameraModel, upp: float = 50.0,
           bounds: Optional[Dict[str, float]] = None,
           usable: Optional[np.ndarray] = None,
           white: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, float]]:
    """Frames ``[(image, (stageX, stageY))]`` -> (uint8 picture, its bounds in µm), every
    canvas pixel looked up through the full model (one interpolation). Only ``usable``
    pixels count; parts no frame shows stay black. Pixel (row, col) covers stage
    ``minX + col*upp``, ``minY + row*upp``, as in overview_stitch.stitch. With ``white``
    (``white_reference``) every frame is divided by it, and with ``usable`` also by the light
    that its own clear glass shows (``light_on_white``): clear glass comes out at WHITE."""
    if not shots:
        raise ValueError("No snapshots to stitch.")
    outline = footprint(model, usable)
    if bounds is None:
        allx = np.concatenate([outline[:, 0] + pos[0] for _, pos in shots])
        ally = np.concatenate([outline[:, 1] + pos[1] for _, pos in shots])
        bounds = {"minX": float(allx.min()), "maxX": float(allx.max()),
                  "minY": float(ally.min()), "maxY": float(ally.max())}
    width, height = ovs.canvas_size(bounds, upp)

    def flat(img):
        if white is None:
            return img
        out = np.atleast_3d(img)[..., :3].astype(np.float32) * (WHITE / np.maximum(white, 8.0))
        if usable is not None:
            out /= light_on_white(img, white, usable)
        return np.clip(out, 0, 255).astype(np.uint8)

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

    return ovs.compose([flat(img) for img, _ in shots], (height, width), warp, usable), dict(bounds)


def merge(old: np.ndarray, old_bounds: Dict[str, float], new: np.ndarray, new_bounds: Dict[str, float],
          areas: Sequence[Dict[str, float]], upp: float) -> Tuple[np.ndarray, Dict[str, float]]:
    """The ``areas`` (stage µm rectangles: the slides taken again) of the ``new`` picture over
    the ``old`` one, on one canvas around both, on the pixel grid of ``new``: (picture,
    bounds). What neither shows stays black, as in ``stitch``."""
    def rgb(img):
        img = np.asarray(img)
        return np.repeat(img[..., None], 3, axis=2) if img.ndim == 2 else img[..., :3]
    old, new = rgb(old), rgb(new)
    left = int(np.ceil((new_bounds["minX"] - min(old_bounds["minX"], new_bounds["minX"])) / upp - 1e-6))
    top = int(np.ceil((new_bounds["minY"] - min(old_bounds["minY"], new_bounds["minY"])) / upp - 1e-6))
    minX, minY = new_bounds["minX"] - left * upp, new_bounds["minY"] - top * upp
    width = int(np.ceil((max(old_bounds["maxX"], new_bounds["maxX"]) - minX) / upp - 1e-6))
    height = int(np.ceil((max(old_bounds["maxY"], new_bounds["maxY"]) - minY) / upp - 1e-6))
    canvas = np.zeros((height, width, 3), np.uint8)
    c, r = int(round((old_bounds["minX"] - minX) / upp)), int(round((old_bounds["minY"] - minY) / upp))
    h, w = min(old.shape[0], height - r), min(old.shape[1], width - c)
    canvas[r:r + h, c:c + w] = old[:h, :w]
    for a in areas:
        c0 = int(np.clip(np.floor((a["minX"] - new_bounds["minX"]) / upp), 0, new.shape[1]))
        c1 = int(np.clip(np.ceil((a["maxX"] - new_bounds["minX"]) / upp), 0, new.shape[1]))
        r0 = int(np.clip(np.floor((a["minY"] - new_bounds["minY"]) / upp), 0, new.shape[0]))
        r1 = int(np.clip(np.ceil((a["maxY"] - new_bounds["minY"]) / upp), 0, new.shape[0]))
        canvas[top + r0:top + r1, left + c0:left + c1] = new[r0:r1, c0:c1]
    return canvas, {"minX": minX, "maxX": minX + width * upp, "minY": minY, "maxY": minY + height * upp}


# -- line up with the microscope ----------------------------------------------------------------
def _grey(img) -> np.ndarray:
    img = np.asarray(img, np.float32)
    return img[..., :3].mean(axis=2) if img.ndim == 3 else img


def _peak(a: float, b: float, c: float) -> float:
    """Sub-pixel place of a maximum b between its neighbours a and c (-0.5..0.5)."""
    d = a - 2.0 * b + c
    return float(np.clip(0.5 * (a - c) / d, -0.5, 0.5)) if d < 0 else 0.0


def find_shift(picture: np.ndarray, bounds: Dict[str, float], upp: float,
               reference: np.ndarray, ref_bounds: Dict[str, float],
               covered: Optional[np.ndarray] = None, search_um: float = 10000.0,
               apart_um: float = 1000.0) -> Dict[str, float]:
    """Where the tray ``picture`` (stage ``bounds``, ``upp`` µm per pixel) shows what the
    microscope's ``reference`` shows (its stage ``ref_bounds``; ``covered``: its pixels that
    hold an image, default all), searched within ``search_um`` of where the stage put it.

    {"dx", "dy"}: the picture's place minus the stage's, µm; "score": normalised
    correlation there (1 = the same picture); "runnerUp": the best score at least
    ``apart_um`` away from it (close to "score": the match is ambiguous). Raises
    ValueError when the reference is too small or lies outside the picture."""
    w = int(round((ref_bounds["maxX"] - ref_bounds["minX"]) / upp))
    h = int(round((ref_bounds["maxY"] - ref_bounds["minY"]) / upp))
    if min(w, h) < 12:
        raise ValueError("The microscope's picture is too small to find on the overview: "
                         "%.1f x %.1f mm, at least %.1f mm needed." % (w * upp / 1000, h * upp / 1000,
                                                                     12 * upp / 1000))
    templ = cv2.resize(_grey(reference), (w, h), interpolation=cv2.INTER_AREA)
    mask = None
    if covered is not None and not np.all(covered):
        m = cv2.resize(np.asarray(covered, np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        m = cv2.erode(m, np.ones((3, 3), np.uint8))
        if m.mean() < 0.25:
            raise ValueError("The microscope's picture holds too little image to compare.")
        mask = m.astype(np.float32)
    rows, cols = picture.shape[:2]
    c0 = int(np.clip(np.floor((ref_bounds["minX"] - search_um - bounds["minX"]) / upp), 0, cols))
    r0 = int(np.clip(np.floor((ref_bounds["minY"] - search_um - bounds["minY"]) / upp), 0, rows))
    c1 = int(np.clip(np.ceil((ref_bounds["maxX"] + search_um - bounds["minX"]) / upp), 0, cols))
    r1 = int(np.clip(np.ceil((ref_bounds["maxY"] + search_um - bounds["minY"]) / upp), 0, rows))
    if c1 - c0 < w or r1 - r0 < h:
        raise ValueError("The microscope's picture lies outside the overview: take an overview "
                         "of that slide first.")
    window = cv2.GaussianBlur(_grey(picture)[r0:r1, c0:c1], (0, 0), 1.0)
    templ = cv2.GaussianBlur(templ, (0, 0), 1.0)
    res = cv2.matchTemplate(window, templ, cv2.TM_CCOEFF_NORMED, mask=mask)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, best, _, (bx, by) = cv2.minMaxLoc(res)
    apart = max(2, int(round(apart_um / upp)))
    rest = res.copy()
    rest[max(0, by - apart):by + apart + 1, max(0, bx - apart):bx + apart + 1] = -1.0
    fx = bx + (_peak(res[by, bx - 1], res[by, bx], res[by, bx + 1]) if 0 < bx < res.shape[1] - 1 else 0.0)
    fy = by + (_peak(res[by - 1, bx], res[by, bx], res[by + 1, bx]) if 0 < by < res.shape[0] - 1 else 0.0)
    return {"dx": float(bounds["minX"] + (c0 + fx) * upp - ref_bounds["minX"]),
            "dy": float(bounds["minY"] + (r0 + fy) * upp - ref_bounds["minY"]),
            "score": float(best), "runnerUp": float(rest.max())}

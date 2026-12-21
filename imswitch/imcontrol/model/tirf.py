"""
Objective-type ring TIRF with a galvo: geometry between galvo counts, the objective's back
focal plane (BFP) and the illumination angle in the sample, plus the fits and image numbers
the TIRF tab of the galvo app needs. Plain numpy, no hardware.

Physics in one paragraph: a beam focused into the BFP at a distance r from the optical axis
leaves the objective with NA_ill = n sin(theta) = r / f_obj (Abbe sine condition,
f_obj = tube lens / magnification). It is totally reflected at the coverslip once
NA_ill > n_sample; the evanescent field then decays with
d = lambda / (4 pi sqrt(NA_ill^2 - n_sample^2)). The objective passes NA_ill up to its own
NA (the pupil rim). A galvo in a plane conjugate to the sample moves the focus in the BFP
linearly with its counts, so one number per axis - galvo counts per unit NA - links the
two. It comes from, in this order:

1. "bfp": a camera that looks at the BFP (pupil rim clicked = objective NA) plus the
   galvo -> BFP-camera affine (spot positions for a few galvo positions);
2. "sweep": a measured critical radius (radius sweep on the main camera, the background
   drops where TIR starts), equal to n_sample in NA;
3. "nominal": the relay's design value, um in the BFP per galvo count.

Centre and radii are nominal galvo counts (0..4095) like everywhere in the galvo app; the
scanner's axis scale is applied later, when the ring goes to the board.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DAC_MAX = 4095

DEFAULTS: Dict[str, Any] = {
    "objective_magnification": 100.0,
    "objective_na": 1.49,
    "tube_lens_mm": 200.0,     # the objective maker's tube lens: Nikon 200, Olympus 180, Zeiss 165
    "n_immersion": 1.518,
    "n_sample": 1.33,
    "wavelength_nm": 488.0,
    "um_per_count": 9.6,       # nominal BFP shift per galvo count (relay design value)
    "centre_x": 2048.0,        # optical axis, nominal galvo counts
    "centre_y": 2048.0,
    "bfp_detector": None,      # camera that images the BFP (e.g. the overview camera)
    "pupil": None,             # {"x", "y", "r"} BFP-camera sensor pixels; rim = objective NA
    "bfp_affine": None,        # galvo = A * bfp_px + t: {"a11","a12","tx","a21","a22","ty",...}
    "critical_counts": None,   # critical radius (galvo counts along x) measured for n_sample
    "freq_hz": 200.0,          # ring turns per second
    "points": 100,             # samples per turn (firmware: 8..1024)
    "trigger_every": 0,        # camera trigger pulse every n turns (0 = none)
}

_LIMITS: Dict[str, Tuple[float, float]] = {
    "objective_magnification": (1.0, 250.0),
    "objective_na": (0.1, 1.7),
    "tube_lens_mm": (50.0, 400.0),
    "n_immersion": (1.0, 2.0),
    "n_sample": (1.0, 1.7),
    "wavelength_nm": (300.0, 1100.0),
    "um_per_count": (0.01, 1000.0),
    "centre_x": (0.0, float(DAC_MAX)),
    "centre_y": (0.0, float(DAC_MAX)),
    "critical_counts": (1.0, float(DAC_MAX)),
    "freq_hz": (0.01, 2000.0),
    "points": (8, 1024),
    "trigger_every": (0, 100000),
}
_INTEGER_KEYS = {"points", "trigger_every"}
_AFFINE_KEYS = ("a11", "a12", "tx", "a21", "a22", "ty")

# Firmware timing (uc2-esp32 HighSpeedScannerCore): one 200 us host slot per turn,
# at least 10 us per sample.
HOST_SLOT_US = 200
MIN_SAMPLE_US = 10


# ----------------------------------------------------------------------------- config

def _finite(value: Any, key: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number, got {value!r}")
    if not math.isfinite(v):
        raise ValueError(f"{key} must be finite")
    return v


def _check_pupil(p: Any) -> Optional[Dict[str, float]]:
    if p is None:
        return None
    if not isinstance(p, dict):
        raise ValueError("pupil must be {x, y, r} or null")
    out = {k: _finite(p.get(k), f"pupil.{k}") for k in ("x", "y", "r")}
    if out["r"] <= 0:
        raise ValueError("pupil.r must be > 0")
    for k in ("rms_px", "n"):
        if p.get(k) is not None:
            out[k] = _finite(p[k], f"pupil.{k}")
    return out


def _check_affine(a: Any) -> Optional[Dict[str, float]]:
    if a is None:
        return None
    if not isinstance(a, dict):
        raise ValueError("bfp_affine must be {a11, a12, tx, a21, a22, ty} or null")
    out = {k: _finite(a.get(k), f"bfp_affine.{k}") for k in _AFFINE_KEYS}
    if abs(out["a11"] * out["a22"] - out["a12"] * out["a21"]) < 1e-12:
        raise ValueError("bfp_affine is singular")
    for k in ("rms_px", "n"):
        if a.get(k) is not None:
            out[k] = _finite(a[k], f"bfp_affine.{k}")
    return out


def merge_config(current: Optional[Dict[str, Any]],
                 update: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Defaults <- current <- update, known keys only. Numbers are checked against their
    limits; None clears pupil, bfp_affine, critical_counts and bfp_detector. In `update`
    an unknown key or a bad value raises ValueError (naming the key), so typos do not pass
    silently; in `current` (the setup file, maybe older or hand-edited) such keys are
    skipped and keep their default.
    """
    cfg = dict(DEFAULTS)
    for source, strict in ((current or {}, False), (update or {}, True)):
        for key, value in source.items():
            if key not in DEFAULTS:
                if strict:
                    raise ValueError(f"unknown TIRF setting '{key}'")
                continue
            try:
                cfg[key] = _checked(key, value)
            except ValueError:
                if strict:
                    raise
    return cfg


def _checked(key: str, value: Any) -> Any:
    if key == "pupil":
        return _check_pupil(value)
    if key == "bfp_affine":
        return _check_affine(value)
    if key == "bfp_detector":
        return None if value in (None, "") else str(value)
    if key == "critical_counts" and value is None:
        return None
    v = _finite(value, key)
    lo, hi = _LIMITS[key]
    if not lo <= v <= hi:
        raise ValueError(f"{key} must be within {lo:g}..{hi:g}, got {v:g}")
    return int(round(v)) if key in _INTEGER_KEYS else v


# ----------------------------------------------------------------------------- geometry

def f_objective_mm(cfg: Dict[str, Any]) -> float:
    return cfg["tube_lens_mm"] / cfg["objective_magnification"]


def apply_affine(aff: Dict[str, float], x: float, y: float) -> Tuple[float, float]:
    """BFP-camera pixel -> galvo counts."""
    return (aff["a11"] * x + aff["a12"] * y + aff["tx"],
            aff["a21"] * x + aff["a22"] * y + aff["ty"])


def invert_affine(aff: Dict[str, float], gx: float, gy: float) -> Tuple[float, float]:
    """Galvo counts -> BFP-camera pixel."""
    det = aff["a11"] * aff["a22"] - aff["a12"] * aff["a21"]
    dx, dy = gx - aff["tx"], gy - aff["ty"]
    return ((aff["a22"] * dx - aff["a12"] * dy) / det,
            (-aff["a21"] * dx + aff["a11"] * dy) / det)


def counts_per_na(cfg: Dict[str, Any]) -> Tuple[float, float, str]:
    """
    Galvo counts per unit NA along x and y, and where the number comes from
    ("bfp", "sweep" or "nominal", see the module docstring).

    With the BFP calibration a circle of radius R px in the BFP image is the ellipse
    A * R * (cos t, sin t) in galvo counts; its x and y extents are R * |row 1 of A| and
    R * |row 2 of A|, which is what the firmware's axis-aligned ellipse needs.
    """
    pupil, aff = cfg.get("pupil"), cfg.get("bfp_affine")
    if pupil and aff:
        px_per_na = pupil["r"] / cfg["objective_na"]
        return (px_per_na * math.hypot(aff["a11"], aff["a12"]),
                px_per_na * math.hypot(aff["a21"], aff["a22"]), "bfp")
    if cfg.get("critical_counts"):
        k = cfg["critical_counts"] / cfg["n_sample"]
        return k, k, "sweep"
    k = f_objective_mm(cfg) * 1000.0 / cfg["um_per_count"]
    return k, k, "nominal"


def pupil_centre_counts(cfg: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    """Galvo position that puts the focus on the pupil centre (needs the BFP calibration)."""
    pupil, aff = cfg.get("pupil"), cfg.get("bfp_affine")
    if not (pupil and aff):
        return None
    return apply_affine(aff, pupil["x"], pupil["y"])


def _fits(c: float, r: float) -> bool:
    return 0 <= r <= c and c + r <= DAC_MAX


def ring_for_na(cfg: Dict[str, Any], na: float, cx: Optional[float] = None,
                cy: Optional[float] = None) -> Dict[str, Any]:
    """Centre and radii (nominal counts) of the ring that illuminates at `na`."""
    na = _finite(na, "na")
    if na < 0:
        raise ValueError("na must be >= 0")
    kx, ky, source = counts_per_na(cfg)
    cx = cfg["centre_x"] if cx is None else _finite(cx, "cx")
    cy = cfg["centre_y"] if cy is None else _finite(cy, "cy")
    rx, ry = na * kx, na * ky
    if not (_fits(cx, rx) and _fits(cy, ry)):
        raise ValueError(
            f"NA {na:.3f} needs radii {rx:.0f} x {ry:.0f} counts around ({cx:.0f}, {cy:.0f}): "
            f"the ring leaves the galvo range 0..{DAC_MAX}")
    return {"cx": cx, "cy": cy, "rx": rx, "ry": ry, "source": source}


def ring_for_radius(cfg: Dict[str, Any], r: float, cx: Optional[float] = None,
                    cy: Optional[float] = None) -> Dict[str, Any]:
    """Ring with x radius `r` counts; y follows the calibrated x:y ratio."""
    kx, _, _ = counts_per_na(cfg)
    return ring_for_na(cfg, _finite(r, "r") / kx, cx, cy)


def na_for_depth(cfg: Dict[str, Any], depth_nm: float) -> float:
    """Illumination NA whose evanescent field decays (1/e intensity) over depth_nm."""
    d = _finite(depth_nm, "depth_nm")
    if d <= 0:
        raise ValueError("depth_nm must be > 0")
    lam, ns = cfg["wavelength_nm"], cfg["n_sample"]
    return math.sqrt(ns * ns + (lam / (4.0 * math.pi * d)) ** 2)


def describe(cfg: Dict[str, Any], na: float) -> Dict[str, Any]:
    """Everything the UI shows for one illumination NA."""
    na = max(0.0, _finite(na, "na"))
    ns, n_obj, n_imm = cfg["n_sample"], cfg["objective_na"], cfg["n_immersion"]
    lam = cfg["wavelength_nm"]
    kx, ky, source = counts_per_na(cfg)
    if na > n_obj:
        regime = "outside"     # beyond the pupil rim: clipped by the objective
    elif na > ns:
        regime = "tirf"
    elif na > 0:
        regime = "oblique"     # leaves the coverslip at an angle (HILO when close to critical)
    else:
        regime = "epi"
    depth = None
    if ns < na:
        depth = lam / (4.0 * math.pi * math.sqrt(na * na - ns * ns))
    return {
        "na": na,
        "regime": regime,
        "theta_sample_deg": math.degrees(math.asin(na / ns)) if na <= ns else None,
        "theta_glass_deg": math.degrees(math.asin(na / n_imm)) if na <= n_imm else None,
        "depth_nm": depth,
        "r_bfp_um": f_objective_mm(cfg) * 1000.0 * na,
        "rx": na * kx,
        "ry": na * ky,
        "source": source,
    }


def derived(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Numbers that follow from the configuration (for getTirfConfig)."""
    kx, ky, source = counts_per_na(cfg)
    ns, n_obj = cfg["n_sample"], cfg["objective_na"]
    out: Dict[str, Any] = {
        "f_objective_mm": f_objective_mm(cfg),
        "counts_per_na_x": kx,
        "counts_per_na_y": ky,
        "source": source,
        "critical_counts_x": ns * kx,
        "critical_counts_y": ns * ky,
        "rim_counts_x": n_obj * kx,
        "rim_counts_y": n_obj * ky,
        "pupil_centre_counts": None,
        "bfp_px_per_count_x": None,
        "bfp_px_per_count_y": None,
        "bfp_axes_angle_deg": None,
        "ring_period_us": 1e6 / cfg["freq_hz"],
        "sample_us": (1e6 / cfg["freq_hz"] - HOST_SLOT_US) / cfg["points"],
    }
    centre = pupil_centre_counts(cfg)
    if centre is not None:
        out["pupil_centre_counts"] = {"x": centre[0], "y": centre[1]}
    aff = cfg.get("bfp_affine")
    if aff:
        # Columns of A^-1: BFP pixels moved by one count along galvo x / y
        det = aff["a11"] * aff["a22"] - aff["a12"] * aff["a21"]
        ux = np.array([aff["a22"], -aff["a21"]]) / det
        uy = np.array([-aff["a12"], aff["a11"]]) / det
        out["bfp_px_per_count_x"] = float(np.hypot(*ux))
        out["bfp_px_per_count_y"] = float(np.hypot(*uy))
        cos = float(ux @ uy / (np.hypot(*ux) * np.hypot(*uy)))
        out["bfp_axes_angle_deg"] = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
    return out


def ring_timing_error(freq_hz: float, points: int) -> Optional[str]:
    """Why the firmware would refuse this ring timing, or None."""
    period = 1e6 / freq_hz
    if period <= HOST_SLOT_US or (period - HOST_SLOT_US) / points < MIN_SAMPLE_US:
        return (f"{freq_hz:g} Hz with {points} points is too fast: "
                f"(period - {HOST_SLOT_US} us) / points must be >= {MIN_SAMPLE_US} us")
    return None


# ----------------------------------------------------------------------------- fits

def _xy(points: Iterable[Any], what: str) -> np.ndarray:
    pts = []
    for p in points:
        if isinstance(p, dict):
            pts.append((_finite(p.get("x"), f"{what}.x"), _finite(p.get("y"), f"{what}.y")))
        else:
            x, y = p
            pts.append((_finite(x, f"{what}.x"), _finite(y, f"{what}.y")))
    return np.asarray(pts, dtype=float).reshape(-1, 2)


def fit_circle(points: Iterable[Any]) -> Dict[str, float]:
    """
    Least-squares circle through >= 3 points (x^2 + y^2 + D x + E y + F = 0).
    Returns {"x", "y", "r", "rms_px", "n"}; ValueError for fewer or collinear points.
    """
    pts = _xy(points, "point")
    if len(pts) < 3:
        raise ValueError("a circle needs at least 3 points on the rim")
    x, y = pts[:, 0], pts[:, 1]
    m = np.column_stack([x, y, np.ones_like(x)])
    if np.linalg.matrix_rank(pts - pts.mean(axis=0), tol=1e-6 * max(1.0, float(np.ptp(pts)))) < 2:
        raise ValueError("the rim points lie on a line")
    sol, *_ = np.linalg.lstsq(m, -(x * x + y * y), rcond=None)
    cx, cy = -sol[0] / 2.0, -sol[1] / 2.0
    r2 = cx * cx + cy * cy - sol[2]
    if not r2 > 0:
        raise ValueError("the rim points do not define a circle")
    r = math.sqrt(r2)
    resid = np.hypot(x - cx, y - cy) - r
    return {"x": float(cx), "y": float(cy), "r": float(r),
            "rms_px": float(np.sqrt(np.mean(resid ** 2))), "n": int(len(pts))}


def fit_affine(pairs: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """
    galvo = A * bfp_px + t from >= 3 pairs {"gx", "gy", "px", "py"} whose camera points
    are not collinear. Returns the six coefficients plus rms_px (camera pixels, through the
    inverse) and n.
    """
    if len(pairs) < 3:
        raise ValueError("the BFP calibration needs at least 3 spot positions")
    g = np.array([(_finite(p.get("gx"), "gx"), _finite(p.get("gy"), "gy")) for p in pairs])
    p = np.array([(_finite(q.get("px"), "px"), _finite(q.get("py"), "py")) for q in pairs])
    m = np.column_stack([p, np.ones(len(p))])
    if np.linalg.matrix_rank(m, tol=1e-6 * max(1.0, float(np.ptp(p)))) < 3:
        raise ValueError("the spot positions lie on a line: move the galvo along x and y")
    cx_, *_ = np.linalg.lstsq(m, g[:, 0], rcond=None)
    cy_, *_ = np.linalg.lstsq(m, g[:, 1], rcond=None)
    aff = {"a11": float(cx_[0]), "a12": float(cx_[1]), "tx": float(cx_[2]),
           "a21": float(cy_[0]), "a22": float(cy_[1]), "ty": float(cy_[2])}
    _check_affine(aff)
    back = np.array([invert_affine(aff, gx, gy) for gx, gy in g])
    aff["rms_px"] = float(np.sqrt(np.mean(np.sum((back - p) ** 2, axis=1))))
    aff["n"] = int(len(pairs))
    return aff


# ----------------------------------------------------------------------------- images

def to_gray(frame: Any) -> np.ndarray:
    img = np.asarray(frame)
    if img.ndim == 3:
        img = img.mean(axis=-1)
    img = np.squeeze(img)
    if img.ndim != 2 or img.size == 0:
        raise ValueError(f"expected a 2D frame, got shape {np.shape(frame)}")
    return img.astype(np.float64, copy=False)


def frame_stats(frame: Any, roi: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """
    Intensity numbers of one frame (or of roi = (x0, y0, x1, y1) in pixels): mean, median,
    1st/99th percentile, min, max, and the fraction of pixels at the frame's maximum value
    (saturation hint). Percentiles use at most ~1 Mpx.
    """
    img = to_gray(frame)
    h, w = img.shape
    if roi is not None:
        x0, y0, x1, y1 = (int(round(_finite(v, "roi"))) for v in roi)
        x0, x1 = sorted((max(0, min(w, x0)), max(0, min(w, x1))))
        y0, y1 = sorted((max(0, min(h, y0)), max(0, min(h, y1))))
        if x1 - x0 < 1 or y1 - y0 < 1:
            raise ValueError("roi is empty")
        img = img[y0:y1, x0:x1]
    stride = max(1, int(math.ceil(math.sqrt(img.size / 1.0e6))))
    sub = img[::stride, ::stride]
    p1, p50, p99 = np.percentile(sub, (1, 50, 99))
    vmax = float(img.max())
    return {
        "mean": float(img.mean()), "median": float(p50), "p1": float(p1), "p99": float(p99),
        "min": float(img.min()), "max": vmax, "std": float(sub.std()),
        "saturated_fraction": float(np.mean(sub >= vmax)) if vmax > 0 else 0.0,
        "width": int(w), "height": int(h),
    }


def _box3(img: np.ndarray) -> np.ndarray:
    p = np.pad(img, 1, mode="edge")
    return sum(p[dy:dy + img.shape[0], dx:dx + img.shape[1]]
               for dy in range(3) for dx in range(3)) / 9.0


def find_spot(frame: Any, min_snr: float = 8.0) -> Optional[Dict[str, Any]]:
    """
    The laser spot in a BFP-camera frame: brightest blob after a light blur, refined by the
    intensity-weighted centroid of the pixels above half its height. None when the peak is
    less than min_snr noise levels above the background (no spot).
    """
    img = to_gray(frame)
    h, w = img.shape
    s = max(1, int(math.ceil(max(h, w) / 512)))     # work on <= 512 px for the search
    hs, ws = (h // s) * s, (w // s) * s
    if hs == 0 or ws == 0:
        return None
    small = img[:hs, :ws].reshape(hs // s, s, ws // s, s).mean(axis=(1, 3))
    small = _box3(small)
    bg = float(np.median(small))
    noise = 1.4826 * float(np.median(np.abs(small - bg)))
    iy, ix = np.unravel_index(int(np.argmax(small)), small.shape)
    peak = float(small[iy, ix])
    snr = (peak - bg) / max(noise, 1e-9 * max(1.0, abs(peak)))
    if peak <= bg or snr < min_snr:
        return None
    # Refine on the full-resolution frame around the coarse maximum
    half = max(6, 4 * s)
    cx0, cy0 = ix * s + s // 2, iy * s + s // 2
    x0, x1 = max(0, cx0 - half), min(w, cx0 + half + 1)
    y0, y1 = max(0, cy0 - half), min(h, cy0 + half + 1)
    win = img[y0:y1, x0:x1] - bg
    level = 0.5 * float(win.max())
    wts = np.clip(win - level, 0, None)
    total = float(wts.sum())
    if total <= 0:
        x, y = float(cx0), float(cy0)
    else:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        x, y = float((wts * xx).sum() / total), float((wts * yy).sum() / total)
    return {"x": x, "y": y, "peak": peak, "background": bg, "snr": float(snr),
            "radius_px": float(math.sqrt(np.count_nonzero(wts) / math.pi))}


# ----------------------------------------------------------------------------- sweep

def analyse_sweep(radii: Sequence[float], signal: Sequence[float],
                  cfg: Optional[Dict[str, Any]] = None,
                  min_drop: float = 0.2) -> Dict[str, Any]:
    """
    Critical radius of a ring-radius sweep on the main camera: where the (lightly smoothed)
    signal first falls below halfway between its plateau (median of the first quarter) and
    its floor (5th percentile). Needs >= 5 points and a drop of at least `min_drop` of the
    plateau; else critical_counts is None and `reason` says why. With cfg, also the NA of
    the crossing under the current calibration.
    """
    r = np.asarray([_finite(v, "radius") for v in radii], dtype=float)
    s = np.asarray([_finite(v, "signal") for v in signal], dtype=float)
    out: Dict[str, Any] = {"critical_counts": None, "critical_na": None,
                           "plateau": None, "floor": None, "reason": None}
    if len(r) != len(s):
        raise ValueError("radii and signal differ in length")
    if len(r) < 5:
        out["reason"] = "need at least 5 radii"
        return out
    order = np.argsort(r)
    r, s = r[order], s[order]
    sm = np.convolve(np.pad(s, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
    hi = float(np.median(sm[: max(3, len(sm) // 4)]))
    lo = float(np.percentile(sm, 5))
    out["plateau"], out["floor"] = hi, lo
    if hi <= 0 or (hi - lo) < min_drop * abs(hi):
        out["reason"] = (f"no clear drop (floor {lo:.4g} vs plateau {hi:.4g}): "
                         "extend the sweep past the critical angle")
        return out
    half = 0.5 * (hi + lo)
    idx = np.where((sm[:-1] >= half) & (sm[1:] < half))[0]
    if not len(idx):
        out["reason"] = "the signal never crosses halfway down"
        return out
    i = int(idx[0])
    rc = float(r[i] + (half - sm[i]) * (r[i + 1] - r[i]) / (sm[i + 1] - sm[i]))
    out["critical_counts"] = rc
    if cfg is not None:
        out["critical_na"] = rc / counts_per_na(cfg)[0]
    return out


def sweep_radii(r_from: float, r_to: float, step: float) -> List[float]:
    """Radii from r_from to r_to (inclusive when it falls on the grid), step > 0, <= 400 steps."""
    a, b, d = _finite(r_from, "r_from"), _finite(r_to, "r_to"), _finite(step, "step")
    if d <= 0:
        raise ValueError("step must be > 0")
    n = int(math.floor((b - a) / d + 1e-9)) + 1
    if n < 2:
        raise ValueError("r_to must be larger than r_from")
    if n > 400:
        raise ValueError(f"{n} radii: use a larger step (at most 400)")
    return [a + i * d for i in range(n)]


# Copyright (C) 2020-2026 ImSwitch developers
# This file is part of ImSwitch.
#
# ImSwitch is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# ImSwitch is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

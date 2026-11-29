"""Find the sample: a coarse, bounded Z search for a slide whose focus is unknown.

Pure helpers for AutofocusController.findSample (no ImSwitch imports, unit
tested in test_find_sample.py). All distances are µm in the stage's user frame.

The sweep moves Z from the bottom of a window upwards in steps of about one
depth of field, scores every frame and keeps the whole curve; the sharpest
peak is refined with a fifth of the step. On an inverted stand like the FRAME
+Z moves the objective towards the slide, so the window reaches only half as
far above the objective's stored focus as below it, and never past the stage's
travel limits. Every sample plane on the way (dust on the coverslip, the
tissue, the far side of the slide) shows up as its own peak; the strongest
wins and the others are reported, so a dust plane cannot hide the tissue.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

WAVELENGTH_UM = 0.55
STEP_RANGE_UM = (2.0, 50.0)        # coarse step: about one depth of field, clipped
BELOW_RANGE_UM = (100.0, 1500.0)   # 40 steps below the stored focus, clipped
ABOVE_RANGE_UM = (50.0, 1000.0)    # 20 steps above it (towards the slide), clipped
SCORE_MAX_SIDE_PX = 768            # frames are scored at most this many pixels wide


def plan(na: Optional[float], focus_z: Optional[float], current_z: float,
         z_min: Optional[float] = None, z_max: Optional[float] = None, step: float = 0.0,
         limits: Tuple[float, float] = (-np.inf, np.inf)) -> Dict:
    """Window and step of a sweep.

    ``na`` is the objective's numerical aperture (0.25 when unknown) and
    ``focus_z`` its stored focus; without one the window is centred on
    ``current_z``. Given ``z_min``/``z_max``/``step`` win over the defaults;
    the window is always clipped to ``limits`` (the stage's travel range).
    ``error`` is set when nothing is left to sweep.
    """
    na = float(na) if na and na > 0 else 0.25
    default_step = float(np.clip(WAVELENGTH_UM / na ** 2, *STEP_RANGE_UM))
    centre = float(focus_z) if focus_z else float(current_z)
    below = float(np.clip(40 * default_step, *BELOW_RANGE_UM))
    above = float(np.clip(20 * default_step, *ABOVE_RANGE_UM))
    lo = centre - below if z_min is None else float(z_min)
    hi = centre + above if z_max is None else float(z_max)
    lo, hi = max(lo, float(limits[0])), min(hi, float(limits[1]))
    step = float(step) if step and step > 0 else default_step
    out = {"zMin": lo, "zMax": hi, "step": step, "centre": centre,
           "focusZ": float(focus_z) if focus_z else None, "na": na,
           "nSteps": len(positions(lo, hi, step)), "error": ""}
    if hi <= lo:
        out["error"] = f"Nothing to sweep: the window {lo:.1f}..{hi:.1f} µm is empty"
    return out


def positions(z_min: float, z_max: float, step: float) -> List[float]:
    """Z from ``z_min`` up to ``z_max`` every ``step`` (never above ``z_max``)."""
    if step <= 0 or z_max < z_min:
        return []
    n = int(np.floor((z_max - z_min) / step + 1e-6)) + 1
    return [round(z_min + i * step, 3) for i in range(n)]


def score(frame) -> Tuple[float, float]:
    """``(sharpness, mean)`` of a frame.

    Sharpness is the variance of the Laplacian of a grey copy at most
    ``SCORE_MAX_SIDE_PX`` wide: it follows structure a few camera pixels
    across, so the peak stays wide enough for a coarse step, and noise counts
    for little.
    """
    img = np.asarray(frame)
    if img.ndim == 3:
        img = img[..., :3].mean(axis=2)
    img = img.astype(np.float32)
    h, w = img.shape[:2]
    f = max(1, int(np.ceil(max(h, w) / SCORE_MAX_SIDE_PX)))
    if f > 1:
        img = cv2.resize(img, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(img, cv2.CV_32F).var()), float(img.mean())


def peaks(zs: Sequence[float], scores: Sequence[float], max_peaks: int = 5) -> List[Dict]:
    """Local maxima of a focus curve, strongest first: ``[{z, score, atEdge}]``.

    A peak stands out from the curve: above 1.5 times its median and a fifth
    of the strongest sample (a flat curve has none). Peaks closer than three samples are one
    peak (the stronger is kept). ``atEdge`` marks a maximum at either end of
    the window: the focus may lie beyond it.
    """
    s = np.asarray(scores, dtype=float)
    z = np.asarray(zs, dtype=float)
    if len(s) < 3 or not np.isfinite(s).any():
        return []
    s = np.where(np.isfinite(s), s, -np.inf)
    floor = max(1.5 * float(np.median(s[np.isfinite(s)])), 0.2 * float(s.max()))
    found = []
    for i in range(len(s)):
        left = s[i - 1] if i > 0 else -np.inf
        right = s[i + 1] if i < len(s) - 1 else -np.inf
        if s[i] > floor and s[i] > left and s[i] >= right:
            found.append(i)
    kept = []
    for i in sorted(found, key=lambda k: -s[k]):
        if all(abs(i - j) >= 3 for j in kept):
            kept.append(i)
    return [{"z": float(z[i]), "score": float(s[i]), "atEdge": i in (0, len(s) - 1)}
            for i in kept[:max_peaks]]


def refine_positions(best_z: float, step: float, z_min: float, z_max: float) -> List[float]:
    """Fine positions one coarse step either side of ``best_z``, a fifth of the step apart."""
    fine = max(step / 5.0, 0.5)
    return positions(max(z_min, best_z - step), min(z_max, best_z + step), fine)


def vertex(zs: Sequence[float], scores: Sequence[float]) -> float:
    """Z of the sharpest sample, moved to the vertex of a parabola through it
    and its neighbours (at most half a step, so a lopsided curve cannot pull
    it off)."""
    s = np.asarray(scores, dtype=float)
    z = np.asarray(zs, dtype=float)
    i = int(np.nanargmax(s))
    if 0 < i < len(s) - 1:
        a, b, c = s[i - 1], s[i], s[i + 1]
        denom = a - 2 * b + c
        if denom < 0:
            dz = (z[i + 1] - z[i - 1]) / 2.0
            return float(z[i] + np.clip(0.5 * (a - c) / denom, -0.5, 0.5) * dz)
    return float(z[i])

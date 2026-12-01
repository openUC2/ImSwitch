"""How far apart the two Z lifts of a FRAME are, from the tilt of the focus plane.

The FRAME's sample plate rides on two LZ40 focus stages on one line along Y,
LIFT_SPACING_MM apart (FR120 CAD: at y = -89 and +89 mm), each pushed by its
own captive-rod motor through a ~1.04:1 bell-crank. Both motors hang on one
driver, so a lost step on one side tilts the plate along Y and stays: the
focus then changes by slope_y x Y over the slide. The plate cannot tilt along
X through the lifts (both sit at x = 0), so slope_x is the slide holder or the
lift tops, not something the lifts correct.

From focus points (x, y, z in µm) a plane z = a x + b y + c is fitted:
slope_y = b (µm of focus per mm of Y = b x 1000), and the two lifts differ by
slope_y x spacing. On a FRAME +Z lowers the plate towards the objective, so
the side that needs more Z for focus stands higher: with a positive slope the
+Y lift is the higher one.

What to do with it:
- |difference| above RESYNC_UM: re-synchronise the lifts first (Z-Stage Sync
  drives both against the mechanical stop), then measure again;
- what stays after that is mechanical: turn the adjustment on one side by
  difference / (pitch x lever) turns.
"""
from typing import Dict, Iterable, Optional

import numpy as np

LIFT_SPACING_MM = 178.0    # FR120 CAD: LZ40 focus stages at y = -89 and +89 mm
LEVER_RATIO = 1.04         # Z per push of the LZ40 bell-crank (CAD)
ADJUST_PITCH_UM = 500.0    # an M3 thread per turn (assumed adjustment)
RESYNC_UM = 50.0           # above this, re-sync the lifts before adjusting by hand
LEVEL_UM = 10.0            # below this the lifts count as level


def fit_plane(points: Iterable[Dict]) -> Optional[Dict]:
    """Least-squares plane through points with x, y, z (µm), or None when the
    points do not span an area (fewer than 3, or all on one line)."""
    pts = np.array([[float(p["x"]), float(p["y"]), float(p["z"])] for p in points], dtype=float)
    if len(pts) < 3:
        return None
    A = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])
    if np.linalg.matrix_rank(A) < 3:
        return None
    (a, b, c), *_ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    residual = pts[:, 2] - A @ np.array([a, b, c])
    return {"a": float(a), "b": float(b), "c": float(c), "n": int(len(pts)),
            "rms_um": float(np.sqrt(np.mean(residual ** 2))),
            "span_x_mm": float(np.ptp(pts[:, 0]) / 1000.0),
            "span_y_mm": float(np.ptp(pts[:, 1]) / 1000.0)}


def lift_leveling(points: Iterable[Dict], lift_spacing_mm: float = LIFT_SPACING_MM,
                  adjust_pitch_um: float = ADJUST_PITCH_UM,
                  lever_ratio: float = LEVER_RATIO) -> Dict:
    """Slopes of the focus plane and what they mean for the two Z lifts."""
    plane = fit_plane(points)
    if plane is None:
        return {"status": "error",
                "message": "need at least 3 focus points that are not on one line"}
    slope_x = plane["a"] * 1000.0      # µm of Z per mm of X
    slope_y = plane["b"] * 1000.0      # µm of Z per mm of Y
    diff = slope_y * lift_spacing_mm  # +Y lift minus -Y lift, µm of Z
    turns = abs(diff) / (adjust_pitch_um * lever_ratio) if adjust_pitch_um > 0 else None
    if abs(diff) <= LEVEL_UM:
        advice = "level: the two lifts agree within %g µm" % LEVEL_UM
    elif abs(diff) > RESYNC_UM:
        advice = ("re-sync the lifts (Z-Stage Sync), then measure again; "
                  "adjust by hand only what stays")
    else:
        advice = "adjust by hand: lower the %s lift by %.0f µm (%.2f turns)" % (
            "+Y" if diff > 0 else "-Y", abs(diff), turns or 0)
    return {"status": "ok", "slopeXUmPerMm": round(slope_x, 3),
            "slopeYUmPerMm": round(slope_y, 3),
            "liftDifferenceUm": round(diff, 1),
            "higherLift": "+Y" if diff > 0 else "-Y",
            "adjustTurns": round(turns, 2) if turns is not None else None,
            "liftSpacingMm": lift_spacing_mm, "adjustPitchUm": adjust_pitch_um,
            "leverRatio": lever_ratio, "fit": plane, "advice": advice}

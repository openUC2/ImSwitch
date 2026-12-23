"""
Goniometer / Contact Angle Measurement Controller
===================================================
Measures left and right contact angles of a sessile drop on a substrate
using the mirror-geometry algorithm (contact_angle_cropped.py).

Assumes the droplet is cropped in view (or a crop ROI is set).
The mirror reflection produces a symmetric lens shape; the widest horizontal
line is the substrate baseline.

Provides:
- Snap image from camera (with optional crop ROI)
- Automated contact angle measurement (Canny + widest contour + polynomial tangent)
- Manual contact angle measurement (3-point tangent)
- Crop ROI management (set_crop / reset_crop)
- Live focus metric endpoint (Laplacian variance)
- Measurement history with CSV/JSON export
- Annotated result image download
"""

import numpy as np
import time
import base64
import traceback
from typing import Optional, Dict, Any, List
from scipy.ndimage import uniform_filter1d

try:
    import cv2
    hasCV2 = True
except ImportError:
    hasCV2 = False

from imswitch.imcommon.model import initLogger, APIExport
from imswitch.imcommon.framework import Signal, Thread, Worker, Mutex
from ..basecontrollers import LiveUpdatedController


# ──────────────────────────────────────────────
#  Default config — mirror-geometry algorithm
# ──────────────────────────────────────────────
DEFAULT_CONFIG = dict(
    canny_low=30,
    canny_high=100,
    blur_ksize=5,
    fit_frac=0.15,          # Fit radius as fraction of drop width
    poly_degree=2,          # Degree of local polynomial fit
    waist_rise_thresh=3,    # Min width increase (px) to confirm hydrophobic waist
    angle_range=(1, 179),
)


# ──────────────────────────────────────────────
#  Contact-angle image processing
#  Auto-detects hydrophilic (θ < 90°) vs hydrophobic (θ > 90°)
# ──────────────────────────────────────────────

def find_drop_contour(gray, config):
    """Find the drop+reflection contour via Canny."""
    k = config['blur_ksize']
    if k % 2 == 0:
        k += 1
    blurred = cv2.GaussianBlur(gray, (k, k), 1.5)
    edges = cv2.Canny(blurred, config['canny_low'], config['canny_high'])
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return max(contours, key=lambda c: cv2.boundingRect(c)[2])


def detect_regime(contour, waist_rise_thresh=3):
    """Determine whether the drop is hydrophobic (waist exists) or hydrophilic.

    Builds a width-vs-row profile and looks for a local width minimum (waist)
    below the widest row (equator). A waist means the drop overhangs the
    contact line → hydrophobic.

    Returns:
        ('hydrophobic', ys, lefts, rights, widths, waist_idx)  or
        ('hydrophilic', ys, lefts, rights, widths, equator_idx)
    """
    pts = contour[:, 0, :]
    y_min, y_max = int(pts[:, 1].min()), int(pts[:, 1].max())
    ys = np.arange(y_min, y_max + 1)
    n = len(ys)
    lefts = np.full(n, np.inf)
    rights = np.full(n, -np.inf)

    for x, y in pts:
        idx = y - y_min
        if 0 <= idx < n:
            if x < lefts[idx]:
                lefts[idx] = x
            if x > rights[idx]:
                rights[idx] = x

    valid = (lefts < np.inf) & (rights > -np.inf)
    widths = np.where(valid, rights - lefts, 0).astype(float)
    smooth_w = uniform_filter1d(widths, size=max(3, n // 30))

    equator_idx = int(np.argmax(smooth_w))

    # Search below equator for a waist
    min_idx = equator_idx
    found_waist = False
    for i in range(equator_idx + 1, len(smooth_w) - 1):
        if smooth_w[i] < smooth_w[min_idx]:
            min_idx = i
        elif smooth_w[i] > smooth_w[min_idx] + waist_rise_thresh:
            found_waist = True
            break

    if found_waist and min_idx > equator_idx:
        return 'hydrophobic', ys, lefts, rights, widths, min_idx
    else:
        return 'hydrophilic', ys, lefts, rights, widths, equator_idx


def measure_hydrophilic(contour, config):
    """Measure contact angles for a hydrophilic drop (θ < 90°).

    The tips (leftmost/rightmost contour points) are the contact points.
    Baseline = straight line through the two tips.
    Fits y(x) on the upper contour near each tip.
    """
    pts = contour[:, 0, :]
    left_tip = pts[np.argmin(pts[:, 0])].copy()
    right_tip = pts[np.argmax(pts[:, 0])].copy()

    dx = right_tip[0] - left_tip[0]
    dy = right_tip[1] - left_tip[1]
    slope = dy / (dx + 1e-10)
    intercept = left_tip[1] - slope * left_tip[0]
    baseline_tilt = float(np.degrees(np.arctan(slope)))

    # Upper contour (above baseline)
    baseline_y_at_x = slope * pts[:, 0] + intercept
    upper = pts[pts[:, 1] < baseline_y_at_x - 1]
    upper = upper[upper[:, 0].argsort()]

    drop_width = right_tip[0] - left_tip[0]
    fit_radius = max(10, int(drop_width * config['fit_frac']))

    def fit_and_angle(tip_x, side):
        if side == 'left':
            mask = (upper[:, 0] >= tip_x) & (upper[:, 0] <= tip_x + fit_radius)
        else:
            mask = (upper[:, 0] <= tip_x) & (upper[:, 0] >= tip_x - fit_radius)
        local = upper[mask]
        if len(local) < config['poly_degree'] + 1:
            return None, None
        try:
            poly = np.polyfit(local[:, 0].astype(float), local[:, 1].astype(float),
                              config['poly_degree'])
        except np.linalg.LinAlgError:
            return None, None
        delta = 1.0
        yp = np.polyval(poly, tip_x + delta) - np.polyval(poly, tip_x - delta)
        tangent = np.array([2 * delta, yp])
        baseline_dir = np.array([1.0, slope])
        cos_a = np.dot(tangent, baseline_dir) / (
            np.linalg.norm(tangent) * np.linalg.norm(baseline_dir) + 1e-10)
        angle = float(np.degrees(np.arccos(np.clip(cos_a, -1, 1))))
        return poly, angle

    poly_l, angle_l = fit_and_angle(left_tip[0], 'left')
    poly_r, angle_r = fit_and_angle(right_tip[0], 'right')

    result = {
        'left_angle': angle_l, 'right_angle': angle_r,
        'left_contact': (int(left_tip[0]), int(left_tip[1])),
        'right_contact': (int(right_tip[0]), int(right_tip[1])),
        'baseline_tilt_deg': baseline_tilt,
        'is_hydrophobic': False,
        'success': angle_l is not None and angle_r is not None,
    }
    debug = {
        'contour': contour, 'upper_contour': upper,
        'baseline_slope': slope, 'baseline_intercept': intercept,
        'poly_left': poly_l, 'poly_right': poly_r,
        'fit_radius': fit_radius, 'fit_mode': 'y(x)',
    }
    return result, debug


def measure_hydrophobic(contour, ys, lefts, rights, waist_idx, config):
    """Measure contact angles for a hydrophobic drop (θ > 90°).

    The "waist" (local width minimum below the equator) defines the baseline.
    Contact points are the left/right edges at the waist row.
    Fits x(y) on each edge above the waist.
    """
    baseline_y = int(ys[waist_idx])
    contact_left_x = int(lefts[waist_idx])
    contact_right_x = int(rights[waist_idx])

    # Build left/right edge arrays above waist
    valid_above = np.arange(waist_idx)
    valid_mask = (lefts[valid_above] < np.inf) & (rights[valid_above] > -np.inf)
    vi = valid_above[valid_mask]
    left_edge = np.column_stack([lefts[vi], ys[vi]])
    right_edge = np.column_stack([rights[vi], ys[vi]])

    drop_width = contact_right_x - contact_left_x
    fit_radius = max(10, int(drop_width * config['fit_frac']))

    def fit_and_angle(edge, side):
        mask = (edge[:, 1] >= baseline_y - fit_radius) & (edge[:, 1] < baseline_y)
        local = edge[mask]
        if len(local) < config['poly_degree'] + 1:
            return None, None
        try:
            poly = np.polyfit(local[:, 1].astype(float), local[:, 0].astype(float),
                              config['poly_degree'])
        except np.linalg.LinAlgError:
            return None, None
        delta = 1.0
        x_above = np.polyval(poly, baseline_y - delta)
        x_at = np.polyval(poly, baseline_y)
        tangent_up = np.array([x_above - x_at, delta])
        baseline_in = np.array([1.0, 0.0]) if side == 'left' else np.array([-1.0, 0.0])
        cos_a = np.dot(tangent_up, baseline_in) / (np.linalg.norm(tangent_up) + 1e-10)
        angle = float(np.degrees(np.arccos(np.clip(cos_a, -1, 1))))
        return poly, angle

    poly_l, angle_l = fit_and_angle(left_edge, 'left')
    poly_r, angle_r = fit_and_angle(right_edge, 'right')

    result = {
        'left_angle': angle_l, 'right_angle': angle_r,
        'left_contact': (contact_left_x, baseline_y),
        'right_contact': (contact_right_x, baseline_y),
        'baseline_tilt_deg': 0.0,
        'is_hydrophobic': True,
        'success': angle_l is not None and angle_r is not None,
    }
    debug = {
        'contour': contour,
        'baseline_y': baseline_y,
        'baseline_slope': 0.0, 'baseline_intercept': float(baseline_y),
        'left_edge': left_edge, 'right_edge': right_edge,
        'poly_left': poly_l, 'poly_right': poly_r,
        'fit_radius': fit_radius, 'fit_mode': 'x(y)',
    }
    return result, debug


def measure_contact_angles(gray, config=None, return_debug=False):
    """Measure contact angles, auto-detecting hydrophilic vs hydrophobic."""
    if config is None:
        config = DEFAULT_CONFIG
    gray = _resize_to_max(gray)
    contour = find_drop_contour(gray, config)
    if contour is None:
        r = {'left_angle': None, 'right_angle': None, 'success': False,
             'is_hydrophobic': False, 'baseline_tilt_deg': 0.0,
             'left_contact': None, 'right_contact': None}
        return (r, {}) if return_debug else r

    regime, ys, lefts, rights, widths, key_idx = detect_regime(
        contour, config.get('waist_rise_thresh', 3)
    )

    if regime == 'hydrophobic':
        result, debug = measure_hydrophobic(contour, ys, lefts, rights, key_idx, config)
    else:
        result, debug = measure_hydrophilic(contour, config)
    print("Measured angles: left=%.1f, right=%.1f, regime=%s, we are in hydrophobic regime" if result.get('is_hydrophobic') else "we are in hydrophilic regime", result['left_angle'], result['right_angle'], "hydrophobic" if result.get('is_hydrophobic') else "hydrophilic")
    lo, hi = config['angle_range']
    if result['left_angle'] is not None and not (lo <= result['left_angle'] <= hi):
        result['left_angle'] = None
    if result['right_angle'] is not None and not (lo <= result['right_angle'] <= hi):
        result['right_angle'] = None
    result['success'] = (
        result['left_angle'] is not None and result['right_angle'] is not None
    )
    return (result, debug) if return_debug else result


def _resize_to_max(frame, max_dim=800):
    """Resize frame so its longest edge does not exceed max_dim, preserving aspect ratio."""
    h, w = frame.shape[:2]
    if max(h, w) <= max_dim:
        return frame
    scale = max_dim / max(h, w)
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def draw_result(frame, result, debug, config=None, crop_offset=None):
    """Overlay measurement annotations on *frame* and return a resized display image.

    Supports both hydrophilic (fit_mode='y(x)') and hydrophobic (fit_mode='x(y)') rendering.
    Annotation thicknesses and font sizes scale proportionally with the image size
    (reference: 500 px). The image is down-scaled to max 800 px at the end.

    crop_offset = (ox, oy) shifts contour/curve points from cropped into full-frame coords.
    """
    if config is None:
        config = DEFAULT_CONFIG
    frame = _resize_to_max(frame)
    vis = frame.copy() if len(frame.shape) == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    h, w = vis.shape[:2]

    # Annotation scale factor: 1.0 at 500 px reference, larger for higher-res images.
    ann = max(h, w) / 500.0

    ox, oy = crop_offset if crop_offset else (0, 0)

    if 'contour' in debug:
        shifted = debug['contour'].copy()
        shifted[:, 0, 0] += ox
        shifted[:, 0, 1] += oy
        cv2.drawContours(vis, [shifted], -1, (0, 0, 180), max(1, round(ann)))

    if not result.get('success', False):
        cv2.putText(vis, "Detection failed",
                    (round(30 * ann), round(40 * ann)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.5, 0.9 * ann),
                    (0, 0, 255), max(1, round(2 * ann)))
        return vis

    left_pt = result['left_contact']
    right_pt = result['right_contact']
    fit_radius = debug.get('fit_radius', 60)
    fit_mode = debug.get('fit_mode', 'y(x)')
    slope = debug.get('baseline_slope', 0.0)
    intercept = debug.get('baseline_intercept', float(left_pt[1]))

    # Baseline across full image
    y_left  = int(slope * (0 - ox) + intercept + oy)
    y_right = int(slope * (w - ox) + intercept + oy)
    cv2.line(vis, (0, y_left), (w, y_right), (0, 255, 0), max(1, round(2 * ann)))

    cv2.circle(vis, left_pt,  max(3, round(6 * ann)), (0, 255, 255), -1)
    cv2.circle(vis, right_pt, max(3, round(6 * ann)), (0, 255, 255), -1)

    tangent_len = max(round(80 * ann), round(fit_radius * 1.5))
    delta = 1.0

    for side, poly, contact, angle in [
        ('left',  debug.get('poly_left'),  left_pt,  result['left_angle']),
        ('right', debug.get('poly_right'), right_pt, result['right_angle']),
    ]:
        if poly is None or angle is None:
            continue

        if fit_mode == 'y(x)':
            # Hydrophilic: polynomial y(x), draw curve and tangent in x-direction
            cx = contact[0] - ox
            if side == 'left':
                xs = np.linspace(cx, cx + fit_radius, 200)
            else:
                xs = np.linspace(cx - fit_radius, cx, 200)
            ys_fit = np.polyval(poly, xs)
            curve = np.column_stack((xs + ox, ys_fit + oy)).astype(np.int32)
            yp = np.polyval(poly, cx + delta) - np.polyval(poly, cx - delta)
            tvec = np.array([2 * delta, yp])
        else:
            # Hydrophobic: polynomial x(y), draw curve and tangent in y-direction
            baseline_y = debug['baseline_y']
            ys_fit = np.linspace(baseline_y - fit_radius, baseline_y, 200)
            xs_fit = np.polyval(poly, ys_fit)
            curve = np.column_stack((xs_fit + ox, ys_fit + oy)).astype(np.int32)
            x_above = np.polyval(poly, baseline_y - delta)
            x_at = np.polyval(poly, baseline_y)
            tvec = np.array([x_above - x_at, -delta])  # Image coords (y-down)

        for i in range(len(curve) - 1):
            cv2.line(vis, tuple(curve[i]), tuple(curve[i + 1]),
                     (0, 255, 255), max(1, round(2 * ann)))

        tvec = tvec / (np.linalg.norm(tvec) + 1e-10)
        pt = np.array([float(contact[0]), float(contact[1])])
        cv2.line(vis,
                 tuple((pt - tvec * tangent_len).astype(int)),
                 tuple((pt + tvec * tangent_len).astype(int)),
                 (255, 0, 255), max(1, round(2 * ann)))

        text = f"{angle:.1f} deg"
        if side == 'left':
            tx, ty = contact[0] + round(12 * ann), contact[1] - round(15 * ann)
        else:
            tx, ty = contact[0] - round(120 * ann), contact[1] - round(15 * ann)
        cv2.putText(vis, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.4, 0.7 * ann), (255, 255, 255), max(1, round(2 * ann)))

    left_a  = result['left_angle']  or 0
    right_a = result['right_angle'] or 0
    label = "hydrophobic" if result.get('is_hydrophobic') else "hydrophilic"
    cv2.putText(vis, f"{(left_a + right_a) / 2:.1f} deg avg ({label})",
                (round(15 * ann), round(25 * ann)),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.4, 0.6 * ann),
                (255, 255, 255), max(1, round(2 * ann)))
    tilt = result.get('baseline_tilt_deg', 0) or 0
    cv2.putText(vis, f"Tilt: {tilt:+.2f} deg",
                (round(15 * ann), round(50 * ann)),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.4, 0.6 * ann),
                (0, 255, 0), max(1, round(2 * ann)))
    return vis


def compute_manual_angle(baseline_pt1, baseline_pt2, tangent_pt):
    """Compute contact angle from 3 manually selected points.

    baseline_pt1/2 define the substrate line; tangent_pt is on the drop edge.
    The contact point is the closest baseline endpoint to tangent_pt.
    """
    b1 = np.array(baseline_pt1, dtype=float)
    b2 = np.array(baseline_pt2, dtype=float)
    tp = np.array(tangent_pt, dtype=float)
    contact = b1 if np.linalg.norm(tp - b1) < np.linalg.norm(tp - b2) else b2
    baseline_vec = b2 - b1
    tangent_vec = tp - contact
    cos_angle = np.dot(baseline_vec, tangent_vec) / (
        np.linalg.norm(baseline_vec) * np.linalg.norm(tangent_vec) + 1e-10
    )
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


# ──────────────────────────────────────────────
#  Controller
# ──────────────────────────────────────────────

class GoniometerController(LiveUpdatedController):
    """
    Goniometer – contact angle measurement controller (mirror-geometry algorithm).

    Provides snap, crop ROI management, automated measurement,
    manual 3-point measurement, live focus metric, measurement history,
    and annotated result image download.
    """

    sigGoniometerResult = Signal(object)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._logger = initLogger(self)

        # Camera
        if hasattr(self._setupInfo, 'goniometer') and self._setupInfo.goniometer is not None:
            self.camera = getattr(self._setupInfo.goniometer, 'camera', None)
        else:
            self.camera = None
        if self.camera is None:
            try:
                all_detectors = self._master.detectorsManager.getAllDeviceNames()
                if all_detectors:
                    self.camera = all_detectors[0]
            except Exception:
                pass

        # Processing config
        self._config = dict(DEFAULT_CONFIG)

        # Snapped image (numpy)
        self._snapped_image = None   # BGR
        self._snapped_gray = None    # grayscale

        # Crop ROI in full-frame camera pixel space: dict(x1, y1, x2, y2) or None
        self._crop_roi: Optional[Dict[str, int]] = None

        # Last annotated result image (BGR)
        self._result_image = None

        # Measurement history
        self._measurements: List[Dict[str, Any]] = []

        self._logger.info("GoniometerController initialized (camera=%s)", self.camera)

    # ───────── helpers ─────────

    def _get_frame(self):
        """Grab the latest frame from the detector."""
        if self.camera is None:
            raise ValueError("No camera configured")
        detector = self._master.detectorsManager[self.camera]
        frame = detector.getLatestFrame()
        if frame is None:
            raise ValueError("No frame available from camera")
        return frame

    def _normalise_frame(self, frame):
        """Ensure uint8 BGR with percentile-based contrast stretch. Colour frames
        arrive RGB, as every ImSwitch camera delivers them.

        Normalises by the 1st–99th percentile so that a single hot pixel or
        a near-uniformly-bright 16-bit frame does not collapse to white.
        """
        if frame.dtype != np.uint8:
            f = frame.astype(np.float32)
            lo = float(np.percentile(f, 1))
            hi = float(np.percentile(f, 99))
            if hi > lo:
                f = np.clip((f - lo) / (hi - lo) * 255.0, 0.0, 255.0)
            else:
                # Fallback: simple bit-shift for 16-bit, zero for others
                f = (frame >> 8).astype(np.float32) if frame.dtype == np.uint16 else np.zeros_like(frame, dtype=np.float32)
            frame = f.astype(np.uint8)
        if len(frame.shape) == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        return cv2.cvtColor(np.ascontiguousarray(frame[..., :3]), cv2.COLOR_RGB2BGR)

    def _image_to_base64(self, image):
        """Encode image to base64 data-URI (JPEG)."""
        ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        b64 = base64.b64encode(buf.tobytes()).decode('ascii')
        return f"data:image/jpeg;base64,{b64}"

    def _apply_crop(self, frame_bgr, frame_gray):
        """Apply _crop_roi to both BGR and gray frames. Returns (bgr, gray, offset)."""
        if self._crop_roi is None:
            return frame_bgr, frame_gray, (0, 0)
        h, w = frame_bgr.shape[:2]
        x1 = max(0, self._crop_roi['x1'])
        y1 = max(0, self._crop_roi['y1'])
        x2 = min(w, self._crop_roi['x2'])
        y2 = min(h, self._crop_roi['y2'])
        if x2 <= x1 or y2 <= y1:
            return frame_bgr, frame_gray, (0, 0)
        return frame_bgr[y1:y2, x1:x2], frame_gray[y1:y2, x1:x2], (x1, y1)

    # ───────── API: configuration ─────────

    @APIExport(runOnUIThread=True)
    def get_config_goniometer(self) -> Dict[str, Any]:
        """Return current processing configuration."""
        return dict(self._config)

    @APIExport(runOnUIThread=True, requestType="POST")
    def set_config_goniometer(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Update one or more processing parameters."""
        for key, value in params.items():
            if key in self._config:
                self._config[key] = value
        return dict(self._config)

    @APIExport(runOnUIThread=True, requestType="POST")
    def reset_config_goniometer(self) -> Dict[str, Any]:
        """Reset processing parameters to defaults."""
        self._config = dict(DEFAULT_CONFIG)
        return dict(self._config)

    # ───────── API: crop ROI ─────────

    @APIExport(runOnUIThread=True, requestType="POST")
    def set_crop_goniometer(self,
                             x1: int = 0, y1: int = 0,
                             x2: int = 0, y2: int = 0) -> Dict[str, Any]:
        """Set a crop ROI in full sensor-pixel coordinates.

        The snap and processing pipeline will apply this crop.
        x1, y1, x2, y2 are pixel indices in the full camera frame.
        """
        if x2 <= x1 or y2 <= y1:
            return {"success": False, "error": "Invalid crop: x2>x1 and y2>y1 required"}
        self._crop_roi = dict(x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2))
        self._logger.info("Crop ROI set: %s", self._crop_roi)
        return {"success": True, "crop_roi": self._crop_roi}

    @APIExport(runOnUIThread=True, requestType="POST")
    def reset_crop_goniometer(self) -> Dict[str, Any]:
        """Clear the crop ROI so the full frame is used."""
        self._crop_roi = None
        return {"success": True, "crop_roi": None}

    @APIExport(runOnUIThread=True)
    def get_crop_goniometer(self) -> Dict[str, Any]:
        """Return the current crop ROI (or null if none)."""
        return {"crop_roi": self._crop_roi}

    # ───────── API: snap ─────────

    @APIExport(runOnUIThread=True)
    def snap_goniometer(self) -> Dict[str, Any]:
        """Capture the current frame, apply crop if set, and return as base64 JPEG."""
        try:
            raw = self._get_frame()
            bgr = self._normalise_frame(raw)
            if len(bgr.shape) == 3:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            else:
                gray = bgr
                bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

            # Apply crop (stores cropped versions; offset used during drawing)
            crop_bgr, crop_gray, offset = self._apply_crop(bgr, gray)

            self._snapped_image = crop_bgr
            self._snapped_gray = crop_gray
            self._result_image = None

            # Encode the cropped image for display
            display_img = self._image_to_base64(self._snapped_image)

            # If a crop is active, also encode a full-frame view with the crop rectangle drawn
            preview_img = display_img
            if self._crop_roi is not None:
                full_vis = bgr.copy()
                r = self._crop_roi
                cv2.rectangle(full_vis, (r['x1'], r['y1']), (r['x2'], r['y2']), (80, 180, 255), 2)
                preview_img = self._image_to_base64(full_vis)

            return {
                "success": True,
                "image": display_img,
                "preview_image": preview_img,
                "shape": list(self._snapped_image.shape),
                "crop_roi": self._crop_roi,
                "timestamp": time.time(),
            }
        except Exception as e:
            self._logger.error("snap_goniometer failed: %s", traceback.format_exc())
            return {"success": False, "error": str(e)}

    # ───────── API: automated measurement ─────────

    @APIExport(runOnUIThread=True)
    def measure_auto_goniometer(self) -> Dict[str, Any]:
        """Run automated contact-angle measurement on the snapped (cropped) image."""
        if self._snapped_gray is None:
            return {"success": False, "error": "No image snapped yet"}
        try:
            result, debug = measure_contact_angles(
                self._snapped_gray, self._config, return_debug=True
            )

            # Draw on the snapped (cropped) image BEFORE shifting contact points,
            # so all coordinates remain in the snapped-image coordinate space.
            self._result_image = draw_result(
                self._snapped_image, result, debug, self._config, crop_offset=None
            )

            # Shift contact points into full-frame coords for the returned data.
            crop_offset = (self._crop_roi['x1'], self._crop_roi['y1']) if self._crop_roi else None
            if crop_offset and result.get('left_contact') is not None:
                result['left_contact'] = (
                    result['left_contact'][0] + crop_offset[0],
                    result['left_contact'][1] + crop_offset[1],
                )
                result['right_contact'] = (
                    result['right_contact'][0] + crop_offset[0],
                    result['right_contact'][1] + crop_offset[1],
                )

            return {
                "success": result.get("success", False),
                "left_angle": result.get("left_angle"),
                "right_angle": result.get("right_angle"),
                "baseline_tilt_deg": result.get("baseline_tilt_deg"),
                "is_hydrophobic": result.get("is_hydrophobic", False),
                "left_contact": result.get("left_contact"),
                "right_contact": result.get("right_contact"),
                "annotated_image": self._image_to_base64(self._result_image),
                "timestamp": time.time(),
            }
        except Exception as e:
            self._logger.error("measure_auto_goniometer failed: %s", traceback.format_exc())
            return {"success": False, "error": str(e)}

    # ───────── API: manual measurement ─────────

    @APIExport(runOnUIThread=True, requestType="POST")
    def measure_manual_goniometer(self,
                                  baseline_x1: float = 0, baseline_y1: float = 0,
                                  baseline_x2: float = 0, baseline_y2: float = 0,
                                  tangent_x: float = 0, tangent_y: float = 0) -> Dict[str, Any]:
        """Compute contact angle from 3 user-selected points."""
        try:
            angle = compute_manual_angle(
                (baseline_x1, baseline_y1),
                (baseline_x2, baseline_y2),
                (tangent_x, tangent_y),
            )
            annotated_b64 = None
            if self._snapped_image is not None:
                vis = self._snapped_image.copy()
                mh, mw = vis.shape[:2]
                ann = max(mh, mw) / 500.0
                b1 = (int(baseline_x1), int(baseline_y1))
                b2 = (int(baseline_x2), int(baseline_y2))
                tp = (int(tangent_x), int(tangent_y))
                d1 = np.linalg.norm(np.array(tp) - np.array(b1, dtype=float))
                d2 = np.linalg.norm(np.array(tp) - np.array(b2, dtype=float))
                contact = b1 if d1 < d2 else b2
                cv2.line(vis, b1, b2, (0, 255, 0), max(1, round(2 * ann)))
                cv2.line(vis, contact, tp, (255, 0, 255), max(1, round(2 * ann)))
                cv2.circle(vis, contact, max(3, round(6 * ann)), (255, 255, 0), -1)
                cv2.circle(vis, tp, max(3, round(6 * ann)), (0, 255, 255), -1)
                cv2.putText(vis, f"{angle:.1f} deg",
                            (contact[0] + round(10 * ann), contact[1] - round(20 * ann)),
                            cv2.FONT_HERSHEY_SIMPLEX, max(0.4, 0.8 * ann),
                            (255, 255, 255), max(1, round(2 * ann)))
                self._result_image = vis
                annotated_b64 = self._image_to_base64(vis)

            return {
                "success": True,
                "angle": 180-angle,
                "annotated_image": annotated_b64,
                "timestamp": time.time(),
            }
        except Exception as e:
            self._logger.error("measure_manual_goniometer failed: %s", traceback.format_exc())
            return {"success": False, "error": str(e)}

    # ───────── API: focus metric ─────────

    @APIExport(runOnUIThread=True)
    def get_focus_metric_goniometer(self) -> Dict[str, Any]:
        """Return a live focus sharpness metric (Laplacian variance) of the current frame.

        Higher is sharper. Useful for manual focus alignment before measurement.
        The crop ROI is applied if set, so the metric reflects only the droplet region.
        """
        try:
            raw = self._get_frame()
            bgr = self._normalise_frame(raw)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if len(bgr.shape) == 3 else bgr

            # Apply crop for more localised metric
            _, gray_crop, _ = self._apply_crop(bgr, gray)

            lap = cv2.Laplacian(gray_crop, cv2.CV_64F)
            metric = float(np.var(lap))
            return {
                "success": True,
                "focus_metric": metric,
                "timestamp": time.time(),
            }
        except Exception as e:
            return {"success": False, "focus_metric": 0.0, "error": str(e)}

    # ───────── API: measurement history ─────────

    @APIExport(runOnUIThread=True, requestType="POST")
    def add_measurement_goniometer(self, measurement: Dict[str, Any] = None) -> Dict[str, Any]:
        """Add a measurement result to the history list."""
        if measurement is None:
            measurement = {}
        entry = {
            "id": len(self._measurements) + 1,
            "timestamp": measurement.get("timestamp", time.time()),
            "left_angle": measurement.get("left_angle"),
            "right_angle": measurement.get("right_angle"),
            "mode": measurement.get("mode", "auto"),
        }
        self._measurements.append(entry)
        return {"success": True, "measurement": entry, "total": len(self._measurements)}

    @APIExport(runOnUIThread=True)
    def get_measurements_goniometer(self) -> Dict[str, Any]:
        """Return the full measurement history."""
        return {"measurements": self._measurements, "total": len(self._measurements)}

    @APIExport(runOnUIThread=True, requestType="POST")
    def clear_measurements_goniometer(self) -> Dict[str, Any]:
        """Clear all stored measurements."""
        self._measurements = []
        return {"success": True, "total": 0}

    # ───────── API: camera settings ─────────

    @APIExport(runOnUIThread=True)
    def get_camera_settings_goniometer(self) -> Dict[str, Any]:
        """Return current camera exposure time and gain."""
        if self.camera is None:
            return {"success": False, "exposure_time": None, "gain": None}
        try:
            det = self._master.detectorsManager[self.camera]
            exposure = None
            gain = None
            for attr in ('getExposureTime', 'exposureTime', 'exposure_time'):
                if hasattr(det, attr):
                    val = getattr(det, attr)
                    exposure = val() if callable(val) else val
                    break
            for attr in ('getGain', 'gain'):
                if hasattr(det, attr):
                    val = getattr(det, attr)
                    gain = val() if callable(val) else val
                    break
            return {"success": True, "exposure_time": exposure, "gain": gain}
        except Exception as e:
            return {"success": False, "exposure_time": None, "gain": None, "error": str(e)}

    @APIExport(runOnUIThread=True, requestType="POST")
    def set_camera_settings_goniometer(self,
                                        exposure_time: float = None,
                                        gain: float = None) -> Dict[str, Any]:
        """Set camera exposure time and/or gain via the detector manager."""
        if self.camera is None:
            return {"success": False, "error": "No camera configured"}
        try:
            det = self._master.detectorsManager[self.camera]
            if exposure_time is not None:
                for method in ('setExposureTime', 'setParameter'):
                    if hasattr(det, method):
                        if method == 'setParameter':
                            det.setParameter('exposure', float(exposure_time))
                        else:
                            getattr(det, method)(float(exposure_time))
                        break
            if gain is not None:
                for method in ('setGain', 'setParameter'):
                    if hasattr(det, method):
                        if method == 'setParameter':
                            det.setParameter('gain', float(gain))
                        else:
                            getattr(det, method)(float(gain))
                        break
            return {"success": True}
        except Exception as e:
            self._logger.error("set_camera_settings_goniometer failed: %s", e)
            return {"success": False, "error": str(e)}

    # ───────── API: download result image ─────────

    @APIExport(runOnUIThread=True)
    def download_result_image_goniometer(self, format: str = "png"):
        """Return the last annotated result image as a downloadable response."""
        if self._result_image is None:
            return {"success": False, "error": "No result image available"}
        try:
            from fastapi.responses import Response
            if format == "jpg":
                ok, buf = cv2.imencode('.jpg', self._result_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                media = "image/jpeg"
            else:
                ok, buf = cv2.imencode('.png', self._result_image)
                media = "image/png"
            if not ok:
                return {"success": False, "error": "Encoding failed"}
            return Response(content=buf.tobytes(), media_type=media)
        except ImportError:
            return {"success": True, "image": self._image_to_base64(self._result_image)}

    @APIExport(runOnUIThread=True)
    def download_snapped_image_goniometer(self, format: str = "png"):
        """Return the snapped (raw/cropped) image as a downloadable response."""
        if self._snapped_image is None:
            return {"success": False, "error": "No snapped image available"}
        try:
            from fastapi.responses import Response
            if format == "jpg":
                ok, buf = cv2.imencode('.jpg', self._snapped_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                media = "image/jpeg"
            else:
                ok, buf = cv2.imencode('.png', self._snapped_image)
                media = "image/png"
            if not ok:
                return {"success": False, "error": "Encoding failed"}
            return Response(content=buf.tobytes(), media_type=media)
        except ImportError:
            return {"success": True, "image": self._image_to_base64(self._snapped_image)}

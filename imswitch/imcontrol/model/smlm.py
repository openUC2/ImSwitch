"""Single-molecule localization fast enough to follow the camera (numpy and OpenCV only).

``localize`` works on a block of frames: each frame is band-passed (difference of Gaussians),
local maxima above k times its noise become candidates, and the windows around all candidates
of the block are fitted at once. ``LiveReconstruction`` adds them up to a super-resolved
image and to numbers that tell whether the blinking is any good.

Coordinates are camera pixels with a pixel's centre at its integer index; photons are
electrons, (ADU - offset) * electrons_per_adu.
"""
import collections
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np
from pydantic import BaseModel, Field
from scipy.special import ndtr

from .smlm_drift import DriftTracker, interpolate

# one localization: columns of the arrays below
COLUMNS = ("frame", "x", "y", "photons", "background", "sigma", "precision")
FRAME, X, Y, PHOTONS, BACKGROUND, SIGMA, PRECISION = range(len(COLUMNS))
# what ThunderSTORM, Picasso and webSMLM read
CSV_HEADER = ('"frame","x [nm]","y [nm]","sigma [nm]","intensity [photon]",'
              '"offset [photon]","uncertainty [nm]"\n')
MAX_CANVAS = 4096       # px; the reconstruction's zoom is lowered to fit


class LocalizationSettings(BaseModel):
    """How to find and fit blinks, and what the reconstruction looks like."""
    threshold: float = Field(5.0, ge=1, le=50, description="Detection: a local maximum of the "
                             "band-passed frame above this many times its noise")
    psf_sigma_px: float = Field(1.3, ge=0.6, le=5, description="Expected width (sigma) of a "
                                "molecule's image, camera px; about 0.21 * wavelength / NA")
    fit: Literal["mle", "phasor"] = Field("mle", description="mle: Gaussian maximum-likelihood fit "
                                          "with precision; phasor: several times faster, no width")
    remove_static: bool = Field(False, description="Detection ignores what does not blink "
                                "(background structure, beads): the median of the last seconds")
    max_precision_nm: float = Field(50, gt=0, description="Drop localizations worse than this")
    pixel_size_nm: Optional[float] = Field(None, gt=0, description="Camera pixel in the sample; "
                                           "None: the pixel size of the current objective")
    super_resolution_pixel_size_nm: float = Field(20.0, gt=0, description="Pixel of the "
                                                  "reconstruction")
    offset_adu: Optional[float] = Field(None, ge=0, description="Camera value without light; "
                                        "None: the darkest pixels of the first frame")
    electrons_per_adu: float = Field(1.0, gt=0, description="Camera gain")
    read_noise_e: float = Field(1.6, ge=0, description="Read noise, electrons")
    correct_drift: bool = Field(True, description="Follow the XY drift of the sample from the "
                                "localizations and take it out of the reconstruction; the "
                                "localization table keeps the measured positions")
    drift_localizations: int = Field(500, ge=100, le=20000, description="Localizations per drift "
                                     "estimate: more are steadier, fewer follow faster")


def bandpass(frame: np.ndarray, sigma: float) -> np.ndarray:
    image = frame.astype(np.float32)
    return cv2.GaussianBlur(image, (0, 0), sigma) - cv2.GaussianBlur(image, (0, 0), 2 * sigma)


def detect(filtered: np.ndarray, threshold: float, radius: int) -> Tuple[np.ndarray, np.ndarray]:
    """Rows and columns of the local maxima above ``threshold`` times the noise."""
    sample = filtered[::5, ::5]
    noise = 1.4826 * float(np.median(np.abs(sample - np.median(sample)))) or 1e-6
    size = 2 * radius + 1
    highest = cv2.dilate(filtered, np.ones((size, size), np.uint8))
    h, w = filtered.shape
    bright = np.flatnonzero(filtered > threshold * noise)
    rows, cols = np.divmod(bright[filtered.ravel()[bright] >= highest.ravel()[bright]], w)
    inside = (rows >= radius) & (rows < h - radius) & (cols >= radius) & (cols < w - radius)
    return rows[inside], cols[inside]


def phasor(windows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """x, y from the window's centre by the phase of the first Fourier coefficient
    (Martens et al. 2018)."""
    w = windows.shape[1]
    wave = np.exp(-2j * np.pi * np.arange(w) / w)
    angles = (np.angle(windows.sum(axis=1) @ wave), np.angle(windows.sum(axis=2) @ wave))
    return tuple((-a % (2 * np.pi)) * w / (2 * np.pi) - w // 2 for a in angles)


def _moments(windows: np.ndarray, sigma: float) -> np.ndarray:
    """Start values (n, 5) of the fit: x, y, photons, background, sigma."""
    n, w = windows.shape[:2]
    edge = np.concatenate([windows[:, 0], windows[:, -1], windows[:, 1:-1, 0],
                           windows[:, 1:-1, -1]], axis=1)
    background = np.maximum(np.median(edge, axis=1), 0.01)
    r = w // 2
    share = math.erf(w / (2 * sigma * math.sqrt(2))) ** 2
    photons = np.maximum((windows.sum((1, 2)) - background * w * w) / share, 10.0)
    x, y = phasor(windows)
    return np.column_stack([np.clip(x, -r / 2, r / 2), np.clip(y, -r / 2, r / 2),
                            photons, background, np.full(n, sigma)])


def fit_gaussians(windows: np.ndarray, sigma: float, read_variance: float,
                  iterations: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Maximum-likelihood fit of a pixel-integrated Gaussian to all windows at once.

    Fisher scoring on x, y, photons, background and sigma; the read noise is added to data
    and model, which makes it right for sCMOS cameras (Huang et al. 2013).

    Returns:
        parameters (n, 5) and the standard error of x and y (n,), px.
    """
    r = windows.shape[1] // 2
    grid = np.arange(-r, r + 1)
    theta = _moments(windows, sigma)
    data = np.maximum(windows + read_variance, 1e-3)
    step_limit = np.array([0.7, 0.7, np.inf, np.inf, 0.25 * sigma])
    information = None
    for _ in range(iterations):
        x, y, photons, background, s = (theta[:, i, None] for i in range(5))

        def axis(centre):
            """Share of each pixel along one axis, its derivative by centre and by sigma."""
            hi, lo = (grid + 0.5 - centre) / s, (grid - 0.5 - centre) / s
            g_hi, g_lo = np.exp(-hi ** 2 / 2), np.exp(-lo ** 2 / 2)
            norm = 1 / (math.sqrt(2 * math.pi) * s)
            return (ndtr(hi) - ndtr(lo), (g_lo - g_hi) * norm, (lo * g_lo - hi * g_hi) * norm)

        (ex, dx, sx), (ey, dy, sy) = axis(x), axis(y)
        n_ = photons[:, :, None]
        psf = ey[:, :, None] * ex[:, None, :]
        derivatives = np.stack([
            n_ * ey[:, :, None] * dx[:, None, :], n_ * dy[:, :, None] * ex[:, None, :], psf,
            np.ones_like(psf),
            n_ * (ey[:, :, None] * sx[:, None, :] + sy[:, :, None] * ex[:, None, :])],
            axis=1).reshape(len(windows), 5, -1)
        model = (n_ * psf + background[:, :, None] + read_variance).reshape(len(windows), 1, -1)
        weighted = derivatives / model
        information = weighted @ derivatives.transpose(0, 2, 1)
        information[:, range(5), range(5)] *= 1 + 1e-6
        residual = data.reshape(len(windows), -1, 1) - model.transpose(0, 2, 1)
        try:
            step = np.linalg.solve(information, weighted @ residual)[..., 0]
        except np.linalg.LinAlgError:
            break
        theta += np.clip(step, -step_limit, step_limit)
        theta[:, :2] = np.clip(theta[:, :2], -r, r)
        theta[:, 2] = np.maximum(theta[:, 2], 1.0)
        theta[:, 3] = np.maximum(theta[:, 3], 0.01)
        theta[:, 4] = np.clip(theta[:, 4], 0.3 * sigma, 3 * sigma)
    try:
        variance = np.linalg.inv(information)[:, range(2), range(2)]
    except np.linalg.LinAlgError:
        variance = np.full((len(windows), 2), np.nan)
    with np.errstate(invalid="ignore"):
        return theta, np.sqrt(variance.mean(axis=1))


class Localizer:
    """``localize`` with the memory that ``remove_static`` needs."""

    def __init__(self, settings: LocalizationSettings):
        self.settings = settings
        self._past: Deque[np.ndarray] = collections.deque(maxlen=20)
        self._static: Optional[np.ndarray] = None
        self._static_at = 0.0
        self.offset = settings.offset_adu

    def _remove_static(self, filtered: np.ndarray) -> np.ndarray:
        now = time.monotonic()
        if self._past and self._past[0].shape != filtered.shape:
            self._past.clear()
            self._static = None
        if now - self._static_at > 0.2:
            self._static_at = now
            self._past.append(filtered)
            # ponytail: one frame every 0.2 s, 4 s in all; a dye that stays on longer fades
            if len(self._past) >= 5:
                self._static = np.median(self._past, axis=0).astype(np.float32)
        return filtered if self._static is None else filtered - self._static

    def localize(self, frames: Sequence[np.ndarray], first_index: int = 0,
                 pixel_nm: float = 100.0) -> np.ndarray:
        """Localizations (n, len(COLUMNS)) of a block of frames; positions and widths in px."""
        s = self.settings
        radius = max(3, int(round(2.5 * s.psf_sigma_px)))
        if self.offset is None:
            self.offset = estimate_offset(frames[0])
        windows: List[np.ndarray] = []
        places = []
        grid = np.arange(-radius, radius + 1)
        for i, frame in enumerate(frames):
            if frame.ndim == 3:
                frame = frame.mean(axis=2)
            filtered = bandpass(frame, s.psf_sigma_px)
            if s.remove_static:
                filtered = self._remove_static(filtered)
            rows, cols = detect(filtered, s.threshold, radius)
            if len(rows):
                windows.append(frame[rows[:, None, None] + grid[:, None],
                                     cols[:, None, None] + grid])
                places.append(np.column_stack([np.full(len(rows), first_index + i), cols, rows]))
        if not windows:
            return np.empty((0, len(COLUMNS)))
        data = (np.concatenate(windows).astype(np.float64) - self.offset) * s.electrons_per_adu
        place = np.concatenate(places).astype(np.float64)
        if s.fit == "phasor":
            theta = _moments(data, s.psf_sigma_px)
            error = self._thompson(theta, s.psf_sigma_px)
        else:
            theta, error = fit_gaussians(data, s.psf_sigma_px, s.read_noise_e ** 2)
        good = ((np.abs(theta[:, :2]) < radius / 2).all(axis=1) & (theta[:, 2] > 10)
                & (theta[:, 4] > 0.5 * s.psf_sigma_px) & (theta[:, 4] < 2 * s.psf_sigma_px)
                & (error * pixel_nm <= s.max_precision_nm))
        found = np.column_stack([place[:, 0], place[:, 1:] + theta[:, :2], theta[:, 2:], error])
        return found[good]

    def _thompson(self, theta: np.ndarray, sigma: float) -> np.ndarray:
        """Standard error of x and y (px) after Mortensen et al. 2010, for the phasor."""
        photons, background = theta[:, 2], theta[:, 3] + self.settings.read_noise_e ** 2
        sa2 = sigma ** 2 + 1 / 12
        return np.sqrt(sa2 / photons * (16 / 9 + 8 * np.pi * sa2 * background / photons))


class LiveReconstruction:
    """Adds up localizations: image, totals and one line per second.

    With ``correct_drift`` new localizations are drawn with the drift known so far and drawn
    again once the drift of their own time is known (every ``drift_localizations``).
    """

    HISTORY = 900           # s
    DRIFT_SHARE = 0.1       # of the time the drift may take; beyond it the steps get longer

    def __init__(self, shape: Tuple[int, int], pixel_nm: float, settings: LocalizationSettings):
        self.pixel_nm = pixel_nm
        self.zoom = min(max(pixel_nm / settings.super_resolution_pixel_size_nm, 1.0),
                        MAX_CANVAS / max(shape))
        self.image = np.zeros([int(math.ceil(n * self.zoom)) for n in shape], np.uint32)
        self.widefield = np.zeros(shape, np.float64)
        self.frames = self.total = 0
        self.drift = DriftTracker((shape[1] * pixel_nm, shape[0] * pixel_nm),
                                  step=settings.drift_localizations
                                  ) if settings.correct_drift else None
        self._waiting: List[np.ndarray] = []        # drawn, but with a drift of earlier
        self._waiting_drift = np.zeros(2)           # px, what they were drawn with
        self._settled_at = time.monotonic()
        self.recent: Deque[np.ndarray] = collections.deque(maxlen=20)    # blocks
        self.history: Deque[List[float]] = collections.deque(maxlen=self.HISTORY)
        self._second = [0, 0]               # frames and localizations of the running second
        self._second_at = time.monotonic()
        self._started = self._second_at

    @property
    def super_resolution_pixel_nm(self) -> float:
        return self.pixel_nm / self.zoom

    def add(self, frames: Sequence[np.ndarray], found: np.ndarray) -> None:
        for frame in frames:
            self.widefield += frame.mean(axis=2) if frame.ndim == 3 else frame
        self.frames += len(frames)
        self.total += len(found)
        if len(found):
            self._draw(found, self._waiting_drift)
            self.recent.append(found)
            if self.drift is not None:
                self._waiting.append(found)
                self._follow_drift(found)
        self._second[0] += len(frames)
        self._second[1] += len(found)
        now = time.monotonic()
        if now - self._second_at >= 1:
            values = self._medians()
            self.history.append([round(now - self._started, 1),
                                 round(self._second[1] / self._second[0], 2),
                                 values["photons"], values["precision_nm"]])
            self._second, self._second_at = [0, 0], now

    def _draw(self, found: np.ndarray, drift_px: np.ndarray, count: int = 1) -> None:
        """Add localizations (count 1) at their place without the drift, or take them away."""
        h, w = self.image.shape
        col = np.floor((found[:, X] - drift_px[..., 0] + 0.5) * self.zoom).astype(int)
        row = np.floor((found[:, Y] - drift_px[..., 1] + 0.5) * self.zoom).astype(int)
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        (np.add if count > 0 else np.subtract).at(self.image, (row[inside], col[inside]), 1)

    def _follow_drift(self, found: np.ndarray) -> None:
        started = time.perf_counter()
        if self.drift.add(found[:, FRAME], (found[:, [X, Y]] + 0.5) * self.pixel_nm):
            self._settle()
            now = time.monotonic()
            spent = time.perf_counter() - started
            if spent > self.DRIFT_SHARE * max(now - self._settled_at, spent):
                self.drift.step = int(1.5 * self.drift.step)
            self._settled_at = now

    def _settle(self) -> None:
        """Draw the waiting localizations again, each with the drift of its own frame."""
        waiting, self._waiting = np.concatenate(self._waiting), []
        self._draw(waiting, self._waiting_drift, -1)
        trace = np.array(self.drift.trace[-2:])
        self._draw(waiting, interpolate(trace, waiting[:, FRAME]) / self.pixel_nm)
        self._waiting_drift = self.drift.drift / self.pixel_nm

    def finish(self) -> None:
        """The run is over: settle the drift of the last localizations."""
        if self._waiting and self.drift.finish():
            self._settle()

    def _medians(self) -> Dict[str, Optional[float]]:
        names = ("photons", "background", "sigma_px", "precision_nm")
        if not self.recent:
            return dict.fromkeys(names)
        found = np.concatenate(list(self.recent))
        m = np.median(found[:, [PHOTONS, BACKGROUND, SIGMA, PRECISION]], axis=0)
        m[3] *= self.pixel_nm
        return {name: round(float(v), 2) for name, v in zip(names, m)}

    def stats(self) -> Dict[str, Any]:
        """Medians of the latest localizations, totals, and the history
        [s, localizations per frame, photons, precision (nm)] once a second."""
        return {"frames": self.frames, "localizations": self.total,
                "locsPerFrame": self.history[-1][1] if self.history else None,
                **self._medians(), "history": list(self.history),
                "drift": self.drift.status() if self.drift is not None else None,
                "superResolutionPixelNm": round(self.super_resolution_pixel_nm, 2)}

    def render(self, kind: str = "reconstruction", max_size: int = 1024) -> np.ndarray:
        """8-bit BGR picture: "reconstruction" (hot) or "widefield" (grey, the mean frame)."""
        image = (self.image if kind == "reconstruction" else self.widefield).astype(np.float32)
        scale = max_size / max(image.shape)
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if kind == "reconstruction":
            image = cv2.GaussianBlur(image, (0, 0), 0.8)
            lit = image[image > 0.05 * image.max()] if self.total else image
            low, high = 0.0, float(np.percentile(lit, 98)) if lit.size else 1.0
        else:
            low, high = (float(v) for v in np.percentile(image, (1, 99.8)))
        grey = np.clip((image - low) / max(high - low, 1e-9), 0, 1) ** 0.7
        grey = (255 * grey).astype(np.uint8)
        if kind == "reconstruction":
            return cv2.applyColorMap(grey, cv2.COLORMAP_HOT)
        return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def render_detections(frame: np.ndarray, found: np.ndarray, sigma: float,
                      max_size: int = 1024) -> np.ndarray:
    """8-bit BGR picture of one frame with a circle around every localization in it."""
    image = frame.astype(np.float32).mean(axis=2) if frame.ndim == 3 else frame.astype(np.float32)
    low, high = np.percentile(image, (1, 100 - 1000 / image.size))     # the 10 brightest pixels
    grey = (255 * np.clip((image - low) / max(high - low, 1e-9), 0, 1)).astype(np.uint8)
    scale = max_size / max(grey.shape)
    grey = cv2.resize(grey, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_NEAREST if scale > 1 else cv2.INTER_AREA)
    picture = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    radius = max(6, int(4 * sigma * scale))
    for x, y in found[:, [X, Y]]:
        cv2.circle(picture, (int((x + 0.5) * scale), int((y + 0.5) * scale)), radius,
                   (80, 220, 80), 1, cv2.LINE_AA)
    return picture


def suggest_settings(frames: Sequence[np.ndarray], settings: LocalizationSettings,
                     pixel_nm: float) -> LocalizationSettings:
    """``settings`` with the PSF width measured on clear spots of a few test frames.

    Returns them unchanged when there are fewer than ten spots to measure.
    """
    sigma = settings.psf_sigma_px
    for _ in range(6):
        trial = settings.model_copy(update={
            "psf_sigma_px": sigma, "threshold": max(settings.threshold, 6.0), "fit": "mle",
            "remove_static": False, "max_precision_nm": 1000.0})
        found = Localizer(trial).localize(frames, 0, pixel_nm)
        if len(found) < 10:
            return settings
        bright = found[found[:, PHOTONS] >= np.median(found[:, PHOTONS])]
        last, sigma = sigma, float(np.clip(np.median(bright[:, SIGMA]), 0.6, 4.0))
        if abs(sigma - last) < 0.02 * last:
            break
    return settings.model_copy(update={"psf_sigma_px": round(sigma, 2)})


def judge_frames(frames: Sequence[np.ndarray], found: np.ndarray, sigma_px: float) -> List[str]:
    """What is wrong with a few test frames, in words; empty when they look fine."""
    notes, per_frame = [], len(found) / len(frames)
    top = max(int(f.max()) for f in frames)
    if top and not top & (top + 1) and np.mean([(f == top).sum() for f in frames]) >= 5:
        notes.append("The brightest pixels are saturated: less light, gain or exposure.")
    height, width = frames[0].shape[:2]
    if per_frame < 1:
        notes.append("Hardly any blink found: check focus and light, or lower the threshold.")
        return notes
    if per_frame * np.pi * (4 * sigma_px) ** 2 > 0.25 * height * width:
        notes.append("The blinks are so dense that many overlap: more laser power and less "
                     "activation light make them sparser.")
    photons = float(np.median(found[:, PHOTONS]))
    if photons < 300:
        notes.append(f"Only {photons:.0f} photons per blink: a longer exposure or more laser "
                     "power makes them more precise.")
    return notes


def estimate_offset(frame: np.ndarray) -> float:
    """Camera value without light, guessed from the darkest pixels (a little low in the dark)."""
    return float(np.percentile(frame, 0.1))


class LiveLocalization:
    """Localizes the frames of a ``BurstRecorder`` next to the recording.

    ``on_frames`` is the recorder's consumer and returns at once; a thread does the work. When
    it cannot follow the camera, frames are left out of the analysis and counted in
    ``skipped``; the recording keeps them all.
    """

    MAX_WAITING = 128 * 2 ** 20     # bytes of frames waiting for the analysis

    def __init__(self, settings: LocalizationSettings, pixel_nm: float,
                 csv_path: Optional[Path] = None):
        self.settings, self.pixel_nm = settings, pixel_nm
        self.on_found: Optional[Callable[[np.ndarray], None]] = None    # gets every block
        self.reconstruction: Optional[LiveReconstruction] = None
        self.last: Optional[Tuple[np.ndarray, np.ndarray]] = None   # frame, its localizations
        self.skipped = 0
        self.ms_per_frame = 0.0
        self.error: Optional[str] = None
        self._localizer = Localizer(settings)
        self._csv = open(csv_path, "w") if csv_path else None
        if self._csv:
            self._csv.write(CSV_HEADER)
        self._wake = threading.Condition()
        self._waiting: Deque[Tuple[Sequence[np.ndarray], int]] = collections.deque()
        self._bytes = 0
        self._stopping = False
        self._thread = threading.Thread(target=self._loop, name="Localization", daemon=True)
        self._thread.start()

    def on_frames(self, frames: Sequence[np.ndarray], first_index: int) -> None:
        with self._wake:
            if self._bytes > self.MAX_WAITING:
                self.skipped += len(frames)
                return
            self._waiting.append((frames, first_index))
            self._bytes += sum(f.nbytes for f in frames)
            self._wake.notify()

    @property
    def full(self) -> bool:
        """True while ``on_frames`` would skip frames."""
        return self._bytes > self.MAX_WAITING

    def set_settings(self, settings: LocalizationSettings) -> None:
        """From the next block on; the reconstruction keeps its pixel size."""
        self.settings, self._localizer = settings, Localizer(settings)

    def stop(self) -> None:
        """Finish the waiting frames and close the CSV."""
        with self._wake:
            self._stopping = True
            self._wake.notify()
        self._thread.join()
        if self.reconstruction is not None:
            self.reconstruction.finish()

    def stats(self) -> Dict[str, Any]:
        stats = self.reconstruction.stats() if self.reconstruction else {
            "frames": 0, "localizations": 0, "history": []}
        return {**stats, "offsetAdu": self._localizer.offset, "skipped": self.skipped,
                "msPerFrame": round(self.ms_per_frame, 2), "error": self.error}

    def _loop(self) -> None:
        while True:
            with self._wake:
                while not self._waiting and not self._stopping:
                    self._wake.wait()
                if not self._waiting:
                    break
                frames, first = self._waiting.popleft()
                self._bytes -= sum(f.nbytes for f in frames)
            try:
                self._analyse(frames, first)
            except Exception as e:      # the recording goes on without the analysis
                self.error = f"{type(e).__name__}: {e}"
                logging.getLogger(__name__).error("Localization failed", exc_info=True)
        if self._csv:
            self._csv.close()

    def _analyse(self, frames: Sequence[np.ndarray], first: int) -> None:
        started = time.perf_counter()
        found = self._localizer.localize(frames, first, self.pixel_nm)
        if self.reconstruction is None:
            self.reconstruction = LiveReconstruction(frames[0].shape[:2], self.pixel_nm,
                                                     self.settings)
        self.reconstruction.add(frames, found)
        self.last = frames[-1], found[found[:, FRAME] == first + len(frames) - 1]
        if self.on_found is not None:
            self.on_found(found)
        if self._csv:
            self._csv.writelines(csv_lines(found, self.pixel_nm))
        spent = 1000 * (time.perf_counter() - started) / len(frames)
        self.ms_per_frame += (spent - self.ms_per_frame) * (0.2 if self.ms_per_frame else 1)


def csv_lines(found: np.ndarray, pixel_nm: float) -> List[str]:
    """Rows for CSV_HEADER; frames count from 1, (0, 0) is the corner of the first pixel."""
    return [f"{int(f[FRAME]) + 1},{(f[X] + 0.5) * pixel_nm:.2f},{(f[Y] + 0.5) * pixel_nm:.2f},"
            f"{f[SIGMA] * pixel_nm:.2f},{f[PHOTONS]:.1f},{f[BACKGROUND]:.2f},"
            f"{f[PRECISION] * pixel_nm:.2f}\n" for f in found]

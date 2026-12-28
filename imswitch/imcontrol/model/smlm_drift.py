"""Lateral drift of a localization recording, from the localizations themselves.

Two estimators, both plain numpy/scipy so that they run on a Raspberry Pi:

``DriftTracker`` follows the drift while the recording runs. Every few hundred localizations
are laid over a blurred picture of all earlier (corrected) ones and shifted until they fit
best. A step costs some 10 ms, so the live reconstruction can be corrected on the fly.

``overlap_drift`` is the slower and finer one for after the run. It follows the idea of COMET
(Reinkensmeier, Aufmkolk, Farabella, Egner, Bates, bioRxiv 2026, doi 10.64898/2026.03.27.714864):
the true drift is the one that makes the localizations overlap best, measured as the sum of
Gaussians of all pair distances, maximised with L-BFGS-B over one shift per short segment, with
a Gaussian that gets narrower from round to round. It is written from the description in the
paper, not from its code: the start value from ``DriftTracker``, the thinning of the pairs, the
widths of the rounds and the interpolation between segments are ours, and it runs on the CPU.

Positions may have any unit as long as all lengths use the same one; here it is nm. The drift is
what has to be SUBTRACTED from the positions; it is 0 at the start of the recording.
"""
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree


class DriftTracker:
    """Drift against everything localized so far, one estimate per ``step`` localizations.

    Args:
        size: Width and height of the field (nm).
        step: Localizations per estimate. With fewer the estimate is refused more often.
        search: How far the drift may jump between two estimates (nm).
        blur: Width (sigma, nm) of the reference picture; about the localization precision.
        limit: An estimate counts when two independent halves agree within this (nm).
    """

    MAX_CANVAS = 4096
    PATIENCE = 4            # this many steps without agreement: go on with the last drift

    def __init__(self, size: Tuple[float, float], step: int = 500, search: float = 200.0,
                 blur: float = 25.0, limit: float = 25.0):
        self.step, self.search, self.blur, self.limit = step, search, blur, limit
        self.grid = max(blur / 1.25, max(size) / self.MAX_CANVAS)      # nm per reference pixel
        self._margin = int(math.ceil(1000 / self.grid))
        width, height = (int(math.ceil(s / self.grid)) + 2 * self._margin for s in size)
        self._canvas = np.zeros((height, width), np.float32)
        self._frames: List[np.ndarray] = []
        self._points: List[np.ndarray] = []
        self._count = 0
        self._filled = False
        self.drift = np.zeros(2)
        self.error: Optional[float] = None                  # nm, of the last estimate
        self.trace: List[Tuple[float, float, float]] = []   # frame, x, y (nm)
        self.refused = 0

    def add(self, frames: np.ndarray, points: np.ndarray) -> bool:
        """Take localizations (their frames and (n, 2) x, y in nm); True when the drift of the
        waiting ones is settled: ``drift`` then belongs to them."""
        if len(points):
            self._frames.append(np.asarray(frames, float))
            self._points.append(np.asarray(points, float))
            self._count += len(points)
        return self._count >= self.step and self._settle(force=self._count
                                                         >= self.PATIENCE * self.step)

    def _settle(self, force: bool) -> bool:
        frames, points = np.concatenate(self._frames), np.concatenate(self._points)
        if self._filled:
            drift, error = self._estimate(points)
            self.error = error
            if error <= self.limit:
                self.drift = drift
            elif not force:
                return False
            else:
                self.refused += 1
        self.trace.append((float(np.median(frames)), float(self.drift[0]), float(self.drift[1])))
        self._fill(points - self.drift)
        self._frames, self._points, self._count = [], [], 0
        return True

    def _fill(self, points: np.ndarray) -> None:
        col, row = (np.floor(points / self.grid).astype(int) + self._margin).T
        h, w = self._canvas.shape
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        np.add.at(self._canvas, (row[inside], col[inside]), 1)
        self._filled = True

    def _estimate(self, points: np.ndarray) -> Tuple[np.ndarray, float]:
        """Best shift of the points, and how far two halves of the field disagree (nm)."""
        sigma = self.blur / self.grid
        # the square root keeps a few very bright spots (beads, dirt) from deciding alone
        reference = np.sqrt(cv2.GaussianBlur(self._canvas, (0, 0), sigma))
        # a chequerboard: the halves share no molecule, so they err independently
        half = np.floor(points / 1500).sum(axis=1) % 2 == 0
        if not 0 < half.sum() < len(half):      # a field of a single tile
            half = np.arange(len(points)) % 2 == 0
        search = self.search
        for _ in range(2):
            scores = [self._scores(reference, points[part], search) for part in (half, ~half)]
            both, at_edge = self._peak(scores[0] + scores[1], search)
            if not at_edge:
                break
            search *= 2.5
        (a, _), (b, _) = (self._peak(score, search) for score in scores)
        return both, float(np.hypot(*(a - b)) / 2)

    def _scores(self, reference: np.ndarray, points: np.ndarray, search: float) -> np.ndarray:
        """Sum of the reference under the points for every shift of the search window."""
        reach = int(math.ceil(search / self.grid))
        if len(points) > 4000:
            points = points[:: len(points) // 4000 + 1]
        moved = (points - self.drift) / self.grid + self._margin
        col, row = np.floor(moved).astype(int).T
        h, w = reference.shape
        inside = ((row >= reach) & (row < h - reach) & (col >= reach) & (col < w - reach))
        offsets = np.arange(-reach, reach + 1)
        base = (row[inside] * w + col[inside])[:, None]
        flat = reference.ravel()
        return np.stack([flat[base - dy * w - offsets].sum(axis=0) for dy in offsets])

    def _peak(self, score: np.ndarray, search: float) -> Tuple[np.ndarray, bool]:
        """The drift at the maximum of the scores (parabola through its neighbours)."""
        n = len(score)
        row, col = np.unravel_index(int(np.argmax(score)), score.shape)
        at_edge = not (0 < row < n - 1 and 0 < col < n - 1)

        def refine(before, at, after):
            curvature = before - 2 * at + after
            return 0.5 * (before - after) / curvature if curvature < 0 else 0.0

        dx = dy = 0.0
        if not at_edge:
            dx = refine(score[row, col - 1], score[row, col], score[row, col + 1])
            dy = refine(score[row - 1, col], score[row, col], score[row + 1, col])
        shift = np.array([col + dx, row + dy]) - n // 2
        return self.drift + shift * self.grid, at_edge

    def finish(self) -> bool:
        """Settle what is still waiting (with the last drift when it is too little)."""
        if not self._count:
            return False
        return self._settle(force=True) if self._count >= self.step // 2 else self._keep()

    def _keep(self) -> bool:
        self._fill(np.concatenate(self._points) - self.drift)
        self._frames, self._points, self._count = [], [], 0
        return True

    def status(self) -> Dict[str, Any]:
        """Drift now and over the run, nm."""
        return {"xNm": round(float(self.drift[0]), 1), "yNm": round(float(self.drift[1]), 1),
                "errorNm": None if self.error is None else round(self.error, 1),
                "refused": self.refused,
                "trace": [[int(f), round(x, 1), round(y, 1)] for f, x, y in self.trace[-900:]]}


def interpolate(trace: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """(n, 2) drift at ``frames`` from a (m, 3) trace of frame, x, y."""
    trace = np.atleast_2d(np.asarray(trace, float))
    if not trace.size:
        return np.zeros((len(frames), 2))
    return np.column_stack([np.interp(frames, trace[:, 0], trace[:, i]) for i in (1, 2)])


def segments(frames: np.ndarray, per_segment: int) -> Tuple[np.ndarray, np.ndarray]:
    """Number of the time segment of every localization (frames stay whole, each segment has at
    least ``per_segment`` localizations), and the mean frame of every segment."""
    unique, inverse, counts = np.unique(frames, return_inverse=True, return_counts=True)
    before = np.concatenate([[0], np.cumsum(counts)[:-1]])
    n = max(1, len(frames) // per_segment)
    number = np.minimum(before * n // len(frames), n - 1)[inverse]
    _, number = np.unique(number, return_inverse=True)      # a frame can fill a whole segment
    centres = np.bincount(number, weights=frames) / np.bincount(number)
    return number, centres


def _pairs(points: np.ndarray, number: np.ndarray, reach: float, most: int,
           rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs closer than ``reach`` from different segments. With more than ``most`` pairs to
    expect, only a random part of the localizations is used."""
    chosen = np.arange(len(points))
    probe = rng.choice(len(points), min(2000, len(points)), replace=False)
    near = cKDTree(points).query_ball_point(points[probe], reach, return_length=True)
    expected = len(points) * max(float(np.mean(near)) - 1, 0) / 2
    if expected > most:
        chosen = np.sort(rng.choice(chosen, int(len(points) * math.sqrt(most / expected)),
                                    replace=False))
    pairs = cKDTree(points[chosen]).query_pairs(reach, output_type="ndarray")
    i, j = chosen[pairs[:, 0]], chosen[pairs[:, 1]]
    different = number[i] != number[j]
    return i[different], j[different], chosen


def _maximise_overlap(points: np.ndarray, number: np.ndarray, shifts: np.ndarray, i: np.ndarray,
                      j: np.ndarray, sigma: float) -> np.ndarray:
    n = len(shifts)
    between = points[i] - points[j]
    a, b = number[i], number[j]
    scale = 1.0 / max(len(i), 1)

    def cost(flat):
        mu = flat.reshape(n, 2)
        d = between - mu[a] + mu[b]
        overlap = np.exp(-(d ** 2).sum(axis=1) / (4 * sigma ** 2))
        pull = overlap[:, None] * d / (2 * sigma ** 2)      # d overlap / d mu[a]
        gradient = np.column_stack([np.bincount(a, pull[:, k], n) - np.bincount(b, pull[:, k], n)
                                    for k in (0, 1)])
        return -scale * overlap.sum(), -scale * gradient.ravel()

    # in units of sigma the variables are of order 1, which L-BFGS likes
    result = minimize(lambda v: (lambda c, g: (c, g * sigma))(*cost(v * sigma)),
                      shifts.ravel() / sigma, jac=True, method="L-BFGS-B",
                      options={"maxiter": 200, "ftol": 1e-9, "gtol": 1e-8})
    return result.x.reshape(n, 2) * sigma


def overlap_drift(frames: np.ndarray, points: np.ndarray, per_segment: int = 400,
                  sigma_start: float = 60.0, sigma_end: float = 12.0, max_segments: int = 500,
                  max_pairs: int = 2_000_000, seed: int = 0) -> np.ndarray:
    """Drift of a whole recording as a (segments, 3) trace of frame, x, y (nm); apply it with
    ``points - interpolate(trace, frames)``.

    Args:
        frames: Frame number of every localization.
        points: (n, 2) x, y (nm).
        per_segment: Localizations that share one shift. The paper recommends a few hundred;
            more for filaments and surfaces, less for small dense spots.
        sigma_start, sigma_end: Width of the Gaussians in the first and last round (nm); the
            end should be about the localization precision.
        max_pairs: More pairs only cost time and memory (2 million: about 150 MB).
    """
    frames, points = np.asarray(frames, float), np.asarray(points, float)
    if len(frames) < 2 * per_segment:
        return np.zeros((0, 3))
    order = np.argsort(frames, kind="stable")
    frames, points = frames[order], points[order]
    low = points.min(axis=0)
    per_segment = max(per_segment, len(frames) // max_segments)

    # start: follow the drift step by step, which also copes with drift of many sigma
    tracker = DriftTracker(tuple(points.max(axis=0) - low + 1), step=max(per_segment, 500))
    number, centres = segments(frames, per_segment)
    bounds = np.flatnonzero(np.diff(number)) + 1
    for part in np.split(np.arange(len(frames)), bounds):
        tracker.add(frames[part], points[part] - low)
    tracker.finish()
    shifts = interpolate(np.array(tracker.trace), centres)

    rng = np.random.default_rng(seed)
    sigma = sigma_start
    while True:
        i, j, _ = _pairs(points - shifts[number], number, 3 * sigma, max_pairs, rng)
        if not len(i):
            break
        shifts = _maximise_overlap(points, number, shifts, i, j, sigma)
        if sigma <= sigma_end:
            break
        sigma = max(sigma / 1.6, sigma_end)
    shifts -= shifts[0]
    return np.column_stack([centres, shifts])


def halves_disagree(frames: np.ndarray, points: np.ndarray, **options) -> Optional[float]:
    """How well the drift is known: median distance (nm) between the drifts found from two
    halves of the field that share no molecule. None with too few localizations."""
    half = np.floor(points / 1500).sum(axis=1) % 2 == 0
    traces = [overlap_drift(frames[part], points[part], **options) for part in (half, ~half)]
    if any(len(t) < 2 for t in traces):
        return None
    at = np.linspace(*np.percentile(frames, (1, 99)), 200)
    a, b = (interpolate(t, at) for t in traces)
    difference = (a - b) - np.median(a - b, axis=0)
    return float(np.median(np.hypot(*difference.T)))

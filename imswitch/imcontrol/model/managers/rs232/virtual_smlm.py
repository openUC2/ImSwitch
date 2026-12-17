"""Virtual single-molecule (SMLM / dSTORM) microscope: blinking dyes on filaments.

Dyes sit along a few curved filaments. Each one is dark, on or bleached and switches at
random; its on time gets shorter and its light brighter with the excitation laser, and the
activation laser (405 nm) brings more dyes back from the dark state. So the lasers, the
exposure and the focus change the data the way they do on a microscope:

  photons per ms    photonsPerMs · s          s = e / (e + 0.2),  e = excitation, 0..1
  on time           onMs / s                  (mean, exponential)
  dark -> on        onRate · (1 + 30 · a)     per s;  a = activation, 0..1
  after a blink     bleached with probability bleachPerBlink
  PSF               Gaussian, σ0 = 0.21 · λem / NA, wider by sqrt(1 + (dz / focusDepthUm)²)
  camera            (Poisson(photons + background) + read noise) / electronsPerADU + offset
  drift             driftUmPerMin (x, y, z): the sample creeps while frames are taken

``truth`` holds the dyes that were on in the last frame, so a localizer can be checked.
"""
import math

import numpy as np
from scipy.special import erf

DEFAULTS = dict(
    width=256, height=256,          # camera pixels
    pixelUm=0.1,                    # pixel size in the sample
    emissionNm=670.0, NA=1.4, focusDepthUm=0.4,
    sampleUm=60.0,                  # period of the sample: every stage position shows some
    nFilaments=24, dyesPerUm=12,
    photonsPerMs=120.0, onMs=15.0, onRate=0.04, bleachPerBlink=0.02,
    backgroundPerMs=0.4,            # photons per pixel and ms at full excitation
    excitationChannel=1, activationChannel=2,     # channel_index of the two virtual lasers
    maxPower=1000.0,                # laser value that counts as 1
    offset=100.0, electronsPerADU=0.5, readNoise=1.6, bitDepth=16,
    driftUmPerMin=(0.0, 0.0, 0.0),
    seed=0,
)


class SMLMSimulator:
    def __init__(self, **params):
        self.p = p = {**DEFAULTS, **{k: v for k, v in params.items() if k in DEFAULTS}}
        self.width, self.height, self.pixelUm = int(p["width"]), int(p["height"]), p["pixelUm"]
        self.rng = np.random.default_rng(p["seed"])
        self.sampleUm = max(p["sampleUm"], max(self.width, self.height) * self.pixelUm + 2)
        self.dyes = self._filaments()                                   # (n, 2) x, y in µm
        n = len(self.dyes)
        self.on = np.zeros(n, bool)
        self.bleached = np.zeros(n, bool)
        self.brightness = self.rng.lognormal(0, 0.25, n).astype(np.float32)
        self.truth = np.zeros((0, 3))                                   # x, y (px), photons
        self._noise = self._noiseLevel = None
        self.drift = np.zeros(3)        # µm so far

    def _filaments(self) -> np.ndarray:
        p, rng, size, step = self.p, self.rng, self.sampleUm, 0.05
        points = []
        for _ in range(int(p["nFilaments"])):
            n = int(1.2 * size / step)
            angle = rng.uniform(0, 2 * math.pi) + np.cumsum(rng.normal(0, 0.02, n))
            path = rng.uniform(0, size, 2) + step * np.cumsum(
                np.stack([np.cos(angle), np.sin(angle)], 1), axis=0)
            dyes = path[rng.integers(0, n, int(n * step * p["dyesPerUm"]))]
            points.append(dyes + rng.normal(0, 0.012, dyes.shape))      # 25 nm wide with its labels
        return np.concatenate(points) % size

    def _switch(self, dt: float, s: float, activation: float) -> np.ndarray:
        """Advance every dye by ``dt`` seconds; the fraction of dt each one was on."""
        p, rng, n = self.p, self.rng, len(self.on)
        k_off = 1000.0 * s / p["onMs"]
        chance = rng.random(n, np.float32)
        starts = ~self.on & ~self.bleached & (
            chance < -math.expm1(-p["onRate"] * (1 + 30 * activation) * dt))
        stops = self.on & (chance < -math.expm1(-k_off * dt))
        share = self.on.astype(np.float32)
        share[stops] = rng.random(int(stops.sum()), np.float32)
        born = np.flatnonzero(starts)
        left = rng.random(len(born), np.float32)                        # of the frame, once on
        life = rng.exponential(1 / max(k_off * dt, 1e-9), len(born))
        share[born] = np.minimum(left, life)
        self.on[stops] = False
        self.on[born] = life > left
        gone = np.concatenate([np.flatnonzero(stops), born[life <= left]])
        self.bleached[gone] = rng.random(len(gone)) < p["bleachPerBlink"]
        return share

    def _noiseField(self, background: float) -> np.ndarray:
        """Background and read noise in electrons, a random piece of a larger field."""
        pad = 256
        if self._noise is None or abs(background - self._noiseLevel) > 0.01 * max(background, 1):
            shape = (self.height + pad, self.width + pad)
            self._noise = (self.rng.poisson(background, shape)
                           + self.rng.normal(0, self.p["readNoise"], shape)).astype(np.float32)
            self._noiseLevel = background
        y, x = self.rng.integers(0, pad, 2)
        return self._noise[y:y + self.height, x:x + self.width]

    def render(self, position: dict, intensity, exposureMs: float) -> np.ndarray:
        """The next camera frame (uint16): stage ``position`` {X, Y, Z} in µm, ``intensity``
        a function channel -> laser value, exposure in ms."""
        p, rng = self.p, self.rng
        e = min(max(float(intensity(p["excitationChannel"])) / p["maxPower"], 0.0), 1.0)
        a = min(max(float(intensity(p["activationChannel"])) / p["maxPower"], 0.0), 1.0)
        s = e / (e + 0.2)
        share = self._switch(exposureMs / 1000.0, s, a)
        self.drift += np.asarray(p["driftUmPerMin"], float) * exposureMs / 60000
        electrons = self._noiseField(p["backgroundPerMs"] * exposureMs * e).copy()

        lit = np.flatnonzero(share)
        stage = np.array([float(position.get("X", 0)), float(position.get("Y", 0))])
        stage = stage + self.drift[:2]
        xy = (self.dyes[lit] + stage) % self.sampleUm / self.pixelUm
        photons = p["photonsPerMs"] * s * exposureMs * share[lit] * self.brightness[lit]
        seen = (xy[:, 0] < self.width) & (xy[:, 1] < self.height) & (photons > 0)
        xy, photons = xy[seen], photons[seen]
        # a pixel's centre is at its integer index, as localizations are usually given
        self.truth = np.column_stack([xy - 0.5, photons])
        if len(xy):
            dz = (float(position.get("Z", 0)) + self.drift[2]) / p["focusDepthUm"]
            sigma = 0.21 * p["emissionNm"] / 1000 / p["NA"] / self.pixelUm * math.hypot(1, dz)
            r = int(min(40, math.ceil(4 * sigma)))
            x0 = np.floor(xy).astype(int)
            edge = np.arange(-r, r + 2)
            cdf = erf((edge[None, None] + x0[..., None] - xy[..., None]) / (sigma * math.sqrt(2)))
            part = np.diff(cdf, axis=2) / 2                             # (n, x|y, 2r + 1)
            spots = rng.poisson(photons[:, None, None] * part[:, 1, :, None] * part[:, 0, None, :])
            cols = x0[:, 0, None, None] + edge[None, None, :-1]
            rows = x0[:, 1, None, None] + edge[None, :-1, None]
            rows, cols = np.broadcast_arrays(rows, cols)
            inside = (rows >= 0) & (rows < self.height) & (cols >= 0) & (cols < self.width)
            np.add.at(electrons, (rows[inside], cols[inside]), spots[inside])
        frame = electrons / p["electronsPerADU"] + p["offset"]
        return np.clip(frame, 0, 2 ** p["bitDepth"] - 1).astype(np.uint16)

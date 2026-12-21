"""Synthetic-data checks of the BIOPHOTON analysis. Run: python test_biophoton.py (or pytest)."""
import csv
import json
import math
import tempfile
from types import SimpleNamespace

import numpy as np
import tifffile

import biophoton as bp

RNG = np.random.default_rng(1)


def emccd_frame(lam, shape=(256, 256), bias=400.0, read_noise=6.0, em_gain_adu=300.0):
    """Bias with an amplifier-glow ramp, read noise, and Poisson photo-electrons through the EM
    register (each one an exponential burst of mean `em_gain_adu`)."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]
    img = bias + 40 * x / w + 113 * y / h + RNG.normal(0, read_noise, shape)
    n = RNG.poisson(lam, shape)
    img += np.where(n > 0, RNG.gamma(np.maximum(n, 1), em_gain_adu), 0)
    return img


def test_photon_events():
    lam, sigma, g = 0.05, 6.0, 300.0
    ev = bp.photon_events(emccd_frame(lam, read_noise=sigma, em_gain_adu=g), nsigma=5)
    assert abs(ev["sigma"] - sigma) / sigma < 0.05, ev["sigma"]
    est = bp.event_stats(ev["mask"], None)["lam"]
    expected = lam * math.exp(-5 * sigma / g)      # threshold efficiency
    assert abs(est - expected) / expected < 0.1, (est, expected)


def test_camera_temperature_keys():
    class S:
        def __init__(self, status):
            self.status = status

        def getCameraStatus(self, detector):
            return self.status

    class C:
        def __init__(self, status):
            self.settingsManager = S(status)

    toupcam = {"hardwareParameters": {"temperature_c": -29.8, "tec_target_c": -30}}
    mmcore = {"temperatureC": -94.0, "temperatureSetpointC": -95.0}
    assert bp.camera_temperature(C(toupcam), "x") == (-29.8, -30)
    assert bp.camera_temperature(C(mmcore), "x") == (-94.0, -95.0)


def write_frames(run_dir, rows):
    with open(run_dir / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, bp.FRAME_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def make_run(tmp, cfg, frames, sensor_c=None):
    """frames: [(label, exposure_s, image)] -> run folder as Acquisition would leave it.
    sensor_c: {part of the label: sensor temperature}."""
    run = bp.Run("TEST", "synthetic", tmp)
    rows = []
    for i, (label, exp_s, img) in enumerate(frames):
        name = f"raw/{label}_{i:04d}.tif"
        tifffile.imwrite(run.dir / name, img.astype(np.uint16))
        rows.append({"index": i, "step": 0, "label": label, "start_iso": "2026-10-23T10:00:00",
                     "start_unix": 1e9 + 2000 * i, "end_unix": 1e9 + 2000 * i + exp_s,
                     "exposure_ms": exp_s * 1000, "file": name, "median": float(np.median(img)),
                     "camera_temperature_c": next(
                         (c for part, c in (sensor_c or {}).items() if part in label), None)})
    write_frames(run.dir, rows)
    run.update_config(**cfg)
    return run.dir


def test_photon_counting_run():
    with tempfile.TemporaryDirectory() as tmp:
        def frame():
            img = emccd_frame(0.002)
            img[100:150, 100:150] = emccd_frame(0.05, shape=(50, 50))[...]   # glowing leaf
            return img
        run_dir = make_run(tmp, {"kind": "timecourse", "analysis": {"mode": "photon_counting"},
                                 "rois": {"sample": [100, 100, 50, 50], "background": [10, 10, 60, 60]}},
                           [("frame", 90, frame()) for _ in range(5)])
        s = bp.redraw(run_dir)
        assert s["frames"] == 5 and s["rate"] > 0 and s["significance_sigma"] > 5, s
        assert (run_dir / "README.md").exists() and (run_dir / "event_map.tif").exists()
        assert (run_dir / "figures" / "timecourse.png").exists()


def test_integrated_run():
    with tempfile.TemporaryDirectory() as tmp:
        def frame():
            img = 1000 + RNG.normal(0, 2, (200, 200))
            img[50:100, 50:100] += 36.0                     # 36 ADU over 1800 s = 0.02 ADU/px/s
            return img
        run_dir = make_run(tmp, {"kind": "timecourse", "analysis": {"mode": "integrated"},
                                 "rois": {"sample": [50, 50, 50, 50], "background": [120, 120, 60, 60]}},
                           [("frame", 1800, frame()) for _ in range(3)])
        s = bp.redraw(run_dir)
        assert abs(s["rate"] - 0.02) < 0.002, s


def test_ptc_and_dark_ladder():
    k, rn_e, offset, dark_e = 0.5, 1.5, 1000.0, 0.005      # ADU/e-, e-, ADU, e-/px/s
    with tempfile.TemporaryDirectory() as tmp:
        signal = np.linspace(100, 5000, 120 * 120).reshape(120, 120)
        bright = np.stack([offset + k * RNG.poisson(signal) + RNG.normal(0, rn_e * k, signal.shape)
                           for _ in range(20)])
        dark = offset + RNG.normal(0, rn_e * k, (20, 120, 120))
        ladder = [(f"dark_{t}s", t, offset + k * RNG.poisson(dark_e * t, (300, 300))
                   + RNG.normal(0, rn_e * k, (300, 300))) for t in (60, 600, 3000) for _ in range(3)]
        run_dir = make_run(tmp, {"kind": "ptc", "dark_ladder_gain": 23, "datasheet_dark_e_px_s": 5e-4},
                           [(lab, t, np.round(img)) for lab, t, img in ladder])
        sess = run_dir / "ptc" / "s1"
        sess.mkdir(parents=True)
        tifffile.imwrite(sess / "bright_stack.tif", np.round(bright).astype(np.uint16))
        tifffile.imwrite(sess / "dark_stack.tif", np.round(dark).astype(np.uint16))
        (sess / "result.json").write_text(json.dumps({"gain": 1.9, "readnoise": 1.4, "offset": 1000}))
        cfg = json.loads((run_dir / "config.json").read_text())
        cfg["ptc_sessions"] = [{"gain": 23, "dir": "ptc/s1"}]
        (run_dir / "config.json").write_text(json.dumps(cfg))

        tp = bp.temporal_ptc(sess / "bright_stack.tif", sess / "dark_stack.tif", step=1)
        assert abs(tp["e_per_adu"] - 1 / k) / (1 / k) < 0.05, tp["e_per_adu"]
        assert abs(tp["read_noise_e"] - rn_e) / rn_e < 0.25, tp["read_noise_e"]
        s = bp.redraw(run_dir)
        assert abs(s["dark_current_e_px_s_from_mean"] - dark_e) / dark_e < 0.2, s
        assert abs(s["dark_current_e_px_s_from_variance"] - dark_e) / dark_e < 0.3, s


MODES = {"low_power_off": {"low_power": False}, "low_power_on": {"low_power": True}}


def test_dark_ladder_steps():
    steps = bp.dark_ladder_steps([1, 60, 900], 4, MODES)
    assert [s["label"] for s in steps] == [
        "dark_low_power_off_1s", "dark_low_power_on_1s", "dark_low_power_on_60s",
        "dark_low_power_off_60s", "dark_low_power_off_900s", "dark_low_power_on_900s"]
    assert all(s["settings"] == MODES[s["label"][len("dark_"):].rsplit("_", 1)[0]] for s in steps)
    plain = bp.dark_ladder_steps([0.2], 2)
    assert plain == [{"label": "dark_0.2s", "exposure_ms": 200, "n_frames": 2}]


def dark_frames(mode, dark_e, offset, k=40.0, read_noise_e=1.3, shape=(300, 300)):
    """A ladder of 4 frames each at the noise and gain (ADU/e-) to be expected at gain 23."""
    return [(f"dark_{mode}_{t}s", t, np.round(
        offset + k * (RNG.poisson(dark_e * t, shape) + RNG.normal(0, read_noise_e, shape))))
        for t in (1, 10, 60, 300, 900) for _ in range(4)]


def test_dark_ladder_per_mode():
    """Ten times less dark current in the second mode, down to the data sheet value, with another
    black level: both values and the factor between them come out."""
    off, on = 5e-3, 5e-4
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = make_run(
            tmp, {"kind": "ptc", "e_per_adu": 1 / 40, "datasheet_dark_e_px_s": 5e-4},
            dark_frames("low_power_off", off, 1000) + dark_frames("low_power_on", on, 1100),
            sensor_c={"low_power_off": -20.1, "low_power_on": -22.6})
        s = bp.redraw(run_dir)
        first, second = s["dark_ladders"]
        assert (first["mode"], second["mode"]) == ("low_power_off", "low_power_on")
        for row, truth in ((first, off), (second, on)):
            for how in ("mean", "variance"):
                value, error = row[f"dark_current_e_px_s_from_{how}"], row[f"error_from_{how}"]
                assert abs(value - truth) < 0.1 * truth + 3 * error, (row["mode"], how, value, error)
        assert 0.07 < second["times_first_from_mean"] < 0.13, second
        assert 0.07 < second["times_first_from_variance"] < 0.13, second
        assert abs(second["dark_offset_adu"] - 1100) < 3, second
        assert first["sensor_temperature_c"] == -20.1
        assert any("2.5 °C apart" in w for w in s["warnings"]), s["warnings"]
        readme = (run_dir / "README.md").read_text(encoding="utf-8")
        assert "**dark_ladders**" in readme and "| low_power_on |" in readme


class FakeServer:
    """The client calls Acquisition makes, on a camera with a low power switch."""

    def __init__(self, takes_low_power=True, low_power=False):
        self.takes, self.low_power, self.frames = takes_low_power, low_power, []
        self.sensor_c = -20.0
        self.settingsManager = self.recordingManager = self

    def getDetectorParameterTree(self, detector):
        return {"groups": [{"name": "Low noise",
                            "parameters": [{"name": "low_power", "value": self.low_power}]}],
                "hardwareParameters": {"supports_low_power": True}}

    def setDetectorParameterValue(self, name, value, detector_name):
        assert name == "low_power" and isinstance(value, bool)
        if self.takes:
            self.low_power = value
            self.sensor_c += 3                 # the restart of the stream cuts the cooler
        return self.getDetectorParameterTree(detector_name)

    def getCameraStatus(self, detector):
        self.sensor_c = max(self.sensor_c - 1, -20.0)
        return {"hardwareParameters": {"temperature_c": self.sensor_c, "tec_target_c": -20.0}}

    def setDetectorExposureTime(self, detector, ms):
        self.exposure_ms = ms

    def getDetectorParameter(self, name, detector):
        return self.exposure_ms

    def snapAndWait(self, name, **kwargs):
        self.frames.append((self.exposure_ms, self.low_power, self.sensor_c))
        return {"relativeFilePath": name}

    def downloadFile(self, rel, local):
        tifffile.imwrite(local, np.full((8, 8), 1000, np.uint16))


def ladder_on(server, tmp):
    run = bp.Run("TEST", "switching", tmp)
    acq = bp.Acquisition(run, server, "cam", bp.dark_ladder_steps([1, 10], 2, MODES),
                         poll_s=0.001, settle_s=0.002, settle_timeout_s=5)
    acq.run()
    return run.dir, acq.state


def test_low_power_is_switched_per_step_and_set_back():
    for before in (False, True):
        server = FakeServer(low_power=before)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, state = ladder_on(server, tmp)
            assert state["phase"] == "done", state
            assert [f[:2] for f in server.frames] == [
                (1000, False), (1000, False), (1000, True), (1000, True),
                (10000, True), (10000, True), (10000, False), (10000, False)], server.frames
            assert all(c <= -19.5 for _, _, c in server.frames), server.frames   # cold again first
            assert server.low_power is before
            assert len(bp.read_table(run_dir / "frames.csv")["file"]) == 8


def test_a_refused_mode_stops_the_ladder():
    server = FakeServer(takes_low_power=False)
    with tempfile.TemporaryDirectory() as tmp:
        run_dir, state = ladder_on(server, tmp)
        assert state["phase"] == "error" and "did not take" in state["error"], state
        assert server.frames == [(1000, False, server.frames[0][2])] * 2


def test_available_modes():
    said = []
    assert bp.available_modes(FakeServer(), "cam", MODES, said.append) == MODES and not said
    assert bp.available_modes(FakeServer(), "cam", None, said.append) is None and not said
    for hardware, reason in (({"supports_low_power": False}, "does not support"), ({}, "ImSwitch")):
        tree = {"groups": [], "hardwareParameters": hardware}
        old = SimpleNamespace(settingsManager=SimpleNamespace(
            getDetectorParameterTree=lambda detector, tree=tree: tree))
        assert bp.available_modes(old, "cam", MODES, said.append) is None
        assert reason in said[-1]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

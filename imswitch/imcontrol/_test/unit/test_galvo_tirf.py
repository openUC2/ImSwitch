"""
Ring TIRF with the galvo: the geometry and fits in model/tirf.py, and the TIRF endpoints of
the GalvoScannerController (ring at an NA, still spot, stop, settings in the setup file,
pupil + galvo->BFP calibration, frame statistics, radius-sweep analysis).

Driven with a fake UC2-REST ``galvo`` and a fake camera; no board, no serial port, no
setup file is written (the controller's _saveSettings is replaced).
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from imswitch.imcontrol.controller.controllers.GalvoScannerController import (
    GalvoScannerController,
)
from imswitch.imcontrol.model import tirf
from imswitch.imcontrol.model.managers.galvoscanners.ESP32GalvoScannerManager import (
    ESP32GalvoScannerManager,
)

K_NOMINAL = 2000.0 / 9.6        # counts per NA: f_obj 2 mm (100x, 200 mm tube lens), 9.6 um/count


# ----------------------------------------------------------------------------- fakes

class FakeGalvo:
    def __init__(self):
        self.calls = []

    def _do(self, name, **kwargs):
        self.calls.append((name, kwargs))
        return {"return": 1, "qid": 1}

    def set_circle(self, **kwargs):
        return self._do("set_circle", **kwargs)

    def stop_galvo_scan(self, timeout=1):
        return self._do("stop_galvo_scan")

    def set_position(self, x, y, timeout=1):
        return self._do("set_position", x=x, y=y)


class FakeCamera:
    def __init__(self, frame):
        self.frame = frame
        self.pixelSizeUm = [1, 1, 1]

    def getLatestFrame(self):
        return self.frame

    def startAcquisition(self):
        pass


class FakeDetectors:
    def __init__(self, cams):
        self.cams = cams

    def getAllDeviceNames(self):
        return list(self.cams)

    def getCurrentDetectorName(self):
        return next(iter(self.cams))

    def __getitem__(self, name):
        return self.cams[name]


@pytest.fixture(autouse=True)
def scratch_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    return tmp_path


def make_ctrl(frame=None, **props):
    galvo = FakeGalvo()
    props = {"rs232device": "ESP32", **props}
    info = SimpleNamespace(managerProperties=props)
    low = {"rs232sManager": {"ESP32": SimpleNamespace(_esp32=SimpleNamespace(galvo=galvo))}}
    mgr = ESP32GalvoScannerManager(info, "galvo", **low)
    cams = {"BFPCamera": FakeCamera(frame if frame is not None else np.zeros((64, 64))),
            "WidefieldCamera": FakeCamera(np.full((32, 32), 100.0))}
    ctrl = GalvoScannerController.__new__(GalvoScannerController)
    ctrl._master = SimpleNamespace(galvoScannersManager={"galvo": mgr},
                                   detectorsManager=FakeDetectors(cams))
    ctrl._setupInfo = SimpleNamespace(galvoScanners={"galvo": info})
    ctrl._resolveScanner = lambda name: name or "galvo"
    ctrl._GalvoScannerController__logger = SimpleNamespace(
        info=lambda *a: None, warning=lambda *a: None, error=lambda *a: None)
    saved = []

    def save(scanner, **settings):
        saved.append(settings)
        props.update(settings)
    ctrl._saveSettings = save
    return ctrl, galvo, props, saved


def gaussian_spot(h, w, x0, y0, sigma=2.5, peak=1000.0, noise=5.0, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = 100.0 + peak * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma ** 2))
    return img + rng.normal(0, noise, img.shape)


# ----------------------------------------------------------------------------- model

def test_nominal_scale_puts_critical_and_rim_where_the_design_note_has_them():
    cfg = tirf.merge_config(None)
    d = tirf.derived(cfg)
    assert d["source"] == "nominal"
    assert d["counts_per_na_x"] == pytest.approx(K_NOMINAL)
    assert d["critical_counts_x"] == pytest.approx(1.33 * K_NOMINAL)      # 277 counts
    assert d["rim_counts_x"] == pytest.approx(1.49 * K_NOMINAL)           # 310 counts


def test_merge_refuses_typos_and_bad_values_but_skips_them_in_the_setup_file():
    with pytest.raises(ValueError, match="unknown TIRF setting 'objective_NA'"):
        tirf.merge_config(None, {"objective_NA": 1.4})
    with pytest.raises(ValueError, match="n_sample must be within"):
        tirf.merge_config(None, {"n_sample": 2.5})
    cfg = tirf.merge_config({"n_sample": "oops", "objective_na": 1.45, "old_key": 1})
    assert cfg["n_sample"] == 1.33 and cfg["objective_na"] == 1.45 and "old_key" not in cfg
    cfg = tirf.merge_config({"pupil": {"x": 1, "y": 2, "r": 3}}, {"pupil": None})
    assert cfg["pupil"] is None
    assert tirf.merge_config(None, {"points": 99.6})["points"] == 100


def test_describe_regimes_angle_and_depth():
    cfg = tirf.merge_config(None)
    assert tirf.describe(cfg, 0)["regime"] == "epi"
    oblique = tirf.describe(cfg, 1.0)
    assert oblique["regime"] == "oblique"
    assert oblique["theta_sample_deg"] == pytest.approx(math.degrees(math.asin(1.0 / 1.33)))
    t = tirf.describe(cfg, 1.40)
    assert t["regime"] == "tirf" and t["theta_sample_deg"] is None
    assert t["depth_nm"] == pytest.approx(488 / (4 * math.pi * math.sqrt(1.40 ** 2 - 1.33 ** 2)))
    assert tirf.describe(cfg, 1.6)["regime"] == "outside"
    assert tirf.na_for_depth(cfg, t["depth_nm"]) == pytest.approx(1.40)


def test_ring_for_na_and_the_galvo_range():
    cfg = tirf.merge_config(None, {"centre_x": 2000})
    ring = tirf.ring_for_na(cfg, 1.40)
    assert (ring["cx"], ring["cy"]) == (2000, 2048)
    assert ring["rx"] == pytest.approx(1.40 * K_NOMINAL) == ring["ry"]
    with pytest.raises(ValueError, match="leaves the galvo range"):
        tirf.ring_for_na(tirf.merge_config(None, {"centre_x": 100}), 1.40)
    assert tirf.ring_for_radius(cfg, 300)["rx"] == pytest.approx(300)


def test_fit_circle_and_collinear_points():
    pts = [{"x": 50 + 30 * math.cos(a), "y": 40 + 30 * math.sin(a)} for a in (0.1, 1.9, 3.5, 5.0)]
    fit = tirf.fit_circle(pts)
    assert (fit["x"], fit["y"], fit["r"]) == pytest.approx((50, 40, 30))
    assert fit["rms_px"] < 1e-9 and fit["n"] == 4
    with pytest.raises(ValueError, match="line"):
        tirf.fit_circle([(0, 0), (1, 1), (2, 2)])
    with pytest.raises(ValueError, match="at least 3"):
        tirf.fit_circle([(0, 0), (1, 1)])


def test_fit_affine_recovers_rotation_scale_and_offset():
    a = math.radians(20)
    A = np.array([[2.0 * math.cos(a), -2.0 * math.sin(a)], [2.2 * math.sin(a), 2.2 * math.cos(a)]])
    t = np.array([1500.0, 1700.0])
    pairs = []
    for px, py in [(100, 100), (300, 120), (120, 280), (250, 260), (200, 190)]:
        gx, gy = A @ [px, py] + t
        pairs.append({"gx": gx, "gy": gy, "px": px, "py": py})
    aff = tirf.fit_affine(pairs)
    assert [aff[k] for k in ("a11", "a12", "a21", "a22")] == pytest.approx(A.ravel().tolist())
    assert (aff["tx"], aff["ty"]) == pytest.approx(t.tolist())
    assert aff["rms_px"] < 1e-6
    assert tirf.invert_affine(aff, *tirf.apply_affine(aff, 33, 44)) == pytest.approx((33, 44))
    with pytest.raises(ValueError, match="line"):
        tirf.fit_affine([{"gx": i, "gy": i, "px": i, "py": 2 * i} for i in range(4)])


def test_bfp_calibration_sets_counts_per_na_and_the_pupil_centre():
    # 0.5 counts per pixel along x, 0.6 along y; pupil of radius 400 px at (500, 450)
    aff = {"a11": 0.5, "a12": 0.0, "tx": 1800.0, "a21": 0.0, "a22": 0.6, "ty": 1780.0}
    cfg = tirf.merge_config(None, {"bfp_affine": aff, "pupil": {"x": 500, "y": 450, "r": 400}})
    kx, ky, source = tirf.counts_per_na(cfg)
    assert source == "bfp"
    assert kx == pytest.approx(400 / 1.49 * 0.5) and ky == pytest.approx(400 / 1.49 * 0.6)
    assert tirf.pupil_centre_counts(cfg) == pytest.approx((2050, 2050))
    d = tirf.derived(cfg)
    assert d["rim_counts_x"] == pytest.approx(200) and d["bfp_axes_angle_deg"] == pytest.approx(90)
    # a measured critical radius is only the fallback
    cfg2 = tirf.merge_config(cfg, {"critical_counts": 280})
    assert tirf.counts_per_na(cfg2)[2] == "bfp"
    cfg3 = tirf.merge_config(cfg2, {"pupil": None})
    assert tirf.counts_per_na(cfg3) == pytest.approx((280 / 1.33, 280 / 1.33, "sweep"))


def test_find_spot_sub_pixel_and_no_spot():
    img = gaussian_spot(300, 400, 123.4, 77.8)
    spot = tirf.find_spot(img)
    assert spot["x"] == pytest.approx(123.4, abs=0.3) and spot["y"] == pytest.approx(77.8, abs=0.3)
    big = gaussian_spot(1200, 1600, 901.3, 655.2, sigma=6)          # coarse search is binned
    spot = tirf.find_spot(big)
    assert spot["x"] == pytest.approx(901.3, abs=0.5) and spot["y"] == pytest.approx(655.2, abs=0.5)
    flat = np.random.default_rng(1).normal(100, 5, (200, 200))
    assert tirf.find_spot(flat) is None
    assert tirf.find_spot(np.dstack([img, img, img]))["x"] == pytest.approx(123.4, abs=0.3)


def test_frame_stats_and_roi():
    img = np.arange(100, dtype=float).reshape(10, 10)
    s = tirf.frame_stats(img)
    assert s["mean"] == pytest.approx(49.5) and s["max"] == 99 and (s["width"], s["height"]) == (10, 10)
    assert tirf.frame_stats(img, [0, 0, 2, 1])["mean"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="empty"):
        tirf.frame_stats(img, [5, 5, 5, 9])


def test_sweep_finds_the_critical_radius():
    rng = np.random.default_rng(2)
    radii = np.arange(200, 341, 2.0)
    signal = np.where(radii < 277, 1000.0, 300.0) + rng.normal(0, 10, radii.size)
    res = tirf.analyse_sweep(radii, signal, tirf.merge_config(None))
    assert res["critical_counts"] == pytest.approx(277, abs=2.5)
    assert res["critical_na"] == pytest.approx(277 / K_NOMINAL, abs=0.015)
    flat = tirf.analyse_sweep(radii, np.full(radii.size, 500.0))
    assert flat["critical_counts"] is None and "no clear drop" in flat["reason"]
    assert tirf.sweep_radii(200, 210, 5) == [200, 205, 210]
    with pytest.raises(ValueError):
        tirf.sweep_radii(200, 100, 5)


# ----------------------------------------------------------------------------- controller

def test_ring_at_an_na_goes_out_in_16_bit_units_through_the_axis_scale():
    ctrl, galvo, props, _ = make_ctrl(scale_x=1.1)
    out = GalvoScannerController.startTirfRing(ctrl, na=1.40, freq_hz=100, points=50)
    assert out["status"] == "ring" and out["describe"]["regime"] == "tirf"
    name, kw = galvo.calls[-1]
    assert name == "set_circle" and kw["bits"] == 16
    assert kw["cx"] == pytest.approx(2048 * 16) and kw["cy"] == pytest.approx(2048 * 16)
    assert kw["rx"] == pytest.approx(1.40 * K_NOMINAL * 1.1 * 16)
    assert kw["ry"] == pytest.approx(1.40 * K_NOMINAL * 16)
    assert kw["freq_hz"] == 100 and kw["points"] == 50
    state = GalvoScannerController.getTirfConfig(ctrl)["state"]
    assert state["mode"] == "ring" and state["na"] == pytest.approx(1.40)


def test_ring_by_depth_by_radius_and_refusals():
    ctrl, galvo, _, _ = make_ctrl()
    out = GalvoScannerController.startTirfRing(ctrl, depth_nm=100)
    assert out["describe"]["depth_nm"] == pytest.approx(100)
    out = GalvoScannerController.startTirfRing(ctrl, r=300)
    assert out["circle"]["rx"] == pytest.approx(300)
    n = len(galvo.calls)
    assert "exactly one" in GalvoScannerController.startTirfRing(ctrl, na=1.4, r=300)["error"]
    assert "galvo range" in GalvoScannerController.startTirfRing(ctrl, na=1.4, cx=100)["error"]
    assert "too fast" in GalvoScannerController.startTirfRing(ctrl, na=1.4, freq_hz=2000)["error"]
    assert len(galvo.calls) == n                      # nothing sent for a refused ring


def test_na_zero_and_spots_hold_the_beam_still():
    ctrl, galvo, _, _ = make_ctrl()
    out = GalvoScannerController.startTirfRing(ctrl, na=0)
    assert out["status"] == "spot" and galvo.calls[-1] == ("set_position", {"x": 2048, "y": 2048})
    out = GalvoScannerController.setTirfSpot(ctrl, na=1.0, azimuth_deg=90)
    assert galvo.calls[-1][1]["y"] == round(2048 + K_NOMINAL)
    assert out["describe"]["na"] == pytest.approx(1.0)
    assert "outside" in GalvoScannerController.setTirfSpot(ctrl, x=5000, y=0)["error"]
    out = GalvoScannerController.stopTirf(ctrl)
    assert out["state"]["mode"] == "off" and galvo.calls[-2][0] == "stop_galvo_scan"


def test_settings_are_saved_in_the_setup_file_and_checked():
    ctrl, _, props, saved = make_ctrl()
    out = GalvoScannerController.setTirfConfig(
        ctrl, config=json.dumps({"objective_magnification": 60, "n_sample": 1.38}))
    assert "error" not in out and props["tirf"]["objective_magnification"] == 60
    assert out["derived"]["counts_per_na_x"] == pytest.approx(200 / 60 * 1000 / 9.6)
    assert "unknown" in GalvoScannerController.setTirfConfig(ctrl, config='{"NA": 1}')["error"]
    assert "too fast" in GalvoScannerController.setTirfConfig(
        ctrl, config='{"freq_hz": 2000, "points": 100}')["error"]
    assert len(saved) == 1
    # a ring uses the saved settings
    out = GalvoScannerController.startTirfRing(ctrl, na=1.40)
    assert out["circle"]["rx"] == pytest.approx(1.40 * 200 / 60 * 1000 / 9.6)


def test_pupil_and_bfp_calibration_endpoints():
    ctrl, _, props, _ = make_ctrl()
    rim = [{"x": 500 + 400 * math.cos(a), "y": 450 + 400 * math.sin(a)} for a in (0, 2, 4)]
    out = GalvoScannerController.setTirfPupil(ctrl, points=json.dumps(rim),
                                              detectorName="BFPCamera")
    assert out["fit"]["r"] == pytest.approx(400) and props["tirf"]["bfp_detector"] == "BFPCamera"
    assert out["derived"]["source"] == "nominal"      # pupil alone gives no counts scale
    pairs = [{"gx": 1800 + 0.5 * px, "gy": 1780 + 0.6 * py, "px": px, "py": py}
             for px, py in [(300, 300), (700, 300), (500, 650)]]
    out = GalvoScannerController.setTirfBfpCalibration(ctrl, pairs=json.dumps(pairs))
    assert out["derived"]["source"] == "bfp"
    assert out["derived"]["pupil_centre_counts"] == pytest.approx({"x": 2050, "y": 2050})
    assert out["fit"]["rms_px"] < 1e-6
    assert "line" in GalvoScannerController.setTirfBfpCalibration(
        ctrl, pairs=json.dumps(pairs[:2] + [{"gx": 0, "gy": 0, "px": 1100, "py": 300}]))["error"]
    assert "JSON" in GalvoScannerController.setTirfPupil(ctrl, points="[{")["error"]


def test_frame_stats_endpoint_finds_the_spot_on_the_bfp_camera():
    ctrl, _, _, _ = make_ctrl(frame=gaussian_spot(240, 320, 200.5, 100.25))
    out = GalvoScannerController.getTirfFrameStats(ctrl, detectorName="BFPCamera", findSpot=True)
    assert out["detectorName"] == "BFPCamera"
    assert out["spot"]["x"] == pytest.approx(200.5, abs=0.3)
    assert out["stats"]["width"] == 320
    out = GalvoScannerController.getTirfFrameStats(ctrl, detectorName="WidefieldCamera",
                                                   roi="[0, 0, 4, 4]")
    assert out["stats"]["mean"] == pytest.approx(100) and out["spot"] is None


def test_sweep_analysis_can_become_the_calibration():
    ctrl, _, props, _ = make_ctrl()
    radii = list(range(200, 342, 4))
    signal = [1000.0 if r < 283 else 250.0 for r in radii]
    out = GalvoScannerController.analyzeTirfSweep(ctrl, radii=json.dumps(radii),
                                                  signal=json.dumps(signal))
    assert out["sweep"]["critical_counts"] == pytest.approx(283, abs=4) and not out["saved"]
    assert "tirf" not in props
    out = GalvoScannerController.analyzeTirfSweep(ctrl, radii=json.dumps(radii),
                                                  signal=json.dumps(signal), save=True)
    assert out["saved"] and out["derived"]["source"] == "sweep"
    assert out["derived"]["critical_counts_x"] == pytest.approx(out["sweep"]["critical_counts"])

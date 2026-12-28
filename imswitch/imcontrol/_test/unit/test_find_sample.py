"""Find the sample: a coarse, bounded Z sweep.

model/find_sample.py and AutofocusController.findSample.

The windows below are the FRAME's (2026-11-28): 4x NA 0.1 focused at 7160 µm,
20x NA 0.75 at 15415 µm, +Z towards the slide.
"""
import logging
import threading
import types

import cv2
import numpy as np
import pytest

from imswitch.imcontrol.controller.controllers.AutofocusController import (
    AutofocusController, AutofocusState)
from imswitch.imcontrol.model import find_sample


# --------------------------------------------------------------------------- #
# The plan, the curve and its peaks
# --------------------------------------------------------------------------- #
def test_the_4x_sweeps_1_5_mm_below_its_focus_and_1_mm_above_in_50_um_steps():
    p = find_sample.plan(0.1, 7160.0, 0.0)
    assert (p["zMin"], p["zMax"], p["step"], p["nSteps"]) == (5660.0, 8160.0, 50.0, 51)


def test_the_20x_reaches_only_50_um_above_its_focus():
    p = find_sample.plan(0.75, 15415.0, 12000.0)
    assert (p["zMin"], p["zMax"], p["step"]) == (15315.0, 15465.0, 2.0)


def test_without_a_stored_focus_the_window_is_centred_on_the_current_z():
    p = find_sample.plan(None, None, 1000.0)  # NA unknown: 0.25, one depth of field 8.8 µm
    assert p["centre"] == 1000.0 and p["step"] == pytest.approx(8.8)
    assert (p["zMin"], p["zMax"]) == pytest.approx((1000.0 - 352.0, 1000.0 + 176.0))


def test_the_window_never_leaves_the_travel_limits():
    p = find_sample.plan(0.1, 7160.0, 0.0, limits=(6000.0, 7500.0))
    assert (p["zMin"], p["zMax"]) == (6000.0, 7500.0)
    p = find_sample.plan(0.1, 7160.0, 0.0, z_min=8000.0, z_max=9000.0, limits=(0.0, 7500.0))
    assert p["error"]


def test_positions_never_pass_the_top_of_the_window():
    assert find_sample.positions(0.0, 100.0, 30.0) == [0.0, 30.0, 60.0, 90.0]
    assert find_sample.positions(0.0, 90.0, 30.0) == [0.0, 30.0, 60.0, 90.0]
    assert find_sample.positions(5.0, 0.0, 1.0) == []


def test_two_planes_the_stronger_wins_and_both_are_reported():
    zs = np.arange(0.0, 1000.0, 25.0)
    dust = 80 * np.exp(-((zs - 300) / 40) ** 2)
    tissue = 200 * np.exp(-((zs - 700) / 40) ** 2)
    p = find_sample.peaks(zs, 10 + dust + tissue)
    assert [q["z"] for q in p] == [700.0, 300.0]
    assert not p[0]["atEdge"]


def test_a_flat_or_noisy_curve_has_no_peak():
    assert find_sample.peaks(range(10), [5.0] * 10) == []
    assert find_sample.peaks(range(10), [0.0] * 10) == []
    noisy = 5 + np.random.default_rng(0).normal(0, 0.3, 30)
    assert find_sample.peaks(np.arange(30), noisy) == []


def test_a_peak_at_the_end_of_the_window_is_flagged():
    p = find_sample.peaks(np.arange(10.0), [1, 1, 1, 1, 1, 1, 1, 2, 5, 20])
    assert p[0]["z"] == 9.0 and p[0]["atEdge"]


def test_the_vertex_lies_between_samples_but_at_most_half_a_step_away():
    assert find_sample.vertex([0.0, 1.0, 2.0], [1.0, 3.0, 3.0]) == pytest.approx(1.5)
    assert find_sample.vertex([0.0, 1.0, 2.0], [1.0, 3.0, 1.0]) == pytest.approx(1.0)
    assert find_sample.vertex([0.0, 1.0, 2.0], [5.0, 3.0, 1.0]) == 0.0


def test_sharpness_falls_with_blur():
    img = (np.random.default_rng(1).random((512, 768)) * 255).astype(np.uint8)
    sharp, mean = find_sample.score(img)
    blurred, _ = find_sample.score(cv2.GaussianBlur(img, (0, 0), 8))
    assert sharp > 5 * blurred and mean == pytest.approx(img.mean(), abs=1)
    rgb, _ = find_sample.score(np.dstack([img] * 3))
    assert rgb == pytest.approx(sharp, rel=1e-3)


# --------------------------------------------------------------------------- #
# The sweep on a simulated microscope
# --------------------------------------------------------------------------- #
class _Stage:
    def __init__(self, z):
        self.position = {"Z": z}
        self.moves = []

    def move(self, value, axis, is_absolute, is_blocking):
        assert axis == "Z" and is_absolute and is_blocking
        self.moves.append(float(value))
        self.position["Z"] = float(value)

    def forceStop(self, axis):
        pass


class _Light:
    def __init__(self):
        self.power, self.enabled = 300.0, False

    def setValue(self, value):
        self.power = value

    def setEnabled(self, enabled):
        self.enabled = enabled


def _texture(seed):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur((rng.random((192, 288)) * 255).astype(np.float32), (0, 0), 1.0)


def _microscope(planes, start_z, na=0.1, stored=7160.0, um_per_blur=25.0, busy=None):
    """``planes``: (z, contrast) of each sharp plane; blur grows with defocus."""
    textures = [_texture(i) for i in range(len(planes))]
    c = AutofocusController.__new__(AutofocusController)
    c._AutofocusController__logger = logging.getLogger("test")
    c._stateLock = threading.Lock()
    c._autofocusState = AutofocusState.IDLE
    c.isAutofusRunning = False
    c._minZ, c._maxZ = -np.inf, np.inf
    c._findSampleState = None
    c.stages = _Stage(start_z)
    c.led = _Light()
    c.noted = []        # what the lens protection is told
    objective = types.SimpleNamespace(currentFocusInfo=lambda: {
        "slot": 0, "name": "4x", "na": na, "focusZ": stored}, sampleInFocus=c.noted.append)
    controllers = {"Objective": objective, **(busy or {})}
    c._master = types.SimpleNamespace(getController=controllers.get, lasersManager={"LED": c.led})
    quiet = types.SimpleNamespace(emit=lambda *a: None)
    c._commChannel = types.SimpleNamespace(sigAutoFocusRunning=quiet)
    c.sigUpdateFocusPlot = c.sigUpdateFocusValue = quiet
    c._beginTriggeredAcquisition = lambda: False
    c._endTriggeredAcquisition = lambda: None
    c.litFrames = 0

    def grab():
        z = c.stages.position["Z"]
        c.litFrames += int(c.led.enabled)
        img = np.full(textures[0].shape if textures else (192, 288), 128.0, np.float32)
        for (z0, contrast), tex in zip(planes, textures):
            sigma = 0.3 + abs(z - z0) / um_per_blur
            img += contrast * (cv2.GaussianBlur(tex, (0, 0), sigma) - tex.mean())
        return np.clip(img, 0, 255).astype(np.uint8)

    c.grabCameraFrame = grab
    return c


def _run(c, **kw):
    res = c.findSample(tSettle=0.0, **kw)
    assert res["status"] == "started", res
    c._AutofocusThead.join(timeout=60)
    return c._findSampleState


def test_it_finds_the_focus_and_never_passes_the_top_of_the_window():
    c = _microscope([(7230.0, 1.0)], start_z=7000.0)
    st = _run(c)
    assert st["phase"] == "done", st["message"]
    assert st["bestZ"] == pytest.approx(7230.0, abs=10.0)  # the fine step is 10 µm
    assert max(c.stages.moves) <= 8160.0
    assert c.stages.position["Z"] == st["bestZ"] and c.noted == [st["bestZ"]]
    assert c._findSampleStatus()["curve"][0]["z"] == 5660.0


def test_dust_below_the_tissue_does_not_win():
    c = _microscope([(7050.0, 0.6), (7230.0, 1.0)], start_z=7000.0)
    st = _run(c)
    assert st["bestZ"] == pytest.approx(7230.0, abs=10.0)
    assert any(abs(p["z"] - 7050.0) <= 50.0 for p in st["peaks"][1:])


def test_without_a_peak_z_goes_back_to_where_it_started():
    c = _microscope([], start_z=7000.0)
    st = _run(c)
    assert st["phase"] == "error" and "No focus" in st["message"]
    assert c.stages.position["Z"] == 7000.0 and st["bestZ"] is None and c.noted == []


def test_a_stop_leaves_z_where_it_is():
    c = _microscope([(7230.0, 1.0)], start_z=7000.0)
    grab = c.grabCameraFrame

    def grab_then_stop():
        if len(c.stages.moves) == 5:
            c.stopAutofocus()
        return grab()

    c.grabCameraFrame = grab_then_stop
    st = _run(c)
    assert st["phase"] == "stopped"
    assert c.stages.moves[-1] == 5660.0 + 4 * 50.0  # no move after the stop


def test_the_20x_window_and_fine_step():
    c = _microscope([(15421.3, 1.0)], start_z=15400.0, na=0.75, stored=15415.0, um_per_blur=2.0)
    st = _run(c)
    assert st["phase"] == "done", st["message"]
    assert max(c.stages.moves) <= 15465.0
    assert st["bestZ"] == pytest.approx(15421.3, abs=0.5)


def test_the_light_is_on_for_the_sweep_and_put_back():
    c = _microscope([(7230.0, 1.0)], start_z=7000.0)
    _run(c, illumination="LED", intensity=800.0)
    assert c.litFrames == len(c.stages.moves) - 1  # every frame lit; the last move has none
    assert (c.led.enabled, c.led.power) == (False, 300.0)


def test_refused_while_an_experiment_runs():
    experiment = types.SimpleNamespace(getExperimentStatus=lambda: {"status": "running"})
    c = _microscope([(7230.0, 1.0)], start_z=7000.0, busy={"Experiment": experiment})
    res = c.findSample(tSettle=0.0)
    assert res["status"] == "error" and "experiment" in res["message"]
    assert c.stages.moves == []


def test_autofocus_hands_on_the_focus_and_not_where_the_user_wants_to_be():
    c = _microscope([(7230.0, 1.0)], start_z=7200.0)
    c.stages.getPosition = lambda: dict(c.stages.position)
    best = c.doAutofocusBackground(rangez=400, resolutionz=20, tSettle=0.0, nCropsize=192, static_offset=30.0)
    assert best == pytest.approx(7260.0, abs=15.0) == c.stages.position["Z"] and c.noted == [best - 30.0]
    c = _microscope([], start_z=7200.0)
    c.stages.getPosition = lambda: dict(c.stages.position)
    assert c.doAutofocusBackground(rangez=400, resolutionz=20, tSettle=0.0, nCropsize=192) is None and c.noted == []

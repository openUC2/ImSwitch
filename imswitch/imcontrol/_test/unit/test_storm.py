"""STORM: localizations match the simulated molecules, and a run saves every frame."""
import asyncio
import io
import json
import logging
import time

import numpy as np
import pytest
import tifffile
from fastapi import HTTPException
from scipy.spatial import cKDTree

from imswitch.imcommon.model import dirtools
from imswitch.imcontrol.controller.controllers.STORMReconController import STORMReconController
from imswitch.imcontrol.model.managers.rs232.virtual_smlm import SMLMSimulator
from imswitch.imcontrol.model.smlm import (
    FRAME, PHOTONS, PRECISION, X, LocalizationSettings, LiveLocalization, Localizer)
from imswitch.imcontrol.model.storm_models import (
    STORMAcquisitionParameters, STORMProcessingParameters, STORMReconstructionRequest)
from imswitch.imcontrol.model.websmlm import WebSMLMBridge

from .test_burst import _Camera

SETTINGS = dict(psf_sigma_px=1.05, electrons_per_adu=0.5)


def _movie(n, activation=0.0):
    simulator = SMLMSimulator()
    frames, truth = [], []
    for i in range(50 + n):
        frame = simulator.render({}, {1: 1000, 2: activation}.get, 10)
        if i >= 50:     # the blinking has settled
            frames.append(frame)
            truth.append(simulator.truth.copy())
    return frames, truth


@pytest.mark.parametrize("fit, limit_nm", [("mle", 7), ("phasor", 8)])
def test_localizations_are_where_the_molecules_are(fit, limit_nm):
    frames, truth = _movie(100)
    found = Localizer(LocalizationSettings(fit=fit, **SETTINGS)).localize(frames)
    errors, photons, missed, bright = [], [], 0, 0
    for i, molecules in enumerate(truth):
        here = found[found[:, FRAME] == i]
        inside = ((molecules[:, :2] > 5) & (molecules[:, :2] < 250)).all(axis=1)
        for x, y, n in molecules[inside & (molecules[:, 2] > 200)]:
            bright += 1
            missed += not len(here) or np.hypot(here[:, X] - x, here[:, X + 1] - y).min() > 1
        if len(here) and len(molecules):
            distance, index = cKDTree(molecules[:, :2]).query(here[:, X:X + 2])
            near = distance < 1
            errors.append((here[:, X:X + 2] - molecules[index, :2])[near])
            photons.append((here[:, PHOTONS] / molecules[index, 2])[near])
    errors = 100 * np.concatenate(errors)                       # nm
    assert len(errors) > 0.95 * len(found) and missed < 0.03 * bright
    assert np.all(np.abs(np.median(errors, axis=0)) < 1)        # no bias
    spread = 1.4826 * np.median(np.abs(errors), axis=0)
    assert np.all(spread < limit_nm)
    assert 0.7 < spread.mean() / (100 * np.median(found[:, PRECISION])) < 1.4
    assert np.median(np.concatenate(photons)) == pytest.approx(1, abs=0.1)


def test_activation_light_makes_more_blinks_and_darkness_none():
    count = {a: np.mean([len(t) for t in _movie(40, a)[1]]) for a in (0, 100)}
    assert count[100] > 2 * count[0] > 0
    dark = SMLMSimulator().render({}, lambda channel: 0, 10)
    assert not len(Localizer(LocalizationSettings(**SETTINGS)).localize([dark]))


def test_what_does_not_blink_is_left_out():
    frames, _ = _movie(40)
    for frame in frames:
        frame[100:103, 60:63] += 2000       # dirt
    localizer = Localizer(LocalizationSettings(remove_static=True, **SETTINGS))
    for i in range(10):
        found = localizer.localize([frames[i]], i)
        localizer._static_at = 0            # as if 0.2 s had passed
    assert len(found) and not (np.hypot(found[:, X] - 61, found[:, X + 1] - 101) < 2).any()


def test_a_slow_analysis_skips_and_counts(monkeypatch):
    live = LiveLocalization(LocalizationSettings(**SETTINGS), 100.0)
    monkeypatch.setattr(live, "MAX_WAITING", 0)
    monkeypatch.setattr(live._localizer, "localize",
                        lambda *a: (time.sleep(0.2), np.empty((0, 7)))[1])
    for i in range(5):
        live.on_frames([np.zeros((32, 32), np.uint16)], i)
    live.stop()
    assert live.skipped >= 3 and live.skipped + live.reconstruction.frames == 5


class _Movie(_Camera):
    def __init__(self, frames):
        super().__init__(fps=200)
        self.frames = frames

    def setFrameTap(self, tap):
        self.tap = tap and (lambda frame, n, t: tap(self.frames[n % len(self.frames)], n, t))
        return True

    def getParameter(self, name):
        return 5


@pytest.fixture
def controller(tmp_path, monkeypatch):
    monkeypatch.setattr(dirtools.UserFileDirs, "getValidatedDataPath",
                        staticmethod(lambda: str(tmp_path)))
    camera = _Movie(_movie(100)[0])

    class Detectors(dict):
        def getAllDeviceNames(self):
            return list(self)

    class Master:
        detectorsManager = Detectors(cam=camera)
        controllers = {}

        def getController(self, name):
            return self.controllers.get(name)

    monkeypatch.setattr(STORMReconController.__mro__[1], "__init__",
                        lambda self, master: setattr(self, "_master", master))
    c = STORMReconController(Master())
    Master.controllers["STORMRecon"] = c
    return c


def test_a_run_saves_frames_localizations_and_reconstruction(controller, tmp_path):
    started = controller.startSTORMReconstructionLocal(STORMReconstructionRequest(
        session_id="cells 1", acquisition_parameters=STORMAcquisitionParameters(max_frames=150),
        processing_parameters=STORMProcessingParameters(**SETTINGS)))
    with pytest.raises(HTTPException) as refused:
        controller.startSTORMReconstructionLocal(STORMReconstructionRequest())
    assert refused.value.status_code == 409
    controller._finisher.join(20)
    status = controller.getSTORMReconstructionStatus()
    assert not status["isReconstructing"] and status["recording"]["lostCamera"] == 0
    assert status["analysis"]["frames"] == 150 and status["analysis"]["localizations"] > 300
    folder = tmp_path / "STORMController" / started["session_id"]
    assert tifffile.imread(folder / f"{folder.name}.ome.tiff").shape == (150, 256, 256)
    table = np.genfromtxt(folder / f"{folder.name}_locs.csv", delimiter=",", skip_header=1)
    assert len(table) == status["analysis"]["localizations"] and table[:, 0].max() <= 150
    image = tifffile.imread(controller.getLastReconstructedImagePath())
    assert image.sum() == len(table) and image.shape == (1280, 1280)
    for kind in ("reconstruction", "widefield", "frame"):
        assert controller.getSTORMImage(kind).body[:2] == b"\xff\xd8"


def test_a_preview_saves_nothing_and_takes_new_settings(controller, tmp_path):
    controller.startSTORMReconstructionLocal(STORMReconstructionRequest(save_enabled=False))
    from imswitch.imcontrol.model.storm_models import STORMProcessingRequest
    controller.setSTORMProcessingParameters(STORMProcessingRequest(
        processing_parameters=STORMProcessingParameters(threshold=9, **SETTINGS)))
    assert controller._live.settings.threshold == 9
    time.sleep(0.3)
    assert controller.stopSTORMReconstructionLocal()["success"]
    assert not list(tmp_path.iterdir())


class _Page:
    """The webSMLM page's side of the WebSocket."""
    def __init__(self):
        self.frames, self.replies, self.stopped = 0, asyncio.Queue(), False

    async def accept(self):
        pass

    async def send_bytes(self, data):
        self.frames += len(tifffile.imread(io.BytesIO(data)))
        await self.replies.put(json.dumps(
            {"cmd": "ack", "framesReceived": self.frames, "chunkCount": 1, "ok": True}))

    async def send_text(self, text):
        self.stopped = json.loads(text) == {"cmd": "stop"}
        await self.replies.put('{"cmd": "stopAck"}')

    async def receive_text(self):
        return await self.replies.get()

    async def close(self):
        pass


def test_websmlm_gets_the_frames_and_the_stop():
    async def run():
        bridge, page = WebSMLMBridge(), _Page()
        bridge.start()
        serving = asyncio.create_task(bridge.serve(page))
        await asyncio.sleep(0.05)
        for i in range(7):
            bridge.on_frames(np.zeros((10, 32, 32), np.uint16))
        await asyncio.sleep(0.2)
        assert page.frames == 64                # two full chunks; the rest comes with the stop
        bridge.end()
        await asyncio.wait_for(serving, 5)
        assert page.frames == 70 and page.stopped
        assert bridge.status() == {"connected": False, "framesSent": 70, "framesAnalysed": 70,
                                   "framesSkipped": 0}
        bridge.start()
        old, new = _Page(), _Page()
        serving = asyncio.create_task(bridge.serve(old))
        await asyncio.sleep(0.05)
        bridge.start()                          # the next run: the page has to connect again
        await asyncio.wait_for(serving, 5)
        serving = asyncio.create_task(bridge.serve(new))
        await asyncio.sleep(0.05)
        for i in range(40):                     # more than is in flight when the run ends
            bridge.on_frames(np.zeros((10, 32, 32), np.uint16))
        bridge.end()
        await asyncio.wait_for(serving, 5)
        assert old.frames == 0 and new.frames == 400 and new.stopped
    logging.getLogger("asyncio").setLevel(logging.WARNING)
    asyncio.run(run())


def test_only_recording_leaves_localizing_to_websmlm(controller, tmp_path):
    started = controller.startSTORMReconstructionLocal(STORMReconstructionRequest(
        acquisition_parameters=STORMAcquisitionParameters(max_frames=40, process_locally=False)))
    controller._finisher.join(20)
    status = controller.getSTORMReconstructionStatus()
    assert status["analysis"] is None and status["recording"]["written"] == 40
    assert 80 < status["offsetAdu"] < 110               # webSMLM needs it; the camera has 100
    assert status["data_folder"] == f"/STORMController/{started['session_id']}"
    assert (tmp_path / status["data_folder"][1:]).is_dir()


def test_the_live_reconstruction_follows_the_drift():
    """Sharper filaments than without, and no localization is lost on the way."""
    simulator = SMLMSimulator(driftUmPerMin=(1.2, -0.8, 0))
    frames = [simulator.render({}, {1: 1000, 2: 30}.get, 10) for _ in range(1200)]
    sharpness, totals = {}, {}
    for correct in (False, True):
        live = LiveLocalization(LocalizationSettings(correct_drift=correct, **SETTINGS), 100.0)
        for first in range(0, len(frames), 64):
            while live._bytes > live.MAX_WAITING:
                time.sleep(0.01)
            live.on_frames(frames[first:first + 64], first)
        live.stop()
        image = live.reconstruction.image.astype(float)
        totals[correct] = image.sum()
        sharpness[correct] = (image ** 2).sum() / image.sum()
        drift = live.stats()["drift"]
        assert (drift is None) is not correct
    assert live.error is None and live.skipped == 0
    # 240 nm and -160 nm in 12 s, counted from the middle of the first step
    assert drift["xNm"] == pytest.approx(215, abs=40) and drift["yNm"] == pytest.approx(-145, abs=40)
    assert totals[True] == pytest.approx(totals[False], rel=0.005)
    assert sharpness[True] > 1.25 * sharpness[False]

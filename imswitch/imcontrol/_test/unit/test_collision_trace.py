"""The live trace of the collision sensor: read only while someone asks."""
import itertools
import logging
import time
import types

from imswitch.imcontrol.controller.controllers.uc2config.collision_api import CollisionApiMixin


def _controller():
    c = CollisionApiMixin()
    c._logger = logging.getLogger("test")
    counter = itertools.count()
    reads = []

    def status():
        reads.append(time.monotonic())
        n = next(counter)
        return {"filtered": 1800 + n, "raw": 1801, "mean": 1800, "sigma": 9, "deviation": n,
                "threshold": 200, "mode": 0, "trip": 0}
    c._master = types.SimpleNamespace(UC2ConfigManager=types.SimpleNamespace(getGpioStatus=status))
    c._setupInfo = types.SimpleNamespace(uc2Config=None)
    c._collisionArmed = c._collisionLatched = c._collisionRequiresHoming = False
    c._initCollisionApi()
    c.TRACE_PERIOD_S, c.TRACE_IDLE_S = 0.01, 0.3
    return c, reads


def _wait_for(fetch, enough, timeout=2.0):
    """Poll ``fetch`` (which keeps the sampler running) until ``enough`` holds; a loaded CI
    runner may give a 10 ms sampler only 2 samples in 100 ms (macOS, PR #344)."""
    deadline = time.monotonic() + timeout
    while True:
        out = fetch()
        if enough(out) or time.monotonic() > deadline:
            return out
        time.sleep(0.05)


def test_samples_arrive_while_asked_and_only_new_ones_are_returned():
    c, reads = _controller()
    first = c.getCollisionTrace()
    out = _wait_for(c.getCollisionTrace, lambda o: len(o["samples"]) >= 3)
    assert len(out["samples"]) >= 3
    assert out["status"]["filtered"] >= 1800 and out["status"]["armed"] is False
    last = out["samples"][-1]["t"]
    newer = _wait_for(lambda: c.getCollisionTrace(since=last)["samples"], bool)
    assert newer and all(s["t"] > last for s in newer)
    assert set(first) == {"samples", "status"}


def test_the_sampler_stops_when_nobody_asks():
    c, reads = _controller()
    c.getCollisionTrace()
    time.sleep(0.6)                                    # idle 0.3 s -> stopped
    n = len(reads)
    time.sleep(0.15)
    assert len(reads) == n and c._traceThread is None


def test_the_masters_own_stop_follows_the_auto_stop_setting():
    calls = []
    c = CollisionApiMixin()
    c._logger = logging.getLogger("test")
    c._master = types.SimpleNamespace(UC2ConfigManager=types.SimpleNamespace(
        getGpioStatus=dict, setCollisionAutoStop=calls.append))
    c._setupInfo = types.SimpleNamespace(
        uc2Config=types.SimpleNamespace(collisionAutoStopOnStart=True))
    c._collisionArmed = c._collisionLatched = c._collisionRequiresHoming = False
    c._initCollisionApi()
    assert c._collisionArmed is True and calls == [True]      # armed at start: the master too
    c._armFirmwareCollisionStop(False)
    assert calls == [True, False]


def test_arming_is_refused_while_the_sensor_reports_a_collision():
    calls = []
    c = CollisionApiMixin()
    c._logger = logging.getLogger("test")
    reading = {"trip": 1, "deviation": 670}
    c._master = types.SimpleNamespace(UC2ConfigManager=types.SimpleNamespace(
        getGpioStatus=lambda: dict(reading), setCollisionAutoStop=calls.append))
    c._setupInfo = types.SimpleNamespace(
        uc2Config=types.SimpleNamespace(collisionAutoStopOnStart=True))
    c._collisionArmed = c._collisionLatched = c._collisionRequiresHoming = False
    c._initCollisionApi()
    assert c._collisionArmed is False and calls == [False]     # not armed at start
    assert "670" in c._collisionArmRefusal()
    reading["trip"] = 0
    assert c._collisionArmRefusal() == ""

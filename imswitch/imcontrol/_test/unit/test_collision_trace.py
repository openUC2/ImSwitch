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


def test_samples_arrive_while_asked_and_only_new_ones_are_returned():
    c, reads = _controller()
    first = c.getCollisionTrace()
    time.sleep(0.1)
    out = c.getCollisionTrace()
    assert len(out["samples"]) >= 3
    assert out["status"]["filtered"] >= 1800 and out["status"]["armed"] is False
    last = out["samples"][-1]["t"]
    time.sleep(0.05)
    newer = c.getCollisionTrace(since=last)["samples"]
    assert newer and all(s["t"] > last for s in newer)
    assert set(first) == {"samples", "status"}


def test_the_sampler_stops_when_nobody_asks():
    c, reads = _controller()
    c.getCollisionTrace()
    time.sleep(0.6)                                    # idle 0.3 s -> stopped
    n = len(reads)
    time.sleep(0.15)
    assert len(reads) == n and c._traceThread is None

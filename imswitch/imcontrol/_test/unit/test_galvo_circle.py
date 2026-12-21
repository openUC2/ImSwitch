"""
Circle (ring TIRF) scan of the ESP32 galvo manager and controller.

Centre and radii go through the axis scale like every other output, a circle the board
did not acknowledge comes back as an error, and starting a raster or a point list ends
the circle state. Driven with a fake UC2-REST ``galvo``; no board, no serial port.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from imswitch.imcontrol.controller.controllers.GalvoScannerController import (
    GalvoScannerController,
)
from imswitch.imcontrol.model.managers.galvoscanners.ESP32GalvoScannerManager import (
    ESP32GalvoScannerManager,
)


class FakeGalvo:
    """Stands in for uc2rest.Galvo; records calls, replies as scripted."""

    def __init__(self):
        self.calls = []
        self.replies = {}

    def _do(self, name, **kwargs):
        self.calls.append((name, kwargs))
        reply = self.replies.get(name, {"return": 1, "qid": 1})
        if isinstance(reply, Exception):
            raise reply
        return reply

    def set_circle(self, **kwargs):
        return self._do("set_circle", **kwargs)

    def stop_galvo_scan(self, timeout=1):
        return self._do("stop_galvo_scan")

    def set_position(self, x, y, timeout=1):
        return self._do("set_position", x=x, y=y)

    def set_arbitrary_points(self, points, laser_trigger="AUTO", timeout=1):
        return self._do("set_arbitrary_points", points=points)


@pytest.fixture(autouse=True)
def scratch_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    return tmp_path


def make_manager(**props):
    galvo = FakeGalvo()
    info = SimpleNamespace(managerProperties={"rs232device": "ESP32", **props})
    low = {"rs232sManager": {"ESP32": SimpleNamespace(_esp32=SimpleNamespace(galvo=galvo))}}
    return ESP32GalvoScannerManager(info, "galvo", **low), galvo


def test_circle_goes_through_the_axis_scale():
    mgr, galvo = make_manager(scale_x=1.1, scale_y=0.9)
    out = mgr.start_circle(r=300, cx=2148, freq_hz=200, trigger_every=10)
    assert out["status"] == "started"
    kw = galvo.calls[-1][1]
    # sent in 16-bit units (fractions of a count survive for 16-bit DAC boards)
    assert kw["bits"] == 16
    assert (kw["cx"], kw["cy"]) == (2158 * 16, 2048 * 16)    # 2048 + 1.1 * 100
    assert kw["rx"] == pytest.approx(330 * 16) and kw["ry"] == pytest.approx(270 * 16)
    assert kw["freq_hz"] == 200 and kw["trigger_every"] == 10
    assert out["circle"]["rx"] == 300                      # state keeps nominal counts
    assert mgr.get_circle_state() == {"circling": True, "circle": out["circle"]}


def test_circle_needs_a_radius():
    mgr, galvo = make_manager()
    assert "error" in mgr.start_circle()
    assert galvo.calls == []


@pytest.mark.parametrize("reply", ["No response received", [{"return": 0, "qid": 5}],
                                   {"success": False, "error": "circle leaves the DAC range"},
                                   ValueError("too fast")])
def test_circle_not_acknowledged_is_an_error(reply):
    mgr, galvo = make_manager()
    galvo.replies["set_circle"] = reply
    out = mgr.start_circle(r=300)
    assert "error" in out and "status" not in out
    assert mgr.get_circle_state()["circling"] is False


def test_stop_circle_parks_and_clears_state():
    mgr, galvo = make_manager(park_x=10, park_y=20)
    mgr.start_circle(r=300)
    out = mgr.stop_circle()
    assert out["status"] == "stopped"
    assert [c[0] for c in galvo.calls][-2:] == ["stop_galvo_scan", "set_position"]
    assert mgr.get_circle_state() == {"circling": False, "circle": None}


def test_points_after_circle_end_the_circle_state():
    mgr, galvo = make_manager()
    mgr.start_circle(r=300)
    mgr.set_arbitrary_points([{"x": 1, "y": 2, "dwell_us": 100}])
    assert mgr.get_circle_state()["circle"] is None


def test_controller_endpoints():
    mgr, galvo = make_manager()
    master = SimpleNamespace(galvoScannersManager={"galvo": mgr})
    ctrl = SimpleNamespace(_master=master, _resolveScanner=lambda name: name or "galvo",
                           _GalvoScannerController__logger=SimpleNamespace(
                               info=lambda *a: None, error=lambda *a: None))
    out = GalvoScannerController.startGalvoCircle(ctrl, r=250, freq_hz=100)
    assert out["status"] == "started" and out["circle"]["rx"] == 250
    state = GalvoScannerController.getGalvoCircleState(ctrl)
    assert state["circling"] is True and state["scannerName"] == "galvo"
    assert GalvoScannerController.stopGalvoCircle(ctrl)["status"] == "stopped"
    galvo.replies["set_circle"] = "No response received"
    assert "error" in GalvoScannerController.startGalvoCircle(ctrl, r=250)

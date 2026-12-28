"""LedPanelController: what it sends to the LED panel display, and when.

No hardware: the controller talks to the virtual board, which simulates the panel node 32.
"""
import threading
import time
import types

import pytest

from imswitch.imcontrol.controller.controllers import LedPanelController as lpc
from imswitch.imcontrol.model.managers.rs232.VirtualESP32Manager import VirtualESP32Manager

JOB = {"name": "Well scan", "tasks": [
    {"id": "home", "task": "home_axes"},
    {"id": "loop", "task": "for_each_well", "label": "Wells", "body": [
        {"id": "af", "task": "autofocus"},
        {"id": "snap", "task": "capture", "label": "Snap DAPI"}]},
    {"id": "off", "task": "lights_off"}]}


# -- the controller --------------------------------------------------------------------------

class _Signal:
    def __init__(self):
        self.handlers = []

    def connect(self, handler):
        self.handlers.append(handler)

    def emit(self, *args):
        for handler in self.handlers:
            handler(*args)


class _Experiment:
    def __init__(self):
        self.status = "idle"
        self._experiment_starting = False
        self.workflow_manager = types.SimpleNamespace(current_context=None)

    def getExperimentStatus(self):
        return {"status": self.status}

    def run(self, name):
        context = types.SimpleNamespace(data={"experimentName": name})
        context.get_metadata = lambda key, default=None: context.data.get(key, default)
        self.workflow_manager.current_context = context
        self.status = "running"


class _Master:
    def __init__(self, esp, controllers):
        self.UC2ConfigManager = types.SimpleNamespace(ESP32=esp)
        self._controllers = controllers

    def getController(self, name):
        return self._controllers.get(name)


@pytest.fixture
def make(monkeypatch):
    made = []

    def factory(block=None, esp=True, controllers=None):
        board = VirtualESP32Manager(types.SimpleNamespace(managerProperties={"noiseC": 0}),
                                    "ESP32") if esp else None
        channel = types.SimpleNamespace(sigDisplayStatus=_Signal(), sigExperimentFinished=_Signal())
        setup = types.SimpleNamespace(ledPanel={"node": 32, "minIntervalS": 0, **(block or {})})
        master = _Master(board._esp32 if board else None, controllers or {})
        monkeypatch.setattr(lpc.LedPanelController, "_loop", lambda self: None)  # driven by hand
        monkeypatch.setattr(lpc, "resolve_device_name", lambda: "frame-7")
        c = lpc.LedPanelController(setup, channel, master, widget=None, factory=None,
                                   moduleCommChannel=None)
        c.saved = []
        c._saveSetup = lambda values: c.saved.append(values)
        c.board = board
        made.append(c)
        return c

    yield factory
    for c in made:
        c.closeEvent()
        if c.board is not None:
            c.board.finalize()


def panel(c):
    return c.board._esp32.ledpanel


def test_first_flush_sends_the_settings_then_the_screen(make):
    c = make({"brightness": 128, "advert": {"url": "openuc2.com"}})
    assert c._flush()
    cmds = panel(c).commands
    assert cmds[0] == {"brightness": 128, "idle": 300, "interleave": 0, "flip": 0,
                       "advert": {"url": "openuc2.com"}, "name": "frame-7"}
    assert cmds[1] == {"mode": "advert"}
    assert c._flush() and len(panel(c).commands) == 2           # nothing changed
    st = c.getLedPanelStatus()
    assert st["connected"] is True and st["brightness"] == 128
    assert st["advert"] == {"url": "openuc2.com"} and st["name"] == "frame-7"
    assert panel(c).screen["name"] == "frame-7"


def test_the_setup_names_the_panel_or_hides_the_name(make):
    c = make({"name": "Lab 3 – FRAME"})
    c._flush()
    assert panel(c).commands[0]["name"] == "Lab 3 - FRAME"
    c = make({"name": ""})
    c._flush()
    assert panel(c).commands[0]["name"] == "" and c.saved == []


def test_experiment_steps_reach_the_panel(make):
    exp = _Experiment()
    c = make(controllers={"Experiment": exp})
    c._flush()
    sig = c._commChannel.sigDisplayStatus
    sig.emit("Experiment running", -1)
    exp.run("Plate 7")
    sig.emit("Focus mapping", -1)
    sig.emit("Acquire tile", 40)
    c._pollExperiment()
    c._flush()
    s = panel(c).screen
    assert s["mode"] == "status" and s["status"] == "Acquire tile" and s["progress"] == 40
    assert s["title"] == "Plate 7"
    exp.status = "paused"
    c._pollExperiment()
    c._flush()
    assert panel(c).screen["detail"] == "Paused" and panel(c).screen["level"] == "warn"
    exp.status = "idle"
    c._commChannel.sigExperimentFinished.emit({"name": "Plate 7"})
    c._flush()
    assert panel(c).screen["status"] == "Finished" and panel(c).screen["level"] == "ok"
    assert c.getLedPanelStatus()["source"] == "experiment"


def test_status_text_outside_an_experiment_is_a_status_line(make):
    c = make(controllers={"Experiment": _Experiment()})
    c._commChannel.sigDisplayStatus.emit("Flat-field reference", -1)
    c._flush()
    assert panel(c).screen["title"] == "Status"
    assert panel(c).screen["status"] == "Flat-field reference"
    c._commChannel.sigDisplayStatus.emit("", -1)
    c._flush()
    assert panel(c).screen["mode"] == "advert"


def test_estop_goes_above_everything(make):
    exp = _Experiment()
    c = make(controllers={"Experiment": exp})
    c._commChannel.sigDisplayStatus.emit("Experiment running", -1)
    c._commChannel.sigDisplayStatus.emit("E-STOP", -1)
    c._flush()
    assert panel(c).screen["title"] == "E-STOP" and panel(c).screen["level"] == "error"
    c._commChannel.sigDisplayStatus.emit("", -1)
    c._flush()
    assert panel(c).screen["title"] == "Experiment"


def test_aufgaben_events_reach_the_panel(make):
    aufgaben = types.SimpleNamespace(sigAufgabenEvent=_Signal(),
                                     _run=types.SimpleNamespace(job=JOB))
    c = make(controllers={"Aufgaben": aufgaben})
    c._connectAufgaben()
    aufgaben.sigAufgabenEvent.emit({"type": "state", "state": "running"})
    aufgaben.sigAufgabenEvent.emit({"type": "node", "node": "af", "task": "autofocus"})
    c._flush()
    s = panel(c).screen
    assert s["mode"] == "workflow" and s["steps"] == ["Home axes", "Wells", "Lights off"]
    assert s["step"] == 1 and s["status"] == "Autofocus" and s["title"] == "Well scan"


def test_sila_command_and_handover(make):
    ctx = types.SimpleNamespace(motion=types.SimpleNamespace(holder=lambda: None),
                                handover=types.SimpleNamespace(state="idle", open=False))
    c = make(controllers={"SiLa2": types.SimpleNamespace(_ctx=ctx)})
    ctx.motion.holder = lambda: "ImagingController.ImageWells"
    c._pollSila()
    c._flush()
    assert panel(c).screen["status"] == "Image wells"
    ctx.motion.holder = lambda: None
    ctx.handover.open = True
    c._pollSila()
    c._flush()
    assert panel(c).screen["status"] == "Plate hand-over"
    ctx.handover.open = False
    c._pollSila()
    c._flush()
    assert panel(c).screen["status"] == "Done"


def test_mode_message_and_auto(make):
    c = make()
    c._flush()
    r = c.setLedPanelMode("test")
    assert r["success"] and panel(c).screen["mode"] == "test" and r["auto"] is False
    c._commChannel.sigDisplayStatus.emit("E-STOP", -1)
    c._flush()
    assert panel(c).screen["mode"] == "test"                    # not following
    c.showLedPanelMessage(status="Demo at 3 pm", title="Welcome", level="ok")
    assert panel(c).screen["status"] == "Demo at 3 pm"
    c.clearLedPanelMessage()
    assert panel(c).screen["mode"] == "test"                    # back to the mode set
    c.setLedPanelMode("auto")
    assert panel(c).screen["title"] == "E-STOP"
    with pytest.raises(ValueError):
        c.setLedPanelMode("disco")


def test_message_with_hold_time(make):
    c = make()
    c.showLedPanelMessage(status="Back in 5 min", holdS=0.05)
    assert panel(c).screen["status"] == "Back in 5 min"
    time.sleep(0.06)
    c._flush()
    assert panel(c).screen["mode"] == "advert"


def test_brightness_and_advert_are_kept(make):
    c = make()
    c._flush()
    c.setLedPanelBrightness(500)
    assert panel(c).screen["brightness"] == 255 and c.saved[-1] == {"brightness": 255}
    r = c.setLedPanelAdvert(lpc.LedPanelAdvert(text=["Hello"], scenes=["ticker"]))
    assert r["success"]
    assert panel(c).screen["advert"]["text"] == ["Hello"]
    assert panel(c).screen["advert"]["url"] == "openuc2.com"     # left as it was
    assert c.saved[-1] == {"advert": {"text": ["Hello"], "scenes": ["ticker"]}}
    with pytest.raises(ValueError):
        c.setLedPanelAdvert(lpc.LedPanelAdvert())


def test_raw_command_and_state(make):
    c = make()
    c.setLedPanelAuto(False)
    assert c.sendLedPanelCommand({"mode": "status", "title": "Raw"})["success"]
    c._flush()
    assert panel(c).screen["title"] == "Raw" and panel(c).screen["mode"] == "status"
    state = c.getLedPanelState()
    assert state["present"] == 1 and state["mode"] == "status"
    too_long = {"mode": "status", "status": "x" * 1200}
    r = c.sendLedPanelCommand(too_long)
    assert not r["success"] and "1000 bytes" in r["lastError"]


def test_absent_panel_backs_off(make):
    c = make({"node": 33})                       # nothing answers on node 33
    assert not c._flush()
    st = c.getLedPanelStatus()
    assert st["connected"] is False and "does not answer" in st["lastError"]
    assert c._flush()                            # waits instead of asking again at once
    assert c._retryAt > time.monotonic() + 20


def test_no_board_and_no_block():
    master = _Master(None, {})
    channel = types.SimpleNamespace(sigDisplayStatus=_Signal(), sigExperimentFinished=_Signal())
    c = lpc.LedPanelController(types.SimpleNamespace(ledPanel=None), channel, master,
                               widget=None, factory=None, moduleCommChannel=None)
    assert c._thread is None
    assert c.getLedPanelStatus()["configured"] is False
    with pytest.raises(ValueError):
        c.setLedPanelMode("advert")
    c.closeEvent()


def test_board_missing_is_reported(make):
    c = make(esp=False)
    assert not c._flush()
    assert c.getLedPanelStatus()["lastError"] == "no UC2 board in this setup"


def test_api_names_are_unique():
    """generateAPI refuses a name another controller exports already."""
    import pathlib
    import re
    names = [n for n in dir(lpc.LedPanelController)
             if callable(getattr(lpc.LedPanelController, n)) and n.startswith(("get", "set", "show",
                                                                                "clear", "send"))
             and "LedPanel" in n]
    folder = pathlib.Path(lpc.__file__).parent
    for other in folder.rglob("*.py"):
        if other.name == "LedPanelController.py":
            continue
        text = other.read_text(encoding="utf-8", errors="ignore")
        for name in names:
            assert not re.search(rf"def {name}\(", text), f"{name} also in {other}"


def test_concurrent_api_calls_and_loop_do_not_interleave(make):
    c = make()
    errors = []

    def worker(i):
        try:
            c.showLedPanelMessage(status=f"msg {i}")
            c._flush(force=True)
        except Exception as e:      # pragma: no cover - reported below
            errors.append(e)
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert panel(c).screen["status"].startswith("msg ")

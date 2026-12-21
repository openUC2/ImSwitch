"""LED panel display: what it shows (model/ledpanel.py, no ImSwitch imports)."""
import json

import pytest

from imswitch.imcontrol.model import ledpanel as lp


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def presenter(**cfg):
    clock = Clock()
    return lp.PanelPresenter(lp.LedPanelConfig(**cfg), clock=clock), clock


# -- text --------------------------------------------------------------------------------------

def test_text_is_made_ascii_and_cut():
    assert lp.to_ascii("Z → 5 µm, 37 °C", 63) == "Z > 5 um, 37 degC"
    assert lp.to_ascii("Größe", 63) == "Groesse"
    assert lp.to_ascii("naïve café", 63) == "naive cafe"
    assert lp.to_ascii("tab\there", 63) == "tab here"
    assert lp.to_ascii("x" * 80, 31) == "x" * 31
    assert lp.to_ascii(None, 10) == ""


def test_names_become_words():
    assert lp.humanize("move_to_well") == "Move to well"
    assert lp.humanize("ImageWells") == "Image wells"
    assert lp.humanize("Imaging.ImageWells") == "Image wells"
    assert lp.humanize("") == ""


def test_advert_object_checks_scenes_and_lengths():
    a = lp.advert_object(text="hello", url="https://openuc2.com/" + "x" * 40, scenes=["logo"])
    assert a == {"text": ["hello"], "url": ("https://openuc2.com/" + "x" * 40)[:31],
                 "scenes": ["logo"]}
    assert len(lp.advert_object(text=["a"] * 6)["text"]) == 4
    with pytest.raises(ValueError):
        lp.advert_object(scenes=["logo", "fireworks"])


# -- setup block -----------------------------------------------------------------------------

def test_setup_block():
    assert lp.LedPanelConfig.from_setup(None) is None
    cfg = lp.LedPanelConfig.from_setup({"node": 33, "brightness": 400, "lingerS": 5,
                                        "sources": {"experiment": False, "bogus": True},
                                        "advert": {"url": "openuc2.com"}, "unknown": 1})
    assert cfg.node == 33 and cfg.brightness == 255 and cfg.lingerS == 5.0
    assert cfg.sources["experiment"] is False and "bogus" not in cfg.sources
    assert cfg.settings() == {"brightness": 255, "idle": 300, "interleave": 0, "flip": 0,
                              "advert": {"url": "openuc2.com"}}
    assert lp.LedPanelConfig.from_setup({"node": None}).node is None
    assert lp.LedPanelConfig.from_setup({"name": "Lab ü " + "x" * 40}).settings()["name"] == \
        "Lab ue " + "x" * 24                            # the panel's 31 characters
    assert lp.LedPanelConfig.from_setup({"name": None}).name is None
    with pytest.raises(ValueError):
        lp.LedPanelConfig.from_setup({"node": 200})
    with pytest.raises(ValueError):
        lp.LedPanelConfig.from_setup([1, 2])


# -- presenter -------------------------------------------------------------------------------

def test_nothing_running_shows_the_advert():
    p, _ = presenter()
    assert p.desired() == {"mode": "advert"}
    assert p.changes() == {"mode": "advert"}
    p.mark_sent({"mode": "advert"})
    assert p.changes() == {}


def test_only_changed_keys_are_sent():
    p, _ = presenter()
    p.update("experiment", title="Plate 1", status="Snap", progress=10)
    first = p.changes()
    assert first == {"mode": "status", "title": "Plate 1", "status": "Snap", "detail": "",
                     "progress": 10, "level": "run"}
    p.mark_sent(first)
    p.update("experiment", status="Move", progress=20)
    assert p.changes() == {"status": "Move", "progress": 20}


def test_priority_and_linger():
    p, clock = presenter(lingerS=30)
    p.update("experiment", title="Exp", status="Snap")
    p.update("aufgaben", title="Job", status="Capture")
    assert p.current()[0] == "aufgaben"
    p.update("alarm", title="E-STOP", status="Emergency stop", level="error")
    assert p.current()[0] == "alarm"
    p.drop("alarm")
    p.end("aufgaben", status="Finished")
    # a running source beats a finished one that still lingers
    assert p.current()[0] == "experiment"
    p.end("experiment", status="Finished")
    clock.t += 1
    assert p.current()[0] == "experiment"          # the one that ended last
    assert p.desired()["level"] == "ok"
    clock.t += 30
    p.expire()
    assert p.current() is None and p.activities == {}
    assert p.desired() == {"mode": "advert"}


def test_an_ended_source_starts_afresh():
    p, _ = presenter()
    p.update("experiment", title="A", status="x", detail="old")
    p.end("experiment", status="Finished")
    p.update("experiment", title="B", status="y")
    assert p.running("experiment")
    assert p.desired()["detail"] == ""


def test_switched_off_sources_are_not_shown():
    p, _ = presenter(sources={**{s: True for s in lp.SOURCES}, "experiment": False})
    p.update("experiment", title="Exp", status="Snap")
    assert p.desired() == {"mode": "advert"}


def test_not_following_shows_messages_and_else_the_rest_mode():
    p, _ = presenter()
    p.follow, p.rest = False, {"mode": "test"}
    p.update("experiment", title="Exp", status="Snap")
    assert p.desired() == {"mode": "test"}
    p.update("manual", title="Hi", status="Demo at 3 pm", level="info")
    assert p.desired()["status"] == "Demo at 3 pm"


def test_a_status_line_without_news_ends():
    p, clock = presenter(idleS=60)
    p.update("line", title="Status", status="Flat-field reference")
    clock.t += 59
    p.expire()
    assert p.current()[0] == "line"
    clock.t += 2
    p.expire()
    assert p.current() is None


def test_workflow_screen_and_limits():
    p, _ = presenter()
    steps = [f"Step {i}" for i in range(20)]
    p.update("aufgaben", title="T" * 40, status="s" * 80, steps=steps, step=3, progress=250)
    d = p.desired()
    assert d["mode"] == "workflow" and len(d["steps"]) == 16 and d["step"] == 3
    assert len(d["title"]) == 31 and len(d["status"]) == 63 and d["progress"] == 100
    p.update("aufgaben", step=17)
    assert p.desired()["step"] == -1
    assert len(json.dumps(d, separators=(",", ":"))) <= 1000


def test_unknown_source_and_field_are_refused():
    p, _ = presenter()
    with pytest.raises(ValueError):
        p.update("tetris", status="x")
    with pytest.raises(ValueError):
        p.update("experiment", colour="red")


# -- Aufgaben jobs ---------------------------------------------------------------------------

JOB = {"name": "Well scan", "tasks": [
    {"id": "home", "task": "home_axes"},
    {"id": "loop", "task": "for_each_well", "label": "Wells", "body": [
        {"id": "af", "task": "autofocus"},
        {"id": "snap", "task": "capture", "label": "Snap DAPI"}]},
    {"id": "off", "task": "lights_off"}]}


def test_job_steps_map_nested_nodes_to_top_level_steps():
    steps, index = lp.job_steps(JOB)
    assert steps == ["Home axes", "Wells", "Lights off"]
    assert index == {"home": 0, "loop": 1, "af": 1, "snap": 1, "off": 2}
    assert lp.job_steps({"tasks": [{"id": "a", "task": "x"}]}) == ([], {})
    assert lp.job_steps({"tasks": [{"id": str(i), "task": "x"} for i in range(17)]}) == ([], {})
    assert lp.node_label(JOB, "snap") == "Snap DAPI"
    assert lp.node_label(JOB, "af") == "Autofocus"


def test_a_job_run_on_the_panel():
    p, _ = presenter()
    steps = lp.job_steps(JOB)

    def ev(**e):
        lp.apply_aufgaben_event(p, e, job=JOB, steps=steps)

    ev(type="node", node="home")                       # nothing runs yet: ignored
    assert p.current() is None
    ev(type="state", state="running")
    d = p.desired()
    assert d["mode"] == "workflow" and d["title"] == "Well scan" and d["step"] == 0
    ev(type="node", node="snap", task="capture")
    d = p.desired()
    assert d["status"] == "Snap DAPI" and d["step"] == 1
    ev(type="task_progress", percentage=40, message="tile 4 of 10")
    assert p.desired()["progress"] == 40 and p.desired()["detail"] == "tile 4 of 10"
    ev(type="state", state="paused")
    assert p.desired()["level"] == "warn" and p.desired()["detail"] == "Paused"
    ev(type="state", state="running")
    assert p.desired()["level"] == "run" and p.desired()["status"] == "Snap DAPI"
    ev(type="question", text="Insert the plate")
    assert p.desired()["status"] == "Waiting for an answer"
    ev(type="state", state="failed", message="camera lost")
    d = p.desired()
    assert d["level"] == "error" and d["status"] == "Failed" and d["detail"] == "camera lost"
    assert not p.running("aufgaben")

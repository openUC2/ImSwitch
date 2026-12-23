"""What the LED panel display of a FRAME shows: the running experiment, Aufgaben job or SiLA
command, else the advert.

The panel is a 64 x 32 RGB LED panel on its own CAN node (firmware env
UC2_canopen_slave_ledpanel, protocol in uc2-esp32 DOCS/LED_PANEL_DISPLAY.md). It takes the
status OLED's ``/display_act`` with more keys; the CAN master forwards a command that names the
node, ``{"task": "/display_act", "node": 32, "display": {...}}``.

No ImSwitch imports: LedPanelController reports what runs (``PanelPresenter.update`` /
``end``), asks for the keys that changed since the last command (``changes``) and sends them.
The panel animates by itself; ImSwitch sends a command only when something changed.
"""
from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

MODES = ("off", "advert", "status", "workflow", "test")
LEVELS = ("info", "run", "ok", "warn", "error")
SCENES = ("logo", "cubes", "scope", "ticker")
# Who may fill the panel; the first one in this order that runs wins. "alarm" is the E-stop,
# "manual" a message sent over the API, "line" the status line of the OLED (sigDisplayStatus)
# when no experiment runs.
SOURCES = ("alarm", "manual", "sila", "aufgaben", "experiment", "line")

MAX_TITLE, MAX_LINE, MAX_STEP, MAX_STEPS = 31, 63, 15, 16
MAX_ADVERT_LINE, MAX_ADVERT_LINES, MAX_URL = 47, 4, 31
MAX_NAME = 31

_ASCII_FIXES = {"→": ">", "←": "<", "µ": "u", "μ": "u", "°": "deg", "–": "-", "—": "-",
                "×": "x", "…": "...", "ß": "ss", "ä": "ae", "ö": "oe", "ü": "ue",
                "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"}


def to_ascii(text: Any, maxlen: int) -> str:
    """The panel's fonts are ASCII: transliterate what we can, drop the rest, cut to maxlen."""
    text = "" if text is None else str(text)
    for src, dst in _ASCII_FIXES.items():
        text = text.replace(src, dst)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return "".join(c if c.isprintable() else " " for c in text).strip()[:maxlen]


def humanize(name: Any) -> str:
    """Task type or command name to words: "move_to_well" -> "Move to well",
    "ImageWells" -> "Image wells", "Imaging.ImageWells" -> "Image wells"."""
    text = str(name or "").rsplit(".", 1)[-1]
    if "_" not in text and "-" not in text and " " not in text:
        text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    words = text.replace("_", " ").replace("-", " ").strip()
    return words[:1].upper() + words[1:].lower() if words else ""


def advert_object(text=None, url=None, scenes=None) -> Dict[str, Any]:
    """The panel's ``advert`` object: up to 4 lines, the website, the scenes in their order."""
    a: Dict[str, Any] = {}
    if text is not None:
        lines = [text] if isinstance(text, str) else list(text)
        a["text"] = [to_ascii(t, MAX_ADVERT_LINE) for t in lines[:MAX_ADVERT_LINES]]
    if url is not None:
        a["url"] = to_ascii(url, MAX_URL)
    if scenes is not None:
        unknown = [s for s in scenes if s not in SCENES]
        if unknown:
            raise ValueError(f"unknown advert scenes {unknown}; known: {list(SCENES)}")
        a["scenes"] = list(scenes)
    return a


@dataclass
class LedPanelConfig:
    """The setup's ``ledPanel`` block (docs/LED_PANEL.md)."""

    enabled: bool = True
    node: Optional[int] = 32           # CAN node, through the master; None: the board is the panel
    autostart: bool = True             # follow what runs from the start; else the advert only
    brightness: int = 255
    idleS: int = 300                   # the panel's own fallback to the advert without news
    interleaveS: int = 0               # alternate status and advert, each this long; 0 off
    flip: bool = False
    lingerS: float = 30.0              # a finished run's result stays this long, then the advert
    minIntervalS: float = 0.5          # at most this often a command
    retryS: float = 30.0               # wait after the panel did not answer
    sources: Dict[str, bool] = field(default_factory=lambda: {s: True for s in SOURCES})
    advert: Optional[Dict[str, Any]] = None   # {text, url, scenes}; None keeps the panel's own
    # Under the logo, as on the status OLED's title line. None: the machine's name (the controller
    # looks it up), "": none
    name: Optional[str] = None

    @classmethod
    def from_setup(cls, block: Optional[Dict[str, Any]]) -> Optional["LedPanelConfig"]:
        """None when the setup has no ``ledPanel`` block. Unknown keys are ignored."""
        if block is None:
            return None
        if not isinstance(block, dict):
            raise ValueError("ledPanel must be an object")
        cfg, defaults = cls(), cls()
        for key, value in block.items():
            if key == "sources" and isinstance(value, dict):
                cfg.sources.update({k: bool(v) for k, v in value.items() if k in SOURCES})
            elif key == "advert":
                cfg.advert = advert_object(**value) if isinstance(value, dict) else None
            elif key == "node":
                cfg.node = None if value is None else int(value)
            elif key == "name":
                cfg.name = None if value is None else str(value)
            elif key in ("enabled", "autostart", "flip"):
                setattr(cfg, key, bool(value))
            elif hasattr(defaults, key) and key != "sources":
                setattr(cfg, key, type(getattr(defaults, key))(value))
        cfg.brightness = max(0, min(255, cfg.brightness))
        if cfg.node is not None and not 1 <= cfg.node <= 127:
            raise ValueError(f"ledPanel.node must be 1..127 or null, not {cfg.node}")
        return cfg

    def settings(self) -> Dict[str, Any]:
        """The panel settings ImSwitch sets once it reaches the panel (the panel keeps them)."""
        d = {"brightness": self.brightness, "idle": self.idleS, "interleave": self.interleaveS,
             "flip": 1 if self.flip else 0}
        if self.advert:
            d["advert"] = dict(self.advert)
        if self.name is not None:
            d["name"] = to_ascii(self.name, MAX_NAME)
        return d


@dataclass
class Activity:
    """What one source shows: the status screen, or the workflow screen when it has steps."""

    title: str = ""
    status: str = ""
    detail: str = ""
    progress: int = -1
    level: str = "run"
    steps: List[str] = field(default_factory=list)
    step: int = -1
    ended: Optional[float] = None      # clock time it ended; None while it runs
    updated: float = 0.0               # clock time of the last update

    def display(self) -> Dict[str, Any]:
        progress = self.progress
        progress = -1 if progress is None or progress < 0 else min(100, int(progress))
        d = {"mode": "workflow" if self.steps else "status",
             "title": to_ascii(self.title, MAX_TITLE), "status": to_ascii(self.status, MAX_LINE),
             "detail": to_ascii(self.detail, MAX_LINE), "progress": progress,
             "level": self.level if self.level in LEVELS else "info"}
        if self.steps:
            d["steps"] = [to_ascii(s, MAX_STEP) for s in self.steps[:MAX_STEPS]]
            d["step"] = self.step if 0 <= self.step < len(d["steps"]) else -1
        return d


class PanelPresenter:
    """Chooses what the panel shows and which keys changed since the last command.

    ``follow`` False: only "manual" messages are shown, else ``rest`` (the mode an API call set).
    """

    STALE = {"line": "idleS"}          # sources that end on their own after this config time

    def __init__(self, config: LedPanelConfig, clock: Callable[[], float] = time.monotonic):
        self.config = config
        self._clock = clock
        self.activities: Dict[str, Activity] = {}
        self.follow = bool(config.autostart)
        self.rest: Dict[str, Any] = {"mode": "advert"}
        self._sent: Dict[str, Any] = {}

    # -- sources ------------------------------------------------------------------------------
    def update(self, source: str, **fields) -> Activity:
        """Source ``source`` runs (again; an ended one starts afresh) and shows ``fields``."""
        if source not in SOURCES:
            raise ValueError(f"unknown source {source!r}")
        act = self.activities.get(source)
        if act is None or act.ended is not None:
            act = self.activities[source] = Activity()
        for key, value in fields.items():
            if key in ("ended", "updated") or not hasattr(act, key):
                raise ValueError(f"unknown field {key!r}")
            setattr(act, key, value)
        act.updated = self._clock()
        return act

    def end(self, source: str, level: str = "ok", **fields) -> None:
        """Source ``source`` stopped; its last screen stays ``lingerS`` with this level."""
        act = self.activities.get(source)
        if act is None or act.ended is not None:
            return
        for key, value in fields.items():
            if key in ("ended", "updated") or not hasattr(act, key):
                raise ValueError(f"unknown field {key!r}")
            setattr(act, key, value)
        act.level = level
        act.ended = act.updated = self._clock()

    def drop(self, source: str) -> None:
        """Forget ``source`` at once (the E-stop was released, a message removed)."""
        self.activities.pop(source, None)

    def running(self, source: str) -> bool:
        act = self.activities.get(source)
        return act is not None and act.ended is None

    def shown(self, source: str) -> bool:
        return self.config.sources.get(source, True) and (self.follow or source == "manual")

    # -- what to show -------------------------------------------------------------------------
    def current(self) -> Optional[Tuple[str, Activity]]:
        """The source that fills the panel: the first one running (SOURCES order), else the one
        that ended last while its result lingers. None: the resting screen."""
        now = self._clock()
        for source in SOURCES:
            act = self.activities.get(source)
            if act is not None and act.ended is None and self.shown(source):
                return source, act
        ended = [(act.ended, source, act) for source, act in self.activities.items()
                 if act.ended is not None and now - act.ended < self.config.lingerS
                 and self.shown(source)]
        if ended:
            _, source, act = max(ended, key=lambda e: e[0])
            return source, act
        return None

    def desired(self) -> Dict[str, Any]:
        cur = self.current()
        return dict(self.rest) if cur is None else cur[1].display()

    def changes(self) -> Dict[str, Any]:
        """Keys of the desired screen that differ from what was last sent ({} when none)."""
        return {k: v for k, v in self.desired().items() if self._sent.get(k, object()) != v}

    def mark_sent(self, display: Dict[str, Any]) -> None:
        self._sent.update(display)

    def forget_sent(self) -> None:
        """The panel may have restarted or missed a command: send everything again."""
        self._sent = {}

    def expire(self) -> None:
        """End stale sources and drop activities whose result no longer lingers."""
        now = self._clock()
        for source, attr in self.STALE.items():
            act = self.activities.get(source)
            if act is not None and act.ended is None \
                    and now - act.updated >= getattr(self.config, attr):
                self.drop(source)
        for source in [s for s, a in self.activities.items()
                       if a.ended is not None and now - a.ended >= self.config.lingerS]:
            del self.activities[source]


# -- Aufgaben jobs --------------------------------------------------------------------------
def _get(obj: Any, key: str, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _node_ids(node: Any) -> Iterable[str]:
    yield _get(node, "id")
    for branch in ("body", "orelse", "idle"):
        for child in _get(node, branch) or []:
            yield from _node_ids(child)


def job_steps(job: Any) -> Tuple[List[str], Dict[str, int]]:
    """Workflow steps of an Aufgaben job: its top-level steps (label, else the task type) when
    there are 2 to 16 of them, and for every node id the index of its top-level step.
    ([], {}) when the job does not fit the workflow screen."""
    tasks = list(_get(job, "tasks") or [])
    if not 2 <= len(tasks) <= MAX_STEPS:
        return [], {}
    steps, index = [], {}
    for i, node in enumerate(tasks):
        steps.append(to_ascii(_get(node, "label") or humanize(_get(node, "task")), MAX_STEP))
        for nid in _node_ids(node):
            index[nid] = i
    return steps, index


def node_label(job: Any, node_id: str) -> Optional[str]:
    """Label (else the humanized task) of node ``node_id`` anywhere in the job."""
    def walk(nodes):
        for node in nodes or []:
            if _get(node, "id") == node_id:
                return _get(node, "label") or humanize(_get(node, "task"))
            for branch in ("body", "orelse", "idle"):
                found = walk(_get(node, branch))
                if found:
                    return found
        return None
    return walk(_get(job, "tasks"))


AUFGABEN_END = {"finished": ("ok", "Finished"), "failed": ("error", "Failed"),
                "aborted": ("warn", "Stopped")}


def _aufgaben_state(presenter: PanelPresenter, event: Dict[str, Any], job: Any,
                    step_names: List[str]) -> None:
    state = event.get("state")
    running = presenter.running("aufgaben")
    if state == "running":
        if running:                              # resumed: the step name is still there
            presenter.update("aufgaben", level="run", detail="")
        else:
            presenter.update("aufgaben", title=_get(job, "name") or "Job", status="Starting",
                             detail="", progress=-1, level="run", steps=list(step_names),
                             step=0 if step_names else -1)
    elif state == "paused" and running:
        presenter.update("aufgaben", level="warn", detail="Paused")
    elif state in AUFGABEN_END:
        level, text = AUFGABEN_END[state]
        presenter.end("aufgaben", level=level, status=text, progress=-1,
                      detail="" if state == "finished" else (event.get("message") or ""))


def apply_aufgaben_event(presenter: PanelPresenter, event: Dict[str, Any], job: Any = None,
                         steps: Optional[Tuple[List[str], Dict[str, int]]] = None) -> None:
    """One sigAufgabenEvent onto the panel. ``job``: the running job document (name, tasks);
    ``steps``: job_steps(job), computed once per run."""
    kind = event.get("type")
    step_names, index = steps if steps is not None else ([], {})
    if kind == "state":
        _aufgaben_state(presenter, event, job, step_names)
    elif not presenter.running("aufgaben"):
        return
    elif kind == "node":
        node_id = event.get("node")
        label = node_label(job, node_id) if job is not None else None
        fields = {"status": label or humanize(event.get("task")), "progress": -1, "detail": "",
                  "level": "run"}
        if node_id in index:
            fields["step"] = index[node_id]
        presenter.update("aufgaben", **fields)
    elif kind == "task_progress":
        fields = {"progress": int(event.get("percentage") or 0)}
        if event.get("message"):
            fields["detail"] = event["message"]
        presenter.update("aufgaben", **fields)
    elif kind == "question":
        presenter.update("aufgaben", level="warn", status="Waiting for an answer",
                         detail=event.get("text") or "")

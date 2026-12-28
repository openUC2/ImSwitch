"""LED panel display of a FRAME: a 64 x 32 RGB LED panel on CAN node 32 (firmware env
UC2_canopen_slave_ledpanel; uc2-esp32 DOCS/LED_PANEL_DISPLAY.md; docs/LED_PANEL.md).

Loaded when the setup has a ``ledPanel`` block. With ``autostart`` (the default) it follows
what the microscope does without being asked:

* the experiment: its name, the step the ExperimentController announces on ``sigDisplayStatus``
  (the OLED's line) with the progress, pause, the result;
* Aufgaben jobs: name, the top-level steps as a workflow, the running step, progress,
  questions, the result;
* SiLA: the command that holds the microscope, a plate hand-over, "recovery required";
* the E-stop, above everything else;
* other text on the OLED's status line (e.g. a flat-field reference) while nothing else runs.

Nothing running: the advert (logo, website, running text, animations), which the panel draws
by itself. ImSwitch sends a command only when something changed, at most twice a second,
everything again once a minute, and waits half a minute after the panel did not answer.
"""
import threading
import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from imswitch.imcommon.framework import Signal
from imswitch.imcommon.model import APIExport, initLogger
from imswitch.imcontrol.controller.basecontrollers import ImConWidgetController
from imswitch.imcontrol.model import ledpanel as lp
from .uc2config.display_api import resolve_device_name

POLL_S = 1.0          # experiment and SiLA state are read this often
REFRESH_S = 60.0      # everything is sent again this often (a panel that restarted catches up)
CONTENT_KEYS = ("mode", "title", "status", "detail", "progress", "level", "steps", "step")


class LedPanelAdvert(BaseModel):
    """Advert content: up to 4 text lines (47 characters each), the website (31), the scenes."""
    text: Optional[List[str]] = None
    url: Optional[str] = None
    scenes: Optional[List[str]] = Field(None, description=f"in order, of {list(lp.SCENES)}")


class LedPanelController(ImConWidgetController):
    """Shows the running experiment, job or SiLA command on the LED panel, else the advert."""

    sigLedPanelStatus = Signal(dict)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._logger = initLogger(self)
        self._config: Optional[lp.LedPanelConfig] = None
        try:
            self._config = lp.LedPanelConfig.from_setup(getattr(self._setupInfo, "ledPanel", None))
        except (TypeError, ValueError) as e:
            self._logger.error(f"ledPanel block of the setup ignored: {e}")
        cfg = self._config or lp.LedPanelConfig(enabled=False, autostart=False)
        if cfg.name is None:    # the machine's name, as the status OLED shows it
            cfg.name = resolve_device_name()
        self._presenter = lp.PanelPresenter(cfg)
        self._lock = threading.RLock()     # state; taken inside _ioLock, never around it
        self._ioLock = threading.Lock()    # one command to the board at a time
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._settingsSent = False
        self._lastSend = 0.0
        self._lastFull = 0.0
        self._retryAt = 0.0
        self._lastError: Optional[str] = None
        self._connected: Optional[bool] = None
        self._manualUntil: Optional[float] = None
        self._aufgaben = None
        self._job = None
        self._jobSteps = ([], {})
        self._experimentRunning = False

        self._commChannel.sigDisplayStatus.connect(self._onDisplayStatus)
        finished = getattr(self._commChannel, "sigExperimentFinished", None)
        if finished is not None:
            finished.connect(self._onExperimentFinished)

        self._thread = None
        if cfg.enabled:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="LedPanel")
            self._thread.start()

    def closeEvent(self):
        self._stop.set()
        self._wake.set()

    # -- sources --------------------------------------------------------------------------------
    def _experiment(self):
        return self._master.getController("Experiment")

    def _experimentState(self) -> Optional[str]:
        """running, paused, stopping, idle; None without an ExperimentController."""
        ctrl = self._experiment()
        if ctrl is None:
            return None
        if getattr(ctrl, "_experiment_starting", False):
            return "running"
        try:
            return (ctrl.getExperimentStatus() or {}).get("status") or "idle"
        except Exception:
            return None

    def _experimentName(self) -> str:
        ctrl = self._experiment()
        context = getattr(getattr(ctrl, "workflow_manager", None), "current_context", None)
        try:
            name = context.get_metadata("experimentName") if context is not None else None
        except Exception:
            name = None
        return str(name) if name else "Experiment"

    def _startExperiment(self):
        """Within _lock: the experiment activity, if it does not run yet."""
        if not self._presenter.running("experiment"):
            self._presenter.update("experiment", title=self._experimentName(), status="Starting",
                                   detail="", progress=-1, level="run")
        self._presenter.drop("line")
        self._experimentRunning = True

    def _onDisplayStatus(self, text: str, progress: int = -1):
        """sigDisplayStatus: "Experiment running" / "Experiment error" and the experiment's
        steps; "E-STOP" / "" from the board's emergency stop; "" when a line is cleared; any
        other text of the OLED's status line."""
        text = "" if text is None else str(text)
        with self._lock:
            p = self._presenter
            if text == "E-STOP":
                p.update("alarm", title="E-STOP", status="Emergency stop", level="error",
                         detail="Release it, then home the stage", progress=-1)
            elif text == "":
                p.drop("alarm")
                p.drop("line")
            elif text == "Experiment running":
                self._startExperiment()
            elif text == "Experiment error":
                if not p.running("experiment"):
                    self._startExperiment()
                p.end("experiment", level="error", status="Error", progress=-1)
                self._experimentRunning = False
            elif self._experimentRunning or getattr(self._experiment(), "_experiment_starting",
                                                    False):
                # (no status call here: this runs in the experiment's thread, maybe under its locks)
                self._startExperiment()
                fields = {"status": text, "level": "run"}
                if progress is not None and progress >= 0:
                    fields["progress"] = int(progress)
                p.update("experiment", **fields)
            else:
                p.update("line", title="Status", status=text, detail="", level="info",
                         progress=int(progress) if progress is not None and progress >= 0 else -1)
        self._wake.set()

    def _onExperimentFinished(self, info: Dict[str, Any]):
        with self._lock:
            if self._presenter.running("experiment"):
                name = (info or {}).get("name")
                fields = {"status": "Finished", "progress": 100, "detail": ""}
                if name:
                    fields["title"] = str(name)
                self._presenter.end("experiment", level="ok", **fields)
            self._experimentRunning = False
        self._wake.set()

    def _pollExperiment(self):
        state = self._experimentState()
        with self._lock:
            p = self._presenter
            if state in ("running", "paused", "stopping"):
                self._startExperiment()
                act = p.activities["experiment"]
                if act.title == "Experiment":       # the name is known once the workflow starts
                    name = self._experimentName()
                    if name != "Experiment":
                        p.update("experiment", title=name)
                detail = {"paused": "Paused", "stopping": "Stopping"}.get(state, "")
                if act.detail in ("Paused", "Stopping", "") and act.detail != detail:
                    p.update("experiment", detail=detail,
                             level="warn" if state == "paused" else "run")
            elif self._experimentRunning:
                if p.running("experiment"):
                    p.end("experiment", level="ok", status="Finished", progress=100, detail="")
                self._experimentRunning = False

    def _onAufgabenEvent(self, event: Dict[str, Any]):
        with self._lock:
            if event.get("type") == "state" and event.get("state") == "running" \
                    and not self._presenter.running("aufgaben"):
                run = getattr(self._aufgaben, "_run", None)
                self._job = getattr(run, "job", None)
                self._jobSteps = lp.job_steps(self._job) if self._job is not None else ([], {})
            lp.apply_aufgaben_event(self._presenter, event, job=self._job, steps=self._jobSteps)
        self._wake.set()

    def _connectAufgaben(self):
        if self._aufgaben is not None:
            return
        ctrl = self._master.getController("Aufgaben")
        signal = getattr(ctrl, "sigAufgabenEvent", None)
        if signal is not None:
            signal.connect(self._onAufgabenEvent)
            self._aufgaben = ctrl

    def _pollSila(self):
        ctx = getattr(self._master.getController("SiLa2"), "_ctx", None)
        if ctx is None:
            return
        try:
            holder = ctx.motion.holder()
            handover = getattr(ctx, "handover", None)
            recovery = getattr(handover, "state", None) == "recovery required"
            handoverOpen = bool(getattr(handover, "open", False))
        except Exception:
            return
        with self._lock:
            p = self._presenter
            if recovery:
                p.update("sila", title="Lab automation", status="Recovery required",
                         level="error", detail="Home the stage", progress=-1)
            elif handoverOpen:
                p.update("sila", title="Lab automation", status="Plate hand-over",
                         level="warn", detail="", progress=-1)
            elif holder:
                p.update("sila", title="Lab automation", status=lp.humanize(holder),
                         level="run", detail="", progress=-1)
            elif p.running("sila"):
                p.end("sila", level="ok", status="Done")

    # -- the loop -------------------------------------------------------------------------------
    def _loop(self):
        nextPoll = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            if now >= nextPoll:
                nextPoll = now + POLL_S
                for poll in (self._connectAufgaben, self._pollExperiment, self._pollSila):
                    try:
                        poll()
                    except Exception as e:
                        self._logger.debug(f"LED panel: {poll.__name__} failed: {e}")
            try:
                self._flush()
            except Exception as e:
                self._logger.debug(f"LED panel: update failed: {e}")
            self._wake.wait(timeout=0.25)
            self._wake.clear()

    def _flush(self, force: bool = False) -> bool:
        """Send what changed. False when a command failed."""
        with self._ioLock:
            now = time.monotonic()
            with self._lock:
                if self._manualUntil is not None and now >= self._manualUntil:
                    self._presenter.drop("manual")
                    self._manualUntil = None
                self._presenter.expire()
                if not force and (now < self._retryAt
                                  or now - self._lastSend < self._presenter.config.minIntervalS):
                    return True
                full = not self._settingsSent or now - self._lastFull >= REFRESH_S
                if full:
                    self._presenter.forget_sent()
                changes = self._presenter.changes()
                settings = None if self._settingsSent else self._presenter.config.settings()
            if settings is not None:
                if not self._send(settings):
                    return False
                with self._lock:
                    self._settingsSent = True
            if changes:
                if not self._send(changes):
                    return False
                with self._lock:
                    self._presenter.mark_sent(changes)
            if full:
                with self._lock:
                    self._lastFull = now
            return True

    def _esp(self):
        return getattr(getattr(self._master, "UC2ConfigManager", None), "ESP32", None)

    def _request(self, task: str, display: Optional[Dict[str, Any]] = None) -> Optional[dict]:
        """One /display_act or /display_get to the panel (caller holds _ioLock): the reply, or
        None (the reason in lastError)."""
        esp = self._esp()
        if esp is None:
            self._noteFailure("no UC2 board in this setup", retryS=300.0)
            return None
        payload: Dict[str, Any] = {"task": task}
        if display is not None:
            payload["display"] = display
        if self._presenter.config.node is not None:
            payload["node"] = int(self._presenter.config.node)
        key = "display" if task == "/display_get" else "success"

        def isReply(frame):
            return isinstance(frame, dict) and (key in frame or "error" in frame)
        try:
            try:
                r = esp.post_json(task, payload, getReturn=True, timeout=3, accept=isReply)
            except TypeError:                   # UC2-REST before 2026-11: no accept
                r = esp.post_json(task, payload, getReturn=True, timeout=3)
        except Exception as e:
            self._noteFailure(f"{task}: {e}")
            return None
        reply = next((f for f in (r if isinstance(r, list) else [r]) if isReply(f)), None)
        if reply is None:
            self._noteFailure(f"no answer to {task}")
            return None
        if "error" in reply:
            abort = reply.get("abort")
            self._noteFailure(str(reply.get("error"))
                              + (f" (abort 0x{int(abort):08X})" if abort is not None else ""))
            return None
        return reply

    def _send(self, display: Dict[str, Any]) -> bool:
        reply = self._request("/display_act", display)
        if reply is None:
            return False
        if reply.get("success") not in (1, True):
            self._noteFailure(f"refused: {reply}")
            return False
        with self._lock:
            self._lastSend = time.monotonic()
            self._connected = True
            self._lastError = None
        self.sigLedPanelStatus.emit(self._status())
        return True

    def _noteFailure(self, message: str, retryS: Optional[float] = None):
        with self._lock:
            if message != self._lastError:
                self._logger.warning(f"LED panel: {message}")
            self._lastError = message
            self._connected = False
            self._settingsSent = False
            self._presenter.forget_sent()
            self._retryAt = time.monotonic() + (retryS or self._presenter.config.retryS)

    def _status(self) -> Dict[str, Any]:
        with self._lock:
            cur = self._presenter.current()
            return {"configured": self._config is not None,
                    "enabled": bool(self._config and self._config.enabled),
                    "auto": self._presenter.follow,
                    "node": self._presenter.config.node,
                    "brightness": self._presenter.config.brightness,
                    "advert": self._presenter.config.advert,
                    "name": self._presenter.config.name,
                    "connected": self._connected,
                    "lastError": self._lastError,
                    "source": cur[0] if cur else None,
                    "display": self._presenter.desired(),
                    "messageLeftS": None if self._manualUntil is None
                    else round(max(0.0, self._manualUntil - time.monotonic()), 1)}

    def _require(self):
        if self._config is None or not self._config.enabled:
            raise ValueError("The setup has no enabled ledPanel block")

    def _result(self, ok: bool) -> Dict[str, Any]:
        return {"success": ok, **self._status()}

    def _now(self) -> Dict[str, Any]:
        """Send what changed now, also while waiting after a failure (API calls)."""
        with self._lock:
            self._retryAt = 0.0
        return self._result(self._flush(force=True))

    def _direct(self, display: Dict[str, Any]) -> Dict[str, Any]:
        """Send ``display`` as it is, now."""
        with self._ioLock:
            ok = self._send(display)
        if ok:
            with self._lock:
                self._presenter.mark_sent({k: v for k, v in display.items() if k in CONTENT_KEYS})
                if not self._presenter.follow and "mode" in display:
                    self._presenter.rest = {"mode": display["mode"]}
        return self._result(ok)

    # -- HTTP -----------------------------------------------------------------------------------
    @APIExport(runOnUIThread=False)
    def getLedPanelStatus(self) -> Dict[str, Any]:
        """What ImSwitch shows on the LED panel: configured, enabled, auto (follows what runs),
        node (CAN node, null: the board on the USB port is the panel), brightness and advert (as
        in the setup; advert null: the panel's own), connected (the last command was answered;
        null before the first), lastError, source (alarm, manual, sila,
        aufgaben, experiment, line; null: the advert or the mode set over the API), display (the
        object ImSwitch wants on the panel), messageLeftS. Sends nothing."""
        return self._status()

    @APIExport(runOnUIThread=False)
    def getLedPanelState(self) -> Dict[str, Any]:
        """The panel's own state, read from the panel (/display_get; through the master the
        fields of its state word: present, mode, brightness, limited, idleFallback,
        lastRejected, updates). {} when it does not answer."""
        self._require()
        with self._ioLock:
            reply = self._request("/display_get")
        state = (reply or {}).get("display")
        return state if isinstance(state, dict) else {}

    @APIExport(runOnUIThread=False)
    def setLedPanelAuto(self, enabled: bool = True) -> Dict[str, Any]:
        """True: show what runs (experiment, job, SiLA, E-stop), else the advert. False: the
        advert, and only API calls change the panel. Not saved: the setup's autostart decides
        after a restart."""
        self._require()
        with self._lock:
            self._presenter.follow = bool(enabled)
            self._presenter.rest = {"mode": "advert"}
        return self._now()

    @APIExport(runOnUIThread=False)
    def setLedPanelMode(self, mode: str = "auto") -> Dict[str, Any]:
        """"auto": show what runs (setLedPanelAuto(True)). "advert", "status", "workflow",
        "test" (colour fields and the current estimate, about 10 s, again and again) or "off"
        (dark): that mode, and stop following what runs. Messages still show."""
        self._require()
        if mode == "auto":
            return self.setLedPanelAuto(True)
        if mode not in lp.MODES:
            raise ValueError(f"mode must be 'auto' or one of {list(lp.MODES)}")
        with self._lock:
            self._presenter.follow = False
            self._presenter.rest = {"mode": mode}
        return self._now()

    @APIExport(runOnUIThread=False)
    def showLedPanelMessage(self, status: str, title: str = "", detail: str = "",
                            level: str = "info", progress: int = -1,
                            holdS: float = 0.0) -> Dict[str, Any]:
        """Show a message above everything but the E-stop: title (31 characters), status (63,
        scrolls when long), detail (63), level info | run | ok | warn | error, progress 0-100
        (-1: no bar). For holdS seconds, or with 0 until clearLedPanelMessage."""
        self._require()
        if level not in lp.LEVELS:
            raise ValueError(f"level must be one of {list(lp.LEVELS)}")
        with self._lock:
            self._presenter.update("manual", title=title, status=status, detail=detail,
                                   level=level, progress=int(progress), steps=[], step=-1)
            self._manualUntil = time.monotonic() + holdS if holdS and holdS > 0 else None
        return self._now()

    @APIExport(runOnUIThread=False)
    def clearLedPanelMessage(self) -> Dict[str, Any]:
        """Remove the message of showLedPanelMessage."""
        self._require()
        with self._lock:
            self._presenter.drop("manual")
            self._manualUntil = None
        return self._now()

    @APIExport(runOnUIThread=False)
    def setLedPanelBrightness(self, brightness: int = 255) -> Dict[str, Any]:
        """Brightness 0-255, kept on the panel and in the setup. Every frame stays within the
        panel's current limit anyway (3 A at full brightness)."""
        self._require()
        brightness = max(0, min(255, int(brightness)))
        self._presenter.config.brightness = brightness
        self._saveSetup({"brightness": brightness})
        return self._direct({"brightness": brightness})

    @APIExport(requestType="POST")
    def setLedPanelAdvert(self, advert: LedPanelAdvert) -> Dict[str, Any]:
        """Advert content: text (up to 4 lines of 47 characters, shown as running text), url
        (31), scenes (logo, cubes, scope, ticker in the order given). Kept on the panel and in
        the setup; keys left out stay as they are."""
        self._require()
        content = lp.advert_object(text=advert.text, url=advert.url, scenes=advert.scenes)
        if not content:
            raise ValueError("give text, url or scenes")
        cfg = self._presenter.config
        cfg.advert = {**(cfg.advert or {}), **content}
        self._saveSetup({"advert": cfg.advert})
        return self._direct({"advert": content})

    @APIExport(requestType="POST")
    def sendLedPanelCommand(self, display: Dict[str, Any]) -> Dict[str, Any]:
        """Send a display object as it is (keys in uc2-esp32 DOCS/LED_PANEL_DISPLAY.md), at most
        1000 bytes as JSON. While ImSwitch follows what runs, its next change replaces it:
        call setLedPanelAuto(false) first."""
        self._require()
        if not isinstance(display, dict) or not display:
            raise ValueError("display must be a non-empty object")
        return self._direct(display)

    def _saveSetup(self, values: Dict[str, Any]):
        self._setupInfo.ledPanel = {**(getattr(self._setupInfo, "ledPanel", None) or {}), **values}
        try:
            import imswitch.imcontrol.model.configfiletools as configfiletools
            options, _ = configfiletools.loadOptions()
            configfiletools.saveSetupInfo(options, self._setupInfo)
        except Exception as e:
            self._logger.warning(f"LED panel setting not saved to the setup file: {e}")

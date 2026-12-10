"""The plate hand-over state, persisted in ``<config>/sila2_handover.json`` (DP17).

States (wire values of HandoverController.HandoverState): idle, preparing for input, ready
for input, preparing for output, ready for output, recovery required. While a hand-over is
open (anything but idle) motion and light are refused from SiLA, HTTP and the UI. A restart
during an open hand-over comes back as "recovery required": nobody knows whether the robot
finished. ``Home`` ends recovery.
"""
import json
import os
import threading
import time
from typing import Optional

IDLE = "idle"
PREP_IN, READY_IN = "preparing for input", "ready for input"
PREP_OUT, READY_OUT = "preparing for output", "ready for output"
RECOVERY = "recovery required"
STATES = (IDLE, PREP_IN, READY_IN, PREP_OUT, READY_OUT, RECOVERY)


class HandoverState:
    def __init__(self, path: Optional[str]):
        self._path = path
        self._mutex = threading.Lock()
        self.state = IDLE
        self.labware = None        # {LabwareType, LabwareUniqueId, LoadName, DeliveredAt}
        self.pending = None        # labware announced by PrepareForInput
        self.last_error = None     # {Step, Reason, Message, OccurredAt}
        self._load()

    def _load(self) -> None:
        if not self._path or not os.path.exists(self._path):
            return
        try:
            with open(self._path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            self.state = RECOVERY
            return
        self.labware = data.get("labware")
        state = data.get("state", IDLE)
        # an open hand-over at start: the robot may or may not have finished
        self.state = state if state in (IDLE, RECOVERY) else RECOVERY

    def _save(self) -> None:
        if not self._path:
            return
        tmp = self._path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"state": self.state, "labware": self.labware}, f)
            os.replace(tmp, self._path)
        except OSError:
            pass

    @property
    def open(self) -> bool:
        return self.state != IDLE

    def set(self, state: str, labware="keep", pending="keep") -> None:
        with self._mutex:
            self.state = state
            if labware != "keep":
                self.labware = labware
            if pending != "keep":
                self.pending = pending
            self._save()

    def compare_and_set(self, expected: str, state: str, labware) -> bool:
        with self._mutex:
            if self.state != expected:
                return False
            self.state, self.labware, self.pending = state, labware, None
            self._save()
            return True

    def fail(self, step: str, reason: str, message: str) -> None:
        self.last_error = {"Step": step, "Reason": reason, "Message": message[:1024],
                           "OccurredAt": time.time()}

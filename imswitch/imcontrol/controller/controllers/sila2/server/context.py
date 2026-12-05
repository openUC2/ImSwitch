"""State the features share: the microscope io, the motion reservation, lock, hand-over,
runs, constraint revision, the last error and the "stopping" state."""
import logging
import os
import threading
import time
import uuid
from typing import List, Optional

from ..io import activity
from ..io.devices import CameraIO, LightIO
from ..io.handover_state import HandoverState
from ..io.motion import MotionReservation
from ..io.plates import PlatesIO
from ..io.stage import ObjectiveIO, StageIO
from .lock import LockState


class Microscope:
    """The io facade the features call (one object, several parts)."""

    def __init__(self, master, policy, logger):
        self.master = master
        self.stage = StageIO(master, policy, logger)
        self.objective = ObjectiveIO(master, self.stage)
        self.camera = CameraIO(master, logger)
        self.light = LightIO(master, policy, logger)

    def stop_axes(self) -> bool:
        return self.stage.stop_axes()

    def all_light_off(self) -> list:
        return self.light.all_off()


class ServerContext:
    def __init__(self, master, policy, setup_info=None, config_dir: Optional[str] = None,
                 data_dir: Optional[str] = None, logger=None):
        self.master = master
        self.policy = policy
        self.setup_info = setup_info
        self.logger = logger or logging.getLogger("sila2")
        self.micro = Microscope(master, policy, self.logger)
        self.plates = PlatesIO(master, self.micro.stage, setup_info)
        self.lock = LockState()
        self.handover = HandoverState(os.path.join(config_dir, "sila2_handover.json")
                                      if config_dir else None)
        self.motion = MotionReservation(busy_check=self._busy_reasons)
        self.session_id = str(uuid.uuid4())
        self.constraint_revision = 0
        self.stopping = 0            # > 0 while a cancel/stop cleanup runs
        self.restarting = False
        self.last_error = None       # {Command, Error, Message, OccurredAt}
        self.pollers = []
        self.registry = None
        self.startup = None
        self.data_dir = data_dir
        self.config_dir = config_dir
        self.runs = None             # io.runs.RunIndex, set by the server
        self.engine = None           # io.acquisition.Engine
        self.on_lock_changed = lambda: None
        self.labware_on_stage_uid = lambda: ""
        self._mutex = threading.Lock()

    # -- busy and readiness ---------------------------------------------------------------------
    def _busy_reasons(self) -> List[str]:
        return [r["Message"] for r in activity.busy_codes(self.master)]

    def handover_open(self) -> bool:
        return self.handover.open

    def handover_message(self) -> str:
        if self.handover.state == "recovery required":
            return "The hand-over needs recovery: call ResetHandover, then Home."
        return (f"A labware hand-over is open ({self.handover.state}): complete it with "
                "LabwareDelivered or LabwareRemoved.")

    def busy_reasons(self) -> list:
        extra = []
        holder = self.motion.holder()
        if holder:
            extra.append(("sila motion", f"the SiLA command {holder} runs"))
        if self.handover.open:
            extra.append(("handover", f"a labware hand-over is open ({self.handover.state})"))
        if self.micro.stage.homing:
            extra.append(("homing", "the stage homes"))
        if self.lock.locked:
            extra.append(("workcell lock", "a workcell holds the SiLA lock"))
        if self.restarting:
            extra.append(("server restart", "the SiLA server restarts"))
        return activity.busy_codes(self.master, extra)

    def readiness_issues(self) -> list:
        p, stage, out = self.policy, self.micro.stage, []
        if not stage.has_stage():
            return [{"Code": "other", "Message": "This setup has no stage."}]
        if p.require_homing and not stage.is_homed():
            out.append({"Code": "not homed", "Message": "Home the stage (StageController.Home)."})
        if p.require_travel_limits and len(stage.travel_limits()) < 3:
            missing = sorted(set("XYZ") - set(stage.travel_limits()))
            out.append({"Code": "travel limits not set",
                        "Message": f"No enabled travel limits for {', '.join(missing)}."})
        out += self._guard_issues()
        for name in self.micro.camera.names():
            state = self.micro.camera.health(name)
            if state != "ready":
                out.append({"Code": "camera not ready", "Message": f"Camera {name}: {state}."})
        if p.require_collision_protection and not activity.collision_armed(self.master):
            out.append({"Code": "collision protection not armed",
                        "Message": "Arm the collision sensor."})
        if not stage.loading_position_taught():
            out.append({"Code": "loading position not taught",
                        "Message": "Teach it with TeachingService.TeachLoadingPosition."})
        if self.runs is not None and self.runs.free_bytes() < 1024 ** 3:
            out.append({"Code": "storage low", "Message": "Less than 1 GiB free for images."})
        return out

    def _guard_issues(self) -> list:
        p = self.policy
        if p.virtual_stage:
            return []
        out = []
        if not p.direction_measured:
            out.append({"Code": "focus guard not set",
                        "Message": "The Z direction toward the sample was not measured: run the "
                                   "FRAME calibration (or set sila2.zTowardSample)."})
        if p.focus_ceiling_z is None:
            out.append({"Code": "focus guard not set",
                        "Message": "No focus ceiling: run the FRAME calibration (or set "
                                   "sila2.focusCeilingZ)."})
        return out

    def state(self) -> str:
        if self.restarting:
            return "restarting"
        if self.stopping > 0:
            return "stopping"
        if self.handover.state == "recovery required":
            return "recovery required"
        if self.handover.open:
            return "handover in progress"
        if self.motion.holder() or self.busy_reasons():
            return "busy"
        if self.readiness_issues():
            return "not ready"
        return "ready"

    def record_error(self, command, error) -> None:
        identifier = getattr(error, "identifier", None) or type(error).__name__
        self.last_error = {"Command": str(getattr(command, "fully_qualified_identifier",
                                                  command))[:512],
                           "Error": str(identifier)[:256], "Message": str(error)[:2048],
                           "OccurredAt": time.time()}

    def stop_pollers(self) -> None:
        for p in self.pollers:
            p.stop()

"""Stage and objective turret, device frame.

Moves block until the stage stands still. A Stop (``stop_axes``) sets ``stop_event``; a move
that returns while it is set raises ``Stopped``. Z moves away from the sample first whenever
XY travels far (hand-over, homing, objective change, RetractFocus), so the objective never
sweeps across a plate rim (review M3).
"""
import threading
import time
from typing import Dict, List, Optional, Tuple

from . import frames
from .errors import (HomingFailed, LimitReached, MotionFailed, NotAvailable, ObjectiveFailed,
                     Stopped)

AXES = ("X", "Y", "Z")
# why the board of an ESP32 stage did not start or not finish a move, that is not a limit
BOARD = ("busy", "unreachable", "estop", "bad_request", "replaced", "error")


class StageIO:
    def __init__(self, master, policy, logger=None):
        self._master = master
        self.policy = policy
        self._logger = logger
        self.stop_event = threading.Event()
        self.moving = 0
        self.homed = set()          # axes homed since ImSwitch started (from Home's result)
        self.homing = False
        self.homing_failed = False

    # -- reading -------------------------------------------------------------------------------
    @property
    def manager(self):
        manager = getattr(self._master, "positionersManager", None)
        names = manager.getAllDeviceNames() if manager is not None else []
        if not names:
            raise NotAvailable("This setup has no stage.")
        return manager[names[0]]

    def has_stage(self) -> bool:
        try:
            self.manager
            return True
        except NotAvailable:
            return False

    def offset(self) -> Dict[str, float]:
        offsets = getattr(self.manager, "stageOffsetPositions", {}) or {}
        return {ax: float(offsets.get(ax, 0.0) or 0.0) for ax in AXES + ("A",)}

    def user_position(self) -> Dict[str, float]:
        pos = self.manager.getPosition() or {}
        return {ax: float(pos.get(ax, 0.0) or 0.0) for ax in AXES + ("A",) if ax in pos or
                ax in AXES}

    def position(self) -> Dict[str, float]:
        """X, Y, Z in the device frame."""
        user = self.user_position()
        return frames.user_to_device({ax: user.get(ax, 0.0) for ax in AXES}, self.offset())

    def turret(self) -> Optional[float]:
        """The A axis (objective turret), device frame; None without one."""
        user = self.user_position()
        if "A" not in user:
            return None
        return user["A"] + self.offset().get("A", 0.0)

    def travel_limits(self) -> Dict[str, Tuple[float, float]]:
        """Enabled travel limits, device frame."""
        m = self.manager
        enabled = getattr(m, "limitEnabled", {}) or {}
        out = {}
        for ax in AXES:
            if enabled.get(ax):
                lo, hi = float(m.minPos[ax]), float(m.maxPos[ax])
                if abs(lo) != float("inf") and abs(hi) != float("inf"):
                    out[ax] = (lo, hi)
        return out

    def bounds(self, axis: str) -> Optional[Tuple[float, float]]:
        """Travel limits of an axis, else sila2.fallbackTravel (virtual stage only)."""
        limits = self.travel_limits()
        if axis in limits:
            return limits[axis]
        if self.policy.virtual_stage and axis in self.policy.fallback_travel:
            return tuple(self.policy.fallback_travel[axis])
        return None

    def z_limit(self) -> Optional[float]:
        """The Z that no move may pass towards the sample here and now: ImSwitch works it out from
        the foci and working distances of the objectives. None: there is none."""
        bound = self.manager.zLimit()
        return None if bound is None else bound.z

    def z_target_bounds(self) -> Optional[Tuple[float, float]]:
        """Z bounds with the sample-side end at the Z limit when that is tighter."""
        b, limit = self.bounds("Z"), self.z_limit()
        if limit is None:
            return b
        lo, hi = b if b is not None else (-frames.WIDE, frames.WIDE)
        if self.policy.toward_sign > 0:
            return (lo, min(hi, limit))
        return (max(lo, limit), hi)

    def safe_z(self) -> float:
        """Retract position: where ImSwitch takes the objectives back to, else the away-side end."""
        back = self.manager.retractZ()
        if back is not None:
            return float(back.z)
        b = self.bounds("Z")
        if b is None and self.policy.virtual_stage:
            return self.position()["Z"]   # a simulated stage: retracting is a no-op
        if b is None:
            raise NotAvailable("No safe Z: store the focus of the objectives or set the Z travel limits.")
        return b[0] if self.policy.toward_sign > 0 else b[1]

    def is_homed(self) -> bool:
        return {"X", "Y"} <= self.homed or self._controller_homed()

    def _controller_homed(self) -> bool:
        positioner = self._master.getController("Positioner")
        try:
            return bool(positioner.getHomingStatus().get("hasHomedSinceStartup"))
        except Exception:
            return False

    def loading_position(self) -> Optional[Dict[str, float]]:
        """The taught loading position, device frame; None when there is none."""
        try:
            stored = getattr(self.manager, "sampleLoadingPositions", None)
        except NotAvailable:
            return None
        if not stored:
            return None
        return {ax: float(stored.get(ax, 0.0) or 0.0) for ax in AXES}

    def loading_position_taught(self) -> bool:
        pos = self.loading_position()
        props = self._stage_properties()
        return pos is not None and (any(f"sampleLoadingPosition{a}" in props for a in AXES)
                                    or any(abs(v) > 0 for v in pos.values()))

    def _stage_properties(self) -> dict:
        info = getattr(self.manager, "_positionerInfo", None) or getattr(
            self.manager, "positionerInfo", None)
        return dict(getattr(info, "managerProperties", {}) or {})

    # -- moving -------------------------------------------------------------------------------
    def _move(self, targets: Dict[str, float], speed: Optional[float] = None) -> None:
        """Absolute device-frame move of the given axes, blocking."""
        from imswitch.imcontrol.model.managers.positioners.PositionerManager import (
            StageLimitError, mustArrive)
        if self.stop_event.is_set():
            raise Stopped("Stopped before the move started.")
        offset = self.offset()
        user = {ax: targets[ax] - offset.get(ax, 0.0) for ax in targets}
        m = self.manager
        combined = getattr(m, "combinedAxes", None) or []
        groups = [("XY", (user["X"], user["Y"]))] if {"X", "Y"} <= set(user) and \
            "XY" in combined else [(ax, user[ax]) for ax in ("X", "Y") if ax in user]
        groups += [(ax, user[ax]) for ax in ("Z", "A") if ax in user]
        self.moving += 1
        try:
            for axis, value in groups:
                kwargs = {"is_absolute": True, "is_blocking": True}
                if speed:
                    kwargs["speed"] = (speed,) * len(axis) if len(axis) > 1 else speed
                end = m.move(value=value, axis=axis, **kwargs)
                if self.stop_event.is_set():
                    raise Stopped("Stop ended the move; the axes stand still.")
                mustArrive(f"The move of {axis}", end)
        except StageLimitError as e:
            kind = Stopped if e.reason == "stopped" else MotionFailed if e.reason in BOARD else LimitReached
            raise kind(str(e)) from None
        except (Stopped, LimitReached):
            raise
        except Exception as e:
            raise MotionFailed(f"{type(e).__name__}: {e}") from None
        finally:
            self.moving -= 1

    def move_xy(self, x: float, y: float, retract: bool = False) -> Dict[str, float]:
        if retract:
            self.retract()
        self._move({"X": x, "Y": y})
        return self.position()

    def move_z(self, z: float) -> Dict[str, float]:
        self._move({"Z": z})
        return self.position()

    def retract(self) -> Dict[str, float]:
        """Z to the safe position, unless Z already lies on the away side of it."""
        safe, z = self.safe_z(), self.position()["Z"]
        if self.policy.is_toward_sample(safe, z):   # z is past safe toward the sample
            self._move({"Z": safe})
        return self.position()

    def move_to_loading(self) -> Dict[str, float]:
        """Z away from the sample, then XY, then Z to the loading height (review M3: was one
        diagonal XYZ move)."""
        target = self.loading_position()
        if target is None:
            raise NotAvailable("This stage has no loading position.")
        self.retract()
        self._move({"X": target["X"], "Y": target["Y"]})
        self._move({"Z": target["Z"]})
        return self.position()

    def stop_axes(self) -> bool:
        """Stop all axes; True when something was moving. Idempotent."""
        was_moving = self.moving > 0 or self.homing
        self.stop_event.set()
        try:
            m = self.manager
        except NotAvailable:
            return was_moving
        for name in ("forceStop", "stopAll"):
            fn = getattr(m, name, None)
            if fn is None:
                continue
            try:
                fn("all") if name == "forceStop" else fn()
                break
            except TypeError:
                fn()
                break
            except Exception as e:
                if self._logger:
                    self._logger.warning(f"SiLA stop: {e}")
        deadline = time.monotonic() + 5
        while self.moving > 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        return was_moving

    def clear_stop(self) -> None:
        self.stop_event.clear()

    def home(self, axes: List[str]) -> Dict[str, float]:
        """Home the axes; with X or Y, Z goes away from the sample first (to the safe position
        when Z is homed, else by homing Z)."""
        axes = [ax for ax in ("Z", "X", "Y") if ax in set(axes)]
        try:
            self.manager.checkHoming()      # locked: before Z goes away from the sample
        except Exception as e:
            raise HomingFailed(str(e)) from None
        self.homing, self.homing_failed = True, False
        try:
            if ("X" in axes or "Y" in axes) and "Z" not in axes:
                if "Z" in self.homed:
                    self.retract()
                else:
                    axes.insert(0, "Z")
            for ax in axes:
                self._home_axis(ax)
                self.homed.add(ax)
                if ax == "Z" and ("X" in axes or "Y" in axes):
                    self.retract()
        except Exception:
            self.homing_failed = True
            raise
        finally:
            self.homing = False
        if {"X", "Y"} <= self.homed:
            positioner = self._master.getController("Positioner")
            if positioner is not None:
                positioner._hasHomedSinceStartup = True
        return self.position()

    def _home_axis(self, axis: str) -> None:
        if self.stop_event.is_set():
            raise Stopped("Stopped before homing.")
        self.moving += 1
        try:
            end = self.manager.doHome(axis, isBlocking=True)
        except Exception as e:
            raise HomingFailed(f"{axis}: {type(e).__name__}: {e}") from None
        finally:
            self.moving -= 1
        if self.stop_event.is_set():
            raise Stopped(f"Stop ended the homing of {axis}.")
        if end not in (None, "reached"):
            raise HomingFailed(f"{axis}: it ended with {end!r}")


class ObjectiveIO:
    """The turret through ObjectiveController (0-based slots there, 1-based in SiLA)."""

    def __init__(self, master, stage: StageIO):
        self._master = master
        self._stage = stage
        self.taught = {}   # slot index -> (monotonic time, labware uid on the stage)

    @property
    def controller(self):
        c = self._master.getController("Objective")
        if c is None:
            raise NotAvailable("This setup has no objective turret.")
        return c

    def available(self) -> bool:
        return self._master.getController("Objective") is not None

    def status(self) -> dict:
        return self.controller.getstatus()

    def names(self) -> List[str]:
        if not self.available():
            return []
        return [str(n) for n in self.status().get("availableObjectivesNames", [])]

    def keys(self) -> List[str]:
        return frames.objective_keys(self.names())

    def current(self) -> Optional[int]:
        if not self.available():
            return None
        slot = self.status().get("currentObjective")
        return int(slot) if isinstance(slot, int) else None

    def moving(self) -> bool:
        return self.available() and bool(self.status().get("isMovingObjective"))

    def stored_focus(self, index: int) -> Optional[float]:
        """Stored focus of a slot, device frame (ImSwitch keeps it in the user frame)."""
        z = (self.status().get("availableObjectiveZPositions") or [None, None])
        if index >= len(z) or z[index] is None:
            return None
        return float(z[index]) + self._stage.offset().get("Z", 0.0)

    def pixel_size(self, index: int) -> Optional[float]:
        sizes = self.status().get("availableObjectivePixelSizes") or []
        if index >= len(sizes) or not sizes[index]:
            return None
        value = float(sizes[index])
        return value if value > 0 else None

    def move(self, index: int, timeout: float = 120.0) -> None:
        reply = self.controller.moveToObjective(index, skipZ=True)
        if not reply.get("accepted"):
            raise ObjectiveFailed(f"Slot {index + 1}: {reply.get('reason', 'refused')}")
        deadline = time.monotonic() + timeout
        while self.moving():
            if time.monotonic() > deadline:
                raise ObjectiveFailed(f"The turret did not reach slot {index + 1} in {timeout} s")
            time.sleep(0.1)
        st = self.status()
        if st.get("lastObjectiveMoveError"):
            raise ObjectiveFailed(str(st["lastObjectiveMoveError"]))
        if st.get("currentObjective") != index:
            raise ObjectiveFailed(f"The turret reports slot {st.get('currentObjective')}, "
                                  f"not {index}")

    def teach_focus(self, labware_uid: str) -> float:
        index = self.current()
        if index is None:
            raise NotAvailable("No objective in the beam.")
        reply = self.controller.saveCurrentZPosition(index)
        if not reply.get("success"):   # no turret positioner: store the stage Z directly
            z_user = self._stage.user_position()["Z"]
            try:
                self.controller.setPositions(**{f"z{index}": z_user})
            except Exception as e:
                raise MotionFailed(f"Could not store the focus: {reply.get('error')}; {e}") \
                    from None
        self.taught[index] = (time.time(), labware_uid)
        return self.stored_focus(index)

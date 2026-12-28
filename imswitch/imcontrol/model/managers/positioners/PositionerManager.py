from abc import ABC, abstractmethod

from typing import Dict, List, Optional

INF = float("inf")


class StageLimitError(ValueError):
    """A move target lies in the no-go area outside an axis' travel limits (reason
    "travelLimit") or past the focus ceiling (reason "focusCeiling"), a lens would come too
    close to the sample (reason "objectiveGuard"), or an axis would be homed while homing is
    locked (reason "homingLocked").

    Or the board of an ESP32 stage did not start it, with its own word as the reason: "busy" (a
    scan runs), "limit" (the axis stands on that end switch), "unreachable" (a motor board does
    not answer), "estop", "bad_request"; "stopped" when a Stop came first."""

    def __init__(self, message: str = "", reason: str = "travelLimit"):
        super().__init__(message)
        self.reason = reason


def mustArrive(what: str, end):
    """For a move or a homing that was waited for: StageLimitError, with how it ended as the
    reason, unless that is "reached". None: this stage does not say how its moves end."""
    if end not in (None, "reached"):
        raise StageLimitError(f"{what} ended with {end!r}", str(end))


class PositionerManager(ABC):
    """ Abstract base class for managers that control positioners. Each type of
    positioner corresponds to a manager derived from this class. """

    @abstractmethod
    def __init__(self, positionerInfo, name: str, initialPosition: Dict[str, float], initialSpeed: Optional[Dict[str, float]]=None):
        """
        Args:
            positionerInfo: See setup file documentation.
            name: The unique name that the device is identified with in the
              setup file.
            initialPosition: The initial position for each axis. This is a dict
              in the format ``{ axis: position }``.
        """

        self._positionerInfo = positionerInfo
        self._position = initialPosition
        self.__axes = positionerInfo.axes
        # SPEED
        if initialSpeed is None:
            # assign default speeds
            initialSpeed = {axis: 0 for axis in positionerInfo.axes} # TODO: Hardcoded - should be updated according to JSon?
        self._speed = initialSpeed
        try: self.setSpeed(positionerInfo.managerProperties.get("initialSpeed")) # force to display the correct values
        except: pass

        # HOME
        initialHome={
            axis: False for axis in positionerInfo.axes 
        }
        self._home = initialHome # is homed?

        # settings for stopping the axis
        initialStop={
            axis: False for axis in positionerInfo.axes # TODO: Hardcoded - hsould be updated according to JSon?
        }
        self._stop = initialStop # is stopped?

        self.__name = name
        try:self.setSpeed(positionerInfo.managerProperties.get("initialSpeed"))
        except: pass
        self.__forPositioning = positionerInfo.forPositioning
        self.__forScanning = positionerInfo.forScanning
        self.__resetOnClose = positionerInfo.resetOnClose
        if not positionerInfo.forPositioning and not positionerInfo.forScanning:
            raise ValueError('At least one of forPositioning and forScanning must be set in'
                             ' PositionerInfo.')

    @property
    def name(self) -> str:
        """ Unique positioner name, defined in the positioner's setup info. """
        return self.__name

    @property
    def position(self) -> Dict[str, float]:
        """ The position of each axis. This is a dict in the format
        ``{ axis: position }``. """
        return self._position

    @property
    def speed(self) -> Dict[str, float]:
        """ The speed of each axis. This is a dict in the format
        ``{ axis: position }``. """
        return self._speed

    @property
    def home(self) -> Dict[str, bool]:
        """ The home of each axis. This is a dict in the format
        ``{ axis: homed }``. """
        return self._home

    @property
    def stop(self) -> Dict[str, bool]:
        """ The stop of each axis. This is a dict in the format
        ``{ axis: stopped }``. """
        return self._stop

    @property
    def axes(self) -> List[str]:
        """ The list of axes that are controlled by this positioner. """
        return self.__axes

    @property
    def combinedAxes(self) -> List[str]:
        """ Multi-axis groups this manager can move in ONE command, e.g.
        ``["XY", "XYZ"]``.

        A combined move takes a tuple ``value`` (one entry per axis of the
        group) instead of a scalar, so the hardware performs a single
        coordinated motion. Managers that only implement per-axis moves keep
        the empty default; callers must then fall back to sequential moves.
        """
        return []

    @property
    def forPositioning(self) -> bool:
        """ Whether the positioner is used for manual positioning. """
        return self.__forPositioning

    @property
    def forScanning(self) -> bool:
        """ Whether the positioner is used for scanning. """
        return self.__forScanning

    @property
    def resetOnClose(self) -> bool:
        """ Whether the positioner should be reset to 0-position upon closing. """
        return self.__resetOnClose

    @abstractmethod
    def move(self, dist: float, axis: str):
        """ Moves the positioner by the specified distance. Returns the word for how a move that
        was waited for ended ("reached", "limit", "stopped", ...), None from a stage that does
        not say (mustArrive). Derived classes will update the position field manually. If
        the positioner controls multiple axes, the axis must be specified. """
        pass

    @abstractmethod
    def moveForever(self, speed=(0, 0, 0, 0), is_stop=False):
        ''' Moves the positioner infinitely at a given speed'''
        pass


    # @abstractmethod
    # def _set_position(self, pos, axis):
    #     pass

    def setPosition(self, position: float, axis: str):
        """ Adjusts the positioner to the specified position and returns the
        new position. Derived classes will update the position field manually.
        If the positioner controls multiple axes, the axis must be specified.
        """
        # result_pos = self._set_position(position, axis)
        # self._position[axis] = result_pos
        pass

    def getPosition(self, axis: str) -> float:
        """ Returns the current position of the specified axis. """
        pass

    def finalize(self) -> None:
        """ Close/cleanup positioner. """
        pass

    def enableMotors(self, enable: bool=None, autoenable:bool=None) -> None:
        """ Enable/disable motors. """
        pass

    def moveToSampleMountingPosition(self) -> None:
        """ Move to sample mounting position. """
        pass

    # ------------------------------------------------------------------ #
    # Travel limits (no-go area). Device frame: user position + stage offset,
    # so moving the user origin (setStageOffsetAxis, FRAME calibration) does
    # not move the window. Setup keys: min<ax>, max<ax> (µm), limit<ax>enabled.
    # ------------------------------------------------------------------ #

    def _initTravelLimits(self, managerProperties, axes):
        def num(key, default):
            v = managerProperties.get(key)
            return default if v is None else float(v)
        self.minPos = {ax: num(f'min{ax}', -INF) for ax in axes}
        self.maxPos = {ax: num(f'max{ax}', INF) for ax in axes}
        self.limitEnabled = {ax: bool(managerProperties.get(f'limit{ax}enabled', False))
                             for ax in axes}
        self._initFocusGuard(managerProperties)

    # Focus guard: the Z direction toward the sample (+1 / -1) and the sample-side Z bound
    # (device frame, µm; None = none), which no interface may pass. The FRAME calibration
    # measures both and stores them as managerProperties zTowardSample ("positive" /
    # "negative") and focusCeilingZ; a setup's sila2 block may override them.
    focusCeilingZ = None
    zTowardSign = 1
    zTowardSampleKnown = False   # True when the setup or a calibration says so

    def _initFocusGuard(self, managerProperties):
        ceiling = managerProperties.get('focusCeilingZ')
        self.focusCeilingZ = None if ceiling is None else float(ceiling)
        toward = managerProperties.get('zTowardSample')
        self.zTowardSampleKnown = toward in ("positive", "negative")
        self.zTowardSign = -1 if toward == "negative" else 1

    def setFocusGuard(self, ceiling=None, towardSign=None):
        """Set the focus guard at run time (FRAME calibration, SiLA policy) and tell listeners
        (sigTravelLimitsChanged with axis "Z": the SiLA server refreshes its Z constraints).
        ``ceiling``: device-frame µm, or None to keep it; ``towardSign``: +1 / -1."""
        if towardSign is not None:
            self.zTowardSign = 1 if towardSign > 0 else -1
            self.zTowardSampleKnown = True
        if ceiling is not None:
            self.focusCeilingZ = float(ceiling)
        signal = getattr(getattr(self, '_commChannel', None), 'sigTravelLimitsChanged', None)
        if signal is not None:
            signal.emit({"positioner": getattr(self, 'name', ''), "axis": "Z",
                         "focusCeiling": self.focusCeilingZ, "zTowardSign": self.zTowardSign})

    def setTravelLimits(self, axis, minPos=None, maxPos=None, enabled=None):
        """Set an axis' travel limits (device frame, µm; None = unchanged) and tell listeners
        (sigTravelLimitsChanged: the SiLA server replaces its constraints)."""
        if minPos is not None:
            self.minPos[axis] = float(minPos)
        if maxPos is not None:
            self.maxPos[axis] = float(maxPos)
        if enabled is not None:
            self.limitEnabled[axis] = bool(enabled)
        signal = getattr(getattr(self, '_commChannel', None), 'sigTravelLimitsChanged', None)
        if signal is not None:
            signal.emit({"positioner": getattr(self, 'name', ''), "axis": axis,
                         "min": self.minPos.get(axis), "max": self.maxPos.get(axis),
                         "enabled": bool(self.limitEnabled.get(axis))})

    def getTravelLimitsUser(self):
        """{axis: {"min", "max", "enabled"}} in the user frame (what getPosition reports):
        the device-frame limits minus the stage offset; an open side is None."""
        offsets = getattr(self, 'stageOffsetPositions', {}) or {}
        limits = {}
        for ax in getattr(self, 'minPos', {}):
            off = float(offsets.get(ax, 0) or 0)
            lo, hi = self.minPos[ax], self.maxPos[ax]
            limits[ax] = {"min": lo - off if lo != -INF else None,
                          "max": hi - off if hi != INF else None,
                          "enabled": bool(self.limitEnabled.get(ax))}
        return limits

    # Homing lock: why no axis may be homed now, "" = it may. One for all stages, set by the
    # PositionersManager before it creates them, so that homing at start-up is locked too.
    homingLock = ""

    def checkHoming(self):
        """Raise StageLimitError (and tell the UI) while homing is locked."""
        if self.homingLock:
            raise self._limitBlocked(f"Homing refused: {self.homingLock}", reason="homingLocked")

    def _limitBlocked(self, message, reason="travelLimit", axis=None):
        """Tell the UI that a move was refused (``axis``: whose limit, for its "Change limit"
        button) and return the error to raise."""
        comm = getattr(self, '_commChannel', None)
        signal = getattr(comm, 'sigStageLimit', None)
        if signal is not None:
            signal.emit({"positioner": self.name, "message": message, "reason": reason,
                         "axis": axis})
        return StageLimitError(message, reason)

    def checkTravelLimits(self, deviceTargets):
        """Raise StageLimitError (and tell the UI) when a device-frame target
        {axis: µm} lies outside an enabled axis' [min, max]."""
        ceiling = None if self.guardReplacesCeiling() else self.focusCeilingZ
        target_z = deviceTargets.get("Z")
        if ceiling is not None and target_z is not None and \
                (float(target_z) - float(ceiling)) * self.zTowardSign > 0:
            raise self._limitBlocked(
                f"{self.name} Z: move refused, target {target_z:.0f} µm (device frame) is past "
                f"the focus ceiling {ceiling:.0f} µm, a software limit (Motor Settings, Z)",
                reason="focusCeiling", axis="Z")
        for ax, target in deviceTargets.items():
            if not getattr(self, 'limitEnabled', {}).get(ax):
                continue
            lo, hi = self.minPos[ax], self.maxPos[ax]
            if not lo <= target <= hi:
                raise self._limitBlocked(
                    f"{self.name} {ax}: move refused, target {target:.0f} µm (device frame) is "
                    f"outside the travel range [{lo:.0f}, {hi:.0f}] µm", axis=ax)

    # Lens protection (GuardedStage.py): only the managers that check every move support it.
    supportsObjectiveGuard = False
    objectiveGuard = None

    def guardReplacesCeiling(self) -> bool:
        """With the lens protection working, its limit per lens counts instead of the one focus
        ceiling for all of them."""
        return False

    def checkGuard(self, targets):
        """Raise StageLimitError when the way to ``targets`` (device frame) brings a lens too
        close to the sample. Without protection every way is fine."""

    def getDevicePositionAxis(self, axis="X"):
        """Raw device position (no offset applied) for the given axis.

        The base implementation reads ``self.position[axis]`` and re-adds the
        offset, which is correct only when ``self.position`` already stores the
        offset-corrected (user) value. Concrete managers should override this
        with a direct read from the hardware whenever possible so that the
        controller can compute a stable offset atomically.
        """
        userPos = self.position.get(axis, 0) if hasattr(self, 'position') else 0
        if hasattr(self, 'stageOffsetPositions'):
            return userPos + self.stageOffsetPositions.get(axis, 0)
        return userPos

    def resetStageOffsetAxis(self, axis="X"):
        """Reset the stage offset for the given axis to 0 (in-memory only)."""
        if hasattr(self, '_logger'):
            self._logger.debug(f'Resetting stage offset for {axis} axis.')
        if hasattr(self, 'stageOffsetPositions'):
            self.stageOffsetPositions[axis] = 0

    def setStageOffsetAxis(self, knownPosition=0, currentDevicePosition=None,
                            knownOffset=None, axis="X"):
        """Set the stage offset using a single canonical contract.

        The offset is defined as ``device_position - user_position`` so that
        ``user_position = device_position - offset`` everywhere. Given a known
        user-coordinate ``knownPosition`` and the raw device position at the
        same physical point (``currentDevicePosition``) the new offset is::

            offset = currentDevicePosition - knownPosition

        When ``knownOffset`` is passed it is stored verbatim (escape hatch for
        callers that already know the desired offset). When
        ``currentDevicePosition`` is omitted the manager reads it via
        :meth:`getDevicePositionAxis`.
        """
        if hasattr(self, '_logger'):
            self._logger.debug(f'Setting stage offset for {axis} axis.')
        if knownOffset is not None:
            offset = float(knownOffset)
        else:
            if currentDevicePosition is None:
                currentDevicePosition = self.getDevicePositionAxis(axis)
            offset = float(currentDevicePosition) - float(knownPosition)
        if hasattr(self, 'stageOffsetPositions'):
            self.stageOffsetPositions[axis] = offset

    def getStageOffsetAxis(self, axis="X"):
        """Return the stage offset for the given axis."""
        if hasattr(self, '_logger'):
            self._logger.debug(f'Getting stage offset for {axis} axis.')
        if hasattr(self, 'stageOffsetPositions'):
            return self.stageOffsetPositions.get(axis, 0)
        return 0

    def moveToSampleLoadingPosition(self, speed=10000, is_blocking=True):
        """ Move to sample loading position. """
        pass

# Copyright (C) 2020-2024 ImSwitch developers
# This file is part of ImSwitch.
#
# ImSwitch is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# ImSwitch is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

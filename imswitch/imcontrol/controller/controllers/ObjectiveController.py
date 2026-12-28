
from imswitch.imcommon.model import APIExport
from imswitch.imcommon.framework import Signal
from imswitch.imcommon.model import initLogger
from imswitch.imcontrol.controller.basecontrollers import LiveUpdatedController
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError
from imswitch.imcontrol.model.aufgaben import storage

from .objective_guard_api import ObjectiveGuardApiMixin

from typing import Tuple, Optional
import threading
import time


class ObjectiveController(ObjectiveGuardApiMixin, LiveUpdatedController):
    """
    Controller for objective operations - Single Source of Truth for all objective state.
    
    This controller manages:
    - Current objective slot (0 or 1)
    - Homing state
    - Pixel size updates to detector
    - Motor movements via ESP32StageManager axis "A"
    
    The ObjectiveManager is only used for reading/writing configuration parameters
    to the setup JSON file. All runtime state is managed here.
    
    Motor Control:
    - Uses ESP32StageManager axis "A" for all movements
    - Objective positions (x0, x1) are stored in config and moved to via absolute positioning
    - Homing uses ESP32StageManager.home_a()
    """

    # Signal for backwards compatibility and UI updates
    sigObjectiveChanged = Signal(dict)  # pixelsize, NA, magnification, objectiveName, FOVx, FOVy

    _slotAssumed = False    # the turret was not homed at start and must not be (_slotAtStart)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._logger = initLogger(self, tryInheritParent=False)

        # Reference to the config manager (only for reading/writing config parameters)
        self._configManager = self._master.objectiveManager

        # === State variables (Single Source of Truth) ===
        self._currentObjective: Optional[int] = None  # 0 or 1, or None if not initialized
        self._isHomed: bool = False
        self._detectorWidth: Optional[int] = None
        self._detectorHeight: Optional[int] = None

        # Track objective move request lifecycle for explicit API acknowledgements.
        self._moveStateLock = threading.Lock()
        self._moveRequestCounter: int = 0
        self._latestMoveRequestId: Optional[int] = None
        self._pendingMoveRequestId: Optional[int] = None
        self._pendingTargetSlot: Optional[int] = None
        self._isMovingObjective: bool = False
        self._lastMoveError: Optional[str] = None
        self._lastFocusError: Optional[str] = None  # Z leveling of the last switch
        self._lastMoveStartedAt: Optional[float] = None
        self._lastMoveCompletedAt: Optional[float] = None
        self._lastCompletedRequestId: Optional[int] = None
        self._lastCompletedSlot: Optional[int] = None

        # Cache configuration values for quick access
        self._objectivePositions = list(self._configManager.objectivePositions)  # [x0, x1] in µm
        self._zPositions = list(self._configManager.zPositions)  # [z0, z1] in µm - Z focus offsets
        self._pixelsizes = list(self._configManager.pixelsizes)
        self._NAs = list(self._configManager.NAs)
        self._magnifications = list(self._configManager.magnifications)
        self._objectiveNames = list(self._configManager.objectiveNames)
        self._immersions = list(getattr(self._configManager, "immersions", []) or [])

        # Compute which slots are actually configured (name truthy AND magnification > 0)
        self._isSlotConfigured = self._computeIsSlotConfigured()

        # Connect to config manager signals for external parameter updates
        self._configManager.sigObjectiveParametersChanged.connect(self._onConfigParametersChanged)

        # Connect to communication channel signals
        self._commChannel.sigSetObjectiveByName.connect(self._onSetObjectiveByName)
        self._commChannel.sigSetObjectiveByID.connect(self._onSetObjectiveByID)

        # Get detector reference and store dimensions
        allDetectorNames = self._master.detectorsManager.getAllDeviceNames()
        self.detector = self._master.detectorsManager[allDetectorNames[0]]
        self._detectorWidth = self.detector._camera.SensorWidth
        self._detectorHeight = self.detector._camera.SensorHeight
        self._logger.debug(f"Detector dimensions: {self._detectorWidth}x{self._detectorHeight}")

        self._positioner = self._turretStage()
        self._hasMotor = self._positioner is not None
        if self._hasMotor:
            self._checkTurretHomingConfig()
        self._initObjectiveGuard()

        # Initialize objective state
        if self._configManager.isActive and self._hasMotor:
            calibrateOnStart = self._configManager.calibrateOnStart

            if calibrateOnStart and not self._homingLock():
                self._logger.info("Calibrating objective on startup...")
                self._currentObjective = self._homeToFirstSlot()
            else:
                self._currentObjective = self._slotAtStart()
                self._logger.info(f"Skipping calibration, objective at slot {self._currentObjective}")
        else:
            # No motor, just set default slot
            self._currentObjective = 0
            self._logger.info("No motor control available, defaulting to objective slot 0")

        # Update detector with current pixel size
        self._updatePixelSize()
        # every image file records the objective it was taken with
        storage.current_objective = self.objectiveMetadata

    def _slotAtStart(self) -> int:
        """The slot the turret sits at when ImSwitch starts; else it is homed and goes to slot 0.

        While homing is locked (SLM/DMD active) nothing moves and a slot is assumed instead.

        The position counts only when the board says A was homed since it started (or does
        not say): after a board restart A counts from 0 again, the 20x's slot on the FRAME,
        and the 4x in place was taken for the 20x - its exposure then stored as the 20x's
        (2026-12-22). calibrateObjective() clears _currentObjective; the caller sets it.
        """
        position = self._positioner.getPosition().get("A", 0)
        slotTolerance = 10  # µm, positions come back as floats
        homed = getattr(self._positioner, "isAxisHomed", lambda axis: None)("A")
        if homed is not False:
            for slot in (0, 1):
                if abs(position - self._objectivePositions[slot]) <= slotTolerance:
                    return slot
        lock = self._homingLock()
        if lock:    # nothing moves: the nearest slot, or without a homed A the usual one
            self._slotAssumed = homed is False
            slot = 0 if self._slotAssumed else min(
                (0, 1), key=lambda s: abs(position - self._objectivePositions[s]))
            self._logger.warning(f"Not homing the turret: {lock} Objective slot {slot} "
                                 f"({self._objectiveNames[slot]}) is assumed to be in place")
            return slot
        if homed is False:
            self._logger.warning("The turret was not homed since the board started: homing it "
                                 "before trusting its slot")
        return self._homeToFirstSlot()

    def _homeToFirstSlot(self) -> Optional[int]:
        """Homes the turret and moves it to slot 0. Returns the slot, None when it is not there."""
        self.calibrateObjective(isBlocking=True)
        return 0 if self._isHomed and self._moveMotorToSlot(0) or not self._guardOn() else None

    def _homingLock(self) -> str:
        """Why the turret must not be homed now ("" = it may)."""
        return getattr(self._positioner, "homingLock", "")

    def _turretUnknown(self) -> bool:
        """The slot was only assumed at start, or homing failed, and the turret has not been homed
        since: its position means nothing, so it must not move. Once it is homed the slot is unknown
        until the next move, which then really moves."""
        if self._slotAssumed and getattr(self._positioner, "isAxisHomed", lambda axis: None)("A") is not False:
            self._slotAssumed, self._currentObjective = False, None
        return self._slotAssumed

    # === State Property Accessors ===

    def _computeIsSlotConfigured(self):
        """Return [bool, bool] — slot i is configured iff its name is truthy AND magnification > 0."""
        result = []
        for i in range(2):
            name = self._objectiveNames[i] if i < len(self._objectiveNames) else None
            mag = self._magnifications[i] if i < len(self._magnifications) else 0
            result.append(bool(name) and (mag if mag is not None else 0) > 0)
        return result

    @APIExport(runOnUIThread=True)
    def isSlotConfigured(self, slot: int) -> bool:
        """Return True if the given slot (0 or 1) has a non-empty name and magnification > 0."""
        if slot not in [0, 1]:
            return False
        return self._isSlotConfigured[slot]

    def _getCurrentPixelSize(self) -> Optional[float]:
        """Get the pixel size for the current objective.

        PixelCalibration is the single source of truth: ask it first for a
        per-(detector, objective) calibration. Fall back to the legacy
        ``ObjectiveInfo.pixelsizes`` list only for migration of old setups.
        """
        if self._currentObjective is None:
            return None

        # Try PixelCalibrationController first.
        try:
            pix_ctrl = self._master._controllersRegistry.get("PixelCalibration", None)
            if pix_ctrl is not None and hasattr(pix_ctrl, "getPixelSize"):
                detector_name = self._master.detectorsManager.getAllDeviceNames()[0]
                sx, sy = pix_ctrl.getPixelSize(detector_name, str(self._currentObjective))
                avg = (abs(sx) + abs(sy)) / 2.0
                if avg > 0 and avg != 1.0:
                    return avg
        except Exception:
            pass

        # Legacy fallback (deprecated): static config-driven pixel sizes.
        if 0 <= self._currentObjective < len(self._pixelsizes):
            value = self._pixelsizes[self._currentObjective]
            if not getattr(self, "_warnedLegacyPixelsize", False):
                self._logger.warning(
                    "ObjectiveInfo.pixelsizes is DEPRECATED - use the PixelCalibration "
                    "controller as the single source of truth. Falling back to the "
                    "value from the setup file (this warning is shown once)."
                )
                self._warnedLegacyPixelsize = True
            return value
        return None

    def _getCurrentNA(self) -> Optional[float]:
        """Get the NA for the current objective."""
        if self._currentObjective is not None and 0 <= self._currentObjective < len(self._NAs):
            return self._NAs[self._currentObjective]
        return None

    def _getCurrentMagnification(self) -> Optional[int]:
        """Get the magnification for the current objective."""
        if self._currentObjective is not None and 0 <= self._currentObjective < len(self._magnifications):
            return self._magnifications[self._currentObjective]
        return None

    def _getCurrentImmersion(self) -> Optional[str]:
        """The current objective's immersion: the setup's ``immersions``, else guessed from the NA."""
        slot = self._currentObjective
        if slot is not None and 0 <= slot < len(self._immersions) and self._immersions[slot]:
            return self._immersions[slot]
        try:
            return storage.immersion_for(float(self._getCurrentNA()))
        except (TypeError, ValueError):
            return None

    def objectiveMetadata(self) -> Optional[dict]:
        """The current objective as image files record it (storage.current_objective): name, NA,
        magnification, immersion; None while no configured slot is in place."""
        slot = self._currentObjective
        if slot is None or not (0 <= slot < len(self._isSlotConfigured)) \
                or not self._isSlotConfigured[slot]:
            return None
        return {"name": self._getCurrentObjectiveName(), "na": self._getCurrentNA(),
                "magnification": self._getCurrentMagnification(),
                "immersion": self._getCurrentImmersion()}

    def currentFocusInfo(self) -> dict:
        """Slot, name and NA of the objective in the beam and its stored focus Z
        (µm, None when not set), for searches that start from it (findSample)."""
        slot = self._currentObjective
        focus = None
        if slot is not None and 0 <= slot < len(self._zPositions):
            focus = float(self._zPositions[slot] or 0.0) or None
        return {"slot": slot, "name": self._getCurrentObjectiveName(),
                "na": self._getCurrentNA(), "focusZ": focus}

    def _getCurrentObjectiveName(self) -> str:
        """Get the name of the current objective."""
        if self._currentObjective is not None and 0 <= self._currentObjective < len(self._objectiveNames):
            return self._objectiveNames[self._currentObjective]
        return "default"

    def _getCurrentFOV(self) -> Optional[Tuple[float, float]]:
        """Get the field of view (FOV_x, FOV_y) in µm for the current objective."""
        if self._detectorWidth is None or self._detectorHeight is None:
            return None
        pixelsize = self._getCurrentPixelSize()
        if pixelsize is None:
            return None
        return (pixelsize * self._detectorWidth, pixelsize * self._detectorHeight)

    # === Motor Control Methods (using ESP32StageManager axis A) ===

    def _moveMotorToSlot(self, slot: int) -> bool:
        """
        Move the objective motor to the position for the given slot using axis A.
        
        Args:
            slot: Objective slot (0 or 1)
            
        Returns:
            True if movement successful, False otherwise
        """
        if not self._hasMotor or self._positioner is None:
            self._logger.warning("No motor available for objective movement")
            return False

        if slot not in [0, 1]:
            self._logger.error(f"Invalid slot {slot}, must be 0 or 1")
            return False

        if slot >= len(self._objectivePositions):
            self._logger.error(f"No position configured for slot {slot}")
            return False

        target_position = self._objectivePositions[slot]
        self._logger.info(f"Moving objective motor (axis A) to position {target_position} µm for slot {slot}")

        try:
            # Use ESP32StageManager to move axis A to absolute position
            return self._turretArrived(self._positioner.move(
                value=target_position,
                axis="A",
                is_absolute=True,
                is_blocking=True,
                speed=self._configManager.moveSpeed
            ))
        except Exception as e:
            self._logger.error(f"Failed to move objective motor: {e}", exc_info=True)
            return False

    def _turretArrived(self, end) -> bool:
        """end: how the turret's move ended, None from a stage that does not say."""
        if end in (None, "reached"):
            return True
        self._logger.error(f"The turret did not arrive: {end}")
        self._currentObjective = None       # it is between the slots: the next change moves it
        return False

    @APIExport(runOnUIThread=True, runInThreadpool=True)
    def calibrateObjective(self, homeDirection: int = None, homePolarity: int = None,
                           isBlocking: bool = False):
        """
        Calibrate (home) the objective turret using ESP32StageManager axis A.
        
        Args:
            homeDirection: Override home direction (optional)
            homePolarity: Override home polarity (optional)
            isBlocking: Wait until homing is done. Startup passes True: the slot move that
                follows must not start while the turret is still homing, or the homing
                zeroes A under it and the turret ends up off its slot.
        """
        if not self._hasMotor or self._positioner is None:
            self._logger.error("No motor available for objective calibration")
            return
        if self._homingLock():      # nothing moved: the slot stays known
            self._positioner.checkHoming()
        try:
            self._prepareTurretHoming()
        except StageLimitError as e:    # the UI was told; nothing moved either
            self._logger.error(f"Turret not homed: {e}")
            return

        self._logger.info("Starting objective calibration (homing axis A)...")

        try:
            # Home axis A using ESP32StageManager. Without overrides it homes with
            # the positioner's homeDirectionA / homeEndstoppolarityA (the objective
            # block's homeDirection is not used; see _checkTurretHomingConfig).
            if (homeDirection is not None or homePolarity is not None) and hasattr(self._positioner, "doHome"):
                end = self._positioner.doHome("A", isBlocking=isBlocking, homeDirection=homeDirection,
                                              homeEndstoppolarity=homePolarity)
            else:
                end = self._positioner.home_a(isBlocking=isBlocking)
        except Exception as e:
            end = str(e)
        self._isHomed = end in (None, "reached")        # None: not waited for, or the setup has no homing
        if end is not None:
            self._slotAssumed = not self._isHomed
        if not self._isHomed:
            self._logger.error(f"Objective homing failed: {end}")
        self._currentObjective = None

    def _turretStage(self):
        """The stage whose A axis changes the objective, or None: the objective block is not
        active, there is no "ESP32Stage", or that stage has no A axis (miniFRAME)."""
        if not self._configManager.isActive:
            self._logger.info("Objective is not active in the setup: no turret motor.")
            return None
        stages = self._master.positionersManager
        if "ESP32Stage" not in stages.getAllDeviceNames():
            self._logger.warning("ESP32Stage not found in positioners. Objective motor control disabled.")
            return None
        stage = stages["ESP32Stage"]
        if "A" not in stage.axes:
            self._logger.info("ESP32Stage has no A axis: the objective is changed by hand.")
            return None
        self._logger.info("ESP32Stage positioner found for objective motor control on axis A")
        return stage

    def _checkTurretHomingConfig(self):
        """Warn when the setup describes the turret's home twice, differently.

        Homing A always uses the positioner's homeDirectionA; objectivePositions
        count from where that leaves the turret (A = 0). The objective block's
        homeDirection is not used for it. When the two directions disagree, a
        setup written for the objective block's end puts the wrong objective on
        the axis after every homing (FRAME berry-muscle 2026-11-26: the 20x sat
        at A = 0 while slot 0, the 4x, was configured at A = 0).
        """
        try:
            hp = (getattr(self._positioner, "homeParams", None) or {}).get("A") or {}
            positioner_dir = hp.get("direction")
            objective_dir = getattr(self._configManager, "homeDirection", None)
            if positioner_dir is None or objective_dir is None:
                return
            if (positioner_dir > 0) != (objective_dir > 0):
                self._logger.warning(
                    f"Turret homing: positioner homeDirectionA={positioner_dir:+d} but "
                    f"objective.homeDirection={objective_dir:+d}. Homing uses the positioner's; "
                    f"objectivePositions {list(self._objectivePositions)} must count from that "
                    f"home (A = 0). Check which objective sits on the axis after homing.")
        except Exception as e:  # diagnostics only
            self._logger.debug(f"Turret homing config check failed: {e}")

    @APIExport(runOnUIThread=True)
    def moveToObjective(self, slot: int, skipZ: bool = False):
        """
        Move to a specific objective slot.
        
        Args:
            slot: Objective slot number (0 or 1)
            skipZ: If True, only move axis A (objective turret) without Z focus adjustment.
                   If False (default), also apply Z delta based on z0/z1 config.
        """
        if slot not in [0, 1]:
            return {
                "accepted": False,
                "reason": "invalid_slot",
                "targetSlot": slot,
                "skipZ": bool(skipZ)
            }

        if not self._isSlotConfigured[slot]:
            return {
                "accepted": False,
                "reason": "slot_not_configured",
                "targetSlot": slot,
                "skipZ": bool(skipZ)
            }

        if self._turretUnknown():
            return {
                "accepted": False,
                "reason": "turret_not_homed",
                "message": "The turret was not homed since the board started, so its position is "
                           "unknown: home it first (Objective > Home turret). "
                           + self._homingLock(),
                "targetSlot": slot,
                "skipZ": bool(skipZ)
            }

        with self._moveStateLock:
            if self._isMovingObjective:
                return {
                    "accepted": False,
                    "reason": "busy",
                    "targetSlot": slot,
                    "skipZ": bool(skipZ),
                    "pendingRequestId": self._pendingMoveRequestId,
                    "pendingTargetSlot": self._pendingTargetSlot
                }

            self._moveRequestCounter += 1
            request_id = self._moveRequestCounter
            started_at = time.time()

            self._latestMoveRequestId = request_id
            self._pendingMoveRequestId = request_id
            self._pendingTargetSlot = slot
            self._isMovingObjective = True
            self._lastMoveError = None
            self._lastMoveStartedAt = started_at

        mThread = threading.Thread(
            target=self.moveToObjectiveThread,
            args=(slot, skipZ, request_id),
            daemon=True,
        )
        mThread.start()

        return {
            "accepted": True,
            "requestId": request_id,
            "targetSlot": slot,
            "skipZ": bool(skipZ),
            "startedAt": started_at,
            "status": "started"
        }

    def moveToObjectiveThread(self, slot: int, skipZ: bool = False, request_id: Optional[int] = None):
        completed_at = None
        success = False
        last_error = None
        if slot not in [0, 1]:
            last_error = f"Invalid objective slot: {slot} (must be 0 or 1)"
            self._logger.error(last_error)
        elif not self._isSlotConfigured[slot]:
            last_error = (
                f"Objective slot {slot} is not configured (empty name or magnification=0); "
                "refusing to issue axis-A motion."
            )
            self._logger.warning(last_error)
        else:
            if slot == self._currentObjective:
                self._logger.debug(f"Already at objective slot {slot}, no movement needed")
                success = True
            else:
                self._logger.info(f"Moving to objective slot {slot} ({self._objectiveNames[slot]}), skipZ={skipZ}")
                self._rememberCameraSettings(self._currentObjective)

                # Z delta: difference of the two stored foci (before changing slot)
                z_delta = 0
                if not skipZ and self._currentObjective is not None and self._currentObjective in [0, 1]:
                    current_z = self._zPositions[self._currentObjective] if self._currentObjective < len(self._zPositions) else 0
                    target_z = self._zPositions[slot] if slot < len(self._zPositions) else 0
                    z_delta = target_z - current_z
                    self._logger.debug(f"Z delta: {z_delta} µm (from z{self._currentObjective}={current_z} to z{slot}={target_z})")
                startZ = None
                try:        # lens protection: back from the sample before anything moves sideways
                    startZ = self._retractForSwitch()
                    if not skipZ and self._currentObjective in [0, 1]:
                        self._moveParcentric(self._currentObjective, slot)
                except Exception as e:
                    last_error = f"Objective not changed: {e}"
                    self._logger.warning(last_error)

                if last_error is not None:
                    success = False
                elif startZ is not None:
                    success = self._moveTurretGuarded(slot, startZ, z_delta)
                else:
                    # Turret (A) and focus difference (Z) in one move where the
                    # stage can: both arrive together (FRAME, 2026-11-30)
                    success = self._moveTurretAndFocus(slot, z_delta)
                if not success and self._hasMotor and last_error is None:
                    last_error = f"Failed to move objective motor to slot {slot}"

        # no turret motor (virtual or manual turret): a valid slot counts as reached
        success = success or (not self._hasMotor and last_error is None)
        if success:
            self._arriveAt(slot)

        completed_at = time.time()
        with self._moveStateLock:
            if request_id is None or self._pendingMoveRequestId == request_id:
                self._isMovingObjective = False
                self._pendingMoveRequestId = None
                self._pendingTargetSlot = None
                self._lastMoveCompletedAt = completed_at
                if success:
                    self._lastMoveError = None
                    self._lastCompletedRequestId = request_id
                    self._lastCompletedSlot = slot
                else:
                    self._lastMoveError = last_error or "objective_move_failed"

    def _moveParcentric(self, from_slot, to_slot):
        """Keep the same sample point centred: move XY by the difference of the
        two objectives' xyOffsets (setup), blocking."""
        offs = getattr(self._setupInfo.objective, "xyOffsets", None) or [[0, 0], [0, 0]]
        for i, ax in enumerate(("X", "Y")):
            d = offs[to_slot][i] - offs[from_slot][i]
            if d and self._positioner is not None:
                self._switchGoesOn()
                self._positioner.move(value=d, axis=ax, is_absolute=False, is_blocking=True)

    def _moveTurretAndFocus(self, slot, z_delta) -> bool:
        """Turret to ``slot`` and Z by ``z_delta`` (µm). One blocking ZA move
        when the stage has that combined axis; else Z, then the turret. A
        refused Z (e.g. travel limit) leaves Z alone, switches the turret and
        keeps the reason in ``_lastFocusError``."""
        self._lastFocusError = None
        stage = self._positioner
        combined = "ZA" in (getattr(stage, "combinedAxes", None) or [])
        if z_delta and self._hasMotor and stage is not None and combined \
                and slot < len(self._objectivePositions):
            try:
                z = float(stage.getPosition()["Z"]) + z_delta
                speeds = (getattr(stage, "speed", {}).get("Z"), self._configManager.moveSpeed)
                self._logger.info(f"Turret to slot {slot} with Z {z_delta:+.1f} µm in one move")
                return self._turretArrived(stage.move(
                    value=(z, self._objectivePositions[slot]), axis="ZA", is_absolute=True,
                    is_blocking=True, speed=speeds if all(speeds) else None))
            except Exception as e:
                self._lastFocusError = f"Z focus adjustment of {z_delta:.1f} µm failed: {e}"
                self._logger.error(self._lastFocusError)
                return self._moveMotorToSlot(slot)
        if z_delta:
            self._moveFocusBy(z_delta)
        return self._moveMotorToSlot(slot)

    def _moveFocusBy(self, z_delta):
        """Blocking relative Z move by the focus difference of two objectives.
        A refused or failed move (e.g. a travel limit) is logged and kept in
        ``_lastFocusError``; the turret switch itself still counts."""
        if self._positioner is None:
            return
        try:
            self._logger.info(f"Applying Z focus adjustment: {z_delta} µm")
            self._positioner.move(value=z_delta, axis="Z", is_absolute=False, is_blocking=True)
        except Exception as e:
            self._lastFocusError = f"Z focus adjustment of {z_delta:.1f} µm failed: {e}"
            self._logger.error(self._lastFocusError, exc_info=True)

    def _arriveAt(self, slot):
        """The turret is at ``slot``: pixel size, and that lens's camera settings."""
        moved = slot != self._currentObjective
        self._currentObjective = slot
        self._updatePixelSize()
        if moved:
            self._applyCameraSettings(slot)

    def _cameraSettings(self):
        """Exposure (ms) and gain of the objective's camera; None where unknown."""
        params = getattr(self.detector, "parameters", None) or {}
        values = []
        for name in ("exposure", "gain"):
            try:
                values.append(float(params[name].value))
            except Exception:
                values.append(None)
        return tuple(values)

    def _rememberCameraSettings(self, slot):
        """Keep the exposure and gain the leaving objective was used with.

        A 20x needs about 25 times the exposure of a 4x for the same light: a
        prescan at 4x after work at 20x came out white, a 20x scan after a 4x
        prescan black (FRAME, 2026-11-28).
        """
        if slot not in (0, 1):
            return
        exposure, gain = self._cameraSettings()
        if exposure is None and gain is None:
            return
        try:
            self._configManager.setObjectiveParameters(slot=slot, exposure=exposure, gain=gain,
                                                       emitSignal=False)
        except Exception as e:
            self._logger.warning(f"Could not keep the camera settings of objective {slot}: {e}")

    def _applyCameraSettings(self, slot):
        """Set the exposure and gain this objective was last used with, if any."""
        stored = self._configManager.getObjectiveParameters(slot)
        exposure, gain = stored.get("exposure"), stored.get("gain")
        if exposure is None and gain is None:
            return
        try:
            settings = self._master.getController("Settings")
            name = self.detector.name
            if exposure is not None:
                settings.setDetectorExposureTime(name, exposure)
            if gain is not None:
                settings.setDetectorGain(name, gain)
            self._logger.info(f"Objective {slot}: camera exposure {exposure} ms, gain {gain}")
        except Exception as e:
            self._logger.warning(f"Could not set the camera settings of objective {slot}: {e}")

    @APIExport(runOnUIThread=True)
    def getCurrentObjective(self):
        """
        Get current objective information.
        
        Returns:
            Tuple of (slot, name)
        """
        return self._currentObjective, self._getCurrentObjectiveName()

    def _updatePixelSize(self):
        """
        Update pixel size in detector based on current objective.
        Internal method called after objective changes.
        Also updates SharedAttributes for metadata tracking.
        """
        if self._currentObjective is None or self._currentObjective not in [0, 1]:
            return

        # Get status and emit signal
        mStatus = self.getstatus()
        self.sigObjectiveChanged.emit(mStatus)

        # Update detector pixel size
        pixelsize = self._getCurrentPixelSize()
        if pixelsize is not None:
            self.detector.setPixelSizeUm(pixelsize)
            self._logger.debug(f"Updated detector pixel size to {pixelsize} µm/px")

        # Update SharedAttributes for metadata tracking
        self._updateSharedAttrs()

    def _onConfigParametersChanged(self, slot: int, params: dict):
        """
        Handle objective parameters changed signal from config manager.
        Updates local cache and detector if current objective changed.
        
        Args:
            slot: Objective slot that was updated
            params: Updated parameters
        """
        self._logger.debug(f"Objective {slot} config parameters changed: {params}")

        # Update local cache
        if "pixelsize" in params and slot < len(self._pixelsizes):
            self._pixelsizes[slot] = params["pixelsize"]
        if "NA" in params and slot < len(self._NAs):
            self._NAs[slot] = params["NA"]
        if "magnification" in params and slot < len(self._magnifications):
            self._magnifications[slot] = params["magnification"]
        if "objectiveName" in params and slot < len(self._objectiveNames):
            self._objectiveNames[slot] = params["objectiveName"]
        if "position" in params and slot < len(self._objectivePositions):
            self._objectivePositions[slot] = params["position"]
        if "zPosition" in params and slot < len(self._zPositions):
            self._zPositions[slot] = params["zPosition"]

        # Recompute configured state in case name/magnification changed
        self._isSlotConfigured = self._computeIsSlotConfigured()
        self._refreshGuard()

        # If this is the current objective, update detector
        if slot == self._currentObjective:
            self._updatePixelSize()

    def _onSetObjectiveByID(self, objective_id):
        """
        Handle request to set objective by ID from communication channel.
        
        Args:
            objective_id: ID of objective to switch to (0 or 1, as int or str)
        """
        try:
            if isinstance(objective_id, str):
                objective_id = int(objective_id)

            if objective_id in [0, 1]:
                if self._currentObjective != objective_id:
                    self._logger.info(f"Received request to move to objective ID {objective_id}")
                    self.moveToObjective(objective_id)
                else:
                    self._logger.debug(f"Already on objective ID {objective_id}, no movement needed")
            else:
                self._logger.warning(f"Invalid objective ID {objective_id} received (must be 0 or 1)")
        except ValueError:
            self._logger.error(f"Invalid objective ID format: {objective_id} (must be convertible to int)")
        except Exception as e:
            self._logger.error(f"Failed to set objective by ID {objective_id}: {e}", exc_info=True)

    def _onSetObjectiveByName(self, objective_name: str):
        """
        Handle request to set objective by name from communication channel.
        
        Args:
            objective_name: Name of objective to switch to (e.g., "10x", "20x")
        """
        try:
            if objective_name in self._objectiveNames:
                slot = self._objectiveNames.index(objective_name)

                if self._currentObjective != slot:
                    self._logger.info(f"Received request to move to objective '{objective_name}' (slot {slot})")
                    self.moveToObjective(slot)
                else:
                    self._logger.debug(f"Already on objective '{objective_name}' (slot {slot}), no movement needed")
            else:
                self._logger.warning(f"Objective '{objective_name}' not found. Available: {self._objectiveNames}")
        except Exception as e:
            self._logger.error(f"Failed to set objective by name '{objective_name}': {e}", exc_info=True)

    def onObj1Clicked(self):
        """Handle UI button click for objective 1 (slot 0)"""
        if self._currentObjective != 0:
            self.moveToObjective(0)

    def onObj2Clicked(self):
        """Handle UI button click for objective 2 (slot 1)"""
        if self._currentObjective != 1:
            self.moveToObjective(1)

    def onCalibrateClicked(self):
        """Handle UI button click for calibration"""
        self.calibrateObjective()

    # Legacy API method for frontend compatibility
    @APIExport(runOnUIThread=True)
    def setPositions(self, x0: float = None, x1: float = None, z0: float = None, z1: float = None, isBlocking: bool = False):
        """
        Set the motor positions for both objective slots (legacy API).
        This updates the configuration and saves to file.
        
        Args:
            x0: Motor position in µm for objective slot 0 (axis A)
            x1: Motor position in µm for objective slot 1 (axis A)
            z0: Z focus position in µm for objective slot 0
            z1: Z focus position in µm for objective slot 1
            isBlocking: Not used, kept for API compatibility
        """
        # Update local cache and config for axis A positions
        if x0 is not None:
            self._objectivePositions[0] = x0
            self._configManager.setObjectiveParameters(slot=0, position=x0, emitSignal=False)

        if x1 is not None:
            self._objectivePositions[1] = x1
            self._configManager.setObjectiveParameters(slot=1, position=x1, emitSignal=False)

        # Update local cache and config for Z focus positions
        if z0 is not None:
            self._zPositions[0] = z0
            self._configManager.setObjectiveParameters(slot=0, zPosition=z0, emitSignal=False)

        if z1 is not None:
            self._zPositions[1] = z1
            self._configManager.setObjectiveParameters(slot=1, zPosition=z1, emitSignal=False)

        if z0 is not None and z1 is not None:       # both are new: the old surface means nothing
            self._clearSurface()
            self._focusStored(0, z0)
        elif z0 is not None or z1 is not None:
            self._focusStored(*((0, z0) if z0 is not None else (1, z1)))
        elif x0 is not None or x1 is not None:
            self._refreshGuard()

        self._logger.info(f"Set objective positions: x0={x0}, x1={x1}, z0={z0}, z1={z1} µm")

    @APIExport(runOnUIThread=True)
    def saveCurrentZPosition(self, slot: int = None):
        """
        Save the current Z axis position as the z0/z1 focus position for the given slot.
        If slot is None, uses the current objective slot.
        
        This is useful for calibrating the focus offset between objectives.
        
        Args:
            slot: Objective slot (0 or 1). If None, uses current objective.
            
        Returns:
            Dictionary with the saved Z position info
        """
        if slot is None:
            slot = self._currentObjective

        if slot not in [0, 1]:
            self._logger.error(f"Invalid slot {slot}, must be 0 or 1")
            return {"success": False, "error": "Invalid slot"}

        if self._positioner is None:
            self._logger.error("No positioner available to read Z position")
            return {"success": False, "error": "No positioner"}

        try:
            positions = self._positioner.getPosition()
            if "Z" not in positions:
                self._logger.error("Z axis not available")
                return {"success": False, "error": "Z axis not available"}

            current_z = positions["Z"]

            # Update local cache and config
            self._zPositions[slot] = current_z
            self._configManager.setObjectiveParameters(slot=slot, zPosition=current_z, emitSignal=True)
            self._focusStored(slot, current_z)

            self._logger.info(f"Saved Z position {current_z} µm for objective slot {slot}")

            return {
                "success": True,
                "slot": slot,
                "zPosition": current_z,
                "objectiveName": self._objectiveNames[slot]
            }
        except Exception as e:
            self._logger.error(f"Failed to save Z position: {e}", exc_info=True)
            return {"success": False, "error": str(e)}

    @APIExport(runOnUIThread=True)
    def setObjectivePosition(self, slot: int, position: float):
        """
        Set the motor position for a specific objective slot.
        This updates the configuration and saves to file.
        
        Args:
            slot: Objective slot number (0 or 1)
            position: Motor position in µm for axis A
        """
        if slot not in [0, 1]:
            raise ValueError("Objective slot must be 0 or 1")

        # Update local cache
        if slot < len(self._objectivePositions):
            self._objectivePositions[slot] = position

        # Update config manager (will save to file)
        self._configManager.setObjectiveParameters(slot=slot, position=position)

        self._logger.info(f"Set objective {slot} position to {position} µm")

    @APIExport(runOnUIThread=True)
    def setMoveSpeed(self, speed: int) -> dict:
        """
        Set the speed used when switching between objective slots and persist to config.
        
        Args:
            speed: Motor speed in steps/s (default 20000 if not configured)
            
        Returns:
            Dictionary with the updated moveSpeed value
        """
        self._configManager.setMoveSpeed(int(speed))
        self._logger.info(f"Updated objective moveSpeed to {speed}")
        return {"moveSpeed": self._configManager.moveSpeed}

    @APIExport(runOnUIThread=True)
    def setObjectiveParameters(self, objectiveSlot: int, pixelsize: float = None,
                               objectiveName: str = None, NA: float = None,
                               magnification: int = None, position: float = None,
                               workingDistance: float = None, noseDiameter: float = None,
                               limitMode: str = None, limitMargin: float = None):
        """
        Set objective parameters for a specific objective slot.
        This updates both the controller state and the config file.
        
        Args:
            objectiveSlot: Objective slot number (0 or 1)
            pixelsize: Pixel size in micrometers
            objectiveName: Name of the objective
            NA: Numerical aperture
            magnification: Magnification value
            position: Motor position in µm for axis A
            workingDistance: Working distance in mm (lens protection)
            noseDiameter: Diameter of the lens front in mm (lens protection)
            limitMode: How far the lens may pass its stored focus: auto (half the working
                distance), custom (limitMargin) or off (not limited)
            limitMargin: Allowed range past the stored focus in µm, for custom
            
        Returns:
            Dictionary with updated parameters
        """
        if objectiveSlot not in [0, 1]:
            raise ValueError("Objective slot must be 0 or 1")
        self._checkProtectionValues(objectiveSlot, workingDistance, noseDiameter, limitMode, limitMargin)

        # Update config manager (will save to file and emit signal)
        self._configManager.setObjectiveParameters(
            slot=objectiveSlot,
            pixelsize=pixelsize,
            NA=NA,
            magnification=magnification,
            objectiveName=objectiveName,
            position=position,
            emitSignal=True,
            workingDistance=workingDistance,
            noseDiameter=noseDiameter,
            limitMode=limitMode,
            limitMargin=limitMargin
        )

        # Recompute configured state — this call may promote a single-objective setup to dual
        self._isSlotConfigured = self._computeIsSlotConfigured()
        self._refreshGuard()
        self._guardChanged(save=False)

        # Return updated parameters
        return self._configManager.getObjectiveParameters(objectiveSlot)

    def _getPerSlotPixelSizes(self):
        """Get pixel sizes for all slots, preferring PixelCalibrationController."""
        result = list(self._pixelsizes)
        try:
            pix_ctrl = self._master._controllersRegistry.get("PixelCalibration", None)
            if pix_ctrl is not None and hasattr(pix_ctrl, "getPixelSize"):
                detector_name = self._master.detectorsManager.getAllDeviceNames()[0]
                for slot in range(len(result)):
                    sx, sy = pix_ctrl.getPixelSize(detector_name, str(slot))
                    avg = (abs(sx) + abs(sy)) / 2.0
                    if avg > 0 and avg != 1.0:
                        result[slot] = avg
        except Exception:
            pass
        return result

    @APIExport(runOnUIThread=True)
    def getstatus(self):
        """
        Get the current status of the objective.

        Returns:
            Dictionary with complete objective status
        """
        per_slot_pixelsizes = self._getPerSlotPixelSizes()

        # Snapshot move lifecycle state atomically to avoid mixed values while
        # the move thread updates these fields.
        with self._moveStateLock:
            is_moving_objective = self._isMovingObjective
            pending_objective_request_id = self._pendingMoveRequestId
            pending_objective_target_slot = self._pendingTargetSlot
            last_objective_request_id = self._latestMoveRequestId
            last_completed_objective_request_id = self._lastCompletedRequestId
            last_completed_objective_slot = self._lastCompletedSlot
            last_objective_move_error = self._lastMoveError
            last_objective_move_started_at = self._lastMoveStartedAt
            last_objective_move_completed_at = self._lastMoveCompletedAt

        status = {
            "currentObjective": self._currentObjective,
            "isHomed": self._isHomed,

            "objectiveName": self._getCurrentObjectiveName(),
            "pixelsize": self._getCurrentPixelSize(),
            "NA": self._getCurrentNA(),
            "magnification": self._getCurrentMagnification(),
            "immersion": self._getCurrentImmersion(),
            "FOV": self._getCurrentFOV(),

            "availableObjectives": [0, 1],
            "slotConfigured": list(self._isSlotConfigured),
            "availableObjectivesNames": list(self._objectiveNames),
            "availableObjectivesPositions": list(self._objectivePositions),
            "availableObjectiveZPositions": list(self._zPositions),
            # the Z leveling of the last switch was refused or failed (None: fine)
            "lastFocusError": self._lastFocusError,
            # camera exposure (ms) and gain each slot was last used with (None: unknown)
            "availableObjectiveExposures": self._configManager.exposures,
            "availableObjectiveGains": self._configManager.gains,
            "availableObjectiveMagnifications": list(self._magnifications),
            "availableObjectiveNAs": list(self._NAs),
            "availableObjectivePixelSizes": per_slot_pixelsizes,

            # Legacy API aliases for x0, x1, z0, z1 (for frontend compatibility)
            "x0": self._objectivePositions[0] if len(self._objectivePositions) > 0 else None,
            "x1": self._objectivePositions[1] if len(self._objectivePositions) > 1 else None,
            "z0": self._zPositions[0] if len(self._zPositions) > 0 else None,
            "z1": self._zPositions[1] if len(self._zPositions) > 1 else None,

            # Motor configuration
            "homeDirection": self._configManager.homeDirection,
            "homePolarity": self._configManager.homePolarity,
            "homeSpeed": self._configManager.homeSpeed,
            "homeAcceleration": self._configManager.homeAcceleration,
            "moveSpeed": self._configManager.moveSpeed,

            # Detector info
            "detectorWidth": self._detectorWidth,
            "detectorHeight": self._detectorHeight,

            # Motor availability
            "hasMotor": self._hasMotor,
            "isActive": self._configManager.isActive,

            # Move request lifecycle
            "isMovingObjective": is_moving_objective,
            "pendingObjectiveRequestId": pending_objective_request_id,
            "pendingObjectiveTargetSlot": pending_objective_target_slot,
            "lastObjectiveRequestId": last_objective_request_id,
            "lastCompletedObjectiveRequestId": last_completed_objective_request_id,
            "lastCompletedObjectiveSlot": last_completed_objective_slot,
            "lastObjectiveMoveError": last_objective_move_error,
            "lastObjectiveMoveStartedAt": last_objective_move_started_at,
            "lastObjectiveMoveCompletedAt": last_objective_move_completed_at,

            # Current motor position (if available)
            "motorPosition": None,
            "zPosition": None,

            # Lens protection (getObjectiveGuard has the details)
            "guardEnabled": self._guard is not None and self._guard.enabled
        }

        # Get current motor positions from positioner if available
        if self._hasMotor and self._positioner is not None:
            try:
                positions = self._positioner.getPosition()
                if "A" in positions:
                    status["motorPosition"] = positions["A"]
                if "Z" in positions:
                    status["zPosition"] = positions["Z"]
            except Exception as e:
                self._logger.debug(f"Could not get motor position: {e}")

        return status

    # === SharedAttributes for metadata tracking ===
    
    def setSharedAttr(self, attr, value):
        """Set a shared attribute for metadata tracking."""
        self._commChannel.sharedAttrs[(_attrCategory, attr)] = value

    def _updateSharedAttrs(self):
        """Update all shared attributes with current objective state."""
        if self._currentObjective is None:
            return
        
        # Update objective metadata for the metadata hub
        self.setSharedAttr(_nameAttr, self._getCurrentObjectiveName())
        self.setSharedAttr(_magnificationAttr, self._getCurrentMagnification())
        self.setSharedAttr(_naAttr, self._getCurrentNA())
        self.setSharedAttr(_immersionAttr, self._getCurrentImmersion())
        self.setSharedAttr(_pixelSizeAttr, self._getCurrentPixelSize())
        self.setSharedAttr(_slotAttr, self._currentObjective)
        
        fov = self._getCurrentFOV()
        if fov:
            self.setSharedAttr(_fovUmAttr, fov)


# Metadata key constants for SharedAttributes
_attrCategory = 'Objective'
_nameAttr = 'Name'
_magnificationAttr = 'Magnification'
_naAttr = 'NA'
_immersionAttr = 'Immersion'
_pixelSizeAttr = 'PixelSizeUm'
_slotAttr = 'TurretIndex'
_fovUmAttr = 'FOVUm'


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

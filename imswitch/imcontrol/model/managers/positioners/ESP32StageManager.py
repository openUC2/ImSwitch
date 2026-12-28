"""A stage on a UC2 board (uc2rest.Motor, uc2-esp32 DOCS/SERIAL_PROTOCOL.md).

Two frames, both in µm: the device frame counts from the end switches, and has the travel
limits; the user frame is that minus the stage offset, and is what the outside sees
(``move``, ``getPosition``, ``position``).

Every motion goes the same way: checked and sent under ``_guardMutex`` (GuardedStage.py), as
absolute device positions (``_moveDevice``, ``_send``), and it is over when the board says so.
"""
import threading
import time

import numpy as np
from uc2rest import NoAnswer, Refused, UC2Error

from imswitch.imcommon.model import initLogger
from .GuardedStage import _Way, ARRIVED_UM, GUARD_REASON, JOG_REACH_UM, GuardedStageMixin
from .PositionerManager import PositionerManager, StageLimitError

MAX_ACCEL = 1000000
FOLLOW_S = 0.2      # how often the board is asked where an axis is that moves
# Minimum distance (µm) Z is lifted out of the bottom before XY are homed, so the
# stage cannot knock the objective into the sample during the homing sweep.
MIN_SAFE_Z_LIFT_HOMING = 3000
# Default TMC stepper-driver parameters. Applied on launch and used as the value
# the frontend reads back: the master cannot read the driver of a motor board.
#
# These defaults favour MAX TORQUE / SPEED over silent running:
#  - rms_current high (torque scales with current; raise toward the motor's rated
#    RMS — ~1.2 A suits a typical NEMA17; too high overheats the driver/motor).
#  - semin = 0 disables CoolStep, so the driver always delivers the full run
#    current instead of throttling it back at low load (max holding/moving torque).
#  - spreadCycle chopper (toff/blank_time) rather than stealthChop — set in
#    firmware; stealthChop is quieter but gives less torque at speed.
TMC_DEFAULTS = {
    "msteps": 16,         # microsteps (must match the stepSize calibration)
    "rms_current": 1200,  # mA RMS — raise toward the motor's rated current for more torque
    "sgthrs": 10,         # StallGuard threshold (sensorless homing)
    "semin": 0,           # 0 = CoolStep OFF -> always full current (max torque)
    "semax": 0,           # CoolStep upper threshold (unused when semin = 0)
    "blank_time": 24,     # spreadCycle comparator blank time
    "toff": 3,            # spreadCycle off time (chopper enabled)
}
# Firmware stepper ids (uc2-esp32 enum Stepper: A=0, X=1, Y=2, Z=3, B..G=4..9; ids >= 4 are
# usually CAN satellites). A setup adds or remaps names with managerProperties "axisIds",
# e.g. {"B": 4, "T": 5}; the legacy "axisOrder" lists the ids of A, X, Y, Z.
DEFAULT_AXIS_IDS = {"A": 0, "X": 1, "Y": 2, "Z": 3, "B": 4, "C": 5, "D": 6, "E": 7, "F": 8, "G": 9}
SCAN_IDS = {"X": 1, "Y": 2, "Z": 3}     # the motors a stage scan of the board drives


class ESP32StageManager(GuardedStageMixin, PositionerManager):
    def __init__(self, positionerInfo, name, **lowLevelManagers):
        super().__init__(positionerInfo, name, initialPosition={axis: 0 for axis in positionerInfo.axes}, initialSpeed={axis: 0 for axis in positionerInfo.axes})
        self._rs232manager = lowLevelManagers['rs232sManager'][positionerInfo.managerProperties['rs232device']]
        self._commChannel = lowLevelManagers['commChannel']
        self.__logger = initLogger(self, instanceName=name)
        self._name = name
        # Grab motor object
        self._motor = self._rs232manager._esp32.motor
        self._jogs = {}     # {axis: guardAsk() of its jog}, until it was stopped or another motion came
        self._homingCallbacks, self._scanCallbacks, self._strobeCallbacks = [], [], []
        mp = positionerInfo.managerProperties

        # Axis name -> firmware stepperid. Several stages can share one board (e.g. the
        # XYZ stage and a CAN satellite with axes B-E) as long as their ids differ:
        # every call into uc2rest passes ids, never names.
        self.axisOrder = mp.get('axisOrder', [0, 1, 2, 3])
        self.axisIds = dict(DEFAULT_AXIS_IDS)
        self.axisIds.update(zip(("A", "X", "Y", "Z"), self.axisOrder))
        self.axisIds.update({str(k).upper(): int(v) for k, v in mp.get('axisIds', {}).items()})

        # Dual Axis if we have A and Z to drive the motor
        self.isDualAxis = mp.get("isDualaxis", False)
        # CoreXY geometry: X and Y each move both belts
        self.isCoreXY = mp.get('isCoreXY', False)
        # Axes this stage configures: the setup's axes, plus A (the second Z motor) on a dual-axis stage
        self._axes = list(positionerInfo.axes) + (["A"] if self.isDualAxis and "A" not in positionerInfo.axes else [])
        unknown = [ax for ax in self._axes if ax not in self.axisIds]
        if unknown:
            raise ValueError(f"{name}: no stepperid for axes {unknown}; add them to managerProperties.axisIds")
        self._position = {ax: 0.0 for ax in self._axes}

        def perAxis(key, default):
            # per-axis setup values are named <key><axis>, e.g. stepsizeX, homeSpeedB
            return {ax: mp.get(f'{key}{ax}', default) for ax in self._axes}

        # global offset (i.e. difference between stage zero and device zero)
        self.stageOffsetPositions = {ax: positionerInfo.stageOffsets.get(f'stageOffsetPosition{ax}', 0) for ax in self._axes}
        # orders the board's position reports and offset changes (_setOffset)
        self._frameLock = threading.RLock()

        # Calibrated stepsizes in µm/step
        self.stepSizes = perAxis('stepsize', 1)
        if self.isDualAxis and "Z" in self.stepSizes:
            self.stepSizes["A"] = self.stepSizes["Z"]

        # Travel limits (no-go area) in µm, DEVICE frame, checked by move() and the jog
        # when limit<axis>enabled is set; measured by the FRAME calibration (probeTravelEnd)
        self._initTravelLimits(mp, self._axes)
        # Hardware hard limits - enable physical endstop protection per axis (default True)
        self.hardLimitsEnabled = perAxis('hardLimitsEnabled', True)

        # maximum / default speed and acceleration per axis
        self.maxSpeed = perAxis('maxSpeed', 10000)
        self._speed = {ax: mp.get(f'speed{ax}', mp.get(f'initialSpeed{ax}', 10000)) for ax in self._axes}
        self.acceleration = {ax: MAX_ACCEL for ax in self._axes}

        self.sampleLoadingPositions = perAxis('sampleLoadingPosition', 0)

        # transportation position - stage is moved here so the locking
        # blocks can be bolted on before shipping. Loaded from the setup JSON and
        # persisted back via PositionerController.setTransportPosition.
        self.transportPositions = {ax: mp.get(f'transportPosition{ax}', {"X": 65000, "Y": 40000}.get(ax, 0)) for ax in self._axes}

        # move z before homing? Sign encodes the safe (away-from-sample) direction.
        # The frame-homing procedure always lifts Z by at least MIN_SAFE_Z_LIFT_HOMING
        # before homing XY so the stage cannot drive the objective into the sample.
        self._safeDistanceZHoming = mp.get('safeDistanceZHoming', 0)

        # frame-homing runtime state (observable by the frontend)
        self._frameHomingThread = None
        self._frameHomingState = {
            "active": False,
            "cancelled": False,
            "phase": "idle",
            "axes": {"Z": "idle", "X": "idle", "Y": "idle", "A": "idle"},
            "message": "",
        }

        # Z-stage synchronisation runtime state. The two Z motors can drift apart
        # if one loses steps; this procedure drives Z into the mechanical stop to
        # mechanically re-sync them. The 'out' direction always follows the Z home
        # direction; only the default travel distance comes from config.
        self._zSyncThread = None
        self._zSyncDefaultSteps = mp.get('zSyncSteps', 10000)
        self._zSyncState = {
            "active": False,
            "cancelled": False,
            "phase": "idle",
            "message": "",
            "steps": self._zSyncDefaultSteps,
        }

        # Homing per axis: endstop homing in the firmware ("enabled") or a blind
        # move of "steps"; "hard" = home, ram the mechanical stop to square dual
        # motors, back off, re-home ("onStart": home when ImSwitch starts)
        self.homeParams = {}
        for ax in self._axes:
            self.setHomeParametersAxis(axis=ax, speed=mp.get(f'homeSpeed{ax}', 15000),
                                       direction=mp.get(f'homeDirection{ax}', -1),
                                       endstoppolarity=mp.get(f'homeEndstoppolarity{ax}', 1),
                                       endposrelease=mp.get(f'homeEndposRelease{ax}', 0),
                                       timeout=mp.get(f'homeTimeout{ax}', 20000))
            self.homeParams[ax].update(enabled=mp.get(f'home{ax}enabled', False),
                                       onStart=mp.get(f'homeOnStart{ax}', 0),
                                       steps=mp.get(f'homeSteps{ax}', 0),
                                       hard=mp.get(f'homeHard{ax}', False))

        # TMC settings per axis: the setup's values override the defaults. This cache is what the
        # frontend reads back; the axes that the setup has values for get them now.
        self._tmcSettings = {ax: {key: mp.get(f'{key}{ax}', default) for key, default in TMC_DEFAULTS.items()}
                             for ax in self._axes}
        # The gamepad's direction and speed per axis, likewise
        self._joystickSettings = {ax: bool(v) for ax, v in perAxis('joystickInverted', False).items()}
        self._speedMultiplier = perAxis('speedMultiplier', 1)

        for ax in self._axes:
            self.setupMotor(ax)
        self.is_enabled = mp.get('isEnable', True)
        self.enableauto = mp.get('enableauto', True)
        self._applyAtStart("the motors on", self.enalbeMotors, self.is_enabled, self.enableauto)
        for ax in self._axes:
            if mp.get(f'msteps{ax}') is not None:
                self._applyAtStart(f"the driver of {ax}", self.setupMotorDriver, ax, **self._tmcSettings[ax])
            if mp.get(f'joystickInverted{ax}') is not None:
                self._applyAtStart(f"the gamepad direction of {ax}", self._motor.set_joystick_direction,
                                   self.axisIds[ax], self._joystickSettings[ax])
            if mp.get(f'speedMultiplier{ax}') is not None:
                self._applyAtStart(f"the gamepad speed of {ax}", self._motor.set_speed_multiplier,
                                   self.axisIds[ax], self._speedMultiplier[ax])
            self._applyAtStart(f"the end switches of {ax}", self._setHardLimits, ax, self.hardLimitsEnabled[ax])

        # get bootup position and write to GUI
        self.getPosition()
        # every stage on this board gets the positions of all its motors
        self._motor.register_callback(self._name, self._onPosition)
        self._moving = threading.Event()
        threading.Thread(target=self._follow, name=f"{name} positions", daemon=True).start()

        # save z-position prior to homing
        self._zPositionPriorHoming = self._position.get("Z", 0)

        # optional: home on startup
        onStart = [ax for ax in self._axes if self.homeParams[ax]["onStart"]]
        if self.homingLock and (onStart or mp.get('frameHomeOnStart', 0)):
            self.__logger.warning(f"Not homed at start: {self.homingLock}")
            onStart = []
        for ax in onStart:
            self._homeAxis(ax)
            time.sleep(0.5)

        # do frame homing if enabled
        if mp.get('frameHomeOnStart', 0) and not self.homingLock:
            self.frameHomingProcedure(False)

    # ------------------------------------------------------------------ #
    # Settings of the motors
    # ------------------------------------------------------------------ #

    def _applyAtStart(self, what, send, *args, **kwargs):
        """One setting that the board does not take must not cost the others, or the stage."""
        try:
            send(*args, **kwargs)
        except UC2Error as e:
            self.__logger.warning(f"Could not set {what}: {e}")

    def setHomeParametersAxis(self, axis, speed, direction, endstoppolarity, endposrelease, timeout=None):
        self.homeParams.setdefault(axis, {}).update(
            speed=speed, direction=1 if direction > 0 else -1, endstoppolarity=endstoppolarity,
            endposrelease=endposrelease, timeout=timeout)

    def setAxisOrder(self, order=[0,1,2,3]):
        """Legacy: order lists the stepperids of A, X, Y, Z."""
        self.axisOrder = list(order)
        self.setAxisIds(dict(zip(("A", "X", "Y", "Z"), order)))

    def setAxisIds(self, ids):
        self.axisIds.update({str(k).upper(): int(v) for k, v in ids.items()})
        for ax in self._axes:
            self.setupMotor(ax)

    def enalbeMotors(self, enable=None, enableauto=None):
        """
        enable - Enable Motors (i.e. switch on/off power to motors)
        enableauto - Enable automatic motor power off after motors are not used for a while; will be turned on automatically
        """
        self._motor.set_motor_enable(enable=enable, enableauto=enableauto)

    def setEnabled(self, is_enabled):
        self.enalbeMotors(enable=is_enabled)
        self.is_enabled = is_enabled

    def setupMotor(self, axis):
        self._motor.setup_motor(self.axisIds[axis], self.stepSizes[axis])

    def _setHardLimits(self, axis, enabled):
        """The end switches stop ``axis`` in every motion. The level of the pressed switch is the one
        for homing."""
        self._motor.set_hard_limits(self.axisIds[axis], enabled=enabled,
                                    polarity=int(self.homeParams[axis]["endstoppolarity"]))
        self.hardLimitsEnabled[axis] = enabled

    def setupMotorDriver(self, axis="X", **settings):
        """``settings``: those of TMC_DEFAULTS, None: as it is."""
        axis = axis.upper()
        settings = {key: value for key, value in settings.items() if value is not None}
        self._motor.set_tmc_parameters(axis=self.axisIds[axis], **settings)
        self._tmcSettings.setdefault(axis, dict(TMC_DEFAULTS)).update(settings)

    def setSpeed(self, speed, axis=None):
        # TODO: Map that to the JSON!
        if speed is None:
            return
        if axis is None:
            for ax in self._speed:
                self._speed[ax] = speed
        else:
            self._speed[axis] = speed

    # ------------------------------------------------------------------ #
    # Where the axes are
    # ------------------------------------------------------------------ #

    def _motorsOf(self, axis):
        """The stepperids that move with ``axis``: both belts of a CoreXY stage, both Z motors of a
        dual-axis one."""
        names = [axis]
        if self.isCoreXY and axis in ("X", "Y"):
            names = ["X", "Y"]
        elif self.isDualAxis and axis == "Z":
            names = ["Z", "A"]
        return [self.axisIds[ax] for ax in names]

    def _reported(self):
        """{axis: device µm}, as the board reported last. An axis whose motor board has not reported
        since it started is not in it."""
        reported = self._motor.position
        found = {ax: reported.get(self.axisIds[ax]) for ax in self._axes}
        if self.isCoreXY:
            belts = found.pop("X"), found.pop("Y")
            if None not in belts:
                found["X"], found["Y"] = self._motor.cartesian2corexy(*belts)       # its own inverse
        return {ax: float(v) for ax, v in found.items() if v is not None}

    def _sync(self):
        """Brings the cached user positions up to date: the newest reports with the newest offset."""
        with self._frameLock:
            self._position.update({ax: v - self.stageOffsetPositions[ax] for ax, v in self._reported().items()})

    def _onPosition(self, _):
        """uc2rest: the board has reported a new position."""
        self._sync()
        self._emitPosition()

    def _emitPosition(self):
        """Send the cached user positions (µm) to the UI (sigUpdateMotorPosition)."""
        self._commChannel.sigUpdateMotorPosition.emit({self._name: dict(self._position)})

    def _follow(self):
        """While an axis moves the board is asked where it is, for the UI: on its own it only tells
        where one came to rest."""
        while self._moving.wait():
            self._moving.clear()
            while any(map(self._isMoving, self._axes)):
                time.sleep(FOLLOW_S)
                try:
                    self._motor.state()
                except UC2Error as e:
                    self.__logger.debug(f"No positions of the moving axes: {e}")

    def _look(self, axes):
        """Asks the board where ``axes`` are now. StageLimitError when it does not say."""
        try:
            state = self._motor.state()
        except UC2Error as e:
            raise self._refused("The board does not say where the axes are", e) from e
        silent = [ax for ax in axes if not all(state.get(motor) and state[motor].fresh and state[motor].position is not None
                                               for motor in self._motorsOf(ax))]
        if silent:
            raise self._limitBlocked(f"The motor board of {'/'.join(silent)} does not say where the axis is. Is it "
                                     "connected?", reason="unreachable", axis=silent[0])

    def _refused(self, what, error, axis=None):
        """The board said no, or nothing: tells the UI and returns the error to raise."""
        return self._limitBlocked(f"{what}: {error}", reason=getattr(error, "error", "unreachable"), axis=axis)

    def getPosition(self):
        """The user positions, asked from the board."""
        try:
            self._motor.state()
        except UC2Error as e:
            self.__logger.warning(f"The board does not say where the axes are, these are the last known positions: {e}")
        self._sync()
        return dict(self._position)

    def get_abs(self, axis):
        return self._position[axis]

    def getDevicePositionAxis(self, axis="X"):
        """Live raw device position for one axis (no offset applied).

        Reads directly from the ESP32 firmware; the firmware preserves position
        across software restarts (steps survive reboot) so this is the stable
        reference for offset calibration. Raises when the board does not say.
        """
        self._look([axis])
        return self._reported()[axis]

    def isAxisHomed(self, axis: str):
        """The board's word whether ``axis`` was homed since its motor board started: True, False,
        or None when it does not say. After such a start A counts from 0 again, which is the 20x's
        slot on the FRAME: without asking, the turret's slot came from that number (2026-12-22, the
        4x in place taken for the 20x)."""
        try:
            state = self._motor.state().get(self.axisIds[axis])
        except UC2Error:
            return None
        return None if state is None or state.position is None else state.homed

    # what the lens protection needs to know (GuardedStage.py)

    def _device(self, axis):
        return self._reported().get(axis, super()._device(axis))

    def _isMoving(self, axis):
        moving = self._motor.moving
        return any(moving.get(motor) for motor in self._motorsOf(axis))

    def _zLost(self):
        return self._motor.homed.get(self.axisIds["Z"]) is False

    def _homeSide(self, axis):
        hp = self.homeParams[axis]      # steps: µm of this axis; direction: that of the motor
        return int(np.sign(hp["steps"] or hp["direction"] * self.stepSizes[axis]))

    def _guardLook(self):
        self._look(self._guardAxes)
        for ax, way in list(self._ways.items()):    # a motion without an answer: did it start?
            if way.motion is None and not (self._isMoving(ax) and
                                           way.lo - ARRIVED_UM <= self._device(ax) <= way.hi + ARRIVED_UM):
                del self._ways[ax]

    # ------------------------------------------------------------------ #
    # Moves
    # ------------------------------------------------------------------ #

    @property
    def combinedAxes(self):
        """Firmware moves X/Y (and X/Y/Z) as one coordinated motion; Z/A
        together for an objective switch (turret and focus arrive together)."""
        return ["XY", "XYZ", "ZA"]

    def move(self, value=0, axis="X", is_absolute=False, is_blocking=True, acceleration=None, speed=None, timeout=None):
        '''
        Move the motor to a new position
        :param value: The new position (µm); a tuple for a combined axis ("XY", "XYZ")
        :param axis: The axis to move: one of this stage's axes ("X", "B", ...) or a combined axis
        :param is_absolute: If True, the motor will move to the absolute position given by value. If False, the motor will move by the amount given by value.
        :param is_blocking: If True, the function will block until the motor has come to rest. If False, the function will return as soon as the board has accepted the move.
        :param acceleration: The acceleration to use for the move (one value or a tuple). If None, the default acceleration for the axis will be used.
        :param speed: The speed to use for the move (one value or a tuple). If None, the default speed for the axis will be used.
        :param timeout: The maximum time (s) to wait, None: as long as it moves. If the motor still moves after this time, a TimeoutError will be raised.
        :return: how the move ended: "reached", or the board's word for what kept it from that ("stopped", "limit", "replaced", "error"). None when it was not waited for.
        A move that must not start, or that the board does not start, raises StageLimitError.
        '''
        axes = list(axis) if axis in self.combinedAxes else [axis]
        if any(ax not in self._axes for ax in axes):
            self.__logger.error(f'Wrong axis {axis}: this stage has {self._axes} and {self.combinedAxes}')
            return

        def perMove(v, default):
            if v is None:
                return {ax: default[ax] for ax in axes}
            return dict(zip(axes, v if isinstance(v, (list, tuple, np.ndarray)) else [v] * len(axes)))

        values = dict(zip(axes, value if len(axes) > 1 else [value]))
        speeds = perMove(speed, self.speed)
        if any(s <= 0 for s in speeds.values()):
            self.__logger.error(f'Speed for {axis} has to be > 0')
            return
        if is_absolute:
            targets = {ax: v + self.stageOffsetPositions[ax] for ax, v in values.items()}
        else:
            targets = {ax: v for ax, v in values.items() if v}
            if not targets:
                return "reached"
        try:
            motion = self._moveDevice(targets, speeds, perMove(acceleration, self.acceleration),
                                      is_absolute=is_absolute, limited=True, timeout=timeout)
        except StageLimitError as e:
            self.__logger.warning(str(e))
            raise
        return self._ended(motion, timeout) if is_blocking else None

    def _moveDevice(self, targets, speed, acceleration=None, is_absolute=True, asked=None, limited=False, guarded=True, timeout=None):
        """Starts a move {axis: device µm} and returns uc2rest's Move; ``_ended`` waits for it.

        speed, acceleration: {axis: value} or one value for all.
        asked: guardAsk() of the procedure this move is a part of: a Stop since then calls it off.
        limited: only within the travel limits.
        guarded: with the lens protection. It may make two moves of it, the lens back first: then this
            waits for the first one (``timeout``).
        StageLimitError when it must not start, or the board does not start it.
        """
        if asked is None:
            asked = self.guardAsk()
        with self._guardMutex:
            if not is_absolute:
                start = self._whereFrom(targets)
                targets = {ax: start[ax] + v for ax, v in targets.items()}
            if limited:
                self.checkTravelLimits(targets)
            legs = self.guardLegs(targets) if guarded else [targets]
            motion = self._startMove(legs[0], speed, acceleration, asked)
        for before, leg in zip(legs, legs[1:]):
            if self._ended(motion, timeout) != "reached" or self.guardCalledOff(asked, targets):
                raise self._limitBlocked(f"{'/'.join(leg)} not moved: {'/'.join(before)} had to go first and was "
                                         "stopped. Lens protection, Objective page.", reason=GUARD_REASON, axis="Z")
            with self._guardMutex:      # something else may have moved meanwhile
                self.checkGuard(leg)
                motion = self._startMove(leg, speed, acceleration, asked)
        return motion

    def _whereFrom(self, axes):
        """Where a relative move of ``axes`` starts (device µm): where they are going at the moment, or
        stand."""
        start = {ax: way.goal for ax, way in self._ways.items() if ax in axes and way.motion is not None
                 and way.goal is not None and not way.over and not self.guardCalledOff(way.asked, [ax])}
        standing = [ax for ax in axes if ax not in start]
        if standing:
            self._look(standing)
            reported = self._reported()
            start.update({ax: reported[ax] for ax in standing})
        return start

    def _startMove(self, targets, speed, acceleration, asked, goal=True):
        """Sends a move {axis: device µm} that was checked, under the mutex. Not ``goal``: a jog, which
        will be stopped on the way."""
        def each(values):
            return dict(values) if isinstance(values, dict) else dict.fromkeys(targets, values)
        motors, speeds, accelerations = dict(targets), each(speed), each(acceleration)
        if self.isCoreXY and ("X" in targets or "Y" in targets):    # both belts move for X and for Y
            place = {**self._whereFrom([ax for ax in ("X", "Y") if ax not in targets]), **targets}
            motors["X"], motors["Y"] = self._motor.cartesian2corexy(place["X"], place["Y"])
            for values in (speeds, accelerations):
                values["X"] = values["Y"] = values.get("X", values.get("Y"))
        if self.isDualAxis and "Z" in targets:
            for values in (motors, speeds, accelerations):
                values["A"] = values["Z"]
        ids = self.axisIds
        return self._send(targets, asked, lambda unless: self._motor.move(
            {ids[ax]: v for ax, v in motors.items()}, speed={ids[ax]: speeds[ax] for ax in motors},
            acceleration={ids[ax]: accelerations[ax] for ax in motors}, wait=False, unless=unless), targets if goal else {})

    def _send(self, way, asked, start, goals={}):
        """Starts a motion that was checked, under the mutex: ``start(unless)`` sends it.

        way: {axis: device µm or (lo, hi)}, where it may go; that counts for what is checked from now
        on, until the board says that the motion is over. goals: {axis: where it ends}, if it is known.
        """
        before = dict(self._ways)
        self._ways.update({ax: _Way(*self._reach(ax, way), asked, goals.get(ax)) for ax in way})
        try:
            motion = start(lambda: self.guardCalledOff(asked, way))
        except NoAnswer as e:       # it may move: the way counts until the board says that it stands
            raise self._refused(f"Nobody knows whether {'/'.join(way)} moves", e, next(iter(way), None)) from e
        except Refused as e:
            self._ways = before
            raise self._refused(f"{'/'.join(way)} not moved", e, next(iter(way), None)) from e
        except ValueError:
            self._ways = before
            raise
        if self._neverSent(motion):
            self._ways = before
            raise StageLimitError(f"{'/'.join(way)} not moved: stopped before the move began.", "stopped")
        self._ways.update({ax: self._ways[ax]._replace(motion=motion) for ax in way})
        for ax in way:
            if ax in before and self._jogs.get(ax) is before[ax].asked:     # that jog is over
                self._jogs.pop(ax, None)
        self._moving.set()
        return motion

    @staticmethod
    def _neverSent(motion):
        """A Stop came first."""
        return motion.end == "stopped" and not motion.positions

    def _ended(self, motion, timeout=None):
        """Waits until a motion is over, and returns how it ended."""
        try:
            end = motion.wait(timeout)
        except NoAnswer as e:
            raise self._refused("Nobody knows where the axes stand", e) from e
        finally:
            self._sync()
        if end != "reached":
            self.__logger.warning(f"A move ended with {end!r}, at {dict(self._position)}")
        return end

    def _go(self, targets, speed, asked, **kwargs):
        """A move that a procedure waits for, and cannot go on without."""
        self._must(f"The move of {'/'.join(targets)}", self._ended(self._moveDevice(targets, speed, asked=asked, **kwargs)))

    @staticmethod
    def _must(what, end):
        if end != "reached":
            raise StageLimitError(f"{what} ended with {end!r}", str(end))

    # ------------------------------------------------------------------ #
    # Jogs and Stop
    # ------------------------------------------------------------------ #

    def moveForeverByAxis(self, speed=0, axis="X", is_stop=False):
        self.moveForever(speed={axis: speed}, is_stop=is_stop)

    def moveForever(self, speed=(0, 0, 0, 0), is_stop:bool=False):
        """speed: {axis: speed} or the legacy tuple (A, X, Y, Z). A speed of 0 ends a jog of that
        axis, is_stop ends whatever moves the axes.

        An axis with travel limits enabled, or one that would bring a lens too close to the
        sample, jogs as an absolute move to the limit in the direction of travel, so it stops
        there. The board's own gamepad jogs in the firmware and is not limited here.
        """
        if not isinstance(speed, dict):
            speed = dict(zip(("A", "X", "Y", "Z"), speed))
        speed = {ax: v for ax, v in speed.items() if ax in self._axes}
        ended = [ax for ax, v in speed.items() if is_stop or not v and ax in self._jogs]
        jogs = {} if is_stop else {ax: v for ax, v in speed.items() if v}
        asked = self.guardAsk()
        self._jogs.update(dict.fromkeys(jogs, asked))       # an older one that still waits will not start
        if ended:       # first: it must not wait for the checks of the others
            self._stopAxes(ended)
        for ax, v in jogs.items():
            try:
                self._jog(ax, v, asked)
            except StageLimitError as e:        # the UI was told
                self.__logger.warning(str(e))

    def _jog(self, axis, speed, asked):
        with self._guardMutex:
            if self._jogs.get(axis) is not asked:
                return      # let go meanwhile, or a newer one came
            end = self._jogEnd(axis, speed, self.guardJogEnd(axis, speed))
            if np.isfinite(end):
                if (end - self._guardRange(axis)[0 if speed > 0 else 1]) * speed <= 0:
                    raise self._limitBlocked(f"{self._name} {axis}: at the travel limit {end:.0f} µm (device frame), "
                                             "jog refused", axis=axis)
                self._startMove({axis: end}, abs(speed), None, asked, goal=False)
                return
            speeds = dict.fromkeys(self._motorsOf(axis), speed)
            if self.isCoreXY and axis in ("X", "Y"):
                belts = self._motor.cartesian2corexy(*((speed, 0) if axis == "X" else (0, speed)))
                speeds = dict(zip(self._motorsOf(axis), belts))
            self._send({axis: self._device(axis) + np.sign(speed) * JOG_REACH_UM}, asked,
                       lambda unless: self._motor.jog(speeds, unless=unless))

    def _jogEnd(self, axis, speed, guardEnd=None) -> float:
        """Where a jog ends (device µm): the travel limit or ``guardEnd`` (where a lens has to
        stop), the nearer; ±inf: nowhere."""
        end = np.sign(speed) * np.inf
        if self.limitEnabled.get(axis):
            end = self.maxPos[axis] if speed > 0 else self.minPos[axis]
        if guardEnd is not None:
            end = min(end, guardEnd) if speed > 0 else max(end, guardEnd)
        return end

    def forceStop(self, axis):
        self._stopAxes([axis] if axis in self._axes else self._axes)

    def stopAll(self):
        self._stopAxes(self._axes)

    def _stopAxes(self, axes):
        """Stops ``axes``, and what was asked for before and waits to move them will not start. Waits
        for nothing but the board. StageLimitError when it does not confirm that they stand."""
        jogs = {ax: self._jogs.get(ax) for ax in axes}
        self._stops.update({ax: object() for ax in axes})
        try:
            self._motor.stop([motor for ax in axes for motor in self._motorsOf(ax)])
        except UC2Error as e:
            raise self._refused(f"The Stop of {'/'.join(axes)} was not confirmed", e, axes[0]) from e
        for ax, jog in jogs.items():
            if self._jogs.get(ax) is jog:
                self._jogs.pop(ax, None)

    # ------------------------------------------------------------------ #
    # Homing
    # ------------------------------------------------------------------ #

    def _sweep(self, axis, distance, speed, asked):
        """Drives ``axis`` by ``distance`` (µm) whatever its limits: into the end switch, or a
        mechanical stop. Waits for it, and returns how it ended."""
        with self._guardMutex:
            self.checkGuardSweep(axis, np.sign(distance))
            motion = self._moveDevice({axis: distance}, speed, is_absolute=False, asked=asked, guarded=False)
        return self._ended(motion)

    def probeTravelEnd(self, axis, maxUm, speed=None, backoffUm=500.0):
        """Measure where an axis' far end switch is (FRAME calibration).

        Drives ``axis`` up to ``maxUm`` away from its home switch with the firmware hard
        limit on: the end switch stops the motor there. Then backs off ``backoffUm``
        (the firmware allows moves away from a tripped switch; leaving it clears the
        lockout). Bypasses the travel limits: the old ones may be wrong.
        Returns (start, end) in the device frame (µm); end is None when the axis ran
        the full distance without a switch. Call with the axis homed and Z retracted.
        """
        if not self.hardLimitsEnabled.get(axis):
            raise RuntimeError(f"hard limits are off for {axis} (hardLimitsEnabled{axis}): "
                               "without them the probe would ram the mechanical stop")
        if self.isCoreXY:
            raise RuntimeError("travel probing is not supported on CoreXY stages")
        speed, away, asked = speed or self.homeParams[axis]["speed"], -self._homeSide(axis), self.guardAsk()
        start = self.getDevicePositionAxis(axis)
        ended = self._sweep(axis, away * maxUm, speed, asked)
        if ended != "limit":
            self._must(f"The search for the end switch of {axis}", ended)
        end = self.getDevicePositionAxis(axis)
        self._go({axis: -away * backoffUm}, speed, asked, is_absolute=False)
        return start, (end if ended == "limit" else None)

    def doHome(self, axis, isBlocking=False, homeDirection=None, homeSpeed=None, homeEndstoppolarity=None, homeEndposRelease=None, homeTimeout=None, hardHome=None):
        if axis in self.homeParams:
            return self._homeAxis(axis, isBlocking, hardHome)

    def _homeAxis(self, axis, isBlocking=False, hardHome=None, asked=None):
        """Home one axis, as the setup says. Returns how that ended ("reached", "timeout",
        "stopped", ...); None when it is not waited for, or the axis has no homing.
        StageLimitError while homing is locked, and when it must not or does not start."""
        self.checkHoming()
        hp = self.homeParams[axis]
        if not hp["enabled"] and not hp["steps"]:
            self.__logger.info(f"No homing parameters set for {axis} axis or not enabled in settings.")
            return None
        if asked is None:
            asked = self.guardAsk()
        side, speed = self._homeSide(axis), hp["speed"]
        # move z prior to homing X/Y?
        if axis in ("X", "Y") and self._safeDistanceZHoming != 0 and "Z" in self.homeParams:
            z = self._zPositionPriorHoming + self._safeDistanceZHoming + self.stageOffsetPositions["Z"]
            self._go({"Z": z}, self.homeParams["Z"]["speed"], asked, limited=True)
        if hp["steps"]:
            # no end switch: move by homeSteps into the mechanical stop, release, call that 0
            self._must(f"Homing {axis}", self._sweep(axis, hp["steps"], speed, asked))
            if hp["endposrelease"]:
                self._go({axis: -side * abs(hp["endposrelease"])}, speed, asked, is_absolute=False)
            self._motor.set_position(self.axisIds[axis], 0)
            ended = "reached"
        else:
            hard = hp["hard"] if hardHome is None else hardHome
            with self._guardMutex:
                self.checkGuardSweep(axis, side)
                release = self._homeRelease(axis)       # motor steps
                here, there = self._device(axis), release * self.stepSizes[axis]
                # it may be anywhere, but not farther from the switch than now or at the end
                way = (min(0.0, here - JOG_REACH_UM), max(0.0, here + JOG_REACH_UM))
                if axis == "Z":
                    way = (here - JOG_REACH_UM, there) if side < 0 else (there, here + JOG_REACH_UM)
                motion = self._send({axis: way}, asked, lambda unless: self._motor.home(
                    self.axisIds[axis], speed=speed, direction=hp["direction"], timeout=(hp["timeout"] or 20000) / 1000,
                    polarity=hp["endstoppolarity"], offset=release, hard=bool(hard), wait=False,
                    on_end=self._homingEnded, unless=unless))
            ended = self._ended(motion) if isBlocking else None
        if axis == "Z":
            self._zPositionPriorHoming = 0
        return ended

    def _homeRelease(self, axis):
        """Where ``axis`` stops after homing, in motor steps from its end switch."""
        hp = self.homeParams[axis]
        release = hp["endposrelease"]
        if axis == "Z":     # not where a lens could be too close
            release = self.guardCapZ(release * self.stepSizes[axis]) / self.stepSizes[axis]
        if release * hp["direction"] > 0:
            self.__logger.warning(f"{axis} stays at its end switch after homing: homeEndposRelease{axis} = "
                                  f"{hp['endposrelease']} points into it")
            return 0
        return int(release)

    def _homingEnded(self, motion):
        if motion.end == "reached":
            for callback in self._homingCallbacks:
                callback()

    def register_homing_callback(self, on_homed_fct):
        """``on_homed_fct()`` is called whenever the board has homed an axis."""
        self._homingCallbacks.append(on_homed_fct)

    # per-axis shortcuts used by other controllers
    def home_x(self, isBlocking=False, *args, **kwargs):
        return self._homeAxis("X", isBlocking)

    def home_y(self, isBlocking=False, *args, **kwargs):
        return self._homeAxis("Y", isBlocking)

    def home_z(self, isBlocking=False, *args, hardHome=None, **kwargs):
        return self._homeAxis("Z", isBlocking, hardHome)

    def home_a(self, isBlocking=False, *args, **kwargs):
        return self._homeAxis("A", isBlocking)

    # ------------------------------------------------------------------ #
    # Stage offset
    # ------------------------------------------------------------------ #

    def setStageOffsetAxis(self, knownPosition=0, currentDevicePosition=None,
                            knownOffset=None, axis="X"):
        """Set the stage offset for one axis using the canonical contract.

        ``offset = currentDevicePosition - knownPosition`` so that the user
        coordinate equals ``knownPosition`` at the current physical place.
        ``currentDevicePosition`` is provided by the controller to avoid a
        race with asynchronous position updates; falling back to a live read
        is only a convenience for direct callers.
        """
        if knownOffset is not None:
            offset = float(knownOffset)
        else:
            if currentDevicePosition is None:
                currentDevicePosition = self.getDevicePositionAxis(axis)
            offset = float(currentDevicePosition) - float(knownPosition)
        self._setOffset(axis, offset)
        self.__logger.info(
            f"Set offset for {axis} axis to {offset} um "
            f"(device={currentDevicePosition}, known={knownPosition}, knownOffset={knownOffset})."
        )

    def resetStageOffsetAxis(self, axis="X"):
        """Reset the stage offset for the given axis to 0."""
        self.__logger.info(f"Resetting stage offset for {axis} axis.")
        self._setOffset(axis, 0)

    def _setOffset(self, axis, offset):
        """Store the stage offset of ``axis`` (device - user, µm) and show the position in the
        new frame."""
        with self._frameLock:
            self.stageOffsetPositions[axis] = offset
            self._sync()
        self._emitPosition()

    def getStageOffsetAxis(self, axis:str="X"):
        """ Get the current stage offset for a given axis.
        If no axis is given, the current stage is used.
        """
        try:
            return self.stageOffsetPositions[axis]
        except KeyError:
            self.__logger.error(f"Axis {axis} not found in stageOffsetPositions.")
            return 0

    # ------------------------------------------------------------------ #
    # Stage scan: the board goes from place to place and triggers the camera
    # ------------------------------------------------------------------ #

    def start_stage_scanning(self, xstart=None, xstep=1, nx=100,
                             ystart=None, ystep=1, ny=100,
                             zstart=None, zstep=0, nz=1,
                             tsettle=0.1, tExposure=50, illumination=None, led=None,
                             speed=20000, acceleration=None, tTrig=None):
        """
        Start a stage scanning operation with the given parameters. Returns when the board has
        accepted it; register_stagescan_callback tells of its end. StageLimitError when it must
        not start: one scan at a time, and all of it within the travel limits and the lens
        protection.

        :param xstart: Starting position in X direction (µm, like move()); None: where the axis stands.
        :param xstep: Step size in X direction.
        :param nx: Number of steps in X direction.
        :param ystart: Starting position in Y direction; None: where the axis stands.
        :param ystep: Step size in Y direction.
        :param ny: Number of steps in Y direction.
        :param zstart: Starting position in Z direction; None: where the axis stands.
        :param zstep: Step size in Z direction (0 = no Z-stacking).
        :param nz: Number of steps in Z direction (1 = single plane).
        :param tsettle: Settle time after each step (ms).
        :param tExposure: Exposure time at each position (ms).
        :param illumination: Optional illumination settings tuple (4 values).
        :param led: Optional LED intensity (0-255).
        :param speed: Motor speed for scanning.
        :param acceleration: Motor acceleration (None = default).
        :param tTrig: Camera trigger pulse width (ms); None = firmware default.
        """
        asked = self.guardAsk()
        xstep, ystep, zstep = (self.scanStep(ax, step) for ax, step in (("X", xstep), ("Y", ystep), ("Z", zstep)))
        lines = {ax: (start, step, max(int(n), 1)) for ax, start, step, n in
                 (("X", xstart, xstep, nx), ("Y", ystart, ystep, ny), ("Z", zstart, zstep, nz)) if start is not None or n > 1}
        wrong = [ax for ax in lines if ax not in self._axes or self._motorsOf(ax) != [SCAN_IDS[ax]]]
        if wrong:
            raise ValueError(f"{self._name}: the board scans with the motors {SCAN_IDS}, not with what drives {wrong} here")
        optional = {key: value for key, value in (("acceleration", acceleration), ("tTrig", tTrig)) if value is not None}
        with self._guardMutex:
            first = self._whereFrom([ax for ax, (start, _, _) in lines.items() if start is None])
            first.update({ax: start + self.stageOffsetPositions[ax] for ax, (start, _, _) in lines.items() if start is not None})
            last = {ax: first[ax] + step * (n - 1) for ax, (_, step, n) in lines.items()}
            self.checkTravelLimits(first)
            self.checkTravelLimits(last)
            area = {ax: (min(first[ax], last[ax]), max(first[ax], last[ax])) for ax in lines}
            self.checkGuard(area)
            return self._send(area, asked, lambda unless: self._motor.scan(
                xstart=first.get("X"), xstep=xstep, nx=nx, ystart=first.get("Y"), ystep=ystep, ny=ny,
                zstart=first.get("Z"), zstep=zstep, nz=nz, tsettle=tsettle, tExposure=tExposure,
                illumination=illumination or (), led=led or 0, speed=speed, on_end=self._scanEnded, unless=unless, **optional))

    def scanStep(self, axis, step):
        """The step a scan makes when it is asked for ``step`` (µm): whole steps of the motor. Half a
        motor step more or less adds up to 16 µm over the 100 columns of a FRAME."""
        size = abs(self.stepSizes.get(axis, 0)) or 1
        return round(step / size) * size

    def stop_stage_scanning(self):
        """
        Stop the current stage scanning operation, and its axes.
        """
        self._stops.update({ax: object() for ax in SCAN_IDS})
        try:
            self._motor.stop_scan()
        except UC2Error as e:
            raise self._refused("The Stop of the stage scan was not confirmed", e) from e
        self.__logger.info("Stage scanning stopped.")

    def _scanEnded(self, motion):
        """uc2rest: a stage scan is over, or the board is gone."""
        if self._neverSent(motion):
            return
        result = {"end": motion.end or "error", "frames": motion.result.get("frames", 0),
                  "message": motion.result.get("message") or motion.result.get("lost") or ""}
        for callback in list(self._scanCallbacks):
            callback(result)

    def register_stagescan_callback(self, on_stagescan_complete_fct):
        """``on_stagescan_complete_fct({"end", "frames", "message"})`` when a stage scan is over:
        "reached", or the word for what ended it early ("stopped", "limit", "error", ...)."""
        self._scanCallbacks.append(on_stagescan_complete_fct)

    def unregister_stagescan_callback(self, on_stagescan_complete_fct=None):
        if on_stagescan_complete_fct in self._scanCallbacks:
            self._scanCallbacks.remove(on_stagescan_complete_fct)

    # ------------------------------------------------------------------ #
    # Stored positions, frame homing
    # ------------------------------------------------------------------ #

    def moveToSampleLoadingPosition(self, speed=10000, is_blocking=True):
        motion = self._moveDevice({ax: self.sampleLoadingPositions[ax] for ax in ("X", "Y", "Z")}, speed)
        if is_blocking:
            self._ended(motion)

    moveToSampleMountingPosition = moveToSampleLoadingPosition

    def _emitHomingState(self, phase=None, axis=None, axisStatus=None, message=None,
                         active=None, cancelled=None):
        """Update the frame-homing state dict and broadcast it to the frontend."""
        if phase is not None:
            self._frameHomingState["phase"] = phase
        if axis is not None and axisStatus is not None:
            self._frameHomingState["axes"][axis] = axisStatus
        if message is not None:
            self._frameHomingState["message"] = message
        if active is not None:
            self._frameHomingState["active"] = active
        if cancelled is not None:
            self._frameHomingState["cancelled"] = cancelled
        try:
            self._commChannel.sigHomingState.emit(dict(self._frameHomingState))
        except Exception as e:
            self.__logger.error(f"Could not emit homing state: {e}")

    def isFrameHomingActive(self):
        return self._frameHomingState.get("active", False)

    def getFrameHomingState(self):
        return dict(self._frameHomingState)

    def cancelFrameHoming(self):
        """Stops an in-progress frame-homing run, like any other Stop."""
        if not self._frameHomingState.get("active", False):
            return
        self.__logger.info("Frame homing cancellation requested.")
        try:
            self.stopAll()
        except StageLimitError as e:
            self.__logger.error(f"stopAll during cancel failed: {e}")

    def frameHomingProcedure(self, is_blocking=False):
        '''
        Collision-safe global homing:
          1. Store current Z
          2. Home Z (establish the bottom reference)
          3. Lift Z by a safe distance (>= MIN_SAFE_Z_LIFT_HOMING) out of the bottom
          4. Home X
          5. Home Y
          6. Go to the transport position in X and Y
          7. Restore Z to the previous height, if that was known

        It ends at the first step that does not go well, and with every Stop
        (cancelFrameHoming). It emits per-axis progress through
        self._commChannel.sigHomingState. Runs in a background thread unless
        is_blocking=True.
        '''
        if self._frameHomingState.get("active", False):
            self.__logger.warning("Frame homing already in progress; ignoring start request.")
            return
        self.checkHoming()

        # Safe lift distance after homing Z. After Z hits its home endstop the
        # device position is 0 and the only valid travel is *away* from the
        # endstop. We retract by at least MIN_SAFE_Z_LIFT_HOMING so XY never sweep
        # with the objective near the sample. A non-zero configured
        # safeDistanceZHoming overrides the direction (the operator knows their
        # geometry) but is still floored to the 3 mm minimum magnitude.
        lift = self._safeDistanceZHoming or -self._homeSide("Z")
        safeLift = np.sign(lift) * max(abs(lift), MIN_SAFE_Z_LIFT_HOMING)
        speeds = {ax: hp["speed"] for ax, hp in self.homeParams.items()}
        asked = self.guardAsk()
        self._frameHomingState = {
            "active": True,
            "cancelled": False,
            "phase": "starting",
            "axes": {"Z": "pending", "X": "pending", "Y": "pending", "A": "idle"},
            "message": "Starting frame homing",
        }

        def home(axis):
            self._emitHomingState(phase=f"homing_{axis.lower()}", axis=axis, axisStatus="homing",
                                  message=f"Homing {axis} axis")
            ended = self._homeAxis(axis, isBlocking=True, asked=asked)
            if ended is None and axis == "Z":
                raise RuntimeError("Z has no homing set up, so there is no safe height for X and Y")
            self._must(f"Homing {axis}", ended or "reached")

        def homingThreadFunction():
            try:
                self._emitHomingState()
                # where Z was, to return there afterwards; from before its homing that says nothing
                zPrior = self.getDevicePositionAxis("Z") if self.isAxisHomed("Z") is not False else None

                # Z first (so the objective retracts before XY move), then out of the bottom (Z ~ 0 now)
                home("Z")
                self._emitHomingState(phase="lifting_z", axis="Z", axisStatus="done", message="Lifting Z to safe height")
                self._go({"Z": self.guardCapZ(safeLift + self.stageOffsetPositions["Z"])}, speeds["Z"], asked, limited=True)

                for axis in ("X", "Y"):
                    home(axis)
                    # part of homing: not limit-checked (same target as before: user 1000)
                    self._moveDevice({axis: 1000 + self.stageOffsetPositions[axis]}, speeds[axis], asked=asked)
                    self._emitHomingState(axis=axis, axisStatus="done")

                # to a safe position (e.g. transport position) to avoid collisions during Z restore
                self._emitHomingState(phase="moving_to_safe_xy", message="Moving to safe XY position")
                self._go({ax: self.transportPositions[ax] for ax in ("X", "Y")}, speeds["X"], asked)

                self._emitHomingState(phase="restoring_z", message="Restoring Z position")
                message = "Frame homing complete"
                try:
                    if zPrior is not None:
                        self._go({"Z": zPrior}, speeds["Z"], asked, limited=True)
                except StageLimitError as e:
                    if e.reason != GUARD_REASON:
                        raise
                    message = "Frame homing complete, the lens stays retracted (lens protection)"

                self._emitHomingState(phase="done", active=False, message=message)
                self.__logger.info("Frame homing procedure completed.")
            except Exception as e:
                if self.guardCalledOff(asked, self._axes):
                    self._emitHomingState(phase="cancelled", active=False, cancelled=True, message="Frame homing cancelled")
                    self.__logger.info("Frame homing cancelled.")
                    return
                self.__logger.error(f"Frame homing failed: {e}")
                self._emitHomingState(phase="error", active=False,
                                      message=f"Frame homing failed: {e}")

        if is_blocking:
            homingThreadFunction()
        else:
            self._frameHomingThread = threading.Thread(target=homingThreadFunction)
            self._frameHomingThread.start()

    def moveToTransportPosition(self, speed=10000, is_blocking=True, override_endstop_z=True,
                                sampleRemoved=False):
        """Move the stage to the stored transportation (locking) position.

        It lies past the focus of the lenses on some stands: with the lens protection on such
        a move is refused unless the sample is out (``sampleRemoved``)."""
        targets = {ax: self.transportPositions[ax] for ax in ("X", "Y", "Z") if ax in self._axes}
        if not sampleRemoved:
            self.guardLegs(targets)     # raises, before the end switches of Z go off
        if override_endstop_z and "Z" in self._axes:
            self.__logger.warning("Overriding Z endstops to move to transport position.")
            self._setHardLimits("Z", False)
        motion = self._moveDevice(targets, speed, guarded=not sampleRemoved)
        if is_blocking:
            self._ended(motion)
        others = {ax: v for ax, v in self.transportPositions.items()
                  if ax not in ("X", "Y", "Z") and not (ax == "A" and self.isDualAxis)}      # that A is a Z motor
        if others:
            try:
                motion = self._moveDevice(others, speed, guarded=not sampleRemoved)
                if is_blocking:
                    self._ended(motion)
            except Exception as e:
                self.__logger.error(f"Could not move {list(others)} to transport position: {e}")

    def getTransportPositions(self):
        """Return the stored transportation position as an {axis: position} dict."""
        return dict(self.transportPositions)

    def setTransportPositions(self, positions=None):
        """Set the transport position, in motor positions (device frame, µm).

        It belongs to the machine, like the loading position and the travel limits: it does
        not move when the stage offset is measured again, and moveToTransportPosition and the
        frame homing drive there in that frame. (Until 2026-12 the current pose was stored in
        stage µm, so a move there landed one stage offset away.) ``positions`` None takes the
        current motor positions; otherwise the given per-axis values, device µm (missing axes
        are left unchanged). Returns the updated transport position dict.
        """
        if positions is None:
            self._look(self._axes)
            positions = self._reported()
        self.transportPositions.update({ax: float(v) for ax, v in positions.items() if ax in self._axes and v is not None})
        self.__logger.info(f"Transport position set to {self.transportPositions}")
        return dict(self.transportPositions)

    # ========================================================================
    # Z-stage synchronisation (re-sync the two Z motors against a mechanical stop)
    # ========================================================================

    def isZStageSyncActive(self):
        return self._zSyncState.get("active", False)

    def getZStageSyncState(self):
        return dict(self._zSyncState)

    def _emitZSyncState(self, phase=None, message=None, active=None, cancelled=None):
        """Update the Z-sync state dict. The frontend reads this via periodic
        polling of getZStageSyncState (no websocket signal)."""
        if phase is not None:
            self._zSyncState["phase"] = phase
        if message is not None:
            self._zSyncState["message"] = message
        if active is not None:
            self._zSyncState["active"] = active
        if cancelled is not None:
            self._zSyncState["cancelled"] = cancelled

    def cancelZStageSync(self):
        """Stops an in-progress Z-sync run, like any other Stop."""
        if not self._zSyncState.get("active", False):
            return
        self.__logger.info("Z-stage sync cancellation requested.")
        try:
            self.stopAll()
        except StageLimitError as e:
            self.__logger.error(f"stopAll during Z-sync cancel failed: {e}")

    def zStageSyncProcedure(self, steps=None, speed=None):
        """Re-synchronise the two Z motors against the mechanical stop.

        Two stepper motors push the Z stage up together; if one loses steps they
        desync. This drives Z 'out' (past its end switch) by a large
        amount so both motors stall together at the mechanical end, backs off by
        half, restores the limit switch and re-homes Z.

        steps : magnitude (µm) of the 'out' travel (default from config, 10000).
        The Z end switches are temporarily switched off and always restored,
        even on cancel/error. It ends at the first step that does not go well, and with
        every Stop. Runs in a background thread.
        """
        if self._zSyncState.get("active", False):
            self.__logger.warning("Z-stage sync already in progress; ignoring start request.")
            return
        self.checkHoming()      # it ends with homing Z
        if steps is None:
            steps = self._zSyncDefaultSteps
        steps = abs(float(steps))
        if speed is None:
            speed = self.homeParams["Z"]["speed"]
        out = self._homeSide("Z") * steps
        asked = self.guardAsk()
        self._zSyncState = {
            "active": True,
            "cancelled": False,
            "phase": "starting",
            "message": "Starting Z-stage synchronisation",
            "steps": steps,
        }

        def threadFn():
            restoreHard = self.hardLimitsEnabled["Z"]
            try:
                # Remember where Z was so we can return there after re-homing.
                before = self.getDevicePositionAxis("Z")
                self._emitZSyncState(phase="disabling_limit", message="Disabling Z limit switch")
                self._setHardLimits("Z", False)
                # both motors stall together
                self._emitZSyncState(phase="moving_out", message=f"Moving Z out by {steps:.0f} µm")
                self._go({"Z": out}, speed, asked, is_absolute=False)
                self._emitZSyncState(phase="moving_back", message=f"Moving Z back by {steps / 2:.0f} µm")
                self._go({"Z": -out / 2}, speed, asked, is_absolute=False)
                self._emitZSyncState(phase="enabling_limit", message="Re-enabling Z limit switch")
                self._setHardLimits("Z", restoreHard)
                self._emitZSyncState(phase="homing", message="Homing Z axis")
                self._must("Homing Z", self._homeAxis("Z", isBlocking=True, asked=asked))
                self._emitZSyncState(phase="restoring", message=f"Returning to previous Z ({before:.0f} um)")
                self._go({"Z": before}, speed, asked, limited=True)
                self._emitZSyncState(phase="done", active=False,
                                     message="Z-stage synchronisation complete")
                self.__logger.info("Z-stage sync procedure completed.")
            except Exception as e:
                if self.guardCalledOff(asked, ["Z"]):
                    self._emitZSyncState(phase="cancelled", active=False, cancelled=True, message="Z-stage sync cancelled")
                    self.__logger.info("Z-stage sync cancelled.")
                else:
                    self.__logger.error(f"Z-stage sync failed: {e}")
                    self._emitZSyncState(phase="error", active=False,
                                         message=f"Z-stage sync failed: {e}")
            finally:
                if self.hardLimitsEnabled["Z"] != restoreHard:      # never leave them off
                    try:
                        self._setHardLimits("Z", restoreHard)
                    except UC2Error as e:
                        self.__logger.error(f"Could not restore the Z end switches after the sync: {e}")

        self._zSyncThread = threading.Thread(target=threadFn)
        self._zSyncThread.start()

    # ------------------------------------------------------------------ #
    # Strobed sweep: constant-velocity line with a camera trigger, an LED
    # flash and a latched position on every CANopen SYNC (firmware module
    # "strobesweep"). Coordinates here are the user frame, like move() and
    # getPosition(); uc2rest works in the device frame (user + offset).
    # ------------------------------------------------------------------ #

    def hasStrobeSweep(self) -> bool:
        """True when the firmware can do the strobed sweep."""
        try:
            return self._motor.has_sweep()
        except UC2Error as e:
            self.__logger.warning(f"Strobe sweep capability query failed: {e}")
            return False

    def startStrobeSweep(self, axis="X", target=0.0, speed=None, period_us=33333,
                         trig_us=100, laser=-1, delay_us=None, width_us=None,
                         latch=True, report=16, max_frames=0) -> bool:
        """Drive ``axis`` to ``target`` (µm, user frame, absolute) at constant speed
        while the firmware sends a SYNC every ``period_us``.

        Each SYNC pulses the camera trigger (``trig_us`` wide), flashes logical
        laser ``laser`` ``delay_us`` after it for ``width_us`` (both given and
        ``laser >= 0``: the firmware enables the strobe for the sweep and
        disables it afterwards; -1 = no flash) and latches the axis position.
        ``speed`` has the same units as move(). ``max_frames > 0`` runs exactly
        that many frames, even without motion. Returns immediately; progress
        arrives through registerStrobeSweepCallback. Returns False when the
        sweep did not start (target outside the soft limits, another scan runs, ...).
        """
        axis, asked = str(axis).upper(), self.guardAsk()
        if axis not in self._axes:
            self.__logger.warning(f"Strobe sweep: {axis} is not an axis of {self._name}")
            return False
        end = {axis: float(target) + float(self.stageOffsetPositions[axis])}

        def pictures(numbers, positions):
            offset = float(self.stageOffsetPositions[axis])
            self._strobeEvent({"type": "report", "n": numbers, "x": [v - offset for v in positions]})

        def over(motion):
            if not self._neverSent(motion):
                self._strobeEvent({**motion.result, "type": "done", "end": motion.end or "error"})

        try:
            with self._guardMutex:
                # Same limits as move(); a blocked sweep is refused, never forced.
                self.checkTravelLimits(end)
                self.checkGuard(end)
                self._send(end, asked, lambda unless: self._motor.sweep(
                    self.axisIds[axis], end[axis], self.speed[axis] if speed is None else speed, period_us=period_us,
                    trig_us=trig_us, laser=laser, delay_us=None if delay_us is None else round(delay_us),
                    width_us=None if width_us is None else round(width_us), latch=latch, report=report,
                    max_frames=max_frames, on_frames=pictures, on_end=over, unless=unless))
        except StageLimitError as e:
            self.__logger.warning(f"Strobe sweep did not start: {e}")
            return False
        return True

    def stopStrobeSweep(self):
        """Abort a running strobed sweep (motor stops, strobe off, done event follows)."""
        try:
            self.stop_stage_scanning()
            return True
        except StageLimitError as e:
            self.__logger.error(f"stopStrobeSweep failed: {e}")
            return False

    def _strobeEvent(self, event):
        for callback in list(self._strobeCallbacks):
            callback(event)

    def registerStrobeSweepCallback(self, cb):
        """Receive the events of the sweeps, in uc2rest's callback thread:

        {"type": "report", "n": [numbers of the pictures], "x": [where the axis was, user frame]}
        {"type": "done", "end": "reached" | "stopped" | ..., "frames", "camera", "flashes",
         "positions", "latch", "strobe"}
        """
        self._strobeCallbacks.append(cb)

    def unregisterStrobeSweepCallback(self, cb):
        if cb in self._strobeCallbacks:
            self._strobeCallbacks.remove(cb)

    # ============================================================================
    # Motor Settings API - Unified configuration interface
    # ============================================================================

    def getMotorSettings(self) -> dict:
        """
        Get all motor settings in a unified format.
        Returns a dictionary with settings for all axes plus global settings.
        """
        settings = {
            'global': {
                'axisOrder': self.axisOrder,
                'axisIds': {ax: self.axisIds[ax] for ax in self._axes},
                'isCoreXY': self.isCoreXY,
                'isEnabled': self.is_enabled,
                'enableAuto': self.enableauto,
                'isDualAxis': self.isDualAxis,
            },
            'axes': {}
        }

        for axis in self._axes:
            settings['axes'][axis] = self.getMotorSettingsForAxis(axis)

        return settings

    def getMotorSettingsForAxis(self, axis: str) -> dict:
        """
        Get motor settings for a specific axis.
        """
        axis = axis.upper()
        if axis not in self._axes:
            return {'axis': axis, 'error': f'{self._name} has no axis {axis}'}

        motion = {
            'stepSize': self.stepSizes[axis],
            'maxSpeed': self.maxSpeed[axis],
            'speed': self._speed.get(axis, 10000),
            'acceleration': self.acceleration[axis],
            'minPos': self.minPos[axis] if self.minPos[axis] != float('-inf') else None,
            'maxPos': self.maxPos[axis] if self.maxPos[axis] != float('inf') else None,
        }
        hp = self.homeParams[axis]
        homing = {
            'enabled': hp['enabled'],
            'speed': hp['speed'],
            'direction': hp['direction'],
            'endstopPolarity': hp['endstoppolarity'],
            'endposRelease': hp['endposrelease'],
            'timeout': hp['timeout'],
            'homeOnStart': hp['onStart'],
            'homeSteps': hp['steps'],
        }
        limits = {'enabled': self.limitEnabled[axis], 'hardLimitsEnabled': self.hardLimitsEnabled[axis]}
        if axis == 'Z':  # device frame (µm), None = none; zTowardSign: the way it is approached
            limits.update(focusCeiling=self.focusCeilingZ, zTowardSign=self.zTowardSign)

        return {
            'axis': axis,
            'stepperId': self.axisIds[axis],
            'motion': motion,
            'homing': homing,
            'limits': limits,
        }

    def setMotorSettingsForAxis(self, axis: str, settings: dict) -> dict:
        """
        Set motor settings for a specific axis.
        Updates both in-memory values and sends to device if applicable.
        """
        axis = axis.upper()
        result = {'axis': axis, 'updated': [], 'errors': []}
        if axis not in self._axes:
            result['success'] = False
            result['errors'].append(f'{self._name} has no axis {axis}')
            return result

        try:
            # Update motion settings
            if 'motion' in settings:
                motion = settings['motion']
                for key, target in (('stepSize', self.stepSizes), ('maxSpeed', self.maxSpeed),
                                    ('acceleration', self.acceleration)):
                    if key in motion:
                        target[axis] = motion[key]
                        result['updated'].append(key)
                if 'speed' in motion:
                    self.setSpeed(motion['speed'], axis)
                    result['updated'].append('speed')
                if 'minPos' in motion:
                    self.minPos[axis] = motion['minPos'] if motion['minPos'] is not None else float('-inf')
                    result['updated'].append('minPos')
                if 'maxPos' in motion:
                    self.maxPos[axis] = motion['maxPos'] if motion['maxPos'] is not None else float('inf')
                    result['updated'].append('maxPos')

                if 'stepSize' in motion:
                    self.setupMotor(axis)

            # Update homing settings
            if 'homing' in settings:
                homing = settings['homing']
                hp = self.homeParams[axis]
                for key, name in (('enabled', 'enabled'), ('speed', 'speed'), ('endstopPolarity', 'endstoppolarity'),
                                  ('endposRelease', 'endposrelease'), ('timeout', 'timeout'),
                                  ('homeOnStart', 'onStart'), ('homeSteps', 'steps')):
                    if key in homing:
                        hp[name] = homing[key]
                        result['updated'].append(f'homing.{key}')
                if 'direction' in homing:
                    hp['direction'] = 1 if homing['direction'] > 0 else -1
                    result['updated'].append('homing.direction')

            # Update limit settings
            if 'limits' in settings:
                limits = settings['limits']
                if 'enabled' in limits:
                    self.limitEnabled[axis] = limits['enabled']
                    result['updated'].append('limits.enabled')
                if axis == 'Z' and 'focusCeiling' in limits:
                    ceiling = limits['focusCeiling']
                    self.focusCeilingZ = None if ceiling is None else float(ceiling)
                    self.setFocusGuard()  # tells the listeners
                    result['updated'].append('limits.focusCeiling')

                if 'hardLimitsEnabled' in limits:
                    # Push the new setting to the hardware immediately
                    try:
                        self._setHardLimits(axis, bool(limits['hardLimitsEnabled']))
                        result['updated'].append('limits.hardLimitsEnabled')
                    except UC2Error as e:
                        result['errors'].append(f'Failed to set hard limits on device: {e}')

            result['success'] = True
            self.__logger.info(f"Updated motor settings for axis {axis}: {result['updated']}")

        except Exception as e:
            result['success'] = False
            result['errors'].append(str(e))
            self.__logger.error(f"Error updating motor settings for axis {axis}: {e}")

        return result

    def getTMCSettingsForAxis(self, axis: str) -> dict:
        """
        Get TMC stepper driver settings for a specific axis.

        Read from the ImSwitch-side cache ONLY — we push TMC params to the device
        on startup, and the CAN master cannot read them back from a motor board.
        The cache holds the config values merged over TMC_DEFAULTS.
        """
        axis = axis.upper()
        result = {'axis': axis, 'success': False}

        merged = dict(self._tmcSettings.get(axis, TMC_DEFAULTS))
        try:
            result['settings'] = {
                'msteps': merged.get('msteps'),
                'rmsCurrent': merged.get('rms_current'),
                'sgthrs': merged.get('sgthrs'),
                'semin': merged.get('semin'),
                'semax': merged.get('semax'),
                'blankTime': merged.get('blank_time'),
                'toff': merged.get('toff'),
            }
            result['source'] = 'cache'
            result['success'] = True
            self.__logger.debug(f"Retrieved cached TMC settings for axis {axis}")
        except Exception as e:
            result['error'] = str(e)
            self.__logger.error(f"Error getting TMC settings for axis {axis}: {e}")

        return result

    def setTMCSettingsForAxis(self, axis: str, settings: dict) -> dict:
        """
        Set TMC stepper driver settings for a specific axis.
        Sends the settings directly to the device.
        """
        axis = axis.upper()
        result = {'axis': axis, 'success': False}

        try:
            self.setupMotorDriver(
                axis=axis,
                msteps=settings.get('msteps'),
                rms_current=settings.get('rmsCurrent'),
                sgthrs=settings.get('sgthrs'),
                semin=settings.get('semin'),
                semax=settings.get('semax'),
                blank_time=settings.get('blankTime'),
                toff=settings.get('toff')
            )
            result['success'] = True
            self.__logger.info(f"Updated TMC settings for axis {axis}")
        except Exception as e:
            result['error'] = str(e)
            self.__logger.error(f"Error updating TMC settings for axis {axis}: {e}")

        return result

    def getJoystickDirectionSettings(self) -> dict:
        """Return the in-memory joystick inversion cache: {axis: bool}.

        Read from cache only — no device round-trip required.
        """
        return {ax: bool(self._joystickSettings.get(ax, False)) for ax in self._axes}

    def setJoystickDirectionSettings(self, axis: str, inverted: bool) -> dict:
        """Update the joystick inversion for one axis in-memory and on the device.

        :param axis:     Axis name ("X", "B", ...).
        :param inverted: True to reverse joystick movement for that axis.
        :return:         {success, axis, inverted} or {success, error}.
        """
        axis = axis.upper()
        result = {"axis": axis, "inverted": bool(inverted), "success": False}
        try:
            self._motor.set_joystick_direction(axis=self.axisIds[axis], inverted=bool(inverted))
            self._joystickSettings[axis] = bool(inverted)
            result["success"] = True
            self.__logger.info(f"Joystick direction set: axis={axis}, inverted={inverted}")
        except Exception as e:
            result["error"] = str(e)
            self.__logger.error(f"setJoystickDirectionSettings failed for axis {axis}: {e}")
        return result

    def getSpeedMultiplierSettings(self) -> dict:
        """Return the in-memory joystick-jog speed-multiplier cache: {axis: number}.

        Read from cache only — no device round-trip required.
        """
        return {ax: self._speedMultiplier.get(ax, 1) for ax in self._axes}

    def setSpeedMultiplierSettings(self, axis: str, multiplier) -> dict:
        """Update the joystick-jog speed multiplier for one axis in-memory and on the device.

        :param axis:       Axis name ("X", "B", ...).
        :param multiplier: Speed multiplier to apply for that axis.
        :return:           {success, axis, multiplier} or {success, error}.
        """
        axis = axis.upper()
        result = {"axis": axis, "multiplier": multiplier, "success": False}
        try:
            self._motor.set_speed_multiplier(axis=self.axisIds[axis], multiplier=multiplier)
            self._speedMultiplier[axis] = multiplier
            result["success"] = True
            self.__logger.info(f"Speed multiplier set: axis={axis}, multiplier={multiplier}")
        except Exception as e:
            result["error"] = str(e)
            self.__logger.error(f"setSpeedMultiplierSettings failed for axis {axis}: {e}")
        return result

    def setGlobalMotorSettings(self, settings: dict) -> dict:
        """
        Set global motor settings (axis ids, CoreXY, enable, etc.)
        """
        result = {'updated': [], 'errors': []}

        try:
            if 'axisOrder' in settings:
                self.setAxisOrder(order=settings['axisOrder'])
                result['updated'].append('axisOrder')

            if 'axisIds' in settings:
                self.setAxisIds(settings['axisIds'])
                result['updated'].append('axisIds')

            if 'isCoreXY' in settings:
                self.isCoreXY = settings['isCoreXY']
                result['updated'].append('isCoreXY')

            for key, name in (('isEnabled', 'is_enabled'), ('enableAuto', 'enableauto')):
                if key in settings:
                    setattr(self, name, settings[key])
                    result['updated'].append(key)
            if 'isEnabled' in settings or 'enableAuto' in settings:
                self.enalbeMotors(enable=self.is_enabled, enableauto=self.enableauto)

            if 'isDualAxis' in settings:
                self.isDualAxis = settings['isDualAxis']
                result['updated'].append('isDualAxis')

            result['success'] = True
            self.__logger.info(f"Updated global motor settings: {result['updated']}")

        except Exception as e:
            result['success'] = False
            result['errors'].append(str(e))
            self.__logger.error(f"Error updating global motor settings: {e}")

        return result

# Copyright (C) 2020, 2021 The imswitch developers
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

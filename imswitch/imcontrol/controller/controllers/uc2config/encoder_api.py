"""UC2ConfigController endpoints for motor axes with an encoder (experimental).

A CAN motor slave with an encoder (e.g. the linear encoder on a FRAME's X)
runs its axis in one of four modes (uc2-esp32 AxisController):

    0 OPEN_LOOP  the steps are the position, as without an encoder
    1 MONITOR    move open loop, compare with the encoder, report a deviation
    2 CORRECT    move open loop, verify, correct within bounds, adopt the encoder
    3 SERVO      a PID loop drives to the target in encoder counts

Modes 2 and 3 move the axis on their own; set them only on an axis whose
encoder is calibrated. Homing pauses the feedback on the slave in every mode
and re-anchors the encoder at the new zero (uc2-esp32 2026-11-30), so the
watchdog no longer fights the end stop. Faults (STALL, LOST_STEPS,
DIVERGENCE, ...) arrive as {"event": "axis", ...}; the latest are kept here
and forwarded as sigAxisEncoderEvent. The move that a fault stops ends with "error".

The axis is addressed by its CAN node: A=10, X=11, Y=12, Z=13 (firmware
defaults), or uc2Config.axisNodes in the setup.
"""
import collections
import time

from imswitch.imcommon.model import APIExport

DEFAULT_AXIS_NODES = {"A": 10, "X": 11, "Y": 12, "Z": 13}
MODE_NAMES = {0: "OPEN_LOOP", 1: "MONITOR", 2: "CORRECT", 3: "SERVO"}


class EncoderApiMixin:

    def _initEncoderApi(self):
        self._axisEvents = collections.deque(maxlen=50)
        motor = getattr(getattr(self._master.UC2ConfigManager, "ESP32", None), "motor", None)
        register = getattr(motor, "register_axis_event_callback", None)
        if callable(register):
            try:
                register(self._onAxisEncoderEvent)
            except Exception as e:
                self._logger.debug(f"Axis event callback not registered: {e}")

    def _onAxisEncoderEvent(self, event):
        event = dict(event or {}, time=time.time())
        self._axisEvents.append(event)
        self._logger.warning(f"Axis encoder event: {event}")
        try:
            self.sigAxisEncoderEvent.emit(event)
        except Exception as e:
            self._logger.debug(f"sigAxisEncoderEvent: {e}")

    def _axisMotor(self):
        motor = getattr(getattr(self._master.UC2ConfigManager, "ESP32", None), "motor", None)
        if motor is None or not hasattr(motor, "getAxisFeedback"):
            raise RuntimeError("the board has no encoder interface (uc2rest motor.getAxisFeedback)")
        return motor

    def _axisNode(self, axis: str) -> int:
        axis = str(axis).upper()
        nodes = dict(DEFAULT_AXIS_NODES)
        info = getattr(self._setupInfo, "uc2Config", None)
        nodes.update({str(k).upper(): int(v)
                      for k, v in (getattr(info, "axisNodes", None) or {}).items()})
        if axis not in nodes:
            raise ValueError(f"no CAN node known for axis {axis!r}")
        return nodes[axis]

    def _encoderCall(self, axis, fn):
        try:
            return fn(self._axisMotor(), self._axisNode(axis))
        except Exception as e:     # an axis without encoder support: polled, so no error log
            self._logger.debug(f"Encoder call for axis {axis} failed: {e}")
            return {"status": "error", "message": str(e)}

    @APIExport(runOnUIThread=False)
    def getAxisEncoderStatus(self, axis: str = "X") -> dict:
        """Feedback of one axis' motor slave, in steps: commandedSteps,
        measuredSteps, positionErrorSteps, mode (0-3, mode_name), health,
        fault, calibrated, referenced, rawCounts, plus the calibration
        (countsPerStep, backlashSteps). Without an encoder: OPEN_LOOP, zeros."""
        def read(motor, node):
            status = dict(motor.getAxisFeedback(node))
            status.update({"axis": axis.upper(), "node": node,
                           "calibration": motor.getAxisCalibration(node)})
            return status
        return self._encoderCall(axis, read)

    @APIExport(runOnUIThread=False)
    def setAxisEncoderMode(self, axis: str = "X", mode: int = 0) -> dict:
        """Mode of the axis: 0 OPEN_LOOP, 1 MONITOR, 2 CORRECT, 3 SERVO (or the
        name). 2 and 3 let the board move the axis on its own: calibrate the
        encoder first and ask before setting them on hardware."""
        if isinstance(mode, str) and not mode.isdigit():
            names = {v: k for k, v in MODE_NAMES.items()}
            mode = names.get(mode.upper(), -1)
        mode = int(mode)
        if mode not in MODE_NAMES:
            return {"status": "error", "message": f"mode must be 0-3, not {mode}"}

        def write(motor, node):
            ok = motor.setAxisMode(node, mode)
            return {"status": "ok" if ok else "error", "axis": axis.upper(), "node": node,
                    "mode": mode, "mode_name": MODE_NAMES[mode],
                    **({} if ok else {"message": "the slave refused the mode (no encoder?)"})}
        return self._encoderCall(axis, write)

    @APIExport(runOnUIThread=False)
    def resetAxisEncoder(self, axis: str = "X", policy: str = "TRUST_ENCODER") -> dict:
        """Clear a latched fault: TRUST_ENCODER (the steps follow the encoder),
        TRUST_STEPS (the encoder is zeroed to the steps) or FORCE_REHOME (the
        axis needs homing before it counts as referenced). Does not move."""
        def reset(motor, node):
            ok = motor.resetAxis(node, policy)
            return {"status": "ok" if ok else "error", "axis": axis.upper(), "policy": policy}
        return self._encoderCall(axis, reset)

    @APIExport(runOnUIThread=False)
    def calibrateAxisEncoder(self, axis: str = "X", timeout: float = 60.0) -> dict:
        """Run the slave's sign/scale/backlash calibration: it MOVES the axis
        back and forth (10 x 5000 steps with uc2-esp32 PR #135). Ask first on
        hardware. Blocks until the slave reports calibrated, failed or timeout."""
        return self._encoderCall(
            axis, lambda motor, node: motor.calibrateAxis(node, wait=True, timeout=float(timeout)))

    @APIExport(runOnUIThread=False)
    def getAxisEncoderEvents(self) -> list:
        """The latest axis fault events, oldest first: {axis (0 A, 1 X, 2 Y, 3 Z), node,
        fault, posErrSteps, time}, from a board without CAN also commandedSteps, measuredSteps."""
        return list(self._axisEvents)

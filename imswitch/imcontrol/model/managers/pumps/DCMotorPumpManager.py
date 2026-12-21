"""A pump on a DC motor: the openUC2 XIAO microscopy board (H-bridge, PWM)."""
import threading
import time

import numpy as np

from imswitch.imcommon.model import initLogger
from .PumpManager import PumpManager

DONE_GRACE_S = 2.0      # how long after the pumping time the board may take to report the end


class DCMotorPumpManager(PumpManager):
    """managerProperties:

    - ``rs232device``: the pump board's own ``rs232devices`` entry (an ``ESP32Manager``). Pin it
      with ``deviceID`` (its USB serial number), the stage controller with ``requireMaster``
    - ``axis``: the motor on that board, ``"A"`` (0, default) or ``"X"`` (1)
    - ``calibration``: ``[[PWM duty 0..1023, µL/min], ...]``, interpolated in between. A DC
      pump needs some duty to start, so measure the lowest usable point too: run
      ``pump_volume`` for a known time into a balance at a few rates. Rates outside the
      points are refused
    - ``maxRateUlMin``: default the highest calibrated rate
    - ``invert``: true when positive volumes pump the wrong way

    The motor has no encoder: a volume is an on-time at the calibrated duty. The board times it
    itself and reports how long the motor ran, and ``pump_volume`` raises when that is not the
    commanded time (board restarted, unplugged). ``run`` goes on until ``stop``, also when
    ImSwitch crashes or the USB cable is pulled.
    """

    def __init__(self, pumpInfo, name, rs232sManager=None, **_lowLevelManagers):
        super().__init__(pumpInfo, name)
        self._logger = initLogger(self, instanceName=name)
        points = sorted((float(rate), float(duty)) for duty, rate in self.properties["calibration"])
        self._rates, self._duties = (np.array(column) for column in zip(*points))
        if np.any(np.diff(self._rates) <= 0) or np.any(np.diff(self._duties) <= 0) \
                or self._rates[0] < 0 or self._duties[0] < 0 or self._duties[-1] > 1023:
            raise ValueError(f"pump {name}: calibration must be [[duty 0..1023, µL/min], ...] "
                             "with the rate rising with the duty")
        self.maxRateUlMin = min(float(self.properties.get("maxRateUlMin", np.inf)),
                                float(self._rates[-1]))
        self.axis = self.properties.get("axis", "A")
        self._sign = -1 if self.properties.get("invert", False) else 1
        self.boardName = self.properties["rs232device"]
        self._esp32 = rs232sManager[self.boardName]._esp32
        self._commandLock = threading.Lock()    # a stop never overtakes the start it is meant for
        try:
            self._motor()
        except RuntimeError as e:
            self._logger.error(str(e))

    def _motor(self):
        """The board's motor interface; raises unless the pump board is there."""
        if not self._esp32.serial.is_connected:
            raise RuntimeError(f"pump {self.name}: board {self.boardName} is not connected")
        motor = self._esp32.motor
        if not hasattr(motor, "run_dc"):
            raise RuntimeError(f"pump {self.name}: this uc2-rest has no Motor.run_dc, update it")
        if not motor.is_dc_board():     # the same command would move a stage or the turret
            raise RuntimeError(f"pump {self.name}: board {self.boardName} is not an openUC2 XIAO "
                               "microscopy board; check its deviceID")
        return motor

    def _duty(self, rate_ul_min: float) -> int:
        rate = abs(rate_ul_min)
        if rate < self._rates[0]:
            raise ValueError(f"pump {self.name}: {rate:g} µL/min is below its lowest calibrated "
                             f"rate {self._rates[0]:g}")
        duty = int(round(np.interp(rate, self._rates, self._duties)))
        if duty < 1:
            raise ValueError(f"pump {self.name}: {rate:g} µL/min is too slow for its calibration")
        return duty

    def _start(self, duty: int, on_time_ms=None) -> None:
        motor = self._motor()
        with self._commandLock:
            if self._stopped.is_set():
                return
            if motor.run_dc(self.axis, self._sign * duty, on_time_ms):
                return
        self._stop()        # it may have started without the answer reaching us
        raise RuntimeError(f"pump {self.name}: the board did not confirm the start, stopped")

    def _on_time_ms(self):
        """(signed ms the motor ran so far, stands still); raises when the board is silent."""
        state = self._motor().get_dc(self.axis)
        if state is None:
            raise RuntimeError(f"pump {self.name}: board {self.boardName} does not answer")
        return self._sign * state["on_time_ms"], state["isDone"]

    def _pump_volume(self, volume_ul, rate_ul_min):
        on_ms = int(round(abs(volume_ul) / rate_ul_min * 60000))
        duty = self._duty(rate_ul_min)
        if on_ms < 1:
            raise ValueError(f"pump {self.name}: {volume_ul:g} µL is less than 1 ms of pumping")
        forward = 1 if volume_ul > 0 else -1
        before, _ = self._on_time_ms()
        self._start(forward * duty, on_ms)
        if self._stopped.wait(on_ms / 1000):
            return
        deadline = time.monotonic() + DONE_GRACE_S
        after, done = self._on_time_ms()
        while not done and time.monotonic() < deadline:
            time.sleep(0.05)
            after, done = self._on_time_ms()
        if self._stopped.is_set():
            return
        ran_ms = (after - before) * forward
        if not done or abs(ran_ms - on_ms) > max(100, 0.02 * on_ms):
            self._stop()
            raise RuntimeError(f"pump {self.name} ran {ran_ms / 1000:.1f} s instead of "
                               f"{on_ms / 1000:.1f} s, the volume is wrong (board restarted?)")

    def _run(self, rate_ul_min):
        self._start(self._duty(rate_ul_min) * (1 if rate_ul_min > 0 else -1))

    def _stop(self):
        motor = self._motor()
        with self._commandLock:
            # a lost stop leaves the pump running: ask again once
            if not (motor.run_dc(self.axis, 0) or motor.run_dc(self.axis, 0)):
                raise RuntimeError(f"pump {self.name}: the board did not confirm the stop, "
                                   "the pump may still run: switch off its power")

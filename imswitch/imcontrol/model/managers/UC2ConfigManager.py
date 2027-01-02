import uc2rest

from imswitch.imcommon.framework import SignalInterface
from imswitch.imcommon.model import initLogger
from imswitch.imcontrol.model.canbus import board_identity


class UC2ConfigManager(SignalInterface):
    """The UC2 board that the setup calls "ESP32", for everything that is not a stage, laser or LED."""

    def __init__(self, Info, lowLevelManagers, setupInfo=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__logger = initLogger(self)

        # Keep a reference so we can persist serial-port / baudrate overrides
        # back to the setup JSON via configfiletools.saveSetupInfo.
        self._setupInfo = setupInfo

        # TODO: HARDCODED!!
        self._board = None
        try:
            self._board = lowLevelManagers["rs232sManager"]["ESP32"]
        except Exception as e:
            self.__logger.error(f"There is no board \"ESP32\": {e}")

    @property
    def ESP32(self):
        """The uc2rest client. Until a board is connected there is none (AttributeError)."""
        client = getattr(self._board, "client", None)
        if client is None:
            raise AttributeError("No UC2 board is connected")
        return client

    def problem(self):
        """Why the stage, lasers and LEDs of the board are missing: {"message", "solution"}, or None."""
        return self._board.problem() if self._board is not None else None

    def closeSerial(self):
        self.ESP32.close()

    def isConnected(self):
        try:
            return self.ESP32.is_connected
        except AttributeError:
            return False

    def ping(self, timeout=0.5):
        """Does the board answer (/state_get)?"""
        return self.isConnected() and self.ESP32.serial.ping(timeout=timeout)

    @property
    def serialport(self):
        """The port of the board, None without one."""
        return self._board.info().get("port") if self._board is not None else None

    def getFirmwareInfo(self):
        """The board on USB: {fwVersion, fwImage, pindef, isMaster, canId, mac, connected, serialport}.

        fwVersion is the release its firmware was built from (the same string as in version.json on the
        firmware server), fwImage the name of its image. {} without a board."""
        info = self._board.info() if self._board is not None else {}
        if not info:
            return {}
        return {**board_identity(info), "connected": self.isConnected(), "serialport": info["port"]}

    def setJoystickDirection(self, axis, inverted=False):
        """Invert (or un-invert) the PS-controller joystick for one motor axis ("A"/"X"/"Y"/"Z")."""
        return self.ESP32.motor.set_joystick_direction(axis=axis, inverted=bool(inverted))

    def setSpeedMultiplier(self, axis, multiplier=1):
        """Set the joystick-jog speed multiplier for one motor axis ("A"/"X"/"Y"/"Z")."""
        return self.ESP32.motor.set_speed_multiplier(axis=axis, multiplier=multiplier)

    def initSerial(self, port=None, baudrate=None):
        """Connects again; without arguments as before. Raises uc2rest.UC2Error."""
        if self._board is None:
            self.__logger.info("we do not have any esp32 initiliazed")
            return
        self._board.connect(port, baudrate)

    def setSerialConfig(self, port=None, baudrate=None, persist=True):
        """Apply (and optionally persist) a new serial port ("auto": the first with a UC2 board) / baudrate.

        - Reconnects the running serial link via ``initSerial``.
        - When ``persist`` is True, writes the new values into
          ``setupInfo.rs232devices["ESP32"].managerProperties`` and saves
          the setup JSON so the change survives a restart.

        Raises uc2rest.UC2Error and saves nothing when there is no UC2 board on
        that port. One whose firmware does not fit is one: see problem().
        """
        try:
            self.initSerial(port=port, baudrate=baudrate)
        except uc2rest.FirmwareMismatch as e:
            self.__logger.error(e)
        connected = self.isConnected()

        if persist and self._setupInfo is not None:
            try:
                rs232 = getattr(self._setupInfo, "rs232devices", None)
                esp_info = rs232.get("ESP32") if rs232 else None
                if esp_info is None:
                    self.__logger.warning(
                        "Cannot persist serial config: no rs232devices['ESP32'] in setupInfo"
                    )
                else:
                    props = dict(esp_info.managerProperties or {})
                    if port is not None:
                        props["serialport"] = port
                    if baudrate is not None:
                        props["baudrate"] = int(baudrate)
                    esp_info.managerProperties = props

                    from imswitch.imcontrol.model import configfiletools
                    options, _ = configfiletools.loadOptions()
                    configfiletools.saveSetupInfo(options, self._setupInfo)
                    self.__logger.info(
                        f"ESP32 serial config saved (port={port}, baudrate={baudrate})"
                    )
            except Exception as e:
                self.__logger.error(f"Failed to persist serial config: {e}", exc_info=True)

        return {
            "connected": connected,
            "port": self.serialport,
            "baudrate": baudrate,
        }

    def pairBT(self):
        self.ESP32.state.pairBT()

    def restartESP(self):
        self.ESP32.state.espRestart()

    # ──────────────────────────────────────────────────────────────────────
    # CAN-bus power & emergency-stop (safety)
    # ──────────────────────────────────────────────────────────────────────
    def setBusPower(self, enable=True):
        """Enable (default) / disable the high-current CAN-bus power that feeds
        the slaves. Maps to ESP32.state.set_power."""
        return self.ESP32.state.set_power(int(bool(enable)))

    def getBusPower(self):
        """Current CAN-bus power state: 1=ON, 0=OFF, or None if unavailable."""
        try:
            return self.ESP32.state.get_power()
        except Exception:
            return None

    def getEstop(self):
        """The emergency stop as the board reads it now: {active, polarity, raw}; {} if unavailable."""
        try:
            return self.ESP32.state.get_estop() or {}
        except Exception:
            return {}

    def isEmergencyActive(self):
        """Last known emergency-stop state as reported by the firmware (cached,
        no serial round-trip)."""
        try:
            return bool(self.ESP32.state.is_emergency_active())
        except Exception:
            return False

    def registerEmergencyCallback(self, callbackfct):
        """Register a callback invoked when the emergency stop is pressed or
        released: {"event": "estop", "active": 1}."""
        try:
            self.ESP32.state.register_emergency_callback(callbackfct)
            return True
        except Exception as e:
            self.__logger.error(f"Could not register emergency callback: {e}")
            return False

    # ──────────────────────────────────────────────────────────────────────
    # GPIO slave / collision detector (CAN node, default id 60)
    # ──────────────────────────────────────────────────────────────────────
    def registerCollisionCallback(self, callbackfct):
        """Register a callback invoked on asynchronously pushed GPIO events
        (collision trip/clear, E-stop edge on the GPIO slave). The callback
        receives the event dict, e.g. {"event":"gpio","trip":1,"filtered":2365,...}."""
        try:
            self.ESP32.gpio.register_collision_callback(callbackfct)
            return True
        except Exception as e:
            self.__logger.error(f"Could not register collision callback: {e}")
            return False

    def getGpioStatus(self, node=None, timeout=1):
        """Poll the collision detector: {mean, filtered, raw, reference,
        threshold, sensitivity, trip, estop}. Triggers SDO reads on the CAN
        bus — the slave never broadcasts sensor values on its own."""
        try:
            return self.ESP32.gpio.get_status(node=node, timeout=timeout)
        except Exception as e:
            self.__logger.error(f"getGpioStatus failed: {e}")
            return {}

    def setCollisionThreshold(self, threshold, node=None):
        return self.ESP32.gpio.set_threshold(threshold, node=node)

    def setCollisionSensitivity(self, sensitivity, node=None):
        return self.ESP32.gpio.set_sensitivity(sensitivity, node=node)

    def setCollisionReference(self, reference, node=None):
        return self.ESP32.gpio.set_reference(reference, node=node)

    def setCollisionMode(self, mode, node=None):
        """Detection mode: 'auto' (adaptive, parameter-free) or 'manual'."""
        return self.ESP32.gpio.set_mode(mode, node=node)

    def setCollisionAutoStop(self, enabled):
        """Arm the CAN master's own collision stop (it cuts bus power on a trip,
        without the host)."""
        return self.ESP32.gpio.set_autostop(bool(enabled))

    def calibrateCollisionReference(self, node=None):
        """Slave takes its current rolling mean as the new reference (NVS).
        MANUAL mode only — AUTO tracks the baseline itself."""
        return self.ESP32.gpio.calibrate(node=node)

    # ──────────────────────────────────────────────────────────────────────
    # PTZ keyboard bridge (CAN node, default id 61)
    # ──────────────────────────────────────────────────────────────────────
    def registerPtzCallback(self, callbackfct):
        """Register a callback invoked on every asynchronously pushed PTZ key
        event (preset call/set/clear, AUX on/off, iris, …) from the keyboard
        bridge. The callback receives the event dict, e.g.
        {"event":"ptz","node":61,"type":1,"name":"preset_call","arg":1,"seq":7}."""
        try:
            self.ESP32.ptz.register_event_callback(callbackfct)
            return True
        except Exception as e:
            self.__logger.error(f"Could not register PTZ callback: {e}")
            return False

    def getPtzStatus(self, node=None, timeout=1):
        """Poll the PTZ bridge for parser stats + last frame + motion snapshot.
        Key events themselves are pushed (see registerPtzCallback); this is
        diagnostics only."""
        try:
            return self.ESP32.ptz.get_status(node=node, timeout=timeout)
        except Exception as e:
            self.__logger.error(f"getPtzStatus failed: {e}")
            return {}

    def setPtzDebug(self, level, node=None):
        """Bridge serial debug: 0 quiet, 1 decoded frames, 2 + raw RS-485 hex."""
        return self.ESP32.ptz.set_debug(level, node=node)

    def setPtzAddress(self, addr, node=None):
        """Accept keyboard frames only for this Pelco camera address (0=any)."""
        return self.ESP32.ptz.set_address(addr, node=node)

    # ──────────────────────────────────────────────────────────────────────
    # Fan & board temperature
    # ──────────────────────────────────────────────────────────────────────
    def getFan(self):
        """Fan state dict {mode,wiper,manual,rpm,stalled,kick,tempC,curve}."""
        try:
            return self.ESP32.fan.get_fan()
        except Exception:
            return {}

    def setFanMode(self, mode="auto", wiper=None):
        """Set fan mode 'auto'|'manual'|'off'. wiper 0-127 used for 'manual'."""
        return self.ESP32.fan.set_mode(mode=mode, wiper=wiper)

    def getTemperature(self):
        """Board/air temperatures {pcb,air,esp,pcb_ok,air_ok}."""
        try:
            return self.ESP32.fan.get_temp()
        except Exception:
            return {}

    # ──────────────────────────────────────────────────────────────────────
    # Status OLED (0.91" SSD1306 on the CAN-HAT master)
    # ──────────────────────────────────────────────────────────────────────
    def getDisplay(self):
        """{present,on,addr,name,status,progress,fw,flip,contrast,splash}; {} if the firmware has no display."""
        try:
            return self.ESP32.display.get_display()
        except Exception:
            return {}

    def setDisplayName(self, name):
        """Title line (the device name). "" restores the default "openuc2"."""
        return self.ESP32.display.set_name(name)

    def setDisplayStatus(self, status, progress=None):
        """Status line; progress 0-100 shows a bar, -1 hides it."""
        return self.ESP32.display.set_status(status, progress=progress)

    def setDisplayEnabled(self, enabled):
        """Switch the display on or off entirely."""
        return self.ESP32.display.set_on(enabled)

    def setDisplayFlip(self, flip):
        """Rotate the picture by 180 degrees."""
        return self.ESP32.display.set_flip(flip)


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

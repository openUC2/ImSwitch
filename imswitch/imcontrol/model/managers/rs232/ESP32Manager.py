import os

import uc2rest  # pip install UC2-REST
from serial.tools import list_ports

from imswitch.imcommon.model import initLogger


class ESP32Manager:
    """One UC2 board on a USB port, and the boards behind it on its CAN bus.

    managerProperties: ``serialport`` (its name; "auto", none or one that this computer does not have,
    as in a setup from another one: the first UC2 board found),
    ``deviceID`` (only the board with this USB serial number, or a part of it), ``requireMaster``
    (only a CAN master), ``baudrate``, ``debug`` (every line to and from the board goes to the log).

    Without a board, or with a firmware that does not fit this ImSwitch, there is no stage, laser or
    LED on it: ``_esp32``, which their managers take, raises why. ``client`` is there as soon as the
    board on USB fits, so that the others can be updated through it, and problem() is for the web app.
    """

    def __init__(self, rs232Info, name, **_lowLevelManagers):
        self.__logger = initLogger(self, instanceName=name)
        properties = rs232Info.managerProperties
        self._settings = {
            "serialport": properties.get("serialport"),
            "baudrate": properties.get("baudrate", 115200),
            "device_id": properties.get("deviceID"),
            "requireMaster": properties.get("requireMaster", False),
            "DEBUG": bool(properties.get("debug", False))}
        self.client = None
        self._error = None
        self._missing = None        # the port of the setup, when this computer has none of that name
        self._incomplete = False
        try:
            self.connect()
        except uc2rest.UC2Error:
            pass        # kept in _error
        problem = self.problem()
        if problem:
            self._incomplete = True
            self.__logger.error(f"No stage, laser or LED on this board: {problem['message']}")

    def connect(self, port=None, baudrate=None):
        """Connects, or connects again; without arguments as before. Raises uc2rest.UC2Error."""
        self._missing = None
        if port:
            self._settings["serialport"] = port
        if baudrate:
            self._settings["baudrate"] = baudrate
        port = port or self._port()
        try:
            if self.client is None:
                self.client = uc2rest.UC2Client(**{**self._settings, "serialport": port})
            else:
                self.client.connect(port, baudrate)
        except uc2rest.UC2Error as e:
            self._error = e
            raise
        self._error = None

    def _port(self):
        """The port to connect to: that of the setup, or "auto" when this computer has none of that name."""
        port = self._settings["serialport"]
        if (not isinstance(port, str) or port in ("auto", "mock") or os.path.exists(port)
                or port in [p.device for p in list_ports.comports()]):
            return port
        self.__logger.warning(f"This computer has no serial port {port}: looking for the board on all ports")
        self._missing = port
        return "auto"

    @property
    def _esp32(self):
        if self.client is None or self.client.outdated_nodes:
            raise RuntimeError(self.problem()["message"])
        return self.client

    def info(self):
        """What the board on USB says it is (the reply to /state_get), and "port"."""
        if isinstance(self._error, uc2rest.FirmwareMismatch):
            return {**self._error.info, "port": self._error.port}
        if self.client is None:
            return {}
        return {**self.client.serial.info, "port": self.client.serial.serialport}

    def problem(self):
        """Why there is no stage, laser or LED on this board, or None: {"message", "solution"}.

        solution: "update" its firmware, "restart" ImSwitch (the board fits by now), or None."""
        if self._error is not None:
            update = isinstance(self._error, uc2rest.FirmwareMismatch)
            where = f"This computer has no serial port {self._missing}, which the setup names. " if self._missing else ""
            return {"message": f"{where}{self._error}", "solution": "update" if update else None}
        if self.client.outdated_nodes:
            boards = ", ".join(f"{node.get('deviceTypeStr') or 'node'} {node['canId']}"
                               for node in self.client.outdated_nodes)
            return {"message": f"The firmware of these boards on the CAN bus does not fit this ImSwitch: {boards}. "
                               "There is no stage, laser or LED until they are updated.",
                    "solution": "update"}
        if self._incomplete:
            return {"message": "The microscope is connected now. Restart ImSwitch, so that it finds its stage, "
                               "lasers and LEDs.",
                    "solution": "restart"}
        return None

    def finalize(self):
        if self.client is not None:
            self.client.close()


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

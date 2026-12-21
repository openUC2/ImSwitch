import uc2rest as uc2  # pip install UC2-REST
from imswitch.imcommon.model import initLogger

class ESP32Manager:
    """ A low-level wrapper for TCP-IP communication (ESP32 REST API)
    """

    def __init__(self, rs232Info, name, **_lowLevelManagers):
        self.__logger = initLogger(self, instanceName=name)
        self._settings = rs232Info.managerProperties
        self._name = name
        try:
            self._host = rs232Info.managerProperties['host']
        except:
            self._host = None
        try:
            self._port = rs232Info.managerProperties['port']
        except:
            self._port = None
        try:
            self._serialport = rs232Info.managerProperties['serialport']
        except:
            self._serialport = None

        try:
            self._identity = rs232Info.managerProperties['identity']
        except:
            self._identity = "UC2_Feather"

        try:
            self._debugging = rs232Info.managerProperties['debug']
        except:
            self._debugging = False

        try:
            override_firmwarecheck = rs232Info.managerProperties['override_firmwarecheck']
        except:
            override_firmwarecheck = False
            
        try:
            baudrate = rs232Info.managerProperties['baudrate']
        except:
            baudrate = 115200

        # Optional: pin a specific board by USB serial number / port (deviceID)
        # and/or only ever connect to the CANopen master (requireMaster), so a
        # motor/slave board is never picked during auto-discovery.
        device_id = rs232Info.managerProperties.get('deviceID', None)
        require_master = rs232Info.managerProperties.get('requireMaster', False)
        if self._serialport is None and device_id:
            self._serialport = "auto"   # no such port: uc2rest searches for the deviceID

        # initialize the ESP32 device adapter
        self.__logger.info(f"Initializing ESP32 device adapter with host: {self._host}, port: {self._port}, identity: {self._identity}, serialport: {self._serialport}, baudrate: {baudrate}, deviceID: {device_id}, requireMaster: {require_master}")
        self._esp32 = uc2.UC2Client(host=self._host, port=80, identity=self._identity, serialport=self._serialport, baudrate=baudrate, DEBUG=self._debugging, logger=self.__logger, skipFirmwareCheck=override_firmwarecheck, device_id=device_id, requireMaster=require_master)


    def finalize(self):
        self._esp32.close()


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

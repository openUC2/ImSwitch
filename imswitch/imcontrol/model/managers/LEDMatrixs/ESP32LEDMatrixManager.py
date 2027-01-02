from uc2rest import UC2Error

from imswitch.imcommon.model import initLogger
from .LEDMatrixManager import LEDMatrixError, LEDMatrixManager


class ESP32LEDMatrixManager(LEDMatrixManager):
    """ LEDMatrixManager for controlling LEDs and LEDMatrixs connected to an
    ESP32 exposing a REST API
    Each LEDMatrixManager instance controls one LED.

    Manager properties:

    - ``rs232device`` -- name of the defined rs232 communication channel
      through which the communication should take place
    - ``Nx`` / ``Ny`` -- columns and rows; a light strip is one row, e.g. 41 x 1
    - ``ledNodeId`` -- CAN node id of the LED board, for a second one next to the lamp,
      e.g. 31 for the light strip of the overview camera. Without it the commands go to
      the lamp, which the firmware finds by itself (node 30).
    """

    def __init__(self, LEDMatrixInfo, name, **lowLevelManagers):
        self.__logger = initLogger(self, instanceName=name)
        self.power = 0
        self.I_max = 255
        self.intensity=0
        self.enabled = False
        self.channel_index = "led"

        try:
            self.Nx = LEDMatrixInfo.managerProperties['Nx']
            self.Ny = LEDMatrixInfo.managerProperties['Ny']
        except:
            self.Nx = 4
            self.Ny = 4

        # extract the special patterns from the user defined file
        try:
            self.SpecialPattern1 = LEDMatrixInfo.managerProperties['SpecialPattern1']
            self.SpecialPattern2 = LEDMatrixInfo.managerProperties['SpecialPattern2']
        except:
            self.SpecialPattern1 = 0
            self.SpecialPattern2 = 0

        self.NLeds = self.Nx*self.Ny

        self._rs232manager = lowLevelManagers['rs232sManager'][
            LEDMatrixInfo.managerProperties['rs232device']
        ]

        # initialize the LEDMatrix device that holds all necessary states^
        esp32 = self._rs232manager._esp32
        self.ledNodeId = LEDMatrixInfo.managerProperties.get('ledNodeId')
        if self.ledNodeId is None:
            self.mLEDmatrix = esp32.led
        else:
            self.mLEDmatrix = esp32.get_led(node=int(self.ledNodeId), Nx=self.Nx, Ny=self.Ny)

        super().__init__(LEDMatrixInfo, name, isBinary=False, valueUnits='mW', valueDecimals=0)

        if self.ledNodeId is not None:
            # dark from the start, like the lasers; a missing board is in the log right away
            try:
                self.setAll((0, 0, 0))
            except LEDMatrixError as e:
                self.__logger.error(e)

    def _switch(self, command, *args, **kwargs):
        """ One command to the LEDs. Raises LEDMatrixError when their board did not switch. """
        try:
            return command(*args, **kwargs)
        except UC2Error as e:
            self._shown = None
            board = '' if self.ledNodeId is None else f' (CAN node {self.ledNodeId})'
            raise LEDMatrixError(f'{self.name()}{board} did not switch: {e}') from e

    def setIndividualPattern(self, pattern, getReturn=False):
        r = self._switch(self.mLEDmatrix.send_LEDMatrix_array, pattern, getReturn = getReturn)
        self._shows('setIndividualPattern', pattern)
        return r

    def setAll(self, state=(0,0,0), intensity=None, getReturn=True):
        # dealing with on or off,
        # intensity is adjjusting the global value
        self._switch(self.mLEDmatrix.setAll, state=state, intensity=intensity, getReturn=getReturn)
        self._shows('setAll', state, self.mLEDmatrix.intensity)

    def setPattern(self, pattern):
        self._switch(self.mLEDmatrix.setPattern, ledpattern=pattern)

    def getPattern(self):
        return self.mLEDmatrix.getPattern()

    def setEnabled(self, enabled):
        """Turn on (N) or off (F) LEDMatrix emission"""
        self.enabled = enabled

    def setLEDSingle(self, indexled=0, state=(0,0,0)):
        """Handles output power.
        Sends a RS232 command to the LEDMatrix specifying the new intensity.
        """
        self._switch(self.mLEDmatrix.setSingle, indexled, state=state)
        self._shows('setLEDSingle', indexled, state, led=indexled)

    def setLEDIntensity(self, intensity=(0,0,0)):
        """ The LEDs that setAll or setLEDSingle switched on, in a new colour. """
        self._switch(self.mLEDmatrix.setIntensity, intensity)
        on = self.mLEDmatrix.ledpattern[:, :1] >= 1
        if on.all() or not on.any():
            self._shows('setAll', int(on.all()), intensity)
        else:
            self._shows('setIndividualPattern', on * intensity)

    def setValue(self, intensity, getReturn=False):
        """Handles output power.
        Sends a RS232 command to the LEDMatrix specifying the new intensity.
        """
        self.setAll(1, (intensity, intensity, intensity))

    # ----------------------------------------------------------------
    # Additional convenience methods you can add:
    # ----------------------------------------------------------------
    def setHalves(self, region="left", intensity=(255,255,255), getReturn=True, timeout=1):
        """
        Light up only left/right/top/bottom in 'color'.
        """
        self._switch(self.mLEDmatrix.send_LEDMatrix_halves, region=region, intensity=intensity, getReturn=getReturn, timeout=timeout)
        self._shows('setHalves', region, intensity)

    def setRing(self, radius=4, intensity=(255,255,255), getReturn=True, timeout=1):
        """
        Draw ring of radius on the matrix.
        """
        self._switch(self.mLEDmatrix.send_LEDMatrix_rings, radius=radius, intensity=intensity, getReturn=getReturn, timeout=timeout)
        self._shows('setRing', radius, intensity)

    def setCircle(self, radius=4, intensity=(255,255,255), getReturn=True, timeout=1):
        """
        Draw filled circle of radius.
        """
        self._switch(self.mLEDmatrix.send_LEDMatrix_circles, radius=radius, intensity=intensity, getReturn=getReturn, timeout=timeout)
        self._shows('setCircle', radius, intensity)

    def setStatus(self, status:str="idle") -> None:
        """ Sets the value of the LEDMatrix. """
        self._switch(self.mLEDmatrix.send_LEDMatrix_status, status=status)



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

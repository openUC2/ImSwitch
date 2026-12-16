from contextlib import contextmanager
from typing import Dict, List

from fastapi import HTTPException

from imswitch.imcommon.model import APIExport
from imswitch.imcontrol.model.managers.LEDMatrixs.LEDMatrixManager import LEDMatrixError
from ..basecontrollers import ImConWidgetController
from imswitch.imcommon.model import initLogger

class LEDMatrixController(ImConWidgetController):
    """ LED matrices and light strips: the lamp that lights the sample and, where the setup
    has one, e.g. the light strip of the overview camera.

    ``ledMatrixName`` picks one of getLEDMatrices; without it the endpoints mean the lamp.
    HTTP 404: no such matrix; 503: the LED board did not switch. """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__logger = initLogger(self)

        matrices = self._master.LEDMatrixsManager
        names = matrices.getAllDeviceNames()
        if not names:
            raise ValueError("no LED matrix in this setup")
        self.ledMatrix_name = matrices.lampName() or names[0]
        self.ledMatrix = matrices[self.ledMatrix_name]
        self.nLedsX = self.ledMatrix.Nx
        self.nLedsY = self.ledMatrix.Ny

        self._ledmatrixMode = ""

    @contextmanager
    def _matrix(self, name: str = ""):
        """ The LED matrix ``name`` for one command, its errors as HTTP errors. """
        matrices = self._master.LEDMatrixsManager
        if name and name not in matrices.getAllDeviceNames():
            raise HTTPException(status_code=404, detail=f"No LED matrix {name!r} in this setup.")
        try:
            yield matrices[name] if name else self.ledMatrix
        except LEDMatrixError as e:
            raise HTTPException(status_code=503, detail=str(e))

    @APIExport()
    def getLEDMatrices(self) -> List[Dict]:
        """ The LED matrices of the setup: name, columns and rows, isStrip (one row: no rings,
        circles or halves) and rgb, the colour all LEDs show ([0, 0, 0] = off, null = a
        pattern, or not known). """
        return [{"name": name, "nLedsX": matrix.Nx, "nLedsY": matrix.Ny,
                 "isStrip": matrix.isStrip, "rgb": matrix.rgb}
                for name, matrix in self._master.LEDMatrixsManager]

    @APIExport()
    def setAllLEDOn(self, getReturn=True, ledMatrixName: str = ""):
        """ Switch all LEDs on in the last colour. """
        self.setAllLED(state=(1,1,1), getReturn=getReturn, ledMatrixName=ledMatrixName)

    @APIExport()
    def setAllLEDOff(self, getReturn=True, ledMatrixName: str = ""):
        """ Switch all LEDs off. """
        self.setAllLED(state=(0,0,0),getReturn=getReturn, ledMatrixName=ledMatrixName)

    @APIExport()
    def setAllLED(self, state:int=None, intensity:int=None, intensity_r:int=None, intensity_g:int=None, intensity_b:int=None, getReturn:bool=True,
                  ledMatrixName: str = ""):
        """ All LEDs in one colour: intensity_r, intensity_g and intensity_b (0 to 255), or
        ``state`` 0 / 1 with a white ``intensity``. """
        with self._matrix(ledMatrixName) as matrix:
            if intensity_r is not None and intensity_g is not None and intensity_b is not None:
                intensity = (intensity_r, intensity_g, intensity_b)
                matrix.setAll(intensity=intensity, state=(intensity_r>0, intensity_g>0, intensity_b>0),getReturn=getReturn)

            else:
                if intensity is not None:
                    self.setIntensity(intensity=intensity, ledMatrixName=ledMatrixName)
                matrix.setAll(state=state,getReturn=getReturn)

    @APIExport()
    def setIntensity(self, intensity:int=None, ledMatrixName: str = ""):
        """ A new white intensity (0 to 255) for the LEDs that are on. """
        if intensity is None:
            pass
        else:
            # this is only if the GUI/API is calling this function
            intensity = int(intensity)

        with self._matrix(ledMatrixName) as matrix:
            matrix.setLEDIntensity(intensity=(intensity,intensity,intensity))

    @APIExport()
    def setLED(self, LEDid:int, state:int=None, ledMatrixName: str = ""):
        """ Switch one LED, the others stay as they are. """
        self._ledmatrixMode = "single"
        with self._matrix(ledMatrixName) as matrix:
            matrix.setLEDSingle(indexled=int(LEDid), state=state)

    @APIExport()
    def setEnabled(self, enabled:bool, ledMatrixName: str = "") -> None:
        """ Sets the value of the LEDMatrix. """
        self.setAllLED(state=enabled, intensity=None, ledMatrixName=ledMatrixName)

    @APIExport()
    def setValue(self, value:int, ledMatrixName: str = "") -> None:
        """ Sets the value of the LEDMatrix. """
        self.setIntensity(intensity=value, ledMatrixName=ledMatrixName)
        self.setAllLED(state=(1,1,1), intensity=value, ledMatrixName=ledMatrixName)

    @APIExport()
    def setRing(self, ringRadius: int, intensity: int, intensity_r: int=None, intensity_g: int=None, intensity_b: int=None,
                ledMatrixName: str = "") -> None:
        """ Sets the value of the LEDMatrix. """
        #self.setIntensity(intensity=intensity)
        if intensity_r is not None and intensity_g is not None and intensity_b is not None:
            intensity = (intensity_r, intensity_g, intensity_b)
        with self._matrix(ledMatrixName) as matrix:
            matrix.setRing(radius=ringRadius, intensity=intensity)

    @APIExport()
    def setCircle(self, circleRadius: int, intensity: int, intensity_r: int=None, intensity_g: int=None, intensity_b: int=None,
                  ledMatrixName: str = "") -> None:
        """ Sets the value of the LEDMatrix. """
        #self.setIntensity(intensity=intensity)
        if intensity_r is not None and intensity_g is not None and intensity_b is not None:
            intensity = (intensity_r, intensity_g, intensity_b)
        with self._matrix(ledMatrixName) as matrix:
            matrix.setCircle(radius=circleRadius, intensity=intensity)

    @APIExport()
    def setHalves(self, intensity: int, direction: str, intensity_r: int=None, intensity_g: int=None, intensity_b: int=None,
                  ledMatrixName: str = "") -> None:
        """ Sets the value of the LEDMatrix. """
        #self.setIntensity(intensity=intensity)
        if intensity_r is not None and intensity_g is not None and intensity_b is not None:
            intensity = (intensity_r, intensity_g, intensity_b)
        with self._matrix(ledMatrixName) as matrix:
            matrix.setHalves(intensity=intensity, region=direction)

    @APIExport()
    def setStatus(self, status:str="idle", ledMatrixName: str = "") -> None:
        """ Sets the value of the LEDMatrix. """
        with self._matrix(ledMatrixName) as matrix:
            matrix.setStatus(status=status)

    @APIExport()
    def setLEDs(self, ledIds: str = "", intensity_r: int = 255, intensity_g: int = 255,
                intensity_b: int = 255, ledMatrixName: str = "") -> None:
        """ Light exactly the comma-separated chain indices ``ledIds``, all others off. """
        ids = [int(s) for s in ledIds.split(",") if s.strip()]
        with self._matrix(ledMatrixName) as matrix:
            matrix.setLEDs(ids, (intensity_r, intensity_g, intensity_b))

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

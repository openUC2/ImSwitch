from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import numpy as np

from . import ledgeometry


class LEDMatrixError(RuntimeError):
    """ The LEDs did not switch. """


class LEDMatrixManager(ABC):
    """ Abstract base class for managers that control LEDMatrixs. Each type of
    LEDMatrix corresponds to a manager derived from this class.

    Geometry (manager properties, see ledgeometry.py):

    - ``ledLayout`` -- bundled layout name ("geodome80", "illumination_ring136"), CSV path
      or {"grid": [nx, ny], "pitch_mm": .., "height_mm": ..}; default: Nx x Ny grid
    - ``ledCalibration`` -- {"rotation_deg", "flip", "offset_mm"}: LED frame -> camera
    """

    @abstractmethod
    def __init__(self, LEDMatrixInfo, name: str, isBinary: bool, valueUnits: str,
                 valueDecimals: int, isModulated: bool = False) -> None:
        """
        Args:
            LEDMatrixInfo:
        """

        self._LEDMatrixInfo = LEDMatrixInfo
        props = LEDMatrixInfo.managerProperties
        self.ledLayout = props.get('ledLayout', {'grid': [props.get('Nx', 8), props.get('Ny', 8)]})
        self.positions = ledgeometry.load_layout(self.ledLayout)
        self.calibration = {**ledgeometry.DEFAULT_CALIBRATION, **props.get('ledCalibration', {})}
        self.__name = name
        self.__pattern = None
        self.valueUnits = valueUnits
        self.valueDecimals = valueDecimals
        self.isModulated = isModulated
        self.isBinary = False
        self.wavelength = 0
        self.valueRangeMin = 0
        self.valueRangeMax = 255
        self.valueRangeStep = 1
        self.valueUnits = ""
        self._shown = None   # what the LEDs show, see getState


    def name(self) -> str:
        """ Unique LEDMatrix name, defined in the LEDMatrix's setup info. """
        return self.__name

    @property
    def isStrip(self) -> bool:
        """ One row of LEDs: a plain light, without rings, circles or halves. """
        return 1 in (getattr(self, 'Nx', 0), getattr(self, 'Ny', 0))

    def setEnabled(self, enabled: bool) -> None:
        """ Sets whether the LEDMatrix is enabled. """
        pass

    def setAll(self, intensity=0, getReturn=True) -> None:
        """ Sets the value of the LEDMatrix. """
        pass

    def setPattern(self, pattern) -> None:
        """ Sets the value of the LEDMatrix. """
        pass

    def setEnabled(self, enabled) -> None:
        """ Sets the value of the LEDMatrix. """
        pass

    def setLEDSingle(self, index=0, intensity=0) -> None:
        """ Sets the value of the LEDMatrix. """
        pass

    def setIndividualPattern(self, pattern, getReturn=False) -> None:
        """ Sets the value of the LEDMatrix. """
        pass

    def illuminationNA(self) -> np.ndarray:
        """ (N, 2) illumination NA of every LED in camera frame, see ledgeometry. """
        return ledgeometry.illumination_na(self.positions, self.calibration)

    def setLEDs(self, ids, rgb=(255, 255, 255), getReturn=True):
        """ Light exactly the LEDs ``ids`` (chain indices) in ``rgb``, all others off. """
        pattern = np.zeros((len(self.positions), 3), dtype=int)
        pattern[list(ids)] = rgb
        return self.setIndividualPattern(pattern, getReturn=getReturn)

    def setEnabled(self, enabled) -> None:
        """ Sets the value of the LEDMatrix. """
        pass

    def setValue(self, value) -> None:
        """ Sets the value of the LEDMatrix. """
        pass

    def _shows(self, method: str, *args, led: Optional[int] = None) -> None:
        """ Remember a command as what the LEDs show now. One for a single LED (its index
        ``led``) adds to what the others show. """
        others = (self._shown or {}) if led is not None else {}
        self._shown = {**others, led: (method, args)}

    def getState(self) -> Optional[Dict]:
        """ What the LEDs show, for setState; None: not known (no command sent yet). """
        return self._shown

    def setState(self, state: Optional[Dict]) -> None:
        """ Show again what getState returned; None switches the LEDs off. """
        for method, args in (state or {None: ('setAll', ((0, 0, 0),))}).values():
            getattr(self, method)(*args)

    @property
    def rgb(self) -> Optional[Tuple[int, int, int]]:
        """ (r, g, b) of all LEDs, (0, 0, 0) when off; None: a pattern, or not known. """
        method, args = (self._shown or {}).get(None, (None, ()))
        if method != 'setAll' or len(self._shown) > 1:
            return None
        state, colour = args
        return tuple(int(v) for v in np.broadcast_to(colour, 3) * (np.sum(state) > 0))

    def setRing(self, radius: int, intensity: int) -> None:
        """ Sets the value of the LEDMatrix. """
        pass

    def setCircle(self, radius: int, intensity: int) -> None:
        """ Sets the value of the LEDMatrix. """
        pass

    def setHalves(self, intensity: int, region: str) -> None:
        """ Sets the value of the LEDMatrix. """
        pass

    def setStatus(self, status:str="idle") -> None:
        """ Sets the value of the LEDMatrix (e.g. for error indication). """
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

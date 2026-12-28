from uc2rest import UC2Error

from imswitch.imcommon.model import initLogger
from .LaserManager import LaserManager

class ESP32LEDLaserManager(LaserManager):
    """ LaserManager for controlling LEDs and LAsers connected to an
    ESP32 exposing a REST API
    Each LaserManager instance controls one LED/Laser channel on the ESP32.

    Manager properties:

    - ``rs232device`` -- name of the defined rs232 communication channel
      through which the communication should take place

    """

    def __init__(self, laserInfo, name, **lowLevelManagers):
        super().__init__(laserInfo, name, isBinary=False, valueUnits='mW', valueDecimals=0)
        self._rs232manager = lowLevelManagers['rs232sManager'][
            laserInfo.managerProperties['rs232device']
        ]
        if type(laserInfo.managerProperties['channel_index']) != int:
            # In older Versions we allowed the Ledmatrix to be accessible via the name 'LED', this is now deprecated
            raise ValueError("channel_index must be an integer. Most likely you have an old config file, please update it to use the channel index (0-3...) instead of the name 'LED'.")
        
        self.__logger = initLogger(self, instanceName=name)

        self._esp32 = self._rs232manager._esp32
        self._laser = self._esp32.laser

        # preset the pattern
        self.power = 0
        self.channel_index = laserInfo.managerProperties['channel_index']

        # do we want to vary the laser intensity to despeckle the image?
        try:
            self.laser_despeckle_amplitude = laserInfo.managerProperties['laser_despeckle_amplitude']
            self.laser_despeckle_period = laserInfo.managerProperties['laser_despeckle_period']
            self.__logger.debug("Laser despeckle enabled")
        except:
            self.laser_despeckle_amplitude = 0. # %
            self.laser_despeckle_period = 10 # ms
            self.__logger.debug("Laser despeckle disabled")

        # set the laser to 0
        self.enabled = False
        self.setEnabled(self.enabled)

        self._laser.register_callback(self.channel_index, self._switched)

    def _switched(self, value):
        """The gamepad has switched this laser. LaserController tells the web app."""
        self.enabled = value > 0
        if self.enabled:
            self.power = value

    def setEnabled(self, enabled,  getReturn=False):
        """Turn on (N) or off (F) laser emission. getReturn: waits for the board and raises uc2rest's
        Refused or NoAnswer when it did not switch; without it, that is only in the log."""
        self.enabled = enabled
        self._laser.set_laser(self.channel_index,
                                            int(self.power*self.enabled),
                                            despeckleAmplitude = self.laser_despeckle_amplitude,
                                            despecklePeriod = self.laser_despeckle_period,
                                            is_blocking=getReturn)

    def setValue(self, power, getReturn=False):
        """Handles output power.
        Sends a RS232 command to the laser specifying the new intensity.
        """
        self.power = power
        if self.enabled:
            self._laser.set_laser(self.channel_index,
                                int(self.power),
                                despeckleAmplitude = self.laser_despeckle_amplitude,
                                despecklePeriod = self.laser_despeckle_period,
                                is_blocking=getReturn)

    def setStrobe(self, enable, delayUs=0, widthUs=20):
        """Flash this channel on every CANopen SYNC instead of lighting it via PWM.

        ``delayUs`` is the time from SYNC reception to LED on and ``widthUs``
        the flash length, both in µs (the firmware clamps the width to its
        safety limit). While strobing, the firmware ignores normal intensity
        writes for this channel; ``enable=False`` hands the pin back to PWM.

        Returns the board's reply, ``{"strobe": {"supported": 1, ...}}``, with
        an ``"error"`` when it did not do it.
        """
        try:
            return self._laser.set_strobe(self.channel_index, enable=bool(enable),
                                          delay_us=int(round(float(delayUs))),
                                          width_us=int(round(float(widthUs))))
        except UC2Error as e:
            self.__logger.error(f"Could not switch the strobe {'on' if enable else 'off'}: {e}")
            return {"strobe": getattr(e, "reply", {}).get("strobe", {}), "error": str(e)}

    def getPWMSettings(self):
        """Firmware PWM parameters of this channel from /laser_get, e.g.
        {"LASERid":1,"LASERval":0,"LASERmax":1024,"LASERRes":10,"LASERFreq":5000,...};
        None when the board does not report them."""
        try:
            return self._laser.get_laser(self.channel_index)
        except UC2Error as e:
            self.__logger.error(f"getPWMSettings on channel {self.channel_index} failed: {e}")
            return None

    def setPWMSettings(self, frequency=None, resolution=None):
        """Change PWM frequency (Hz) and/or resolution (bits); the firmware
        switches the channel off while doing so (on-board lasers only)."""
        self._laser.set_laser_pwm(self.channel_index, frequency=frequency, resolution=resolution)
        return self.getPWMSettings()

    def sendTrigger(self, triggerId):
        return self._esp32.digitalout.sendTrigger(triggerId)

    def setGalvo(self,channel=1, frequency=1, offset=0, amplitude=1, clk_div=0, phase=0, invert=1, timeout=1):
        self._esp32.galvo.set_dac(
            channel=channel, frequency=frequency, offset=offset, amplitude=amplitude, clk_div=clk_div,
            phase=phase, invert=invert, timeout=timeout)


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

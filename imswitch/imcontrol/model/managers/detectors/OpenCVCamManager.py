import numpy as np

from imswitch.imcommon.model import initLogger
from .DetectorManager import DetectorManager, DetectorAction, DetectorNumberParameter, DetectorListParameter

# Parameters CameraOpenCV.getPropertyValue() can answer. Everything else is
# write-only or ImSwitch-side bookkeeping, and querying it would only produce
# "property does not exist" warnings from the camera wrapper.
_HARDWARE_READABLE_PARAMS = (
    'exposure', 'gain', 'blacklevel', 'image_width', 'image_height',
    'pixel_format', 'exposure_mode', 'awb_mode', 'white_balance_temperature',
)


class OpenCVCamManager(DetectorManager):
    """ DetectorManager for USB (UVC) webcams through OpenCV, e.g. the FRAME's
    overview camera.

    Manager properties:

    - ``cameraListIndex`` -- index into the /dev/video* nodes (Linux), else
      OpenCV's camera index
    - ``cameraDevicePath`` -- the camera's stable name, e.g.
      ``/dev/v4l/by-id/usb-...-video-index0`` or a ``/dev/v4l/by-path/`` name:
      only this camera is opened, never another in its place
    - ``captureWidth``, ``captureHeight``, ``fourcc`` (default MJPG) -- the
      picture size asked for (the camera's default without them)
    - ``exposureMode`` (auto | manual), ``exposureMs``, ``gain``,
      ``whiteBalanceTemperature`` (K; sets the white balance to manual) --
      set at start and at every reopen
    - ``v4l2Controls`` -- further V4L2 controls by the names ``v4l2-ctl
      --list-ctrls`` prints, e.g. ``{"power_line_frequency": 1, "sharpness": 0}``;
      ``powerLineFrequency`` is short for the first
    - ``opencvcam`` -- initial values of the parameters below (older setups)

    Note that the OpenCV/V4L backend has no binning control, so this manager
    only ever reports a binning of 1.
    """

    def __init__(self, detectorInfo, name, **_lowLevelManagers):
        self.__logger = initLogger(self, instanceName=name)
        props = detectorInfo.managerProperties

        try: # FIXME: get that form the real camera
            isRGB = props['isRGB']
        except:
            isRGB = False

        try:
            pixelSize = props['cameraEffPixelsize'] # mum
        except:
            # returning back to default pixelsize
            pixelSize = 1

        # Flip is set by PixelCalibrationController via setFlipImage() once the
        # per-detector affine calibration has been loaded from the setup config.
        flipImage = (False, False)

        controls = dict(props.get('v4l2Controls') or {})
        if 'powerLineFrequency' in props:
            controls.setdefault('power_line_frequency', props['powerLineFrequency'])
        size = (props['captureWidth'], props['captureHeight']) \
            if props.get('captureWidth') and props.get('captureHeight') else None
        self._camera = self._getOpenCVObj(props.get('cameraListIndex', 0), isRGB, flipImage,
                                          devicePath=props.get('cameraDevicePath'), captureSize=size,
                                          fourcc=props.get('fourcc', 'MJPG'), controls=controls)

        model = self._camera.model
        self._running = False

        # the explicit keys win over the older 'opencvcam' block
        explicit = {'exposure': props.get('exposureMs'), 'gain': props.get('gain'),
                    'white_balance_temperature': props.get('whiteBalanceTemperature'),
                    'exposure_mode': props.get('exposureMode'),
                    'awb_mode': 'manual' if props.get('whiteBalanceTemperature') else None}
        for propertyName, propertyValue in (props.get('opencvcam') or {}).items():
            if explicit.get(propertyName) is None:
                self._camera.setPropertyValue(propertyName, propertyValue)
        for propertyName, propertyValue in explicit.items():   # values first, then the modes
            if propertyValue is not None:
                self._camera.setPropertyValue(propertyName, propertyValue)

        fullShape = (self._camera.getPropertyValue('image_width'),
                     self._camera.getPropertyValue('image_height'))

        def now(name, default):
            try:
                value = self._camera.getPropertyValue(name)
            except Exception:
                return default
            return default if value is None or value is False else value

        def limits(control, scale=1.0):
            info = getattr(self._camera, 'controlInfo', lambda _: None)(control)
            return {} if not info else {'valueMin': info['min'] * scale, 'valueMax': info['max'] * scale}

        # Prepare parameters
        parameters = {
            # V4L2 counts the exposure in 100 µs
            'exposure': DetectorNumberParameter(group='Misc', value=now('exposure', 100), valueUnits='ms',
                                                editable=True, **limits('exposure_time_absolute', 0.1)),
            # manual: 'exposure' is applied; auto: the camera's own auto exposure
            'exposure_mode': DetectorListParameter(group='Misc', value=now('exposure_mode', 'auto'),
                                                   options=['auto', 'manual'], editable=True),
            'gain': DetectorNumberParameter(group='Misc', value=now('gain', 1), valueUnits='arb.u.',
                                            editable=True),
            'blacklevel': DetectorNumberParameter(group='Misc', value=100, valueUnits='arb.u.',
                                            editable=True),
            'image_width': DetectorNumberParameter(group='Misc', value=fullShape[0], valueUnits='arb.u.',
                        editable=False),
            'image_height': DetectorNumberParameter(group='Misc', value=fullShape[1], valueUnits='arb.u.',
                        editable=False),
            'pixel_format': DetectorListParameter(group='Misc', value='Mono12', options=['Mono8','Mono12'], editable=True),
            'Camera pixel size': DetectorNumberParameter(group='Miscellaneous', value=pixelSize,
                                                valueUnits='µm', editable=True)
            }
        if isRGB:
            # manual: 'white_balance_temperature' is applied; auto: the camera's own
            parameters['awb_mode'] = DetectorListParameter(group='Misc', value=now('awb_mode', 'auto'),
                                                           options=['auto', 'manual'], editable=True)
            parameters['white_balance_temperature'] = DetectorNumberParameter(
                group='Misc', value=now('white_balance_temperature', 4600), valueUnits='K', editable=True,
                **limits('white_balance_temperature'))

        # Prepare actions
        actions = {
            'More properties': DetectorAction(group='Misc',
                                              func=self._camera.openPropertiesGUI)
        }

        super().__init__(detectorInfo, name, fullShape=fullShape, supportedBinnings=[1],
                         model=model, parameters=parameters, actions=actions, croppable=True)

    def getLatestFrame(self, is_save=False, returnFrameNumber=False):
        if returnFrameNumber:
            frame, frameNumber = self._camera.getLast(returnFrameNumber=returnFrameNumber)
            return frame, frameNumber
        else:
            frame = self._camera.getLast(returnFrameNumber=returnFrameNumber)
            return frame

        if is_save:
            return self._camera.getLastChunk()
        else:
            return self._camera.getLast()

    def setParameter(self, name, value):
        """Sets a parameter value and returns the value.
        If the parameter doesn't exist, i.e. the parameters field doesn't
        contain a key with the specified parameter name, an error will be
        raised."""

        super().setParameter(name, value)

        if name not in self._DetectorManager__parameters:
            raise AttributeError(f'Non-existent parameter "{name}" specified')

        value = self._camera.setPropertyValue(name, value)
        return value

    @property
    def pixelSizeUm(self):
        umxpx = self.parameters['Camera pixel size'].value
        return [1, umxpx, umxpx]

    def setPixelSizeUm(self, pixelSizeUm):
        self.parameters['Camera pixel size'].value = pixelSizeUm

    def getParameter(self, name):
        """Gets a parameter value and returns the value.
        If the parameter doesn't exist, i.e. the parameters field doesn't
        contain a key with the specified parameter name, an error will be
        raised."""

        if name not in self.parameters:
            raise AttributeError(f'Non-existent parameter "{name}" specified')

        value = self._camera.getPropertyValue(name)
        return value

    def refreshParameters(self):
        """Re-read the camera-backed parameters (exposure, gain, ...)."""
        return self._refreshParametersFromCamera(_HARDWARE_READABLE_PARAMS)

    def getCameraStatus(self):
        """ Returns comprehensive OpenCV camera status information. """
        status = super().getCameraStatus()

        status['cameraType'] = 'OpenCV'
        status['isMock'] = self._camera.model == "mock"
        status['isConnected'] = getattr(self._camera, 'camera', None) is not None
        status['isAcquiring'] = self._running
        try:   # device path and node, size, pixel format, V4L2 controls
            status['device'] = self._camera.deviceInfo()
        except Exception:
            pass
        return status

    def getDeviceInfo(self):
        """What identifies the camera and its picture (device, size, format, V4L2
        controls); {} for the stand-in camera."""
        try:
            return self._camera.deviceInfo()
        except Exception:
            return {}

    def setFlipImage(self, flipY: bool, flipX: bool):
        """
        Set flip settings for the camera during runtime.

        Args:
            flipY: Whether to flip vertically
            flipX: Whether to flip horizontally
        """
        self._camera.setFlipImage(flipY, flipX)
        self.__logger.info(f"Updated flip settings: flipY={flipY}, flipX={flipX}")

    def setBinning(self, binning):
        super().setBinning(binning)

    def getChunk(self):
        return np.expand_dims(self._camera.getLastChunk(),0)

    def flushBuffers(self):
        pass

    def startAcquisition(self):
        if not self._running:
            self._camera.start_live()
            self._running = True
            self.__logger.debug('startlive')

    def stopAcquisition(self):
        if self._running:
            self._running = False
            self._camera.suspend_live()
            self.__logger.debug('suspendlive')

    def stopAcquisitionForROIChange(self):
        self._running = False
        self._camera.stop_live()
        self.__logger.debug('stoplive for roi change')

    def finalize(self) -> None:
        super().finalize()
        self.__logger.debug('Safely disconnecting the camera...')
        self._camera.close()

    def crop(self, hpos, vpos, hsize, vsize):
        def cropAction():
            # self.__logger.debug(
            #     f'{self._camera.model}: crop frame to {hsize}x{vsize} at {hpos},{vpos}.'
            # )
            self._camera.setROI(hpos, vpos, hsize, vsize)

        self._performSafeCameraAction(cropAction)
        # TODO: unsure if frameStart is needed? Try without.
        # This should be the only place where self.frameStart is changed
        # self._frameStart = (hpos, vpos)
        # Only place self.shapes is changed
        #vsize = self._camera.getPropertyValue('image_width')
        #hsize = self._camera.getPropertyValue('image_height')
        self._shape = self._camera.shape

    def _performSafeCameraAction(self, function):
        """ This method is used to change those camera properties that need
        the camera to be idle to be able to be adjusted.
        """

        wasrunning = self._running
        self.stopAcquisitionForROIChange()
        function()
        if wasrunning:
            self.startAcquisition()

    def openPropertiesDialog(self):
        self._camera.openPropertiesGUI()

    def _getOpenCVObj(self, cameraindex=0, isRGB=0, flipImage=(False, False), **options):
        try:
            from imswitch.imcontrol.model.interfaces.opencvcam import CameraOpenCV
            self.__logger.debug('Trying to initialize OpenCV IMX219 camera')
            camera = CameraOpenCV(cameraindex, isRGB=isRGB, flipImage=flipImage, **options)
        except Exception as e:
            self.__logger.error(e)
            self.__logger.warning('Failed to initialize OpenCV IMX219 camera, loading TIS mocker')
            from imswitch.imcontrol.model.interfaces.tiscamera_mock import MockCameraTIS
            camera = MockCameraTIS()

        self.__logger.info(f'Initialized camera, model: {camera.model}')
        return camera

    def closeEvent(self):
        self._camera.close()

# Copyright (C) ImSwitch developers 2021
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

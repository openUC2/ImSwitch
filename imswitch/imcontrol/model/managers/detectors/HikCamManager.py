
from imswitch.imcommon.model import initLogger
from .DetectorManager import DetectorManager, DetectorAction, DetectorNumberParameter, DetectorListParameter, DetectorBooleanParameter

# Parameters CameraHIK.getPropertyValue() can answer. Everything else is
# write-only or ImSwitch-side bookkeeping, and querying it would only produce
# "property does not exist" warnings from the camera wrapper.
_HARDWARE_READABLE_PARAMS = (
    'exposure', 'gain', 'blacklevel', 'exposure_mode', 'frame_rate',
    'frame_number', 'image_width', 'image_height', 'trigger_source',
    'awb_mode', 'red_gain', 'blue_gain',
)


class HikCamManager(DetectorManager):
    """ DetectorManager that deals with TheImagingSource cameras and the
    parameters for frame extraction from them.

    Manager properties:

    - ``cameraListIndex`` -- the camera's index in the Hik Vision camera list (list
      indexing starts at 0); set this string to an invalid value, e.g. the
      string "mock" to load a mocker
    - ``hik`` -- dictionary of Hik Vision camera properties
    - ``supportedBinnings`` -- list of selectable binning factors (default
      ``[1, 2, 4]``, applied through the BinningX/BinningY nodes)
    """

    def __init__(self, detectorInfo, name, **_lowLevelManagers):
        self.__logger = initLogger(self, instanceName=name)
        self.detectorInfo = detectorInfo

        cameraId = detectorInfo.managerProperties['cameraListIndex']
        # NOTE: pixel size and flip are owned by PixelCalibrationController and
        # injected via setPixelSizeUm() / setFlipImage() during startup. We only
        # use defaults here so the camera can come up before calibration is loaded.
        pixelSize = 1.0

        try:
            self._mockstackpath = detectorInfo.managerProperties['mockstackpath']
        except:
            self._mockstackpath = None

        try: # FIXME: get that form the real camera
            isRGB = detectorInfo.managerProperties['isRGB']
        except:
            isRGB = False

        try:
            self._mocktype = detectorInfo.managerProperties['mocktype']
        except:
            self._mocktype = "normal"

        # Flip is set by PixelCalibrationController via setFlipImage() once the
        # per-detector affine calibration has been loaded from the setup config.
        flipImage = (False, False)

        # load binning from config
        try:
            binning = detectorInfo.managerProperties['binning']
        except:
            binning = 1
        # Frame rate must reach the CONSTRUCTOR: openCamera() decides there
        # whether to enable the rate limiter at all, and CameraHIK's default is
        # 30 fps. Leaving it out meant a setup file asking for -1 ("no cap")
        # still got a hard 30 fps cap applied behind its back — and on a link
        # that only carries ~29 fps that surplus queues inside the camera and
        # shows up as live-view latency that grows until the stream restarts.
        try:
            frame_rate = float(detectorInfo.managerProperties['hikcam']['frame_rate'])
        except (KeyError, TypeError, ValueError):
            frame_rate = -1

        self._camera = self._getHikObj(cameraId, isRGB, binning, flipImage, frame_rate)

        for propertyName, propertyValue in detectorInfo.managerProperties['hikcam'].items():
            self._camera.setPropertyValue(propertyName, propertyValue)

        fullShape = (self._camera.SensorWidth, #TODO: This can be zero if loaded from Windows, why?
                     self._camera.SensorHeight)
        self._unbinnedWidth = fullShape[0]      # the camera starts unbinned (pixelSizeUm)

        model = self._camera.model
        self._running = False
        self._adjustingParameters = False

        # TODO: Not implemented yet
        self.crop(hpos=0, vpos=0, hsize=fullShape[0], vsize=fullShape[1])

        # Read actual values from camera hardware instead of using hardcoded defaults
        exposure_min = exposure_max = None
        try:
            hw_exposure = self._camera.get_exposuretime()  # returns (current, min, max) in µs
            # SDK returns µs, UI expects ms → divide by 1000
            initial_exposure = hw_exposure[0] / 1000 if hw_exposure and hw_exposure[0] is not None else 100
            if hw_exposure and hw_exposure[1] is not None:
                exposure_min = hw_exposure[1] / 1000
            if hw_exposure and hw_exposure[2] is not None:
                exposure_max = hw_exposure[2] / 1000
        except Exception:
            initial_exposure = 100
        gain_min = gain_max = None
        try:
            hw_gain = self._camera.get_gain()  # returns (current, min, max)
            initial_gain = hw_gain[0] if hw_gain and hw_gain[0] is not None else 1
            gain_min, gain_max = hw_gain[1], hw_gain[2]
        except Exception:
            initial_gain = 1

        try:
            initial_frame_rate = self._camera.getPropertyValue('frame_rate')
        except Exception:
            initial_frame_rate = frame_rate

        # Prepare parameters
        parameters = {
            'exposure': DetectorNumberParameter(group='Misc', value=initial_exposure, valueUnits='ms',
                                                editable=True, valueMin=exposure_min,
                                                valueMax=exposure_max),
            'gain': DetectorNumberParameter(group='Misc', value=initial_gain, valueUnits='arb.u.',
                                            editable=True, valueMin=gain_min, valueMax=gain_max),
            'blacklevel': DetectorNumberParameter(group='Misc', value=100, valueUnits='arb.u.',
                                            editable=True),
            'image_width': DetectorNumberParameter(group='Misc', value=fullShape[0], valueUnits='arb.u.',
                        editable=False),
            'image_height': DetectorNumberParameter(group='Misc', value=fullShape[1], valueUnits='arb.u.',
                        editable=False),
            # Seeded from the camera, not from a constant: a hard-coded -1 here
            # reported "no cap" in the UI while the camera was actually capped.
            'frame_rate': DetectorNumberParameter(group='Misc', value=initial_frame_rate,
                                    valueUnits='fps', editable=True),
            'frame_number': DetectorNumberParameter(group='Misc', value=1, valueUnits='frames',
                                    editable=False),
            'exposure_mode': DetectorListParameter(group='Misc', value='manual',
                            options=['manual', 'auto', 'single'], editable=True),
            'flat_fielding': DetectorBooleanParameter(group='Misc', value=True, editable=True),
            'mode': DetectorBooleanParameter(group='Misc', value=name, editable=False), # auto or manual exposure settings
            'previewMinValue': DetectorNumberParameter(group='Misc', value=0, valueUnits='arb.u.',
                                    editable=True),
            'previewMaxValue': DetectorNumberParameter(group='Misc', value=self._getPreviewMaxValue(), valueUnits='arb.u.',
                                    editable=True),
            'trigger_source': DetectorListParameter(group='Acquisition mode',
                            value='Continous',
                            options=['Continous',
                                        'Internal trigger',
                                        'External trigger'],
                            editable=True),
            'Camera pixel size': DetectorNumberParameter(group='Miscellaneous', value=pixelSize,
                                                valueUnits='µm', editable=True)
            }
        # Colour cameras: white balance through SettingsController.setWhiteBalance /
        # setColourGains. A scan locks it (see ExperimentController) so the colour
        # of a stained slide does not change from tile to tile.
        self._isRGB = bool(isRGB) and getattr(self._camera, "get_white_balance_mode", None) is not None
        stored = detectorInfo.managerProperties.get('whiteBalance')
        if self._isRGB and isinstance(stored, dict) and stored.get('red') and stored.get('blue'):
            # the gains measured on clear glass (SettingsController.setWhiteBalance once / setColourGains)
            try:
                self._camera.set_white_balance_mode('manual')
                self._camera.set_balance_ratio('red', float(stored['red']))
                self._camera.set_balance_ratio('blue', float(stored['blue']))
            except Exception as e:
                self.__logger.warning(f"Stored white balance not applied: {e}")
        if self._isRGB:
            awb = self._camera.get_white_balance_mode() or 'manual'
            parameters.update({
                'awb_mode': DetectorListParameter(group='Color', value=awb,
                                                  options=['auto', 'manual', 'once'], editable=True),
                'red_gain': DetectorNumberParameter(group='Color',
                                                    value=self._camera.get_balance_ratio('red') or 1.0,
                                                    valueUnits='arb.u.', editable=True),
                'blue_gain': DetectorNumberParameter(group='Color',
                                                     value=self._camera.get_balance_ratio('blue') or 1.0,
                                                     valueUnits='arb.u.', editable=True),
            })

        # Prepare actions
        actions = {
            'More properties': DetectorAction(group='Misc',
                                              func=self._camera.openPropertiesGUI)
        }

        try:
            supportedBinnings = [int(b) for b in
                                 detectorInfo.managerProperties['supportedBinnings']]
            if not supportedBinnings:
                raise ValueError('empty supportedBinnings')
        except Exception:
            supportedBinnings = [1, 2, 4]
        # The configured startup binning has to be selectable, otherwise the
        # base class rejects it when it applies supportedBinnings[0].
        if binning not in supportedBinnings:
            supportedBinnings.insert(0, binning)

        super().__init__(detectorInfo, name, fullShape=fullShape,
                         supportedBinnings=supportedBinnings,
                         model=model, parameters=parameters, actions=actions, croppable=True)

        # DetectorManager.__init__ applies supportedBinnings[0]; make sure the
        # camera ends up on the binning that was requested in the setup file.
        if binning != self.binning:
            self.setBinning(binning)

    def _getPreviewMaxValue(self):
        """Return max preview value based on the camera's active pixel format bit depth."""
        try:
            from imswitch.imcontrol.model.interfaces import hikcamera as hik
            bits = {hik.PixelType_Gvsp_Mono10: 10, hik.PixelType_Gvsp_Mono12: 12,
                    hik.PixelType_Gvsp_Mono16: 16}.get(getattr(self._camera, '_activePixelFormat', None))
            if bits:
                return (1 << bits) - 1
        except Exception:
            pass
        return 255  # 8-bit default

    def getLatestFrame(self, is_resize=True, returnFrameNumber=False):
        return self._camera.getLast(returnFrameNumber=returnFrameNumber)

    def flushBuffer(self):
        """Drop buffered frames so the next grab is guaranteed post-move/-settle."""
        if hasattr(self._camera, "flushBuffer"):
            self._camera.flushBuffer()


    def snapSync(self, timeout: float = 2.0):
        """Fire a software trigger and return the resulting (post-move) frame.

        Requires software-trigger mode (``setTriggerSource('software')``). Returns
        None if the camera does not support triggered snaps.
        """
        if hasattr(self._camera, "snapSoftwareTrigger"):
            return self._camera.snapSoftwareTrigger(timeout=timeout)
        return None

    def getFrameNumber(self):
        if hasattr(self._camera, "getFrameNumber"):
            return self._camera.getFrameNumber()
        return -1

    def getStreamDiagnostics(self):
        """Camera-side streaming latency metrics (see hikcamera.getStreamDiagnostics)."""
        if hasattr(self._camera, "getStreamDiagnostics"):
            return self._camera.getStreamDiagnostics()
        return {}

    def setParameter(self, name, value):
        """Sets a parameter value and returns the value.
        If the parameter doesn't exist, i.e. the parameters field doesn't
        contain a key with the specified parameter name, an error will be
        raised."""

        super().setParameter(name, value)

        # Preview min/max only scale the displayed image, there is no camera
        # property behind them (the base class already stored them).
        if name in ('previewMinValue', 'previewMaxValue'):
            return value

        if name not in self._DetectorManager__parameters:
            raise AttributeError(f'Non-existent parameter "{name}" specified')

        value = self._camera.setPropertyValue(name, value)
        if name == 'awb_mode':
            # "once" measures and locks: show the gains it settled on.
            for gain in ('red_gain', 'blue_gain'):
                measured = self._camera.getPropertyValue(gain)
                if measured is not None:
                    self._DetectorManager__parameters[gain].value = measured
            current = self._camera.getPropertyValue('awb_mode')
            if current is not None:
                self._DetectorManager__parameters['awb_mode'].value = current
        return value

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

    def setBinning(self, binning):
        """Apply BinningX/BinningY on the camera and follow the new frame size."""
        super().setBinning(binning)

        if not hasattr(self._camera, 'setBinning'):
            return
        if getattr(self._camera, 'binning', None) == binning:
            # Already applied (e.g. by the camera constructor) – don't restart
            # the stream for a no-op.
            return

        def binningAction():
            self._camera.setBinning(binning)
            # CameraHIK.setBinning re-reads WidthMax/HeightMax, which shrink with
            # the binning factor, so the new full frame size is authoritative.
            width = getattr(self._camera, 'SensorWidth', None)
            height = getattr(self._camera, 'SensorHeight', None)
            if width and height:
                self._shape = (width, height)
                self._frameStart = (0, 0)
                self._setFullShape((width, height))

        try:
            self._performSafeCameraAction(binningAction)
        except Exception as e:
            self.__logger.error(f'Failed to set binning {binning}: {e}')

    def setTriggerSource(self, source):
        # update camera safely and mirror value in GUI parameter list
        self.__logger.debug(f'Setting trigger source to {source}')
        self._camera.setTriggerSource(source)
        self.parameters['trigger_source'].value = source
        return True

    def getChunk(self):
        try:
            return self._camera.getLastChunk()
        except:
            return None

    def getChunkWithTriggerIndex(self):
        """Drain the frame buffer as (frames, frame_ids, trigger_indices).

        The trigger index is the camera's own count of trigger pulses, so a
        caller that knows how many pulses it sent can pair frames with them
        even when some frames were lost. Returns None when the camera (e.g.
        the mock fallback) cannot report it.
        """
        getter = getattr(self._camera, "getLastChunkWithTriggerIndex", None)
        if getter is None:
            return None
        try:
            return getter()
        except Exception as e:
            self.__logger.error(f"getChunkWithTriggerIndex failed: {e}")
            return None

    def _cameraBool(self, method, *args):
        """Call an optional CameraHIK setter; False when missing or failing."""
        fn = getattr(self._camera, method, None)
        if fn is None:
            self.__logger.warning(f"{method} not supported by {self._camera.model}")
            return False
        try:
            return bool(fn(*args))
        except Exception as e:
            self.__logger.error(f"{method}{args} failed: {e}")
            return False

    def getTriggerActivation(self):
        """Current trigger edge/level entry name, or None when unknown."""
        fn = getattr(self._camera, "getTriggerActivation", None)
        if fn is None:
            return None
        try:
            return fn()
        except Exception as e:
            self.__logger.debug(f"getTriggerActivation failed: {e}")
            return None

    def setTriggerActivation(self, edge="RisingEdge"):
        """Trigger edge/level (GenICam TriggerActivation entry); True on success."""
        return self._cameraBool("setTriggerActivation", edge)

    def setTriggerDelayUs(self, us):
        """Delay from trigger edge to exposure start in µs; True on success."""
        return self._cameraBool("setTriggerDelayUs", us)

    def setShutterMode(self, mode):
        """Sensor shutter mode (e.g. "Rolling", "GlobalReset"); False if unsupported."""
        return self._cameraBool("setShutterMode", mode)

    def setTriggerIndexEmbedding(self, enable=True):
        """Have the camera report its trigger counter per frame; False if unsupported."""
        return self._cameraBool("setTriggerIndexEmbedding", enable)

    def flushBuffers(self):
        self._camera.flushBuffer()

    def getResultingFrameRate(self):
        """Frames per second the camera can deliver at its current exposure, or None.

        1 / this is the shortest trigger period the camera honours (exposure
        plus sensor readout); used to pace strobed sweeps.
        """
        fn = getattr(self._camera, "getResultingFrameRate", None)
        if fn is None:
            return None
        try:
            return fn()
        except Exception as e:
            self.__logger.debug(f"getResultingFrameRate failed: {e}")
            return None

    def startAcquisition(self):
        if self._camera.model == "mock":
            self.__logger.debug('We could attempt to reconnect the camera')
            pass

        if not self._running:
            self._camera.start_live()
            self._running = True
            self.__logger.debug('startlive')
            try:
                debug = self._camera.getDiagnostics()
                self.__logger.info(f"Camera diagnostics after starting live: {debug}")
            except Exception as e:
                self.__logger.warning(f"Could not get camera diagnostics: {e}")

    def stopAcquisition(self):
        if self._running:
            self._running = False
            self._camera.suspend_live()
            self.__logger.debug('suspendlive')

    def stopAcquisitionForROIChange(self):
        self._running = False
        self._camera.stop_live()
        self.__logger.debug('stoplive')

    def finalize(self) -> None:
        super().finalize()
        self.__logger.debug('Safely disconnecting the camera...')
        self._camera.close()

    @property
    def pixelSizeUm(self):
        # 'Camera pixel size' is one sensor pixel at the sample, as calibrated unbinned; a
        # pixel of a binned frame covers several. The factor is what the frames show (the
        # width at start over today's), not what was asked for: the MV-CS060-10UC takes
        # binning 2 in Bayer mode and still sends 3072 x 2048 (FRAME, 2026-12-22).
        umxpx = self.parameters['Camera pixel size'].value * self._binnedBy()
        return [1, umxpx, umxpx]

    def _binnedBy(self):
        full, now = getattr(self, '_unbinnedWidth', None), (getattr(self, '_shape', None) or (None,))[0]
        if not full or not now:
            return 1
        return max(1, int(round(full / now)))

    def setPixelSizeUm(self, pixelSizeUm):
        self.parameters['Camera pixel size'].value = pixelSizeUm

    def setFlipImage(self, flipY: bool, flipX: bool):
        """
        Set flip settings for the camera during runtime.

        Args:
            flipY: Whether to flip vertically
            flipX: Whether to flip horizontally
        """
        self._camera.flipImage = (flipY, flipX)
        self.__logger.info(f"Updated flip settings: flipY={flipY}, flipX={flipX}")

    def crop(self, hpos, vpos, hsize, vsize):
        '''
        hpos - horizontal start position of crop window
        vpos - vertical start position of crop window
        hsize - horizontal size of crop window
        vsize - vertical size of crop window
        '''
        def cropAction():
            self.__logger.debug(
                f'{self._camera.model}: crop frame to {hsize}x{vsize} at {hpos},{vpos}.'
            )
            self._camera.setROI(hpos, vpos, hsize, vsize)
            # TODO: THis has to be reviewed as it seems to not be correct !
            self._shape = (hsize, vsize)
            self._frameStart = (hpos, vpos)
            pass
        try:
            self._performSafeCameraAction(cropAction)
        except Exception as e:
            self.__logger.error(e)
            # TODO: unsure if frameStart is needed? Try without.
            # This should be the only place where self.frameStart is changed
            # Only place self.shapes is changed

        pass

    def _performSafeCameraAction(self, function):
        """ This method is used to change those camera properties that need
        the camera to be idle to be able to be adjusted.
        """
        self._adjustingParameters = True
        wasrunning = self._running
        self.stopAcquisitionForROIChange()
        function()
        if wasrunning:
            self.startAcquisition()
        self._adjustingParameters = False

    def openPropertiesDialog(self):
        self._camera.openPropertiesGUI()

    def sendSoftwareTrigger(self):
        """Send a software trigger to the camera."""
        if self._camera.send_trigger():
            self.__logger.debug('Software trigger sent successfully.')
        else:
            self.__logger.warning('Failed to send software trigger.')

    def getCurrentTriggerType(self):
        """Get the current trigger type of the camera."""
        return self._camera.getTriggerSource()

    def getTriggerTypes(self):
        """Get the available trigger types for the camera."""
        return self._camera.getTriggerTypes()

    def _getHikObj(self, cameraId, isRGB=False, binning=1, flipImage=(False, False), frame_rate=-1):
        try:
            from imswitch.imcontrol.model.interfaces.hikcamera import CameraHIK
            self.__logger.debug(f'Trying to initialize Hik camera {cameraId}')
            camera = CameraHIK(cameraNo=cameraId, isRGB=isRGB, binning=binning,
                               flipImage=flipImage, frame_rate=frame_rate)
        except Exception as e:
            self.__logger.error(e)
            self.__logger.warning(f'Failed to initialize CameraHik {cameraId}, loading TIS mocker')
            from imswitch.imcontrol.model.interfaces.tiscamera_mock import MockCameraTIS
            camera = MockCameraTIS(mocktype=self._mocktype, mockstackpath=self._mockstackpath,  isRGB=isRGB)


        self.__logger.info(f'Initialized camera, model: {camera.model}')
        return camera

    def closeEvent(self):
        self._camera.close()

    def getCameraStatus(self):
        """ Returns comprehensive HIK camera status information. """
        # Get base status from parent class
        status = super().getCameraStatus()

        # Add HIK-specific information
        status['cameraType'] = 'HIK'

        # Add acquisition status
        status['isAcquiring'] = self._running
        status['isAdjustingParameters'] = self._adjustingParameters

        # Try to get additional camera parameters if available
        try:
            camera_params = self._camera.get_camera_parameters()
            if camera_params:
                status['hardwareParameters'] = camera_params
        except Exception as e:
            self.__logger.debug(f"Could not retrieve hardware parameters: {e}")

        # Add current trigger source if available
        try:
            status['currentTriggerSource'] = self._camera.getTriggerSource()
            status['availableTriggerTypes'] = self._camera.getTriggerTypes()
        except Exception as e:
            self.__logger.debug(f"Could not retrieve trigger information: {e}")

        return status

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

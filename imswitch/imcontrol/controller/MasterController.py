from imswitch.imcommon.model import VFileItem, initLogger

try:
    from importlib.metadata import entry_points
except ImportError:
    entry_points = None

# TODO: Import managers dynamically - similar to the controllers - to save time
from imswitch.imcontrol.model import (
    DetectorsManager,
    LasersManager,
    MultiManager,
    PositionersManager,
    PumpsManager,
    DigitalIOManager,
    ValvesManager,
    #RecordingManager,  # DEPRECATED - kept for backwards compatibility
    RS232sManager,
    SLMManager,
    SIMManager,
    DPCManager,
    LEDMatrixsManager,
    ROIScanManager,
    WebRTCManager,
    UC2ConfigManager,
    AutofocusManager,
    StresstestManager,
    PixelCalibrationManager,
    LightsheetManager,
    NidaqManager,
    FOVLockManager,
    RotatorsManager,
    LEDsManager,
    FlowStopManager,
    WorkflowManager,
    LepmonManager,
    ExperimentManager,
    ObjectiveManager,
    ArkitektManager,
    SiLa2Manager,
    InstrumentMetadataManager,
)

# New unified I/O service
from imswitch.imcontrol.model.io import RecordingService
from imswitch.imcontrol.model.managers.detectors.DetectorManager import getDetectorExposureMs


class MasterController:
    """
    This class will handle the communication between software and hardware,
    using the managers for each hardware set.
    """

    def __init__(self, setupInfo, commChannel, moduleCommChannel):
        self.__logger = initLogger(self)
        self.__setupInfo = setupInfo
        self.__commChannel = commChannel
        self.__moduleCommChannel = moduleCommChannel

        # Dictionary to hold controller references for inter-controller communication
        self._controllersRegistry = {}

        # Initialize Metadata Hub
        try:
            from imswitch.imcontrol.model.metadata import (
                MetadataHub, SharedAttrsMetadataBridge
            )
            self.metadataHub = MetadataHub()
            self.__logger.info("Metadata Hub initialized")
            
            # Initialize bridge to connect SharedAttrs to MetadataHub
            self.metadataBridge = SharedAttrsMetadataBridge(
                shared_attrs=commChannel.sharedAttrs,
                hub=self.metadataHub
            )
            self.__logger.info("SharedAttrs-MetadataHub bridge initialized")
        except ImportError as e:
            self.__logger.warning(f"Metadata Hub not available: {e}")
            self.metadataHub = None
            self.metadataBridge = None

        # Init managers
        self.rs232sManager = RS232sManager(self.__setupInfo.rs232devices)

        lowLevelManagers = {"rs232sManager": self.rs232sManager}

        self.detectorsManager = DetectorsManager(
            self.__setupInfo.detectors, updatePeriod=100, **lowLevelManagers
        )
        self.lasersManager = LasersManager(
            self.__setupInfo.lasers, self.__commChannel, **lowLevelManagers
        )
        self.positionersManager = PositionersManager(
            self.__setupInfo.positioners, self.__commChannel,
            # a printing plate or a vat may stand in the way of an axis that runs to its switch
            homingLock="" if "SLM" not in self.__setupInfo.availableWidgets else (
                "the SLM/DMD is active and a printing plate or vat may be in the way. Take it out, "
                "then allow homing in the DMD 3D Print app (Zero layer)."),
            **lowLevelManagers
        )
        
        # Initialize galvo scanners manager
        from imswitch.imcontrol.model import GalvoScannersManager
        self.galvoScannersManager = GalvoScannersManager(
            self.__setupInfo.galvoScanners, **lowLevelManagers
        )
        
        self.LEDMatrixsManager = LEDMatrixsManager(
            self.__setupInfo.LEDMatrixs, **lowLevelManagers
        )
        self.rotatorsManager = RotatorsManager(
            self.__setupInfo.rotators, **lowLevelManagers
        )

        self.LEDsManager = LEDsManager(self.__setupInfo.LEDs)
        # Pumps and valves drive a laser channel (PWM) or a positioner axis.
        fluidicsDevices = dict(lasersManager=self.lasersManager,
                               positionersManager=self.positionersManager, **lowLevelManagers)
        self.pumpsManager = PumpsManager(self.__setupInfo.pumps, **fluidicsDevices)
        self.valvesManager = ValvesManager(self.__setupInfo.valves, **fluidicsDevices)
        self.digitalIOManager = DigitalIOManager(self.__setupInfo.digitalIO, **lowLevelManagers)
        
        # Initialize unified I/O service (RecordingService from io module)
        self.recordingService = RecordingService(self.detectorsManager)
        # Connect RecordingService to MetadataHub if available
        if self.metadataHub is not None:
            self.recordingService.set_metadata_hub(self.metadataHub)
            self.__logger.info("RecordingService connected to MetadataHub")
        
        # Alias for backwards compatibility - recordingManager now points to recordingService
        # Legacy RecordingManager has been removed, all functionality is now in RecordingService
        # self.recordingManager = self.recordingService
        
        if "SLM" in self.__setupInfo.availableWidgets:
            self.slmManager = SLMManager(self.__setupInfo.slm)
        self.UC2ConfigManager = UC2ConfigManager(
            self.__setupInfo.uc2Config, lowLevelManagers, setupInfo=self.__setupInfo
        )
        
        # Initialize InstrumentMetadataManager for OME instrument metadata
        self.instrumentMetadataManager = InstrumentMetadataManager(
            instrumentInfo=getattr(self.__setupInfo, 'instrument', None),
            setupInfo=self.__setupInfo,
            lowLevelManagers=lowLevelManagers,
        )
        
        if "SIM" in self.__setupInfo.availableWidgets:
            self.simManager = SIMManager(self.__setupInfo.sim)
        if "DPC" in self.__setupInfo.availableWidgets:
            self.dpcManager = DPCManager(self.__setupInfo.dpc)
        if "NIDAQ" in self.__setupInfo.availableWidgets:
            self.nidaqManager = NidaqManager(self.__setupInfo.nidaq)
        if "ROIScan" in self.__setupInfo.availableWidgets:
            self.roiscanManager = ROIScanManager(self.__setupInfo.roiscan)
        if "Lightsheet" in self.__setupInfo.availableWidgets:
            self.lightsheetManager = LightsheetManager(self.__setupInfo.lightsheet)
        if "WebRTC" in self.__setupInfo.availableWidgets:
            self.webrtcManager = WebRTCManager(self.__setupInfo.webrtc)
        if "Experiment" in self.__setupInfo.availableWidgets:
            self.experimentManager = ExperimentManager(self.__setupInfo.experiment)
        if "Objective" in self.__setupInfo.availableWidgets:
            self.objectiveManager = ObjectiveManager(self.__setupInfo.objective, setupInfo=self.__setupInfo)
        if "Stresstest" in self.__setupInfo.availableWidgets:
            self.StresstestManager = StresstestManager(self.__setupInfo.Stresstest)
        if "FlowStop" in self.__setupInfo.availableWidgets:
            self.FlowStopManager = FlowStopManager(self.__setupInfo.FlowStop)
        if "Lepmon" in self.__setupInfo.availableWidgets:
            self.LepmonManager = LepmonManager(self.__setupInfo.Lepmon)
        if "Spectrometer" in self.__setupInfo.availableWidgets:
            try:
                from imswitch.imcontrol.model.managers.SpectrometerManager import (
                    SpectrometerManager)
                self.spectrometerManager = SpectrometerManager(
                    getattr(self.__setupInfo, "spectrometer", None), self.detectorsManager)
            except Exception as e:
                self.__logger.error(f"SpectrometerManager could not start: {e}")
        # PixelCalibration is the single source of truth for per-detector
        # affine calibration (pixel size + flip). Always instantiate so that
        # downstream code can rely on its presence regardless of the setup
        # JSON having a "PixelCalibration" entry.
        self.PixelCalibrationManager = PixelCalibrationManager(
            self.__setupInfo.PixelCalibration
        )
        if "AutoFocus" in self.__setupInfo.availableWidgets:
            self.AutoFocusManager = AutofocusManager(self.__setupInfo.autofocus)
        if "FOV" in self.__setupInfo.availableWidgets:
            self.FOVLockManager = FOVLockManager(self.__setupInfo.fovLock)
        if "Workflow" in self.__setupInfo.availableWidgets:
            self.workflowManager = WorkflowManager()
        if "Arkitekt" in self.__setupInfo.availableWidgets:
            if ArkitektManager is None:
                self.__logger.warning(
                    "ArkitektManager unavailable; skipping Arkitekt initialization."
                )
            else:
                self.arkitektManager = ArkitektManager(self.__setupInfo.arkitekt)
        # Always present, so the SiLA settings panel can switch it on; the server runs only
        # when "SiLa2" is in availableWidgets and the sila2 block is enabled.
        if SiLa2Manager is None:
            self.__logger.warning("SiLA2Manager unavailable; skipping SiLA2 initialization.")
        else:
            self.sila2Manager = SiLa2Manager(
                self.__setupInfo.sila2, listed="SiLa2" in self.__setupInfo.availableWidgets)
        # load all implugin-related managers and add them to the class
        # try to get it from the plugins
        # If there is a imswitch_sim_manager, we want to add this as self.imswitch_sim_widget to the
        # MasterController Class

        ###################################################################################################
        # PLUGIN SYSTEM FOR MANAGERS
        ###################################################################################################
        eps = list(entry_points(group="imswitch.implugins")) if entry_points else []
        for entry_point in eps:
            InfoClass = None
            print(f"entry_point: {entry_point.name}")
            try:
                if entry_point.name.find("manager") >= 0:
                    # check if there is an info class, too
                    try:
                        InfoClassName = entry_point.name.split("_manager")[0] + "_info"
                        info_entry = next(
                            (ep for ep in eps if ep.name == InfoClassName), None
                        )
                        if info_entry is not None:
                            InfoClass = info_entry.load()
                    except Exception:
                        InfoClass = None
                    ManagerClass = entry_point.load()  # Load the manager class
                    # self.__setupInfo.add_attribute(attr_name=entry_point.name.split("_manager")[0], attr_value={})
                    moduleInfo = None  # TODO: This is not complete yet - the setupinfo would need to be added to the class in the very begnning prior to detecing external plugins/hooks
                    manager = ManagerClass(moduleInfo)  # Initialize the manager
                    setattr(
                        self, entry_point.name, manager
                    )  # Add the manager to the class
            except Exception as e:
                self.__logger.error(e)



        ###################################################################################################
        # PLUGIN SYSTEM FOR MANAGERS
        ###################################################################################################
        # Register detectors with MetadataHub
        if self.metadataHub is not None:
            self._register_detectors_with_hub()

    def _register_detectors_with_hub(self):
        """Register all detectors with the MetadataHub."""
        try:
            from imswitch.imcontrol.model.metadata import DetectorContext
            
            for detectorName in self.detectorsManager.getAllDeviceNames():
                detector = self.detectorsManager[detectorName]
                
                # Get detector properties
                shape_px = detector.shape
                # Safely access pixelSizeUm with fallback
                if hasattr(detector, 'pixelSizeUm') and detector.pixelSizeUm:
                    if isinstance(detector.pixelSizeUm, (list, tuple)) and len(detector.pixelSizeUm) > 1:
                        pixel_size_um = detector.pixelSizeUm[1]
                    elif isinstance(detector.pixelSizeUm, (list, tuple)) and len(detector.pixelSizeUm) == 1:
                        pixel_size_um = detector.pixelSizeUm[0]
                    elif isinstance(detector.pixelSizeUm, (int, float)):
                        pixel_size_um = float(detector.pixelSizeUm)
                    else:
                        pixel_size_um = 1.0
                else:
                    pixel_size_um = 1.0
                
                dtype = str(detector.fullChunk.dtype) if hasattr(detector, 'fullChunk') else 'uint16'
                
                # Create detector context
                context = DetectorContext(
                    name=detectorName,
                    shape_px=shape_px,
                    pixel_size_um=pixel_size_um,
                    dtype=dtype,
                    binning=detector.binning,
                    channel_name=detectorName,
                    is_rgb=getattr(detector, '_isRGB', False),  # Add isRGB flag
                )
                
                # Try to get additional properties if available
                exposure_ms = getDetectorExposureMs(detector)
                if exposure_ms > 0:
                    context.exposure_ms = exposure_ms
                
                try:
                    if hasattr(detector, 'parameters') and 'gain' in detector.parameters:
                        context.gain = detector.parameters['gain'].value
                except Exception:
                    pass
                
                # Try to get bit depth
                try:
                    if hasattr(detector, 'bitDepth'):
                        context.bit_depth = detector.bitDepth
                except Exception:
                    pass
                
                # Register with hub
                self.metadataHub.register_detector(detectorName, context)
                self.__logger.info(f"Registered detector '{detectorName}' with MetadataHub")
        except Exception as e:
            self.__logger.error(f"Error registering detectors with MetadataHub: {e}")

        # Connect signals
        cc = self.__commChannel

        self.detectorsManager.sigAcquisitionStarted.connect(cc.sigAcquisitionStarted)
        self.detectorsManager.sigAcquisitionStopped.connect(cc.sigAcquisitionStopped)
        self.detectorsManager.sigDetectorSwitched.connect(cc.sigDetectorSwitched)
        self.detectorsManager.sigImageUpdated.connect(cc.sigUpdateImage) # TODO: why do we need to map a signal into a signal and cannot direclty use it ?!
        self.detectorsManager.sigNewFrame.connect(cc.sigNewFrame)
        ''' # TODO: Potentially not used anymore 
        self.recordingManager.sigRecordingStarted.connect(cc.sigRecordingStarted)
        self.recordingManager.sigRecordingEnded.connect(cc.sigRecordingEnded)
        self.recordingManager.sigRecordingFrameNumUpdated.connect(
            cc.sigUpdateRecFrameNum
        )
        self.recordingManager.sigRecordingTimeUpdated.connect(cc.sigUpdateRecTime)
        self.recordingManager.sigMemorySnapAvailable.connect(cc.sigMemorySnapAvailable)
        self.recordingManager.sigMemoryRecordingAvailable.connect(
            self.memoryRecordingAvailable
        )
        '''

    def memoryRecordingAvailable(self, name, file, filePath, savedToDisk):
        self.__moduleCommChannel.memoryRecordings[name] = VFileItem(
            data=file, filePath=filePath, savedToDisk=savedToDisk
        )

    def registerController(self, name, controller):
        """Register a controller for inter-controller communication.
        
        This allows controllers to call methods on other controllers directly
        via self._master.getController('ControllerName').
        
        Args:
            name: Name of the controller (e.g., 'Autofocus', 'Arkitekt')
            controller: The controller instance
        """
        self._controllersRegistry[name] = controller
        self.__logger.debug(f"Registered controller: {name}")

    def getController(self, name):
        """Get a registered controller by name.
        
        Args:
            name: Name of the controller (e.g., 'Autofocus', 'Arkitekt')
            
        Returns:
            The controller instance or None if not found
        """
        return self._controllersRegistry.get(name, None)

    def getAllControllerNames(self):
        """Get a list of all registered controller names.
        
        Returns:
            List of controller names
        """
        return list(self._controllersRegistry.keys())

    def closeEvent(self):
        # self.recordingManager.endRecording(emitSignal=False, wait=True)

        for attrName in dir(self):
            attr = getattr(self, attrName)
            if isinstance(attr, MultiManager):
                attr.finalize()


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

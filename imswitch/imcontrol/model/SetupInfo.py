from dataclasses import dataclass, field, make_dataclass
from typing import Any, Dict, List, Optional, Union

from dataclasses_json import dataclass_json, Undefined, CatchAll


@dataclass(frozen=False)
class DeviceInfo:
    analogChannel: Optional[Union[str, int]]
    """ Channel for analog communication. ``null`` if the device is digital or
    doesn't use NI-DAQ. If an integer is specified, it will be translated to
    "Dev1/ao{analogChannel}". """

    digitalLine: Optional[Union[str, int]]
    """ Line for digital communication. ``null`` if the device is analog or
    doesn't use NI-DAQ. If an integer is specified, it will be translated to
    "Dev1/port0/line{digitalLine}". """

    managerName: str
    """ Manager class name. """

    managerProperties: Dict[str, Any]
    """ Properties to be read by the manager. """

    def getAnalogChannel(self):
        """ :meta private: """
        if isinstance(self.analogChannel, int):
            return f'Dev1/ao{self.analogChannel}'  # for backwards compatibility
        else:
            return self.analogChannel

    def getDigitalLine(self):
        """ :meta private: """
        if isinstance(self.digitalLine, int):
            return f'Dev1/port0/line{self.digitalLine}'  # for backwards compatibility
        else:
            return self.digitalLine


@dataclass(frozen=False)
class DetectorInfo(DeviceInfo):
    forAcquisition: bool = False
    """ Whether the detector is used for acquisition. """

    forFocusLock: bool = False
    """ Whether the detector is used for focus lock. """

    defaultStreamSettings: Dict[str, Any] = field(default_factory=dict)
    """ Optional per-detector defaults for the live stream applied at startup.

    Recognised top-level keys (all optional):
      - ``protocol``: ``"binary" | "jpeg" | "mjpeg" | "webrtc"``
      - ``subsampling_factor``: int >= 1, or 0 = automatic (the default)
      - ``throttle_ms``: int
      - ``jpeg_quality``: int (0..100, JPEG-specific)
      - ``compression_algorithm``: ``"lz4" | "zstd" | ...`` (binary-specific)
      - ``compression_level``: int (binary-specific)
      - ``crop_size``: [width, height] or null

    These are baked into the per-detector params on first stream start, so
    the live view comes up with a sensible default per camera (e.g. heavy
    subsampling on a large overview camera, lossless binary on a widefield
    sensor). The frontend cannot mutate these — it can only override the
    *current* session via ``setStreamParameters``/``setDetectorStreamParameters``.
    """


@dataclass(frozen=False)
class LaserInfo(DeviceInfo):
    valueRangeMin: Optional[Union[int, float]]
    """ Minimum value of the laser. ``null`` if laser doesn't setting a value.
    """

    valueRangeMax: Optional[Union[int, float]]
    """ maximum value of the laser. ``null`` if laser doesn't setting a value.
    """

    wavelength: Union[int, float]
    """ Laser wavelength in nanometres. """

    freqRangeMin: Optional[int] = 0
    """ Minimum value of frequency modulation. Don't fill if laser doesn't support it. """

    freqRangeMax: Optional[int] = 0
    """ Minimum value of frequency modulation. Don't fill if laser doesn't support it. """

    freqRangeInit: Optional[int] = 0
    """ Initial value of frequency modulation. Don't fill if laser doesn't support it. """

    valueRangeStep: float = 1.0
    """ The default step size of the value range that the laser can be set to.
    """


@dataclass(frozen=False)
class LEDInfo(DeviceInfo):
    valueRangeMin: Optional[Union[int, float]]
    """ Minimum value of the laser. ``null`` if laser doesn't setting a value.
    """

    valueRangeMax: Optional[Union[int, float]]
    """ maximum value of the laser. ``null`` if laser doesn't setting a value.
    """

    valueRangeStep: float = 1.0
    """ The default step size of the value range that the laser can be set to.
    """


@dataclass(frozen=False)
class LEDMatrixInfo(DeviceInfo):
    pass


@dataclass(frozen=False)
class PositionerInfo(DeviceInfo):
    axes: List[str]
    """ A list of axes (names) that the positioner controls. """

    isPositiveDirection: bool = True
    """ Whether the direction of the positioner is positive. """

    forPositioning: bool = False
    """ Whether the positioner is used for manual positioning. """

    forScanning: bool = False
    """ Whether the positioner is used for scanning. """

    resetOnClose: bool = True
    """ Whether the positioner should be reset to 0-position upon closing ImSwitch. """

    stageOffsets: Dict[str, float] = field(default_factory=dict)
    """ Stage offsets available to select (map preset name -> stage name -> """

@dataclass(frozen=False)
class RS232Info:
    managerName: str
    """ RS232 manager class name. """

    managerProperties: Dict[str, Any]
    """ Properties to be read by the RS232 manager. """


@dataclass(frozen=False)
class PeripheralInfo:
    """ A pump or valve: the manager that drives it and its properties. """

    managerName: str
    """ Manager class name, e.g. ``LaserPumpManager`` or ``LaserValveManager``. """

    managerProperties: Dict[str, Any] = field(default_factory=dict)
    """ Properties to be read by the manager (see each manager's docstring). """


@dataclass(frozen=False)
class DigitalIOInfo:
    """ Names for the UC2 board's digital lines (see ``DigitalIOManager``). """

    outputs: Dict[str, int] = field(default_factory=dict)
    """ Output name -> board output id (1..3), e.g. ``{"shutter": 1}``. """

    inputs: Dict[str, int] = field(default_factory=dict)
    """ Input name -> board input id (1..3), e.g. ``{"door": 2}``. """

    invert: List[str] = field(default_factory=list)
    """ Names of active-low lines; they read and write as logical levels. """

    rs232device: str = "ESP32"
    """ The board's ``rs232devices`` entry. """


@dataclass(frozen=False)
class SLMInfo:
    """A spatial light modulator or DMD driven as a display (HDMI, or over the network)
    in a plane conjugate to the sample. Enabled with "SLM" in availableWidgets; see
    docs/SLM.md."""

    display: str = "virtual"
    """ Output backend: "virtual" (nothing shown; tests and the virtual microscope),
    "framebuffer" (Linux /dev/fb<displayIndex>, the Raspberry Pi HDMI output, no X needed),
    "window" (fullscreen window on monitor displayIndex; needs pygame-ce) or "network"
    (a DMD on its own Raspberry Pi running photondmd at host:port, e.g. the openUC2
    Photon Ultra over USB; its light is switched from ImSwitch). """

    host: Optional[str] = None
    """ display "network": the DMD's address, "192.168.9.2" over USB (photondmd image). """

    port: int = 8000
    """ display "network": HTTP port of the photondmd server. """

    displayIndex: int = 0
    """ Framebuffer number or monitor index (0 = primary, 1 = first external). """

    width: int = 1920
    """ Pattern width in pixels. Once the output is open its real size wins. """

    height: int = 1080
    """ Pattern height in pixels. """

    settleTimeMs: float = 50.0
    """ Wait after a new frame before the camera is triggered: display latency plus the
    DMD/SLM refresh. Too short and the previous pattern is imaged. """

    calibrationDetector: Optional[str] = None
    """ Camera used for the automatic camera<->display calibration; None = the current one. """


@dataclass(frozen=False)
class UC2ConfigInfo:
    checkFirmwareOnConnect: bool = False
    """ Compare the boards' firmware with the firmware server once after
    startup and offer an update (never flashes on its own). """

    firmwareServerUrl: Optional[str] = None
    """ Firmware server (serves the images + version.json). None = the
    Docker default http://host.docker.internal/firmware. """

    firmwareRelease: Optional[str] = None
    """ Take the firmware from a GitHub release of firmwareGithubRepo instead
    of the firmware server: "latest" (newest release with images,
    pre-releases included) or a tag such as "v2026.0.0-beta.4". None = the
    firmware server. """

    firmwareGithubRepo: Optional[str] = None
    """ Repository whose releases firmwareRelease refers to. None =
    youseetoo/uc2-esp32. """

    axisNodes: Optional[Dict[str, int]] = None
    """ CAN node of each axis' motor slave for the encoder endpoints, e.g.
    {"X": 11}. None = the firmware defaults A=10, X=11, Y=12, Z=13. """

    collisionAutoStopOnStart: bool = False
    """ Arm the collision auto-stop when ImSwitch starts (experimental): a
    trip of the collision sensor then cuts bus power and stops all motors. """


@dataclass(frozen=False)
class SIMInfo:
    monitorIdx: int
    """ Index of the monitor in the system list of monitors (indexing starts at
    0). """

    width: int
    """ Width of SLM, in pixels. """

    height: int
    """ Height of SLM, in pixels. """

    wavelength: int
    """ Wavelength of the laser line used with the SLM. """

    pixelSize: float
    """ Pixel size or pixel pitch of the SLM, in millimetres. """

    angleMount: float = 0.0
    """ The angle of incidence and reflection of the laser line that is shaped
    by the SLM, in radians. For adding a blazed grating to create off-axis
    holography. """

    patternsDir: str = ""
    """ Directory of .bmp images provided by Hamamatsu for flatness correction
    at various wavelengths. A combination will be chosen based on the
    wavelength. """


    fastAPISIM_host: str = "192.168.xxx.xxx"

    fastAPISIM_port: str = "8000"

    isFastAPISIM: bool = False

    nRotations: int = 3

    nPhases: int = 3

    simMagnefication: float = 1.0

    isFastAPISIM: bool = False

    simPixelsize: float = 1.0

    simNA: float = 1.0

    simETA: float = 1.0

    simN: float = 1.0

    tWaitSequence: float = 0.0


@dataclass(frozen=False)
class DPCInfo:
    wavelength: int
    """ Wavelength of the laser line used with the SLM. """

    pixelsize: float
    """ Pixel size or pixel pitch of the SLM, in millimetres. """

    magnefication: float

    NA: float

    NAi: float

    n: float

    rotations: List[int]

@dataclass(frozen=False)
class ObjectiveInfo:
    pixelsizes: List
    NAs: List
    magnifications: List
    objectiveNames: List
    objectivePositions: List
    immersions: List = field(default_factory=list)
    """ Immersion per slot as OME names: Air, Water, WaterDipping, Oil, Glycerol, Multi, Other.
    Written into every image file with NA, magnification and name; empty: guessed from the NA. """
    zPositions: List = field(default_factory=lambda: [0, 0])
    exposures: List = field(default_factory=list)
    """ Camera exposure (ms) per slot: kept when the turret leaves a slot and set
    again when it comes back (a 20x needs far more than a 4x). None: left alone. """
    gains: List = field(default_factory=list)
    """ Camera gain per slot, kept and set again like ``exposures``. """
    xyOffsets: List = field(default_factory=lambda: [[0, 0], [0, 0]])
    """ Parcentricity per slot (µm, stage XY). Switching slots moves XY by the
    difference, together with the relative Z move (i.e. unless skipZ). """
    workingDistances: List = field(default_factory=list)
    """ Working distance per slot (mm). None: not known, the slot cannot be protected. """
    noseDiameters: List = field(default_factory=list)
    """ Diameter of the lens front per slot (mm), to keep it clear of the sample holder. """
    limitModes: List = field(default_factory=list)
    """ How far a lens may pass its stored focus: auto (half the working distance), custom
    (limitMargins) or off (not limited). """
    limitMargins: List = field(default_factory=list)
    """ Allowed range past the stored focus per slot (µm), for the mode custom. """
    guard: Dict[str, Any] = field(default_factory=dict)
    """ Lens protection (docs/OBJECTIVE_GUARD.md): enabled, parkedLens, turretClearanceUm,
    glassUm, surface, holder, firmwareLimits. Empty: off. Set on the Objective page. """
    homeDirection: int = -1
    homePolarity: int = 1
    homeSpeed: int = 20000
    homeAcceleration: int = 20000
    moveSpeed: int = 20000  # Speed used when switching between objective slots
    calibrateOnStart: bool = True
    active: bool = True


class ROIScanInfo:
    pass

@dataclass(frozen=False)
class LightsheetInfo:
    pass


def _opmDefaultAxisMap():
    return {"sample.X": "X",  "sample.Z": "Y", "launch.x": "Z", "launch.z": "A"}


@dataclass(frozen=False)
class OPMInfo:
    """ dvOPM digital twin (OPMController). Every field is optional. """

    positioner: Optional[str] = None
    """ Positioner for axes given without a name; default the first one. """

    detector: Optional[str] = None
    """ Camera for the scan; default the first one. """

    axisMap: Dict[str, str] = field(default_factory=_opmDefaultAxisMap)
    """ Model axis -> stage axis: "X", "-X" (opposite direction), "LaunchStage.Z" or ""
    (set by hand). Model axes: sample.X/Y/Z, launch.x/y/z/phi_deg/focus. """

    detection: Dict[str, float] = field(default_factory=dict)
    """ Overrides of the detection model: M, alpha_deg, pixel_um (sensor pitch times
    binning), sensor_tilted_mm, sensor_flat_mm. """

    dish: Dict[str, float] = field(default_factory=dict)
    """ Overrides of the dish model: n_glass, t_glass_mm, G0_mm. """

    tiltedAxis: int = 0
    """ Image axis along the tilted sensor direction: 0 rows, 1 columns. """


def _spectrometerDefaultManualSources():
    return [
        {"id": "qbox520", "label": "Q-Box 520 nm laser (switched by hand)", "kind": "laser",
         "wavelengthNm": 520.0, "sigmaNm": 2.0},
        {"id": "neon", "label": "neon glow lamp (NE-2)", "kind": "lamp", "lineList": "neon"},
        {"id": "cfl", "label": "compact fluorescent lamp (mercury lines)", "kind": "lamp",
         "lineList": "mercury"},
    ]


@dataclass(frozen=False)
class SpectrometerInfo:
    """ Grating spectrometer on an area camera (SpectrometerController). Every field is
    optional; see docs/SPECTROMETER.md. """

    detector: Optional[str] = None
    """ Camera behind the grating; default the first one. """

    name: str = "spectrometer"
    """ Names the settings/calibration file <config>/spectrometer/<name>.json. """

    processing: Dict[str, Any] = field(default_factory=dict)
    """ Start values of the processing: rowStart, rowStop, colStart, colStop, collapse,
    nAverage, removeSpikes, spikeThreshold, subtractDark, smileCorrection. """

    design: Dict[str, Any] = field(default_factory=dict)
    """ Nominal optics: grooveDensityPerMm, diffractionOrder, deviationDeg,
    cameraFocalLengthMm, collimatorFocalLengthMm, pixelPitchUm, sensorWidthPx, slitWidthUm,
    wavelengthDecreasesWithPixel, centerWavelengthNm, leverArmMm. Default: openRAMAN block. """

    laserWavelengthNm: Optional[float] = None
    """ Excitation laser for the Raman-shift axis (cm^-1). """

    ledMatrix: Optional[str] = None
    """ LED matrix (NeoPixel ring) whose R, G, B channels calibrate; default the first one. """

    ledIntensity: int = 64
    """ Channel value (0..255) while an LED channel is measured. """

    referenceSpectraFile: Optional[str] = None
    """ JSON or CSV with the ring's R, G, B spectra measured on another spectrometer
    (relative paths: in <config>/spectrometer). Without it, placeholders are used. """

    calibrationLasers: Optional[List[str]] = None
    """ Lasers offered as calibration lines; default every laser with a wavelength. """

    laserPowerFraction: float = 0.05
    """ Laser value during calibration, as a fraction of its range. """

    manualSources: List[Dict[str, Any]] = field(default_factory=_spectrometerDefaultManualSources)
    """ Sources switched by hand: {id, label, kind, wavelengthNm, sigmaNm} for a laser,
    {id, label, kind: "lamp", lineList: "neon" | "mercury"} for a lamp. """

    alignmentTargetNm: Optional[float] = None
    """ Wavelength that should sit on the camera axis after alignment (Raman: 592.4). """

    bitDepthParameter: Optional[str] = None
    """ Detector parameter that switches the bit depth, if the camera has one. """

    simulate: bool = False
    """ Render frames with the built-in simulator instead of reading the camera. """

    simulation: Dict[str, Any] = field(default_factory=dict)
    """ Simulator settings (rows, cols, focalLengthMm, centerNm, smileBowPx, ...). """


@dataclass(frozen=False)
class GalvoScannerInfo(DeviceInfo):
    """
    Configuration for galvo scanner devices.
    
    Galvo scanners use mirror galvanometers for high-speed 2D laser scanning.
    Position values are in DAC units (0-4095 for 12-bit DAC).
    
    Example configuration:
    {
        "galvoScanners": {
            "ESP32Galvo": {
                "managerName": "ESP32GalvoScannerManager",
                "managerProperties": {
                    "rs232device": "ESP32",
                    "nx": 256,
                    "ny": 256,
                    "x_min": 500,
                    "x_max": 3500,
                    "y_min": 500,
                    "y_max": 3500,
                    "sample_period_us": 1,
                    "frame_count": 0,
                    "bidirectional": false
                }
            }
        }
    }
    """
    
    nx: int = 256
    """ Number of X samples per line. """
    
    ny: int = 256
    """ Number of Y lines per frame. """
    
    x_min: int = 500
    """ Minimum X position (DAC units 0-4095). """
    
    x_max: int = 3500
    """ Maximum X position (DAC units 0-4095). """
    
    y_min: int = 500
    """ Minimum Y position (DAC units 0-4095). """
    
    y_max: int = 3500
    """ Maximum Y position (DAC units 0-4095). """
    
    sample_period_us: int = 1
    """ Microseconds per sample. 0 = maximum speed. """
    
    frame_count: int = 0
    """ Number of frames to acquire. 0 = infinite/continuous. """
    
    bidirectional: bool = False
    """ Enable bidirectional scanning for faster acquisition. """


@dataclass(frozen=False)
class WebRTCInfo:
    pass

@dataclass(frozen=False)
class MockXXInfo:
    pass

@dataclass(frozen=False)
class JetsonNanoInfo:
    pass

@dataclass(frozen=False)
class StresstestInfo:
    pass

@dataclass(frozen=False)
class WorkflowInfo:
    pass

@dataclass(frozen=False)
class FlowStopInfo:
    pass

@dataclass(frozen=False)
class LepmonInfo:
    pass


@dataclass(frozen=False)
class InstrumentInfo:
    """
    Microscope instrument metadata for OME-types integration.
    
    This configuration is loaded from the setup JSON and provides
    static instrument information that doesn't change during operation.
    Dynamic values (firmware version, etc.) are updated at runtime.
    """
    
    # Microscope identification
    name: str = "openUC2 Microscope"
    """ Instrument display name. """
    
    microscopeType: str = "Inverted"
    """ Microscope type: 'Inverted', 'Upright', or 'Other'. """
    
    manufacturer: str = "openUC2"
    """ Instrument manufacturer. """
    
    model: str = "UC2 Frame"
    """ Instrument model. """
    
    serialNumber: str = ""
    """ Instrument serial number. """
    
    # Optical configuration
    tubeLensFocalLengthMm: float = 180.0
    """ Tube lens focal length in millimeters. Standard Nikon = 180mm. """
    
    tubeLensMagnification: float = 1.0
    """ Tube lens magnification factor. """
    
    # UC2 specific metadata
    uc2FrameName: str = ""
    """ Name of the UC2 frame configuration. """
    
    uc2FrameAuthor: str = ""
    """ Author of the UC2 frame configuration. """
    
    uc2FrameVersion: str = "1.0.0"
    """ Version of the UC2 frame configuration. """
    
    uc2Verified: bool = False
    """ Whether the UC2 frame is verified. """
    
    uc2OptiKitConfigPath: Optional[str] = None
    """ Path to UC2 OptiKit JSON configuration file. """
    
    # Filter configuration (static filters defined in setup)
    filters: List[Dict[str, Any]] = field(default_factory=list)
    """ List of optical filters. Each entry: {name, filterType, wavelengthNm, bandwidthNm}. """


@dataclass(frozen=False)
class StorageInfo:
    """Storage configuration for data paths."""

    activeDataPath: Optional[str] = None
    """ Active data storage path. If set, ImSwitch will use this path for saving data. 
    This is typically set via the Storage API when user selects external drives. """

@dataclass(frozen=False)
class PixelCalibrationInfo:
    """
    Configuration for stage-to-camera affine calibration.

    Stores per-detector affine transformation matrices that map pixel coordinates
    to stage micron coordinates. The affine matrix handles rotation, scaling, shear,
    and translation between camera and stage coordinate systems.

    PixelCalibration is the single source of truth for pixel size and flip
    settings of each detector. On startup, PixelCalibrationController reads the
    stored calibration for each detector by name and applies the derived flip
    and pixel size to the matching DetectorManager via setFlipImage() and
    setPixelSizeUm(). DetectorManagers must NOT read flip / pixelsize from their
    own managerProperties any more.
    """

    affineCalibrations: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    """ Per-detector affine calibration data, keyed by detector name.
    Format: {
        "<detectorName>": {
            "affine_matrix": [[a11, a12, tx], [a21, a22, ty]],  # 2x3 matrix
            "metrics": {...},                                    # scale_x_um_per_pixel, scale_y_um_per_pixel, ...
            "timestamp": "...",
            "detector_name": "<detectorName>"
        }
    }

    The affine matrix transforms pixel coordinates to stage coordinates:
    [stage_x]   [a11 a12 tx]   [pixel_x]
    [stage_y] = [a21 a22 ty] × [pixel_y]
                               [   1   ]

    Sign of metrics.scale_x_um_per_pixel / scale_y_um_per_pixel encodes flip
    (negative => flip on that axis).
    """

    defaultAffineMatrix: List[List[float]] = field(default_factory=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    """ Default identity transformation when no calibration is available. """


@dataclass(frozen=False)
class ExperimentInfo:
    """Configuration for experiment management, including OMERO integration."""

    # OMERO configuration
    omeroServerUrl: Optional[str] = "localhost"
    """ OMERO server URL. """

    omeroUsername: Optional[str] = ""
    """ OMERO username for authentication. """

    omeroPassword: Optional[str] = ""
    """ OMERO password for authentication. """

    omeroPort: Optional[int] = 4064
    """ OMERO server port. """

    omeroGroupId: Optional[int] = -1
    """ OMERO group ID for uploads. -1 for default group. """

    omeroProjectId: Optional[int] = -1
    """ OMERO project ID for uploads. -1 for no specific project. """

    omeroDatasetId: Optional[int] = -1
    """ OMERO dataset ID for uploads. -1 for no specific dataset. """

    omeroEnabled: bool = False
    """ Whether OMERO integration is enabled. """

    omeroConnectionTimeout: int = 30
    """ Connection timeout for OMERO in seconds. """

    omeroUploadTimeout: int = 300
    """ Upload timeout for OMERO in seconds. """

    overviewCameraName: Optional[str] = None
    """ Name of the detector to use as overview camera. If ``None``, the
    ExperimentController will look for a detector named ``"overviewcamera"``
    and otherwise leave the overview feature disabled. """

    overviewLight: Optional[Dict[str, Any]] = None
    """ Light of the overview camera: ``{"name": ..., "value": ...}``, a channel of ``lasers``
    or an LED matrix (white, 0 to 255), e.g. a light strip with its own CAN node. The slide
    scanner switches it on, and all others off, while it takes overview pictures. ``None``:
    the lights stay as they are. """

    scanSpeedXY: Optional[float] = None
    """ XY stage speed of scans and prescans that do not set their own, in the
    stage's speed units (UC2/ESP32: firmware steps/s; 80000 = 25 mm/s at
    0.3125 µm/step). ``None``: 20000. Set it to what this stage was tested at. """

    plateMapRotationDeg: float = 0.0
    """ How the plate map shows the stage, in degrees: 0 = stage origin at the top left
    (X to the right, Y down), 180 = turned round, for a stage whose origin is at the front
    right as seen by the user (FRAME). A plate measured at one well lies this way. """

    platePlacements: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    """ Measured plate placements by labware load name (model/labware/placement.py): stage
    µm of the first well, the plate's angle, the wells measured and when. """


@dataclass(frozen=False)
class ISMInfo:
    wavelength: int
    """ Wavelength of the laser line used with the SLM. """

    angleMount: float
    """ The angle of incidence and reflection of the laser line that is shaped
    by the SLM, in radians. For adding a blazed grating to create off-axis
    holography. """

    patternsDir: str
    """ Directory of .bmp images provided by Hamamatsu for flatness correction
    at various wavelengths. A combination will be chosen based on the
    wavelength. """


@dataclass(frozen=False)
class FocusLockInfo:
    camera: str
    """ Detector name. """

    positioner: str
    """ Positioner name. """

    updateFreq: int
    """ Update frequency, in milliseconds. """

    cropCenter: list
    """ Center point for cropping the camera image. """

    cropSize: int
    """ Size of the cropped camera image. """

    piKp: float
    """ Default kp value of feedback loop. """

    piKi: float
    """ Default ki value of feedback loop. """

    focusLockMetric: str
    """ Method to use for focus lock. Options: 'astigmatism', 'phase', 'defocus'. """

    laserName: str
    """ Name of the laser to use for focus lock. """

    laserValue: int
    """ Value of the laser to use for focus lock. This is usually a wavelength in nm. """

    fovWidth: int = 512
    """ Width of the field of view for focus lock, in pixels. """

    fovCenter: list = field(default_factory=lambda: [None, None])
    """ Center of the field of view for focus lock, in pixels. [x, y] """

    calibrationData: Optional[dict] = None
    """ Stored calibration data from previous calibration runs. 
    Contains position_data, focus_data, polynomial_coeffs, sensitivity, r_squared, 
    linear_range, timestamp, and lookup_table. """

    # --- PI loop tuning -----------------------------------------------------
    # FocusLockController reads all of the following out of this object. They
    # have to be declared here to exist at all: an undeclared key in the setup
    # JSON is dropped on load and erased the next time the setup is written
    # back, so the controller would silently fall back to its own defaults.

    piKd: float = 0.0
    """ Default kd value of feedback loop. """

    setPoint: float = 0.0
    """ Initial focus setpoint. Overwritten by the measured value when the
    lock is engaged. """

    fovHeight: Optional[int] = None
    """ Height of the focus lock field of view, in pixels. ``null`` uses
    ``fovWidth`` (a square FOV). """

    scaleUmPerUnit: float = 100.0
    """ Microns of Z per unit of controller output. Only used until a
    calibration has run — after that the measured sensitivity replaces it. """

    minStepThreshold: float = 2.0
    """ Deadband, in **microns**: corrections smaller than this are discarded.

    The historical default of 2 um is larger than most corrections a
    well-calibrated lock computes, which leaves the loop measuring but never
    moving. It is kept as the default so existing setups do not change
    behaviour; a real setup usually wants something like 0.05. """

    safetyMoveLimit: float = 50.0
    """ Largest single Z correction the lock may command, in microns. """

    safetyDistanceLimit: float = 500.0
    """ Total travel budget in microns; exceeding it releases the lock. Only
    enforced when ``safetyMotionActive`` is true. """

    safetyMotionActive: bool = False
    """ Whether the travel budget above is enforced. """

    integralLimit: float = 100.0
    """ Anti-windup clamp on the integral term. """

    outputLowpassAlpha: float = 0.0
    """ EMA smoothing of the controller output. 0 disables it. """

    measLowpassAlpha: float = 0.0
    """ EMA smoothing of the measurement before it reaches the PI. 0 disables
    it. Useful on a noisy sensor; costs loop phase margin. """

@dataclass(frozen=False)
class SiLA2Info:
    enabled: bool = True
    """ Whether SiLA2 server integration is enabled. """

    serverName: str = "OpenUC2 ImSwitch"
    """ Display name of the SiLA2 server. """

    serverDescription: str = "SiLA2 server for OpenUC2 ImSwitch microscope control"
    """ Human-readable description of the server. """

    serverHost: str = "0.0.0.0"
    """ Host address the SiLA2 server binds to. """

    serverPort: int = 50052
    """ TCP port the SiLA2 server listens on. """

    serverVersion: str = "0.1.0"
    """ Semantic version of the SiLA2 server. """

    vendorUrl: str = "https://openuc2.com"
    """ Vendor URL reported in SiLA2 service discovery. """

    serverUUID: Optional[str] = None
    """ SiLA server UUID. None = derived from hostname and setup file, stable across restarts. """

    discovery: bool = True
    """ Announce the server over mDNS (SiLA discovery), so a workcell finds it by UUID. """

    tls: bool = False
    """ Serve SiLA over TLS. Needs certificateChain and privateKey. """

    certificateChain: Optional[str] = None
    """ Path to (or PEM text of) the server certificate chain, for tls. """

    privateKey: Optional[str] = None
    """ Path to (or PEM text of) the server private key, for tls. """

    cloudEndpoint: Optional[str] = None
    """ UniteLabs cloud endpoint hostname (no https://). None = local network only. """

    cloudPort: int = 443
    """ Port of the cloud endpoint (TLS). """

    handoverPositionName: str = "Stage"
    """ Name of the plate hand-over position (LabwareTransferSiteController). """

    plateOrigins: Dict[str, List[float]] = field(default_factory=dict)
    """ Plate origins taught with SetPlateOrigin: labware load name -> [dx, dy] µm, so that
    stage = well position in the labware definition + (dx, dy). """

    # --- SiLA policy (controllers/sila2/io/config.py validates these at start) ---
    zTowardSample: Optional[str] = None
    """ Z direction that moves the objective toward the sample: positive or negative.
    None: the stage's zTowardSample as the FRAME calibration measured it, else positive. """

    focusCeilingZ: Optional[float] = None
    """ Sample-side Z bound, µm, device frame. None: the stage's focusCeilingZ from the FRAME
    calibration. Required on a real stage for Z moves toward the sample; ImSwitch enforces it
    for every interface (PositionerManager). """

    focusMargin: float = 100.0
    """ µm a Z target may lie beyond the reference focus toward the sample. """

    maxRelativeZ: float = 100.0
    """ Largest MoveFocusBy distance, µm. """

    maxZOffset: float = 200.0
    """ Largest FocusSettings.ZOffset and ZStack.TowardSample, µm. """

    maxAutofocusRange: float = 200.0
    """ Largest autofocus range, µm. """

    safeZ: Optional[float] = None
    """ Retract position, µm, device frame; None: the stage's safePositionZHoming. """

    maxObjectiveFocusDifference: float = 3000.0
    """ Largest difference of the stored foci for an objective change with focus correction,
    µm (an estimate; measure on the stand). """

    requireHoming: Optional[bool] = None
    """ Absolute moves need a Home first; None: true on a real stage, false on a virtual one. """

    requireTravelLimits: Optional[bool] = None
    """ Moves need enabled travel limits; None: true on a real stage. """

    requirePixelSizeCalibration: Optional[bool] = None
    """ Imaging needs a calibrated pixel size; None: true on a real stage. """

    requireCollisionProtection: bool = False
    """ Z moves toward the sample need an armed collision sensor. """

    requirePlateForImaging: bool = False
    """ Imaging needs labware on the stage (hand-over). """

    fallbackTravel: Dict[str, List[float]] = field(default_factory=dict)
    """ {axis: [min, max]} µm for axes without enabled limits (virtual stage only). """

    maxIntensityPercent: Dict[str, float] = field(default_factory=dict)
    """ Intensity cap per illumination source, % of its range (missing: 100). """

    maxLightOnSeconds: float = 600.0
    """ Longest SetIllumination on-time, s. """

    maxPositions: int = 10000
    maxImagesPerRun: int = 20000
    maxBinaryBytes: int = 128 * 1024 * 1024
    maxPendingBinaryBytes: int = 256 * 1024 * 1024
    maxExportPartBytes: int = 32 * 1024 * 1024
    preparedLifetime: float = 600.0
    """ s a prepared export or stitched image stays fetchable. """

    previewRate: float = 2.0
    """ JPEG previews per second in intermediate responses. """

    evictableHours: float = 24.0
    runRetention: int = 500
    publishHttpUrl: bool = False
    """ Put RunSummary.DataUrl (the /imswitch/data URL of a run) into responses. """

    executionLifetime: float = 180000.0
    """ s an observable command's result stays readable. """

    plateFocus: Dict[str, Dict[str, float]] = field(default_factory=dict)
    """ Taught plate focus: labware load name -> {objective slot (1-based, text): Z µm,
    device frame}. """


@dataclass(frozen=False)
class ArkitektInfo:
    enabled: bool = True
    """ Whether Arkitekt integration is enabled. """

    appName: str = "imswitch"
    """ App identifier this microscope registers as (lower-cased, spaces become
    dashes). One agent per machine: the server tells microscopes apart by
    their device id. """

    url: str = "https://go.arkitekt.live"
    """ Arkitekt server to bind to, e.g. ``http://nas.local`` for a local
    deployment. Set from the Arkitekt panel when binding. """

    mandateKey: str = ""
    """ Unattended login (no browser approval): a mandate key a member issued
    on the server for one hub. One key serves one app. It is a credential:
    keep it out of setup files that are shared. """

    redeemToken: str = ""
    """ Unused since arkitekt 16 (the server dropped redeem tokens; use
    mandateKey); kept so older setup files load. """

    autoConnect: bool = True
    """ Reconnect at startup when this microscope was bound before (stored
    login or mandate key). Never starts a browser login by itself. """

    allowInsecureTransport: bool = False
    """ Allow the login over plain http to a server that is not localhost
    (a NAS without TLS). Anyone on the network path can read the session. """

    useMikro: bool = True
    """ Offer the image actions (acquire frame, tile scan), which store images
    in the server's mikro service. Turn off for a server without mikro. """

    uploadExperiments: bool = False
    """ After an experiment, queue its OME-Zarr canvases (with their pyramid)
    for mikro. They are uploaded in the background while bound and while the
    microscope is idle; the queue survives restarts. """

    deleteAfterUpload: bool = False
    """ Remove an uploaded OME-Zarr canvas from this microscope once mikro
    holds every level of it (checked on the server first), so each scan is
    stored once. Applies to Run Tile Scan and to queued canvases. """

    syncInAsync: bool = True
    """ Unused since the move from arkitekt_next to arkitekt; kept so older
    setup files load. """

    deconvolveActionHash: str = ""
    """ Unused since the move from arkitekt_next to arkitekt (actions are no
    longer looked up by hash); kept so older setup files load. """


@dataclass(frozen=False)
class FOVLockInfo:
    camera: str
    """ Detector name. """

    positioner: str
    """ Positioner name. """

    updateFreq: int
    """ Update frequency, in milliseconds. """

    frameCropx: int
    """ Starting X position of camera frame crop. """

    frameCropy: int
    """ Starting Y position of camera frame crop. """

    frameCropw: int
    """ Width of camera frame crop. """

    frameCroph: int
    """ Height of camera frame crop. """


    piKp: float
    """ Default kp value of feedback loop. """

    piKi: float
    """ Default ki value of feedback loop. """


@dataclass(frozen=False)
class AutofocusInfo:
    camera: str
    """ Detector name. """

    positioner: str
    """ Positioner name. """

    updateFreq: int
    """ Update frequency, in milliseconds. """

    frameCropx: int
    """ Starting X position of frame crop. """

    frameCropy: int
    """ Starting Y position of frame crop. """

    frameCropw: int
    """ Width of frame crop. """

    frameCroph: int
    """ Height of frame crop. """


@dataclass(frozen=False)
class ScanInfo:
    scanWidgetType: str
    """ Type of scan widget to generate: PointScan/MoNaLISA/Base/etc."""

    scanDesigner: str
    """ Name of the scan designer class to use. """

    scanDesignerParams: Dict[str, Any]
    """ Params to be read by the scan designer. """

    TTLCycleDesigner: str
    """ Name of the TTL cycle designer class to use. """

    TTLCycleDesignerParams: Dict[str, Any]
    """ Params to be read by the TTL cycle designer. """

    sampleRate: int
    """ Scan sample rate. """

    lineClockLine: Optional[Union[str, int]]
    """ Line for line clock output. ``null`` if not wanted or NI-DAQ is not used.
    If integer, it will be translated to "Dev1/port0/line{lineClockLine}".
    """

    frameClockLine: Optional[Union[str, int]]
    """ Line for frame clock output. ``null`` if not wanted or NI-DAQ is not used.
    If integer, it will be translated to "Dev1/port0/line{frameClockLine}".
    """

@dataclass(frozen=False)
class EtSTEDInfo:
    detectorFast: str
    """ Name of the STED detector to use. """

    detectorSlow: str
    """ Name of the widefield detector to use. """

    laserFast: str
    """ Name of the widefield laser to use. """


@dataclass(frozen=False)
class MicroscopeStandInfo:
    name: str = "openUC2 FRAME"
    """ Human-readable model of the microscope stand (default: openUC2 FRAME). """

    managerName: Optional[str] = None
    """ Name of the manager to use. """

    rs232device: Optional[str] = None
    """ Name of the rs232 device to use. """


@dataclass(frozen=False)
class NidaqInfo:
    timerCounterChannel: Optional[Union[str, int]] = None
    """ Output for Counter for timing purposes. If an integer is specified, it
    will be translated to "Dev1/ctr{timerCounterChannel}". """

    startTrigger: bool = False
    """ Boolean for start triggering for sync. """

    def getTimerCounterChannel(self):
        """ :meta private: """
        if isinstance(self.timerCounterChannel, int):
            return f'Dev1/ctr{self.timerCounterChannel}'  # for backwards compatibility
        else:
            return self.timerCounterChannel

@dataclass(frozen=False)
class PulseStreamerInfo:
    ipAddress: Optional[str] = None
    """ IP address of Pulse Streamer hardware. """


@dataclass(frozen=False)
class MMCoreSettingsInfo:
    """ Persisted Micro-Manager (MMCore) camera settings.

    ``savedProperties`` maps a detector name to a dict of
    ``{propertyName: value}`` that the MMCoreController re-applies to the
    device on startup, so camera settings changed through the frontend survive
    a restart. Written by ``MMCoreController.saveMMCoreSettings`` and cleared by
    ``resetMMCoreSettings``. """

    savedProperties: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass_json(undefined=Undefined.INCLUDE)
@dataclass
class SetupInfo:
    # default_factory seems to be required for the field to show up in autodocs for deriving classes
    detectors: Dict[str, DetectorInfo] = field(default_factory=dict)
    """ Detectors in this setup. This is a map from unique detector names to
    DetectorInfo objects. """

    lasers: Dict[str, LaserInfo] = field(default_factory=dict)
    """ Lasers in this setup. This is a map from unique laser names to
    LaserInfo objects. """

    LEDs: Dict[str, LEDInfo] = field(default_factory=dict)
    """ LEDs in this setup. This is a map from unique laser names to
    LEDInfo objects. """

    LEDMatrixs: Dict[str, LEDMatrixInfo] = field(default_factory=dict)
    """ LEDMatrixs in this setup. This is a map from unique LEDMatrix names to
    LEDMatrixInfo objects. """

    positioners: Dict[str, PositionerInfo] = field(default_factory=dict)
    """ Positioners in this setup. This is a map from unique positioner names
    to DetectorInfo objects. """

    galvoScanners: Dict[str, GalvoScannerInfo] = field(default_factory=dict)
    """ Galvo scanners in this setup. This is a map from unique galvo scanner names
    to GalvoScannerInfo objects. Used for high-speed laser scanning microscopy. """

    flimLabs: Optional[dict] = field(default_factory=lambda: None)
    """ Persisted settings for the FLIM LABS bridge (remote flim-imager server
    host/port, laser sync, channels, calibration reference, galvo-sync options).
    Free-form dict written by GalvoScannerController.setFlimLabsConfig; ``null``
    when nothing has been saved.

    Note: this is the *browser-side* bridge panel's state. To use the FLIM card
    as a regular 2D detector from the backend (ExperimentController, autofocus,
    snap), add a ``FLIMLabsDetectorManager`` entry under ``detectors`` instead —
    see that manager's docstring for the property list. """

    pumps: Dict[str, PeripheralInfo] = field(default_factory=dict)
    """ Pumps by name: ``LaserPumpManager`` (speed as a PWM value on a laser channel),
    ``PositionerPumpManager`` (a stepper axis of a positioner), ``DCMotorPumpManager`` (the
    openUC2 XIAO microscopy board on its own USB port), ``VirtualPumpManager``.
    Volumes in µL, rates in µL/min; Aufgaben jobs drive them with pump_volume / pump_run. """

    valves: Dict[str, PeripheralInfo] = field(default_factory=dict)
    """ Valves by name: ``LaserValveManager`` (a PWM value per position on a laser
    channel), ``DigitalOutValveManager`` (board outputs), ``VirtualValveManager``;
    ``managerProperties.positions`` names the positions a job can switch to. """

    processing: Optional[Dict[str, Any]] = field(default_factory=lambda: None)
    """ Processing options. ``{"workerUrl": "http://lab-pc:8090"}`` sends deconvolution jobs
    to a processing worker (uc2-deconvolution, image ghcr.io/openuc2/uc2-deconvolution); set it
    with ProcessingController.setProcessingWorker. Without it, ImSwitch uses
    IMSWITCH_PROCESSING_WORKER_URL (os-rpi sets it for the worker it runs beside ImSwitch). """

    aufgaben: Optional[Dict[str, Any]] = field(default_factory=lambda: None)
    """ Aufgaben options. ``{"allowScripts": true}`` offers the python_script and
    external_process steps (unsandboxed code; a run with them must be confirmed). """

    ledPanel: Optional[Dict[str, Any]] = field(default_factory=lambda: None)
    """ LED panel display of a FRAME (64 x 32 RGB panel, CAN node 32; docs/LED_PANEL.md). Its
    presence loads LedPanelController, which shows the running experiment, job or SiLA command
    and else the advert. Keys: ``node`` (32; null when the panel board itself is the USB board),
    ``autostart`` (true), ``brightness`` (0-255), ``idleS`` (300), ``interleaveS`` (0),
    ``flip``, ``lingerS`` (30), ``sources`` ({"experiment": false, ...}), ``advert``
    ({"text": [...], "url": "...", "scenes": ["logo", "cubes", "scope", "ticker"]}). """

    digitalIO: Optional[DigitalIOInfo] = field(default_factory=lambda: None)
    """ Names for the board's digital outputs and inputs; without it jobs use the
    raw lines "1".."3". """

    rs232devices: Dict[str, RS232Info] = field(default_factory=dict)
    """ RS232 connections in this setup. This is a map from unique RS232
    connection names to RS232Info objects. Some detector/laser/positioner
    managers will require a corresponding RS232 connection to be referenced in
    their properties.
    """

    mmcoreSettings: Optional[MMCoreSettingsInfo] = field(default_factory=lambda: None)
    """ Persisted MMCore (Micro-Manager) camera settings, re-applied on startup
    by the MMCoreController. ``null`` when no settings have been saved. """

    slm: Optional[SLMInfo] = field(default_factory=lambda: None)
    """ SLM settings. Required to be defined to use SLM functionality. """

    sim: Optional[SIMInfo] = field(default_factory=lambda: None)
    """ SIM settings. Required to be defined to use SIM functionality. """

    dpc: Optional[DPCInfo] = field(default_factory=lambda: None)
    """ DPC settings. Required to be defined to use DPC functionality. """

    objective: Optional[ObjectiveInfo] = field(default_factory=lambda: None)
    """ Objective settings. Required to be defined to use Objective functionality. """

    nidaq: NidaqInfo = field(default_factory=NidaqInfo)
    """ NI-DAQ settings. """

    roiscan: Optional[ROIScanInfo] = field(default_factory=lambda: None)
    """ ROIScan settings. Required to be defined to use ROIScan functionality. """

    lightsheet: Optional[LightsheetInfo] = field(default_factory=lambda: None)
    """ lighthseet settings. Required to be defined to use Lightsheet functionality. """

    opm: Optional[OPMInfo] = field(default_factory=lambda: None)
    """ dvOPM digital twin settings (OPMController); defaults apply when missing. """

    spectrometer: Optional[SpectrometerInfo] = field(default_factory=lambda: None)
    """ Grating spectrometer (SpectrometerController); defaults apply when missing. """

    webrtc: Optional[WebRTCInfo] = field(default_factory=lambda: None)
    """ WebRTC settings. Required to be defined to use WebRTC functionality. """

    mockxx: Optional[MockXXInfo] = field(default_factory=lambda: None)
    """ MockXX settings. Required to be defined to use MockXX functionality."""

    jetsonnano: Optional[JetsonNanoInfo] = field(default_factory=lambda: None)
    """ Jetson Nano settings for jetson nano. Required to be defined to use jetson nano functionality. """

    Stresstest: Optional[StresstestInfo] = field(default_factory=lambda: None)
    """ Stresstest settings. Required to be defined to use Stresstest functionality. """

    Workflow: Optional[WorkflowInfo] = field(default_factory=lambda: None)
    """ Workflow settings. Required to be defined to use Workflow functionality. """

    FlowStop:  Optional[FlowStopInfo] = field(default_factory=lambda: None)
    """ FlowStop settings. Required to be defined to use FlowStop functionality. """

    Lepmon: Optional[LepmonInfo] = field(default_factory=lambda: None)
    """ Lepmon settings. Required to be defined to use Lepmon functionality. """

    PixelCalibration: Optional[PixelCalibrationInfo] = field(default_factory=lambda: None)
    """ PixelCalibration settings. Required to be defined to use PixelCalibration functionality. """

    experiment: Optional[ExperimentInfo] = field(default_factory=lambda: None)
    """ Experiment settings including OMERO configuration. Required to be defined for experiment functionality. """

    uc2Config: Optional[UC2ConfigInfo] = field(default_factory=lambda: None)
    """ UC2Config settings. Required to be defined to use UC2Config functionality. """

    ism: Optional[ISMInfo] = field(default_factory=lambda: None)
    """ ISM settings. Required to be defined to use ISM functionality. """

    focusLock: Optional[FocusLockInfo] = field(default_factory=lambda: None)
    """ Focus lock settings. Required to be defined to use focus lock
    functionality. """

    arkitekt: Optional[ArkitektInfo] = field(default_factory=lambda: None)
    """ Arkitekt integration settings. Required to be defined to use Arkitekt
    functionality. """

    sila2: Optional[SiLA2Info] = field(default_factory=lambda: None)
    """ SiLA2 server settings. Required to be defined to use SiLA2
    remote-control functionality. """

    fovLock: Optional[FOVLockInfo] = field(default_factory=lambda: None)
    """ Focus lock settings. Required to be defined to use fov lock
    functionality. """

    autofocus: Optional[AutofocusInfo] = field(default_factory=lambda: None)
    """ Autofocus settings. Required to be defined to use autofocus
    functionality. """

    scan: Optional[ScanInfo] = field(default_factory=lambda: None)
    """ Scan settings. Required to be defined to use scan functionality. """

    etSTED: Optional[EtSTEDInfo] = field(default_factory=lambda: None)
    """ EtSTED settings. Required to be defined to use etSTED functionality. """

    rotators: Optional[Dict[str, DeviceInfo]] = field(default_factory=lambda: None)
    """ Standa motorized rotator mounts settings. Required to be defined to use rotator functionality. """

    microscopeStand: Optional[MicroscopeStandInfo] = field(default_factory=lambda: None)
    """ Microscope stand settings. Required to be defined to use MotCorr widget. """

    storage: Optional[StorageInfo] = field(default_factory=lambda: None)
    """ Storage configuration for data paths. Contains persistent storage settings. """

    instrument: Optional[InstrumentInfo] = field(default_factory=lambda: None)
    """ Instrument metadata for OME-types integration. Contains microscope identification,
    optical configuration, and UC2-specific metadata. """

    overviewRegistration: Optional[Dict[str, Any]] = field(default_factory=lambda: None)
    """ Not used any more: the per-slide registration of the overview camera, replaced by the
    Slide Scanner's tray overview. Kept so that setup files that still have it load. """

    frameCalibration: Optional[Dict[str, Any]] = field(default_factory=lambda: None)
    """ One-button FRAME calibration: {"settings": {...}, "result": {...}}
    (overview homography, placement, last report). Persisted by FrameCalibrationController. """

    nidaq: NidaqInfo = field(default_factory=NidaqInfo)
    """ NI-DAQ settings. """

    pulseStreamer: PulseStreamerInfo = field(default_factory=PulseStreamerInfo)
    """ Pulse Streamer settings. """



    _catchAll: CatchAll = None

    def add_attribute(self, attr_name, attr_value):
        # load all implugin-related setup infos and add them to the class
        # try to get it from the plugins
        # If there is a imswitch_sim_info, we want to add this as self.imswitch_sim_info to the
        # SetupInfo Class

        try:
            from importlib.metadata import entry_points
            eps = entry_points(group='imswitch.implugins')
        except Exception:
            eps = []
        
        for entry_point in eps:
            if entry_point.name == attr_name+"_info":
                ManagerClass = entry_point.load()
                ManagerDataClass = make_dataclass(entry_point.name.split("_info")[0], [(entry_point.name, ManagerClass)])
                setattr(self, entry_point.name.split("_info")[0], field(default_factory=ManagerDataClass))

    def getMicroscopeStandName(self):
        """ Human-readable microscope stand model.

        Falls back to "openUC2 FRAME" when no stand (or no name) is configured,
        since most setups leave ``microscopeStand`` as null.
        """
        stand = getattr(self, "microscopeStand", None)
        if stand is not None:
            name = getattr(stand, "name", None)
            if name:
                return name
        return "openUC2 FRAME"

    def getDevice(self, deviceName):
        """ Returns the DeviceInfo for a specific device.

        :meta private:
        """
        return self.getAllDevices()[deviceName]

    def getTTLDevices(self):
        """ Returns DeviceInfo from all devices that have a digitalLine.

        :meta private:
        """
        devices = {}
        i = 0
        for deviceInfos in self.lasers, self.detectors:
            deviceInfosCopy = deviceInfos.copy()
            for item in list(deviceInfosCopy):
                if deviceInfosCopy[item].getDigitalLine() is None:
                    del deviceInfosCopy[item]
            devices.update(deviceInfosCopy)
            i += 1

        return devices

    def getDetectors(self):
        """ :meta private: """
        devices = {}
        for deviceInfos in self.detectors:
            devices.update(deviceInfos)

        return devices

    def getAllDevices(self):
        """ :meta private: """
        devices = {}
        for deviceInfos in self.lasers, self.detectors, self.positioners:
            devices.update(deviceInfos)

        return devices

    def setAffineCalibration(self, key: str, calibrationData: dict):
        """
        Save affine calibration data for a specific detector to the setup configuration.

        Args:
            key: Detector name (e.g., "WidefieldCamera", "HikCam0"). Legacy callers
                may also pass an objective id; the value is used verbatim as the
                dictionary key in ``affineCalibrations``.
            calibrationData: Dictionary containing:
                - affine_matrix: 2x3 transformation matrix
                - metrics: Quality metrics (incl. signed scale_x/y_um_per_pixel)
                - timestamp: ISO format timestamp
                - detector_name: Detector this calibration belongs to
        """
        if self.PixelCalibration is None:
            self.PixelCalibration = PixelCalibrationInfo()

        self.PixelCalibration.affineCalibrations[key] = calibrationData

    def getAffineCalibration(self, key: str = "default"):
        """
        Get affine calibration data for a specific detector (or legacy objective id).
        """
        if self.PixelCalibration is None:
            return None

        return self.PixelCalibration.affineCalibrations.get(key, None)

    def getAffineMatrix(self, objectiveId: str = "default"):
        """
        Get the affine transformation matrix for a specific objective.
        Returns the default identity matrix if no calibration exists.
        
        Args:
            objectiveId: Identifier for the objective
            
        Returns:
            2x3 numpy array representing the affine transformation
        """
        import numpy as np

        # Try to get calibration
        calib = self.getAffineCalibration(objectiveId)
        if calib and "affine_matrix" in calib:
            return np.array(calib["affine_matrix"])

        # Return default identity matrix
        if self.PixelCalibration and self.PixelCalibration.defaultAffineMatrix:
            return np.array(self.PixelCalibration.defaultAffineMatrix)

        # Fallback to identity
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    def getFlipFromAffineMatrix(self, objectiveId: str = "default"):
        """
        Extract flip information from affine matrix.
        
        The affine matrix encodes flips as negative scale factors:
        - Negative scale in X-axis (M[0,0] < 0): flipX = True
        - Negative scale in Y-axis (M[1,1] < 0): flipY = True
        
        Args:
            objectiveId: Identifier for the objective
            
        Returns:
            Tuple (flipX, flipY) where each is a boolean
        """

        matrix = self.getAffineMatrix(objectiveId)

        # Extract scale components (diagonal elements)
        scale_x = matrix[0, 0]
        scale_y = matrix[1, 1]

        # Flip is indicated by negative scale
        flipX = bool(scale_x < 0)
        flipY = bool(scale_y < 0)

        return (flipY, flipX)  # Return as (flipY, flipX) to match axis convention

    def getPixelSizeFromAffineMatrix(self, objectiveId: str = "default"):
        """
        Extract pixel size from affine calibration metrics.
        
        Args:
            objectiveId: Identifier for the objective
            
        Returns:
            Pixel size in micrometers (average of X and Y) or None if not available
        """
        calib = self.getAffineCalibration(objectiveId)
        if calib and "metrics" in calib:
            metrics = calib["metrics"]
            scale_x = metrics.get("scale_x_um_per_pixel", None)
            scale_y = metrics.get("scale_y_um_per_pixel", None)

            if scale_x is not None and scale_y is not None:
                # Return average pixel size (for isotropic pixels)
                return (abs(scale_x) + abs(scale_y)) / 2.0

        return None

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

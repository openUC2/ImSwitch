// src/constants/appRegistry.js
// Registry of all available applications/components in ImSwitch
// Each app has metadata for display, categorization, and management

import {
  AutoFixHigh as AutoFixHighIcon,
  Cable as CableIcon,
  Dashboard as DashboardIcon,
  Folder as FolderIcon,
  GridOn as GridOnIcon,
  GridView as GridViewIcon,
  Lock as LockIcon,
  SportsEsports as SportsEsportsIcon,
  ThreeDRotation as ThreeDRotationIcon,
  // Additional icons for better differentiation
  ViewModule as ViewModuleIcon,
  CropFree as CropFreeIcon,
  FlashOn as FlashOnIcon,
  Tune as TuneIcon,
  NetworkCheck as NetworkCheckIcon,
  DeviceHub as DeviceHubIcon,
  Hub as HubIcon,
  Speed as SpeedIcon,
  Thermostat as ThermostatIcon,
  PhotoCamera as PhotoCameraIcon,
  Visibility as VisibilityIcon,
  ViewInAr as ViewInArIcon,
  ShowChart as ShowChartIcon,
  // Coding-specific icons
  MenuBook as MenuBookIcon,
  Psychology as PsychologyIcon,
  Map as MapIcon,
  ViewWeek as ViewWeekIcon,
  AccountTree as AccountTreeIcon,
  Texture as TextureIcon,
  Layers as LayersIcon,
  PrecisionManufacturing as PrecisionManufacturingIcon,
} from "@mui/icons-material";

/**
 * Categories for organizing applications
 */
export const APP_CATEGORIES = {
  ESSENTIALS: "essentials",
  APPS: "apps",
  CALIBRATION: "calibration",
  CODING: "coding",
  SYSTEM: "system",
};

/**
 * Complete registry of all available applications
 * Each app entry contains:
 * - id: unique identifier
 * - name: display name
 * - description: what the app does
 * - category: which category it belongs to
 * - icon: Material-UI icon component
 * - enabled: default enabled state
 * - essential: cannot be disabled (for essentials)
 * - keywords: for search functionality
 * - pluginId: corresponding plugin identifier
 */
export const APP_REGISTRY = {
  // === ESSENTIALS - Always enabled ===
  liveView: {
    id: "liveView",
    name: "Live View",
    description:
      "Main microscopy interface for real-time imaging, intensity controls, and stage movement. Essential for all microscopy operations.",
    category: APP_CATEGORIES.ESSENTIALS,
    icon: DashboardIcon,
    enabled: true,
    essential: true,
    keywords: ["live", "camera", "microscopy", "imaging", "realtime", "stage"],
    pluginId: "LiveView",
  },

  fileManager: {
    id: "fileManager",
    name: "File Manager",
    description:
      "Browse, organize, and manage microscopy data files. Upload, download, and preview images and experimental data.",
    category: APP_CATEGORIES.ESSENTIALS,
    icon: FolderIcon,
    enabled: true,
    essential: true,
    keywords: ["files", "data", "browse", "upload", "download", "organize"],
    pluginId: "FileManager",
  },

  vizarrViewer: {
    id: "vizarrViewer",
    name: "OME-Zarr Viewer",
    description:
      "Offline OME-Zarr viewer for multidimensional microscopy data. View and navigate through large datasets locally without internet connection.",
    category: APP_CATEGORIES.ESSENTIALS,
    icon: ViewInArIcon,
    enabled: true,
    essential: true,
    keywords: [
      "zarr",
      "omezarr",
      "viewer",
      "3d",
      "multidimensional",
      "offline",
      "vizarr",
    ],
    pluginId: "VizarrViewer",
  },

  appManager: {
    id: "appManager",
    name: "App Manager",
    description:
      "Customize your workspace by enabling or disabling apps in the navigation drawer. Tailor ImSwitch to your specific workflow needs.",
    category: APP_CATEGORIES.ESSENTIALS,
    icon: GridViewIcon,
    enabled: true,
    essential: true,
    keywords: [
      "apps",
      "manage",
      "customize",
      "workspace",
      "enable",
      "disable",
      "navigation",
    ],
    pluginId: "AppManager",
  },

  aufgaben: {
    id: "aufgaben",
    name: "Aufgaben",
    description:
      "Build acquisition jobs from steps (loops over positions, wells, grids and time, captures, autofocus, conditions, questions), validate them and follow the run. Writes OME-Zarr and OME-TIFF.",
    category: APP_CATEGORIES.ESSENTIALS,
    icon: AccountTreeIcon,
    enabled: true,
    essential: true,
    keywords: [
      "aufgaben",
      "jobs",
      "workflow",
      "protocol",
      "experiment",
      "loop",
      "timelapse",
      "useq",
      "mda",
    ],
    pluginId: "Aufgaben",
    requiredControllers: ["AufgabenController"],
  },

  // === APPS - Optional microscopy applications ===
  mmCore: {
    id: "mmCore",
    name: "MMCore",
    description:
      "Micro-Manager (pymmcore) parameter editor and long-exposure snap-to-disk. Use for Andor and other MM-supported cameras when you need single multi-minute exposures.",
    category: APP_CATEGORIES.APPS,
    icon: PhotoCameraIcon,
    enabled: false,
    essential: false,
    keywords: [
      "mmcore",
      "micromanager",
      "pymmcore",
      "andor",
      "long",
      "exposure",
      "snap",
    ],
    pluginId: "MMCore",
    requiredControllers: ["MMCoreController"],
  },

  wellSelector: {
    id: "wellSelector",
    name: "Multi-dimensional acquisition",
    description:
      "Plan XYZ, time and channel acquisitions on well plates, slides and samples: pick wells or positions, tile, z-stack and run. Also the histology slide scanner: detect tissue, prescan, scan whole slides.",
    category: APP_CATEGORIES.APPS,
    icon: GridOnIcon,
    enabled: false,
    essential: false,
    // the app card shows the first four as tags: histology users must see that this is their scanner
    keywords: [
      "histology", "slide scanner", "well plate", "mda",
      "tissue", "pathology", "whole slide", "wsi", "section", "stain", "h&e",
      "well", "plate", "multiwell", "selection", "screening", "acquisition", "slide", "tiling",
    ],
    pluginId: "WellPlate",
  },

  // GalvoScannerController
  galvoScanner: {
    id: "galvoScanner",
    name: "Galvo Scanner",
    description:
      "High-speed laser scanning control using galvo mirrors. Configure scan patterns and parameters for advanced imaging techniques.",
    category: APP_CATEGORIES.APPS,
    icon: ViewModuleIcon,
    enabled: false,
    essential: false,
    keywords: ["galvo", "scanner", "laser", "scanning", "mirrors", "imaging"],
    pluginId: "GalvoScannerController",
  },

  // SLMController
  slm: {
    id: "slm",
    name: "SLM / DMD",
    description:
      "Spatial light modulator or DMD on an external display conjugate to the sample: static patterns, light where you draw on the camera image, camera-display calibration and pattern sequences synchronised with the camera.",
    category: APP_CATEGORIES.APPS,
    icon: TextureIcon,
    enabled: false,
    essential: false,
    keywords: ["slm", "dmd", "pattern", "structured", "illumination", "photostimulation", "projector", "display"],
    pluginId: "SLM",
    requiredControllers: ["SLMController"],
  },

  // DMDPrintController (comes with the SLM app)
  dmdPrint: {
    id: "dmdPrint",
    name: "DMD 3D Print",
    description:
      "Micro 3D printing with the DMD: an STL part on the print field (DMD field and camera image in µm), scaled to the field, sliced and exposed layer by layer while Z steps, with the layer shown on the live camera image.",
    category: APP_CATEGORIES.APPS,
    icon: LayersIcon,
    enabled: false,
    essential: false,
    keywords: ["print", "3d", "stl", "dmd", "lithography", "slicer", "microfabrication", "holography"],
    pluginId: "DMDPrint",
    requiredControllers: ["DMDPrintController"],
  },

  stormLocal: {
    id: "stormLocal",
    name: "STORM / SMLM",
    description:
      "Single-molecule localization: records every camera frame at full speed and localizes blinking molecules meanwhile, with a live super-resolved image, density and precision, and webSMLM as a cross-check.",
    category: APP_CATEGORIES.APPS,
    icon: AutoFixHighIcon,
    enabled: false,
    essential: false,
    keywords: ["storm", "palm", "paint", "smlm", "blinking", "superresolution", "reconstruction", "singlemolecule", "websmlm"],
    pluginId: "STORMLocal",
  },

  arkitekt: {
    id: "arkitekt",
    name: "Arkitekt",
    description:
      "Bind this microscope to an Arkitekt server (cloud or a local one, e.g. on a NAS) so notebooks, apps and workflows can drive it. Shows the login, what is offered, remote calls and the images sent.",
    category: APP_CATEGORIES.SYSTEM,
    icon: HubIcon,
    enabled: false,
    essential: false,
    keywords: ["arkitekt", "remote", "workflow", "server", "nas", "mikro", "login", "bind"],
    pluginId: "Arkitekt",
    requiredControllers: ["ArkitektController"],
  },

  stageMap: {
    id: "stageMap",
    name: "Stage Map",
    description:
      "Google-Maps-style live sample map (like MicroMagellan): tiles are captured wherever the stage stops and stitched into a growing multi-channel overview. Export as stitched OME-TIFF.",
    category: APP_CATEGORIES.APPS,
    icon: MapIcon,
    enabled: false,
    essential: false,
    keywords: [
      "stage",
      "map",
      "stitching",
      "mosaic",
      "magellan",
      "overview",
      "navigation",
      "tiles",
    ],
    pluginId: "StageMap",
    requiredControllers: ["StageMapController"],
  },

  slideScanner: {
    id: "slideScanner",
    name: "Slide Scanner",
    description:
      "Histology slides, tray first: take an overview (overview camera or fast prescan), check the tissue sections found, scan them; live view and navigation in the Microscope tab.",
    category: APP_CATEGORIES.APPS,
    icon: ViewWeekIcon,
    enabled: false,
    essential: false,
    keywords: ["slide", "scanner", "histology", "tissue", "tray", "overview", "whole slide"],
    pluginId: "SlideScanner",
    requiredControllers: ["SlideScannerController", "ExperimentController", "StageMapController"],
  },

  demoController: {
    id: "demoController",
    name: "Demo Controller",
    description:
      "Simulated microscopy environment for training and testing. Explore ImSwitch features without hardware.",
    category: APP_CATEGORIES.APPS,
    icon: SportsEsportsIcon,
    enabled: false,
    essential: false,
    keywords: ["demo", "simulation", "training", "testing", "features"],
    pluginId: "DemoController",
  },

  frameSettings: {
    id: "frameSettings",
    name: "FRAME Settings",
    description:
      "Comprehensive settings for FRAMEModule including pixel calibration, stage tracking, and laser configuration.",
    category: APP_CATEGORIES.CALIBRATION,
    icon: CropFreeIcon,
    enabled: false,
    essential: false,
    keywords: [
      "frame",
      "settings",
      "pixel",
      "calibration",
      "stage",
      "tracking",
      "laser",
      "configuration",
    ],
    pluginId: "FRAMESettings",
  },

  frameCalibration: {
    id: "frameCalibration",
    name: "FRAME Calibration",
    description:
      "One-button calibration with the FRAME calibration plate: homing, pixel size, rotation and shear per objective, stage offset, parfocality/parcentricity of the objectives, plate placement and overview camera.",
    category: APP_CATEGORIES.CALIBRATION,
    icon: AutoFixHighIcon,
    enabled: true,
    essential: false,
    keywords: ["frame", "calibration", "plate", "pixel", "affine", "offset", "objective", "homing", "overview"],
    pluginId: "FrameCalibration",
    requiredControllers: ["FrameCalibrationController"],
  },

  lightsheet: {
    id: "lightsheet",
    name: "LightSheet",
    description:
      "Light-sheet microscopy control for 3D imaging. Optimized for large sample volumes and reduced phototoxicity.",
    category: APP_CATEGORIES.APPS,
    icon: ThreeDRotationIcon,
    enabled: false,
    essential: false,
    keywords: ["lightsheet", "3d", "volume", "phototoxicity", "large"],
    pluginId: "LightSheet",
  },

  opm: {
    id: "opm",
    name: "dvOPM",
    description:
      "Oblique-plane microscope: digital twin of the launch and stages, light-sheet optics trace, and stage-scan volume acquisition with deskew.",
    category: APP_CATEGORIES.APPS,
    icon: ViewInArIcon,
    enabled: false,
    essential: false,
    keywords: ["opm", "oblique", "dvopm", "lightsheet", "twin", "deskew", "volume"],
    pluginId: "OPM",
    requiredControllers: ["OPMController"],
  },

  spectrometer: {
    id: "spectrometer",
    name: "Spectrometer",
    description:
      "Grating spectrometer on a camera: live spectrum in pixels, nm or cm⁻¹, dark and averaging, calibration wizard with lasers, NeoPixel LEDs or lamps, grating alignment, HDF5/CSV export.",
    category: APP_CATEGORIES.APPS,
    icon: ShowChartIcon,
    enabled: false,
    essential: false,
    keywords: ["spectrometer", "spectrum", "raman", "oct", "wavelength", "calibration", "grating"],
    pluginId: "Spectrometer",
    requiredControllers: ["SpectrometerController"],
  },

  flowStop: {
    id: "flowStop",
    name: "Flow Stop",
    description:
      "Flow-cell imaging for plankton and particles: live preview, pump and focus control, EcoTaxa sample metadata, timed acquisition and gallery.",
    category: APP_CATEGORIES.APPS,
    icon: DeviceHubIcon,
    enabled: false,
    essential: false,
    keywords: ["flow", "stop", "microfluidics", "fluid", "plankton", "planktoscope", "ecotaxa"],
    pluginId: "FlowStop",
    requiredControllers: ["FlowStopController"],
  },

  lepmon: {
    id: "lepmon",
    name: "Lepmon Controller",
    description:
      "Lepmon thermal imaging and monitoring. Control thermal sensors and imaging.",
    category: APP_CATEGORIES.APPS,
    icon: ThermostatIcon,
    enabled: false,
    essential: false,
    keywords: ["lepmon", "thermal", "imaging", "monitoring", "sensors"],
    pluginId: "Lepmon",
  },

  mazeGame: {
    id: "mazeGame",
    name: "Maze Game",
    description:
      "Interactive game for microscope control training. Learn stage navigation through engaging gameplay.",
    category: APP_CATEGORIES.APPS,
    icon: SportsEsportsIcon,
    enabled: false,
    essential: false,
    keywords: ["game", "training", "interactive", "navigation", "learn"],
    pluginId: "MazeGame",
  },

  // === CODING - Development and debugging tools ===
  imjoy: {
    id: "imjoy",
    name: "ImJoy Integration",
    description:
      "Integration with ImJoy platform for advanced image analysis. Run Python and JavaScript plugins in the browser.",
    category: APP_CATEGORIES.CODING,
    icon: PsychologyIcon,
    enabled: false,
    essential: false,
    keywords: ["imjoy", "analysis", "python", "javascript", "plugins"],
    pluginId: "ImJoy",
  },

  jupyterNotebook: {
    id: "jupyterNotebook",
    name: "Jupyter Notebook",
    description:
      "Interactive development environment for Python scripting and data analysis. Execute code cells, visualize data, and create documentation.",
    category: APP_CATEGORIES.CODING,
    icon: MenuBookIcon,
    enabled: false,
    essential: false,
    keywords: [
      "jupyter",
      "notebook",
      "python",
      "interactive",
      "development",
      "analysis",
    ],
    pluginId: "JupyterNotebook",
  },

  // === SYSTEM - Configuration and system tools ===
  focusLock: {
    id: "focusLock",
    name: "Focus Lock",
    description:
      "Hardware-based focus stabilization system. Maintains focus during long-term experiments using feedback control.",
    category: APP_CATEGORIES.SYSTEM,
    icon: LockIcon,
    enabled: false,
    essential: false,
    keywords: ["focus", "lock", "stabilization", "feedback", "longterm"],
    pluginId: "FocusLock",
  },

  i2cSensor: {
    id: "i2cSensor",
    name: "Environmental Sensors",
    description:
      "Continuously logs temperature, humidity and light from I2C sensors (SHT45, TSL2591) on the CAN GPIO slave. Live rolling plot + CSV logging.",
    category: APP_CATEGORIES.APPS,
    icon: ThermostatIcon,
    enabled: false,
    essential: false,
    keywords: ["i2c", "sensor", "temperature", "humidity", "light", "lux",
      "environment", "sht45", "tsl2591", "logging"],
    pluginId: "I2CSensor",
  },

  acceptanceTest: {
    id: "acceptanceTest",
    name: "Acceptance Test",
    description:
      "Automated acceptance testing suite for system validation. Run predefined tests to verify hardware and software functionality.",
    category: APP_CATEGORIES.SYSTEM,
    icon: PsychologyIcon,
    enabled: false,
    essential: false,
    keywords: [
      "acceptance",
      "test",
      "automation",
      "validation",
      "hardware",
      "software",
    ],
    pluginId: "AcceptanceTest",
  },

  holoController: {
    id: "holoController",
    name: "Hologram Processing",
    description:
      "Inline hologram processing with Fresnel propagation. Real-time holographic reconstruction for quantitative phase imaging.",
    category: APP_CATEGORIES.APPS,
    icon: VisibilityIcon,
    enabled: false,
    essential: false,
    keywords: [
      "hologram",
      "holography",
      "fresnel",
      "propagation",
      "phase",
      "inline",
      "reconstruction",
      // Short aliases used by the printed QR-code deep links (?app=holo)
      "holo",
      "holobox",
    ],
    pluginId: "HoloController",
  },

  // Off AxisHoloController is missing from registry - adding it back
  offAxisHoloController: {
    id: "offAxisHoloController",
    name: "Off-Axis Holography",
    description:
      "Off-axis hologram processing for quantitative phase imaging. Real-time reconstruction of phase gradients and amplitude.",
    category: APP_CATEGORIES.APPS,
    icon: VisibilityIcon,
    enabled: false,
    essential: false,
    keywords: [
      "offaxis",
      "holography",
      "phase",
      "imaging",
      "reconstruction",
      "gradient",
      "amplitude",
    ],
    pluginId: "OffAxisHoloController",
  },

  dpcController: {
    id: "dpcController",
    name: "DPC Imaging",
    description:
      "Differential Phase Contrast imaging with 4-pattern LED matrix illumination. Real-time phase gradient reconstruction for label-free imaging.",
    category: APP_CATEGORIES.APPS,
    icon: VisibilityIcon,
    enabled: false,
    essential: false,
    keywords: [
      "dpc",
      "differential",
      "phase",
      "contrast",
      "gradient",
      "led",
      "matrix",
      "illumination",
      "label-free",
    ],
    pluginId: "DPCController",
    requiredControllers: ["LEDMatrixController", "DPCController"],
  },

  goniometerController: {
    id: "goniometerController",
    name: "Goniometer",
    description:
      "Contact angle measurement for sessile drops. Automated Canny-based analysis and manual 3-point annotation with measurement history and export.",
    category: APP_CATEGORIES.APPS,
    icon: VisibilityIcon,
    enabled: false,
    essential: false,
    keywords: [
      "goniometer",
      "contact",
      "angle",
      "droplet",
      "sessile",
      "wetting",
      "surface",
      "measurement",
    ],
    pluginId: "GoniometerController",
  },

  serialDebug: {
    id: "serialDebug",
    name: "Serial Debug",
    description:
      "Debug and monitor serial communication bridges. Troubleshoot hardware connections and protocol issues.",
    category: APP_CATEGORIES.SYSTEM,
    icon: CableIcon,
    enabled: false,
    essential: false,
    keywords: ["serial", "bridge", "debug", "hardware", "communication"],
    pluginId: "SerialDebug",
  },

  objective: {
    id: "objective",
    name: "Objective Controller",
    description:
      "Control motorized objective turret. Switch between objectives during experiments for multi-magnification imaging.",
    category: APP_CATEGORIES.CALIBRATION,
    icon: PhotoCameraIcon,
    enabled: false,
    essential: false,
    keywords: [
      "objective",
      "lens",
      "turret",
      "calibration",
      "magnification",
      "switch",
    ],
    pluginId: "Objective",
    requiredControllers: ["ObjectiveController"],
  },

  stresstest: {
    id: "stresstest",
    name: "Stress Test",
    description:
      "System stress testing and performance monitoring. Test hardware limits and system stability.",
    category: APP_CATEGORIES.SYSTEM,
    icon: SpeedIcon,
    enabled: false,
    essential: false,
    keywords: ["stress", "test", "performance", "stability", "hardware"],
    pluginId: "Stresstest",
  },

  compositeAcquisition: {
    id: "compositeAcquisition",
    name: "Composite Acquisition",
    description:
      "Control multi-illumination composite image acquisition. Configure LED patterns and capture fused RGB images.",
    category: APP_CATEGORIES.APPS,
    icon: PhotoCameraIcon,
    enabled: false,
    essential: false,
    keywords: [
      "composite",
      "acquisition",
      "multi-illumination",
      "led",
      "rgb",
      "fused",
    ],
    pluginId: "CompositeAcquisition",
  },

  compositeStreamViewer: {
    id: "compositeStreamViewer",
    name: "Composite Stream Viewer",
    description:
      "View live fused RGB composite images from multi-illumination acquisition. Real-time display of MJPEG stream from backend.",
    category: APP_CATEGORIES.APPS,
    icon: ViewModuleIcon,
    enabled: false,
    essential: false,
    keywords: [
      "composite",
      "stream",
      "viewer",
      "live",
      "rgb",
      "mjpeg",
      "backend",
    ],
    pluginId: "CompositeStreamViewer",
  },

  compositeComponent: {
    id: "compositeComponent",
    name: "Composite Component",
    description:
      "Backend component for multi-illumination composite image acquisition and processing. Handles LED control and image fusion.",
    category: APP_CATEGORIES.APPS,
    icon: PhotoCameraIcon,
    enabled: false,
    essential: false,
    keywords: [
      "composite",
      "component",
      "multi-illumination",
      "acquisition",
      "processing",
      "led",
      "fusion",
    ],
    pluginId: "CompositeComponent",
  },

  shitScope: {
    id: "shitScope",
    name: "ShitScope",
    description:
      "Dedicated tile scan for the ShitScope: live mosaic, tile registration and stitching at measured positions, placement-error report.",
    category: APP_CATEGORIES.APPS,
    icon: CropFreeIcon,
    enabled: false,
    essential: false,
    keywords: [
      "shitscope",
      "scan",
      "paving",
      "single",
      "dedicated",
      "customer",
      "stitching",
    ],
    pluginId: "ShitScope",
    requiredControllers: ["ShitScopeController"],
  },

  socketView: {
    id: "socketView",
    name: "Socket View Controller",
    description:
      "Monitor and debug WebSocket connections. View real-time communication between frontend and backend for troubleshooting.",
    category: APP_CATEGORIES.SYSTEM,
    icon: NetworkCheckIcon,
    enabled: false,
    essential: false,
    keywords: [
      "socket",
      "websocket",
      "debug",
      "communication",
      "realtime",
      "troubleshoot",
    ],
    pluginId: "SocketView",
  },

  detectorTrigger: {
    id: "detectorTrigger",
    name: "Detector Trigger",
    description:
      "Control detector triggering mechanisms for synchronized image acquisition. Configure external trigger signals and timing.",
    category: APP_CATEGORIES.SYSTEM,
    icon: FlashOnIcon,
    enabled: false,
    essential: false,
    keywords: [
      "detector",
      "trigger",
      "synchronization",
      "acquisition",
      "timing",
      "external",
    ],
    pluginId: "DetectorTrigger",
  },

  siLA2: {
    id: "siLA2",
    name: "Lab Automation (SiLA 2)",
    description:
      "SiLA 2 server for lab-automation workcells. Status, lock, plate hand-over and server settings.",
    category: APP_CATEGORIES.SYSTEM,
    icon: PrecisionManufacturingIcon,
    enabled: false,
    essential: false,
    keywords: ["sila", "sila2", "lab", "automation", "workcell", "robot", "handover"],
    pluginId: "SiLA2",
  },

  extendedLEDMatrix: {
    id: "extendedLEDMatrix",
    name: "Extended LED Matrix",
    description:
      "Advanced LED matrix controller for structured illumination. Control complex LED patterns for enhanced microscopy techniques.",
    category: APP_CATEGORIES.SYSTEM,
    icon: ViewModuleIcon,
    enabled: false,
    essential: false,
    keywords: [
      "led",
      "matrix",
      "illumination",
      "structured",
      "patterns",
      "enhanced",
    ],
    pluginId: "ExtendedLEDMatrix",
    requiredControllers: ["LEDMatrixController"],
  },
};

/**
 * Get apps by category
 */
export const getAppsByCategory = (category) => {
  return Object.values(APP_REGISTRY).filter((app) => app.category === category);
};

/**
 * Get enabled apps
 */
export const getEnabledApps = (enabledAppIds = []) => {
  return Object.values(APP_REGISTRY).filter(
    (app) => app.essential || enabledAppIds.includes(app.id),
  );
};

export const isAppAvailableForControllers = (
  app,
  availableControllers = [],
) => {
  const requiredControllers = app?.requiredControllers || [];
  if (requiredControllers.length === 0) return true;

  const availableSet = new Set(availableControllers);
  return requiredControllers.every((controller) =>
    availableSet.has(controller),
  );
};

export const filterAppsByAvailableControllers = (
  apps,
  availableControllers = [],
) => {
  return apps.filter((app) =>
    isAppAvailableForControllers(app, availableControllers),
  );
};

/**
 * Search apps by keywords
 */
export const searchApps = (query) => {
  if (!query.trim()) return Object.values(APP_REGISTRY);

  const searchTerm = query.toLowerCase();
  return Object.values(APP_REGISTRY).filter(
    (app) =>
      app.name.toLowerCase().includes(searchTerm) ||
      app.description.toLowerCase().includes(searchTerm) ||
      app.keywords.some((keyword) =>
        keyword.toLowerCase().includes(searchTerm),
      ),
  );
};

export default APP_REGISTRY;

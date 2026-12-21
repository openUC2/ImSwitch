/**
 * Galvo Scanner API functions
 * 
 * Provides API functions for communicating with the GalvoScannerController backend.
 * Follows the same pattern as other API modules in the frontend.
 */

/**
 * Build API base URL
 */
const getApiBase = (hostIP, hostPort) => 
  `${hostIP}:${hostPort}/imswitch/api/GalvoScannerController`;

/**
 * Get all galvo scanner device names
 */
export const apiGetGalvoScannerNames = async (hostIP, hostPort) => {
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/getGalvoScannerNames`);
  return response.json();
};

/**
 * Get configuration for a scanner
 */
export const apiGetGalvoScannerConfig = async (hostIP, hostPort, scannerName = null) => {
  const params = scannerName ? `?scannerName=${scannerName}` : '';
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/getGalvoScannerConfig${params}`);
  return response.json();
};

/**
 * Get status of a scanner
 */
export const apiGetGalvoScannerStatus = async (hostIP, hostPort, scannerName = null) => {
  const params = scannerName ? `?scannerName=${scannerName}` : '';
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/getGalvoScannerStatus${params}`);
  return response.json();
};

/**
 * Set scan configuration (without starting)
 */
export const apiSetGalvoScanConfig = async (hostIP, hostPort, scannerName, config) => {
  const params = new URLSearchParams({ scannerName });
  
  // Add config parameters
  Object.entries(config).forEach(([key, value]) => {
    if (value !== undefined && value !== null) {
      params.append(key, String(value));
    }
  });
  
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/setGalvoScanConfig?${params}`);
  return response.json();
};

/**
 * Start galvo scan with given configuration
 */
export const apiStartGalvoScan = async (hostIP, hostPort, scannerName, config) => {
  const params = new URLSearchParams({ scannerName });
  
  // Add config parameters
  Object.entries(config).forEach(([key, value]) => {
    if (value !== undefined && value !== null) {
      params.append(key, String(value));
    }
  });
  
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/startGalvoScan?${params}`);
  return response.json();
};

/**
 * Stop galvo scan
 */
export const apiStopGalvoScan = async (hostIP, hostPort, scannerName = null) => {
  const params = scannerName ? `?scannerName=${scannerName}` : '';
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/stopGalvoScan${params}`);
  return response.json();
};

/**
 * Get parking configuration (park_x, park_y, park_on_stop)
 */
export const apiGetGalvoParkConfig = async (hostIP, hostPort, scannerName = null) => {
  const params = scannerName ? `?scannerName=${scannerName}` : '';
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/getGalvoParkConfig${params}`);
  return response.json();
};

/**
 * Update parking configuration
 * @param {{park_x?: number, park_y?: number, park_on_stop?: boolean}} park
 */
export const apiSetGalvoParkConfig = async (hostIP, hostPort, scannerName, park) => {
  const params = new URLSearchParams({ scannerName });
  if (park.park_x !== undefined) params.append('park_x', String(park.park_x));
  if (park.park_y !== undefined) params.append('park_y', String(park.park_y));
  if (park.park_on_stop !== undefined) params.append('park_on_stop', String(park.park_on_stop));
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/setGalvoParkConfig?${params}`);
  return response.json();
};

/**
 * Output scale of the X and Y channel ({scale_x, scale_y}, 1.0 = nominal)
 */
export const apiGetGalvoAxisScale = async (hostIP, hostPort, scannerName = null) => {
  const params = scannerName ? `?scannerName=${scannerName}` : '';
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/getGalvoAxisScale${params}`);
  return response.json();
};

/**
 * Set the output scale of the X and/or Y channel (0.1-2.0); saved on the server
 * @param {{scale_x?: number, scale_y?: number}} scale
 */
export const apiSetGalvoAxisScale = async (hostIP, hostPort, scannerName, scale) => {
  const params = new URLSearchParams({ scannerName });
  if (scale.scale_x !== undefined) params.append('scale_x', String(scale.scale_x));
  if (scale.scale_y !== undefined) params.append('scale_y', String(scale.scale_y));
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/setGalvoAxisScale?${params}`);
  return response.json();
};

/**
 * Get persisted FLIM LABS bridge settings from the ImSwitch setup file
 */
export const apiGetFlimLabsConfig = async (hostIP, hostPort) => {
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/getFlimLabsConfig`);
  return response.json();
};

/**
 * Persist FLIM LABS bridge settings into the ImSwitch setup file.
 * FastAPI maps the endpoint's single dict parameter to the raw JSON body.
 */
export const apiSetFlimLabsConfig = async (hostIP, hostPort, config) => {
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/setFlimLabsConfig`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(config),
  });
  return response.json();
};

/**
 * Immediately move the beam to the configured park position
 */
export const apiParkGalvo = async (hostIP, hostPort, scannerName = null) => {
  const params = scannerName ? `?scannerName=${scannerName}` : '';
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/parkGalvo${params}`);
  return response.json();
};

/**
 * Get status of all scanners
 */
export const apiGetAllGalvoScannersStatus = async (hostIP, hostPort) => {
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/getAllGalvoScannersStatus`);
  return response.json();
};

/**
 * Stop all galvo scans
 */
export const apiStopAllGalvoScans = async (hostIP, hostPort) => {
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/stopAllGalvoScans`);
  return response.json();
};

// ========================
// Arbitrary Points API
// ========================

/**
 * Set arbitrary points for scanning
 * @param {Array} points - Array of {x, y, dwell_us, laser_intensity}
 * @param {boolean} applyAffine - Whether to apply camera->galvo affine transform
 */
export const apiSetArbitraryPoints = async (hostIP, hostPort, scannerName, points, laserTrigger = 'AUTO', applyAffine = true) => {
  const params = new URLSearchParams({
    scannerName,
    points: JSON.stringify(points),
    laser_trigger: laserTrigger,
    apply_affine: String(applyAffine),
  });
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/setArbitraryPoints?${params}`);
  return response.json();
};

/**
 * Start arbitrary point scanning
 */
export const apiStartArbitraryScan = async (hostIP, hostPort, scannerName, points, laserTrigger = 'AUTO', applyAffine = true) => {
  const params = new URLSearchParams({
    scannerName,
    points: JSON.stringify(points),
    laser_trigger: laserTrigger,
    apply_affine: String(applyAffine),
  });
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/startArbitraryScan?${params}`);
  return response.json();
};

/**
 * Stop arbitrary point scanning
 */
export const apiStopArbitraryScan = async (hostIP, hostPort, scannerName = null) => {
  const params = scannerName ? `?scannerName=${scannerName}` : '';
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/stopArbitraryScan${params}`);
  return response.json();
};

/**
 * Pause arbitrary point scanning
 */
export const apiPauseArbitraryScan = async (hostIP, hostPort, scannerName = null) => {
  const params = scannerName ? `?scannerName=${scannerName}` : '';
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/pauseArbitraryScan${params}`);
  return response.json();
};

/**
 * Resume arbitrary point scanning
 */
export const apiResumeArbitraryScan = async (hostIP, hostPort, scannerName = null) => {
  const params = scannerName ? `?scannerName=${scannerName}` : '';
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/resumeArbitraryScan${params}`);
  return response.json();
};

/**
 * Get arbitrary scan state
 */
export const apiGetArbitraryScanState = async (hostIP, hostPort, scannerName = null) => {
  const params = scannerName ? `?scannerName=${scannerName}` : '';
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/getArbitraryScanState${params}`);
  return response.json();
};

// ========================
// Affine Transform API
// ========================

/**
 * Get current affine transform
 */
export const apiGetAffineTransform = async (hostIP, hostPort, scannerName = null) => {
  const params = scannerName ? `?scannerName=${scannerName}` : '';
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/getAffineTransform${params}`);
  return response.json();
};

/**
 * Set affine transform parameters
 */
export const apiSetAffineTransform = async (hostIP, hostPort, scannerName, affine, save = true) => {
  const params = new URLSearchParams({ scannerName, save: String(save) });
  Object.entries(affine).forEach(([key, value]) => {
    if (value !== undefined && value !== null) {
      params.append(key, String(value));
    }
  });
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/setAffineTransform?${params}`);
  return response.json();
};

/**
 * Reset affine transform to identity
 */
export const apiResetAffineTransform = async (hostIP, hostPort, scannerName = null, save = true) => {
  const params = new URLSearchParams();
  if (scannerName) params.append('scannerName', scannerName);
  params.append('save', String(save));
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/resetAffineTransform?${params}`);
  return response.json();
};

/**
 * Run affine calibration from point pairs
 */
export const apiRunAffineCalibration = async (hostIP, hostPort, scannerName, camPoints, galvoPoints, save = true) => {
  const calibrationData = JSON.stringify({
    cam_points: camPoints,
    galvo_points: galvoPoints,
  });
  const params = new URLSearchParams({
    scannerName,
    calibration_data: calibrationData,
    save: String(save),
  });
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/runAffineCalibration?${params}`);
  return response.json();
};

/**
 * Get calibration points suggestion
 */
export const apiGetCalibrationPoints = async (hostIP, hostPort, scannerName = null) => {
  const params = scannerName ? `?scannerName=${scannerName}` : '';
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/getCalibrationPoints${params}`);
  return response.json();
};

// ========================
// Camera <-> scanner calibration (physical units)
// ========================

/**
 * Calibration summary: affine + camera pixel size -> µm per DAC count, plus
 * which 2D cameras are available. umPerDacX/Y are null while uncalibrated.
 */
export const apiGetGalvoCameraCalibration = async (hostIP, hostPort, scannerName = null, detectorName = null) => {
  const params = new URLSearchParams();
  if (scannerName) params.append('scannerName', scannerName);
  if (detectorName) params.append('detectorName', detectorName);
  const qs = params.toString();
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/getGalvoCameraCalibration${qs ? `?${qs}` : ''}`);
  return response.json();
};

/**
 * Grab one contrast-stretched camera frame (base64 PNG) to draw behind the
 * scan pattern preview. Returns { image, width, height, frameWidth,
 * frameHeight, subsampling, pixelSizeUmX, pixelSizeUmY, detectorName }.
 */
export const apiSnapGalvoCameraBackground = async (hostIP, hostPort, scannerName = null, detectorName = null, maxDim = 1024) => {
  const params = new URLSearchParams({ maxDim: String(maxDim) });
  if (scannerName) params.append('scannerName', scannerName);
  if (detectorName) params.append('detectorName', detectorName);
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/snapGalvoCameraBackground?${params}`);
  return response.json();
};

// ========================
// TIRF: ring illumination through the objective's back focal plane
// ========================

// GET with query parameters; lists and objects go as JSON text, empty values are left out
const tirfCall = async (hostIP, hostPort, endpoint, params = {}) => {
  const query = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value === null || value === undefined || value === '') return;
    query.append(key, typeof value === 'object' ? JSON.stringify(value) : String(value));
  });
  const qs = query.toString();
  const response = await fetch(`${getApiBase(hostIP, hostPort)}/${endpoint}${qs ? `?${qs}` : ''}`);
  return response.json();
};

/** TIRF settings, derived numbers (counts per NA and their source, critical and rim
 *  radius in counts), cameras and what the illumination does now. */
export const apiGetTirfConfig = (hostIP, hostPort, scannerName = null) =>
  tirfCall(hostIP, hostPort, 'getTirfConfig', { scannerName });

/** Change and save TIRF settings; `config` is an object (null clears a calibration). */
export const apiSetTirfConfig = (hostIP, hostPort, scannerName, config) =>
  tirfCall(hostIP, hostPort, 'setTirfConfig', { scannerName, config });

/** Ring at an illumination NA, or x radius `r` in counts, or penetration depth `depth_nm`
 *  (give one). Optional cx, cy, freq_hz, points, trigger_every. */
export const apiStartTirfRing = (hostIP, hostPort, scannerName, ring = {}) =>
  tirfCall(hostIP, hostPort, 'startTirfRing', { scannerName, ...ring });

/** Hold the beam still: at { x, y } counts, or { na, azimuth_deg } from the ring centre. */
export const apiSetTirfSpot = (hostIP, hostPort, scannerName, spot = {}) =>
  tirfCall(hostIP, hostPort, 'setTirfSpot', { scannerName, ...spot });

/** End the ring or spot. */
export const apiStopTirf = (hostIP, hostPort, scannerName) =>
  tirfCall(hostIP, hostPort, 'stopTirf', { scannerName });

/** Intensity numbers of a camera's latest frame, and with findSpot the laser spot
 *  (sensor pixels). roi = [x0, y0, x1, y1] in sensor pixels. */
export const apiGetTirfFrameStats = (hostIP, hostPort, detectorName, findSpot = false, roi = null) =>
  tirfCall(hostIP, hostPort, 'getTirfFrameStats', { detectorName, findSpot, roi });

/** Fit and save the pupil rim from >= 3 clicked points [{x, y}] (sensor pixels). */
export const apiSetTirfPupil = (hostIP, hostPort, scannerName, points, detectorName = null) =>
  tirfCall(hostIP, hostPort, 'setTirfPupil', { scannerName, points, detectorName });

/** Fit and save the galvo -> BFP camera mapping from [{gx, gy, px, py}]. */
export const apiSetTirfBfpCalibration = (hostIP, hostPort, scannerName, pairs, detectorName = null) =>
  tirfCall(hostIP, hostPort, 'setTirfBfpCalibration', { scannerName, pairs, detectorName });

/** Critical radius of a radius sweep; with save it becomes the "sweep" calibration. */
export const apiAnalyzeTirfSweep = (hostIP, hostPort, scannerName, radii, signal, save = false) =>
  tirfCall(hostIP, hostPort, 'analyzeTirfSweep', { scannerName, radii, signal, save });

export default {
  apiGetGalvoScannerNames,
  apiGetGalvoScannerConfig,
  apiGetGalvoScannerStatus,
  apiSetGalvoScanConfig,
  apiStartGalvoScan,
  apiStopGalvoScan,
  apiGetGalvoParkConfig,
  apiSetGalvoParkConfig,
  apiParkGalvo,
  apiGetFlimLabsConfig,
  apiSetFlimLabsConfig,
  apiGetAllGalvoScannersStatus,
  apiStopAllGalvoScans,
  apiSetArbitraryPoints,
  apiStartArbitraryScan,
  apiStopArbitraryScan,
  apiPauseArbitraryScan,
  apiResumeArbitraryScan,
  apiGetArbitraryScanState,
  apiGetAffineTransform,
  apiSetAffineTransform,
  apiResetAffineTransform,
  apiRunAffineCalibration,
  apiGetCalibrationPoints,
  apiGetGalvoCameraCalibration,
  apiSnapGalvoCameraBackground,
  apiGetTirfConfig,
  apiSetTirfConfig,
  apiStartTirfRing,
  apiSetTirfSpot,
  apiStopTirf,
  apiGetTirfFrameStats,
  apiSetTirfPupil,
  apiSetTirfBfpCalibration,
  apiAnalyzeTirfSweep,
};

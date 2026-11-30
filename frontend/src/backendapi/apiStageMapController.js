// src/backendapi/apiStageMapController.js
// API wrappers for the StageMapController backend (MicroMagellan-style
// live stage mapping). Grouped in one module since the endpoints are
// small and always used together by the StageMap app.

import createAxiosInstance from "./createAxiosInstance";

const get = async (path, params) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get(`/StageMapController/${path}`, {
    params,
  });
  return response.data;
};

export const apiStageMapGetStatus = () => get("getStageMapStatus");

export const apiStageMapGetParams = () => get("getStageMapParams");

export const apiStageMapSetParams = async (params) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.post(
    "/StageMapController/setStageMapParams",
    params,
  );
  return response.data;
};

export const apiStageMapStart = () => get("startStageMap");

/** {rev, bbox, umPerPx, blocks, full} of the scan's picture on the plate map. */
export const apiStageMapGetScanPictureInfo = () => get("getScanPictureInfo");

/** The scan's picture: {blob (JPEG, long side <= maxSize px), bbox [x0, y0, x1, y1] µm}. */
export const apiStageMapGetScanPicture = async (maxSize = 1600) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/StageMapController/getScanPicture", {
    params: { maxSize },
    responseType: "blob",
  });
  const bbox = String(response.headers?.["x-scan-bbox"] || "")
    .split(",")
    .map(Number);
  return { blob: response.data, bbox: bbox.length === 4 && bbox.every(Number.isFinite) ? bbox : null };
};

export const apiStageMapStop = () => get("stopStageMap");

export const apiStageMapSnapTile = () => get("snapStageMapTile");

export const apiStageMapClear = () => get("clearStageMap");

export const apiStageMapSetChannel = (channel) =>
  get("setStageMapChannel", { channel });

export const apiStageMapGetTiles = (fromId = 0, includePreviews = true) =>
  get("getStageMapTiles", { fromId, includePreviews });

export const apiStageMapGotoPosition = (x, y, isAbsolute = true, isBlocking = false) =>
  get("gotoStagePosition", { x, y, isAbsolute, isBlocking });

// Fast prescan: sweeps the area and drops strips into the same tile store the
// map uses, so the existing overlay draws them with no new render path.
export const apiStageMapStartPrescan = async (area) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.post(
    "/StageMapController/startPrescan",
    null,
    { params: area },
  );
  return response.data;
};

export const apiStageMapStopPrescan = () => get("stopPrescan");

// Strobed prescan: find the flash delay (µs after the camera trigger) at which
// one flash lights every sensor row. The stage does not move; the LED flashes
// and the camera is triggered for the duration. The backend stores the best
// delay in params.strobeDelayUs and returns the whole table.
export const apiStageMapCalibrateStrobeDelay = async (options = {}) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.post(
    "/StageMapController/calibrateStageMapStrobeDelay",
    null,
    { params: options },
  );
  return response.data;
};

// Strobed prescan: full calibration with the stage still: flash delay, flash
// width (to params.strobeTargetLevel of full scale) and a frame check at the
// prescan's frame rate that lengthens the period until no trigger is skipped.
// The backend stores and persists the result; the answer carries plain-language
// hints ("Every trigger gave one frame lit by one flash, ...").
export const apiStageMapCalibrateStrobe = async (options = {}) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.post(
    "/StageMapController/calibrateStageMapStrobe",
    null,
    { params: options },
  );
  return response.data;
};

// The whole map as one image plus the stage extent it covers (µm). For
// consumers outside this app.
export const apiStageMapGetOverview = (maxWidthPx = 2048) =>
  get("getStageMapOverview", { maxWidthPx });

export const apiStageMapSaveOmeTiff = (filename = "") =>
  get("saveStitchedOmeTiff", { filename });

// Tissue on the prescanned slides: per slide (stage-µm rectangles from the
// plate layout) the tissue regions with their outlines, tile plan and focus
// points, marker-pen ink, and a blank-glass spot for the flat-field. Moves
// nothing; needs a prescan on the map first.
export const apiStageMapDetectTissue = async (request) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.post("/StageMapController/detectTissue", request);
  return response.data;
};

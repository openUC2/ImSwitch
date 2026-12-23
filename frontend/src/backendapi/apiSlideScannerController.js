// src/backendapi/apiSlideScannerController.js
// API wrappers for the SlideScannerController: tray overview from the overview
// camera, scan plan and start. Used by the Slide Scanner app and the WellPlate app's Overview tab.

import createAxiosInstance from "./createAxiosInstance";

const BASE = "/SlideScannerController";

const get = async (path, params) => {
  const response = await createAxiosInstance().get(`${BASE}/${path}`, { params });
  return response.data;
};

const post = async (path, body) => {
  const response = await createAxiosInstance().post(`${BASE}/${path}`, body);
  return response.data;
};

export const apiSlideScannerGetInfo = () => get("getSlideScannerInfo");
export const apiSlideScannerSnapOverview = () => get("snapOverviewCamera");
// The stage position that puts what the overview camera shows at pixel (x, y) of a picture of
// width x height px under the objective: {x, y, warning?}. Moves nothing.
export const apiSlideScannerOverviewPixelToStage = (x, y, width, height) =>
  get("overviewPixelToStage", { x, y, width, height });
// {name, value}: on, alone, while overview pictures are taken; name "": the lights stay as they are
export const apiSlideScannerSetOverviewLight = (light) => post("setOverviewLight", light);
// {pixels: [[u, v]], stage: [[x, y]], stageX, stageY, width, height}
export const apiSlideScannerCalibrateOverview = (calibration) =>
  post("calibrateOverviewCamera", calibration);
export const apiSlideScannerCaptureTray = (slots) => post("captureTrayOverview", { slots });
// Shifts the overview camera's mapping, and the last overview, onto the microscope's own
// picture (prescan, else last scan): {shiftX, shiftY, score, reference}. Moves nothing.
export const apiSlideScannerAlignOverview = () => post("alignOverviewWithMicroscope", {});
// {columns, rows, exposureMs, speed}, all optional; runs in the background
export const apiSlideScannerCalibrateWithStage = (request) =>
  post("calibrateOverviewWithStage", request);
export const apiSlideScannerCalibrationState = () => get("getOverviewCalibrationState");
export const apiSlideScannerStopCalibration = () => get("stopOverviewCalibration");
// Autofocus on a slide at stage (x, y) in the scan's light: {z, objectiveSlot}, the slide's
// ``focus`` in the plan. Answers when done; stopAutofocus ends it.
export const apiSlideScannerFocusSlide = ({ x, y, profile }) => post("focusSlide", { x, y, profile });
// {slides: [{slot, name, blank, focus, sections: [{id, tiles | bounds, focusPoints}]}], profile}
export const apiSlideScannerPlan = (request) => post("planSlideScan", request);
export const apiSlideScannerStart = (request) => post("startSlideScan", request);

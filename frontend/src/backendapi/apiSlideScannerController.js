// src/backendapi/apiSlideScannerController.js
// API wrappers for the SlideScannerController: tray overview from the overview
// camera, scan plan and start. The Slide Scanner app is their only user.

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
// {name, value}: on, alone, while overview pictures are taken; name "": the lights stay as they are
export const apiSlideScannerSetOverviewLight = (light) => post("setOverviewLight", light);
// {pixels: [[u, v]], stage: [[x, y]], stageX, stageY, width, height}
export const apiSlideScannerCalibrateOverview = (calibration) =>
  post("calibrateOverviewCamera", calibration);
export const apiSlideScannerCaptureTray = (slots, overlap = 0.15) =>
  post("captureTrayOverview", { slots, overlap });
// {slides: [{slot, name, blank, sections: [{id, tiles | bounds, focusPoints}]}], profile}
export const apiSlideScannerPlan = (request) => post("planSlideScan", request);
export const apiSlideScannerStart = (request) => post("startSlideScan", request);

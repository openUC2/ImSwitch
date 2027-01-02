// src/backendapi/apiDMDPrintController.js
// API wrappers for the DMDPrintController (micro 3D printing with the DMD of the SLM app).
// One function per endpoint; the DMD 3D Print app is their only user.

import createAxiosInstance from "./createAxiosInstance";

const BASE = "/DMDPrintController";

const get = async (path, params) => (await createAxiosInstance().get(`${BASE}/${path}`, { params })).data;
const post = async (path, body) => (await createAxiosInstance().post(`${BASE}/${path}`, body)).data;
const url = (path, query) =>
  `${createAxiosInstance().defaults.baseURL}${BASE}/${path}?${new URLSearchParams(query)}`;

// Light off when the app opens; what was measured on prints
export const apiPrintDarken = () => post("darkenPrinter");
export const apiPrintGetCalibration = () => get("getPrintCalibration");
export const apiPrintSetCalibration = (body) => post("setPrintCalibration", body);

// STL models
export const apiPrintUploadModel = (name, dataB64) => post("uploadPrintModel", { name, data_b64: dataB64 });
export const apiPrintListModels = () => get("listPrintModels");
export const apiPrintDeleteModel = (name) => get("deletePrintModel", { name });
export const printModelFileUrl = (name, nonce = 0) => url("getPrintModelFile", { name, t: nonce });

// Field of view, slicing (plan + layers)
export const apiPrintGetField = (pixelSizeUm = 0, detectorName = "") =>
  get("getPrintField", { pixelSizeUm, detectorName });
export const apiPrintPlan = (body) => post("planPrint", body);
export const apiPrintGetSteps = (layer) => get("getPrintSteps", { layer });
export const apiPrintShowLayer = (layer) => get("showPrintLayer", { layer });
export const printLayerUrl = (layer, maxSize = 512, nonce = 0) => url("getPrintLayer", { layer, maxSize, t: nonce });

// The print
export const apiPrintStart = (body) => post("startPrint", body);
export const apiPrintPause = () => get("pausePrint");
export const apiPrintResume = () => get("resumePrint");
export const apiPrintStop = () => get("stopPrint");
export const apiPrintLiftPart = () => get("liftPart");
export const apiPrintGetStatus = () => get("getPrintStatus");

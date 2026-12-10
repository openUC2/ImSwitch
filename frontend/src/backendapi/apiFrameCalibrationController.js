// src/backendapi/apiFrameCalibrationController.js
// API wrappers for the FrameCalibrationController (one-button FRAME calibration).

import createAxiosInstance from "./createAxiosInstance";

const BASE = "/FrameCalibrationController";

const get = async (path) => (await createAxiosInstance().get(`${BASE}/${path}`)).data;
const post = async (path, body) => (await createAxiosInstance().post(`${BASE}/${path}`, body)).data;
const getBlob = async (path, params) =>
  (await createAxiosInstance().get(`${BASE}/${path}`, { params, responseType: "blob" })).data;

export const apiFrameCalibrationGetStatus = () => get("getFrameCalibrationStatus");
export const apiFrameCalibrationGetPlate = () => get("getFrameCalibrationPlate");
export const apiFrameCalibrationGetSettings = () => get("getFrameCalibrationSettings");
export const apiFrameCalibrationSetSettings = (settings) => post("setFrameCalibrationSettings", settings);
export const apiFrameCalibrationStart = () => post("startFrameCalibration");
export const apiFrameCalibrationStop = () => post("stopFrameCalibration");
export const apiFrameCalibrationContinue = () => post("continueFrameCalibration");
// Answer the run's question (status.question: {text, choices}), e.g. which way Z moved
export const apiFrameCalibrationAnswer = async (answer) =>
  (await createAxiosInstance().post(`${BASE}/answerFrameCalibrationQuestion`, null, { params: { answer } })).data;
// X/Y to a landmark of the target ("Left 1".."Right 3", "Centre via", ...); a scalar POST
// argument is a query parameter in FastAPI
export const apiFrameCalibrationMoveToLandmark = async (name) =>
  (await createAxiosInstance().post(`${BASE}/moveToFrameCalibrationLandmark`, null, { params: { name } })).data;

// Report of the running or last run: figures (expected vs measured), PDF, raw data.
export const apiFrameCalibrationGetFigures = () => get("getFrameCalibrationFigures");
export const apiFrameCalibrationGetFigure = (figureId) => getBlob("getFrameCalibrationFigure", { figureId });
export const apiFrameCalibrationGetReportPdf = () => getBlob("getFrameCalibrationReportPdf");
export const apiFrameCalibrationGetReportZip = () => getBlob("getFrameCalibrationReportZip");

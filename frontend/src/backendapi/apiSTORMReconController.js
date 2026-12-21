// src/backendapi/apiSTORMReconController.js
// API wrappers for the STORMReconController (docs/STORM_INLOOP_ANALYSIS.md), one module: the
// STORM app uses them together.
import createAxiosInstance from "./createAxiosInstance";

const get = async (path, params) =>
  (await createAxiosInstance().get(`/STORMReconController/${path}`, { params })).data;
const post = async (path, body) =>
  (await createAxiosInstance().post(`/STORMReconController/${path}`, body)).data;

// request: {session_id, acquisition_parameters, processing_parameters, save_enabled}
export const apiSTORMStart = (request) => post("startSTORMReconstructionLocal", request);
export const apiSTORMStop = () => get("stopSTORMReconstructionLocal");
export const apiSTORMGetStatus = () => get("getSTORMReconstructionStatus");
export const apiSTORMGetParameters = () => get("getSTORMProcessingParameters");
export const apiSTORMSetParameters = (parameters) =>
  post("setSTORMProcessingParameters", { processing_parameters: parameters });
// kind: reconstruction | widefield | frame; revision only defeats the browser's cache
export const apiSTORMImageUrl = (kind, revision, maxSize = 1024) =>
  createAxiosInstance().getUri({
    url: "/STORMReconController/getSTORMImage",
    params: { kind, maxSize, revision },
  });

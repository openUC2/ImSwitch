// src/backendapi/apiStorageControllerUpload.js
// Copies of recordings on a NAS or in Dropbox (StorageController, storage_upload_api.py).
import createAxiosInstance from "./createAxiosInstance";

const get = async (path, params) =>
  (await createAxiosInstance().get(`/StorageController/${path}`, { params })).data;
const post = async (path, body, params) =>
  (await createAxiosInstance().post(`/StorageController/${path}`, body, { params })).data;

// [{name, kind: folder | webdav | dropbox, path | url, user | app_key, folder}]
export const apiGetUploadTargets = () => get("getUploadTargets");
// the same with password, code and code_verifier; tried before it is kept
export const apiSetUploadTarget = (target) => post("setUploadTarget", target);
export const apiDeleteUploadTarget = (name) => post("deleteUploadTarget", undefined, { name });
export const apiGetDropboxLink = (appKey) => get("getDropboxLink", { app_key: appKey });
// paths below the data folder
export const apiStartUpload = (target, paths) => post("startUpload", { target, paths });
// {state, target, files, filesDone, skipped, bytes, bytesDone, bytesPerSecond, current, error, reason}
export const apiGetUploadStatus = () => get("getUploadStatus");
export const apiCancelUpload = () => post("cancelUpload");

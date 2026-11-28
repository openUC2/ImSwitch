// src/utils/openInFileManager.js
//
// Show the File Manager at a folder below the data folder (e.g. a run folder
// from getExperimentRuns) from anywhere in the UI. The app shell (App.jsx)
// owns the selected app and the File Manager's path, so components ask it
// through this event instead of having the setters passed down to them.

export const OPEN_FILE_MANAGER_EVENT = "imswitch:openFileManager";

/** @param {string} path - folder below the data folder, e.g. "/ExperimentController/20261128_205443" */
export function openInFileManager(path) {
  if (typeof window === "undefined" || typeof window.dispatchEvent !== "function") return;
  window.dispatchEvent(new CustomEvent(OPEN_FILE_MANAGER_EVENT, { detail: { path } }));
}

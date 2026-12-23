// Show another app from anywhere in the UI and keep it in the side menu, e.g. from the Slide
// Scanner to the multi-dimensional acquisition. App.jsx owns the selected app and listens (as
// for openInFileManager).

export const OPEN_APP_EVENT = "imswitch:openApp";

/** @param {string} id - the app's key in constants/appRegistry.js, e.g. "wellSelector" */
export const openApp = (id) =>
  window.dispatchEvent(new CustomEvent(OPEN_APP_EVENT, { detail: { id } }));

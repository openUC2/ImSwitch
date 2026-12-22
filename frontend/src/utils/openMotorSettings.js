// Show Motor Settings at the limits of an axis from anywhere in the UI, e.g. from the toast
// of a refused move. App.jsx owns the selected app and listens (as for openInFileManager).

export const OPEN_MOTOR_SETTINGS_EVENT = "imswitch:openMotorSettings";

/** @param {string} axis - e.g. "Z" */
export const openMotorSettings = (axis) =>
  window.dispatchEvent(new CustomEvent(OPEN_MOTOR_SETTINGS_EVENT, { detail: { axis } }));

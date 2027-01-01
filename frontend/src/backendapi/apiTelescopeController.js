// src/backendapi/apiTelescopeController.js
// API wrappers for a telescope mount (TelescopeController, docs/TELESCOPE.md).
// The controller exists only when the setup has a "telescope" block: calls then answer 404.
// Every call answers the mount's status; a refusal is an HTTP error with
// detail {reason, message}: 503 unreachable | timeout, 409 refused, 422 bad_request.

import createAxiosInstance from "./createAxiosInstance";

const get = async (name, params) =>
  (await createAxiosInstance().get(`/TelescopeController/${name}`, params ? { params } : undefined))
    .data;

// {driver, connected, error, control, moving, focusing, holdS, position, location, sky,
//  attitude, focus}; sends nothing to the telescope
export const apiTelescopeGetStatus = () => get("getTelescopeStatus");

// angle: degrees in the tele picture, 0 = right, 90 = up; speed: above 0, at most 1.
// The mount stops by itself holdS after the last call.
export const apiTelescopeJog = (angle, speed) => get("jogTelescope", { angle, speed });

// One short move
export const apiTelescopeNudge = (angle, speed) => get("nudgeTelescope", { angle, speed });

// direction 0 or 1; continuous: a run that ends holdS after the last call
export const apiTelescopeFocus = (direction, continuous = false) =>
  get("focusTelescope", { direction, continuous });

// Stops a jog, a focus run and a GoTo that is still on its way
export const apiTelescopeStop = () => get("stopTelescope");

// ra in hours, dec in degrees (J2000); lon, lat: where the telescope stands, degrees.
// The telescope then follows that place until apiTelescopeStopGoto.
export const apiTelescopeGoto = ({ ra, dec, name = "", lon, lat, nearSun = false }) =>
  get("gotoTelescope", { ra, dec, name, lon, lat, nearSun });

export const apiTelescopeStopGoto = () => get("stopTelescopeGoto");

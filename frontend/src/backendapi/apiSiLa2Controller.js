// src/backendapi/apiSiLa2Controller.js
// API wrappers for the SiLA 2 server (SiLa2Controller): settings panel and status.

import createAxiosInstance from "./createAxiosInstance";

const BASE = "/SiLa2Controller";

// {enabled, cdkInstalled, running, error, uuid, addresses, settings{...}, privateKeySet}
export const apiSiLa2GetSettings = async () =>
  (await createAxiosInstance().get(`${BASE}/getSiLA2Settings`)).data;

// Body: any of the settings keys, "enabled", "restart" (apply now). 422 names a bad value.
export const apiSiLa2SetSettings = async (settings) =>
  (await createAxiosInstance().post(`${BASE}/setSiLA2Settings`, settings)).data;

// {enabled, running, error, config, cloud, locked, state, handover, readiness, focusGuard, ...}
export const apiSiLa2GetStatus = async () =>
  (await createAxiosInstance().get(`${BASE}/getSiLA2Status`)).data;

export const apiSiLa2ReleaseLock = async () =>
  (await createAxiosInstance().post(`${BASE}/releaseWorkcellLock`)).data;

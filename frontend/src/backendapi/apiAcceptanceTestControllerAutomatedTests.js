// src/backendapi/apiAcceptanceTestControllerAutomatedTests.js
// API wrappers for the automated hardware tests of the AcceptanceTestController.
// One function per endpoint; AutomatedTestPanel.jsx is their only user.

import createAxiosInstance from "./createAxiosInstance";

const BASE = "/AcceptanceTestController";

const get = async (path) => (await createAxiosInstance().get(`${BASE}/${path}`)).data;
const post = async (path, body) => (await createAxiosInstance().post(`${BASE}/${path}`, body)).data;

export const apiGetAutomatedTests = () => get("getAutomatedTests");
export const apiStartAutomatedTests = (tests) => post("startAutomatedTests", tests);
export const apiStopAutomatedTests = () => post("stopAutomatedTests");
export const apiGetAutomatedTestStatus = () => get("getAutomatedTestStatus");
export const automatedTestReportUrl = () =>
  `${createAxiosInstance().defaults.baseURL}${BASE}/getAutomatedTestReport?t=${Date.now()}`;

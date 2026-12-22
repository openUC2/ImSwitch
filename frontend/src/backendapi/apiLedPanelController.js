// src/backendapi/apiLedPanelController.js
// API wrappers for the LED panel display of a FRAME (LedPanelController, docs/LED_PANEL.md).
// The controller exists only when the setup has a "ledPanel" block: calls then answer 404.

import createAxiosInstance from "./createAxiosInstance";

const BASE = "/LedPanelController";
const get = async (name, params) =>
  (await createAxiosInstance().get(`${BASE}/${name}`, params ? { params } : undefined)).data;
const post = async (name, body) =>
  (await createAxiosInstance().post(`${BASE}/${name}`, body)).data;

// {configured, enabled, auto, node, connected, lastError, source, display, messageLeftS}
export const apiLedPanelGetStatus = () => get("getLedPanelStatus");

// Read from the panel: {present, type, mode, brightness, limited, idleFallback, lastRejected,
// updates, state}; {} when it does not answer.
export const apiLedPanelGetState = () => get("getLedPanelState");

// The calls below answer {success, ...status}.
export const apiLedPanelSetAuto = (enabled) => get("setLedPanelAuto", { enabled });

// "auto" | "advert" | "status" | "workflow" | "test" | "off"
export const apiLedPanelSetMode = (mode) => get("setLedPanelMode", { mode });

// level: info | run | ok | warn | error; progress 0-100 or -1; holdS 0 = until cleared
export const apiLedPanelShowMessage = ({ status, title = "", detail = "", level = "info",
  progress = -1, holdS = 0 }) =>
  get("showLedPanelMessage", { status, title, detail, level, progress, holdS });

export const apiLedPanelClearMessage = () => get("clearLedPanelMessage");

export const apiLedPanelSetBrightness = (brightness) =>
  get("setLedPanelBrightness", { brightness });

// {text: [up to 4 lines], url, scenes: ["logo", "cubes", "scope", "ticker"]}; keys left out stay
export const apiLedPanelSetAdvert = (advert) => post("setLedPanelAdvert", advert);

// A display object as it is (uc2-esp32 DOCS/LED_PANEL_DISPLAY.md)
export const apiLedPanelSendCommand = (display) => post("sendLedPanelCommand", display);

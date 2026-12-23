import { createSlice } from "@reduxjs/toolkit";

// LocalStorage keys for overlay preferences (persist across page reloads).
const LS_OVERLAY_ENABLED = "overviewRegistration.overlayEnabled";
const LS_OVERLAY_OPACITY = "overviewRegistration.overlayOpacity";

const readBool = (key, fallback) => {
  try {
    const v = window.localStorage.getItem(key);
    if (v === null) return fallback;
    return v === "true";
  } catch {
    return fallback;
  }
};
const readNumber = (key, fallback) => {
  try {
    const v = window.localStorage.getItem(key);
    if (v === null) return fallback;
    const n = parseFloat(v);
    return isNaN(n) ? fallback : n;
  } catch {
    return fallback;
  }
};
const writeLS = (key, value) => {
  try {
    window.localStorage.setItem(key, String(value));
  } catch {
    /* ignore quota / SSR errors */
  }
};

/**
 * The overview camera's layer on the plate map: the slide pictures of the tray overview
 * (ExperimentController.getOverviewOverlayData), shown or not, and how opaque.
 */
const initialOverviewRegistrationState = {
  layoutName: "Heidstar 4x Histosample",
  cameraName: "",
  overlayEnabled: readBool(LS_OVERLAY_ENABLED, false),
  overlayOpacity: readNumber(LS_OVERLAY_OPACITY, 0.6),
  overlayData: {}, // { slides: { "1": {imageBase64, stageBounds, ...}, ... } }
};

const overviewRegistrationSlice = createSlice({
  name: "overviewRegistrationState",
  initialState: initialOverviewRegistrationState,
  reducers: {
    setOverlayEnabled: (state, action) => {
      state.overlayEnabled = action.payload;
      writeLS(LS_OVERLAY_ENABLED, action.payload);
    },
    setOverlayOpacity: (state, action) => {
      state.overlayOpacity = action.payload;
      if (isNaN(state.overlayOpacity)) state.overlayOpacity = 0.6;
      writeLS(LS_OVERLAY_OPACITY, state.overlayOpacity);
    },
    setOverlayData: (state, action) => {
      state.overlayData = action.payload;
    },
  },
});

export const { setOverlayEnabled, setOverlayOpacity, setOverlayData } = overviewRegistrationSlice.actions;

export const getOverviewRegistrationState = (state) => state.overviewRegistrationState;

export default overviewRegistrationSlice.reducer;

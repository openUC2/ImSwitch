// src/state/slices/UIPreferencesSlice.js
// Frontend-only UI preferences. Persisted via the root persist whitelist in
// store.js, so a kiosk keeps its choice across reloads.
//
// Both settings are tri-state: "auto" follows the device (see
// hooks/useDeviceProfile.js), "on"/"off" force it — e.g. a Raspberry Pi
// touchscreen with a mouse plugged in reports a fine pointer and would
// otherwise get the desktop UI.

import { createSelector, createSlice } from "@reduxjs/toolkit";

export const TRI_STATE = ["auto", "on", "off"];

const initialState = {
  // Larger touch targets and the stream-first compact layouts.
  touchMode: "auto",
  // On-screen number pad for numeric fields (there is no OS keyboard on a
  // kiosk). "auto" = touch UI on a device without its own soft keyboard.
  onScreenKeypad: "auto",
  // Size of the whole interface (text, spacing, controls), 1 = as designed.
  // Scales like the browser's zoom but leaves canvases alone (themes/appTheme.js).
  uiScale: 1,
  // Controls shown at the live image (components/LiveViewQuickBar.jsx)
  liveQuickItems: ["auto", "follow", "histogram", "format", "detail", "stream", "region", "light", "focus"],
  liveFocusSlider: false,
};

const uiPreferencesSlice = createSlice({
  name: "uiPreferencesState",
  initialState,
  reducers: {
    setTouchMode: (state, action) => {
      if (TRI_STATE.includes(action.payload)) state.touchMode = action.payload;
    },
    setOnScreenKeypad: (state, action) => {
      if (TRI_STATE.includes(action.payload)) {
        state.onScreenKeypad = action.payload;
      }
    },
    setUiScale: (state, action) => {
      const s = Number(action.payload);
      if (s >= 0.5 && s <= 1.6) state.uiScale = Math.round(s * 100) / 100;
    },
    setLiveQuickItems: (state, action) => {
      state.liveQuickItems = action.payload;
    },
    setLiveFocusSlider: (state, action) => {
      state.liveFocusSlider = Boolean(action.payload);
    },
  },
});

export const {
  setTouchMode, setOnScreenKeypad, setUiScale, setLiveQuickItems, setLiveFocusSlider,
} = uiPreferencesSlice.actions;
// What an older version of the app has stored lacks the preferences added since.
export const getUIPreferences = createSelector(
  (state) => state.uiPreferencesState,
  (stored) => ({ ...initialState, ...stored }),
);
export default uiPreferencesSlice.reducer;

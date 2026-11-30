// redux/store.js
import { configureStore } from "@reduxjs/toolkit";
import { persistStore, persistReducer, createMigrate } from "redux-persist";
import { combineReducers } from "redux";

// storage types
import storage from "redux-persist/lib/storage";
import autoMergeLevel2 from "redux-persist/lib/stateReconciler/autoMergeLevel2";
import { migrations, PERSIST_VERSION } from "./persistMigrations";

// Import slices
import connectionSettingsReducer from "./slices/ConnectionSettingsSlice";
import webSocketReducer from "./slices/WebSocketSlice";
import positionReducer from "./slices/PositionSlice";
import wellSelectorReducer from "./slices/WellSelectorSlice";
import experimentReducer from "./slices/ExperimentSlice";
import experimentStatusReducer from "./slices/ExperimentStatusSlice";
import parameterRangeReducer from "./slices/ParameterRangeSlice";
import liveStreamReducer from "./slices/LiveStreamSlice";
import tileStreamReducer from "./slices/TileStreamSlice";
import objectiveReducer from "./slices/ObjectiveSlice";
import LEDMatrixReducer from "./slices/LEDMatrixSlice";
import experimentStateReducer from "./slices/ExperimentStateSlice";
import liveViewReducer from "./slices/LiveViewSlice";
import widgetReducer from "./slices/WidgetSlice";
import lepmonReducer from "./slices/LepmonSlice";
import uc2Reducer from "./slices/UC2Slice";
import flowStopReducer from "./slices/FlowStopSlice";
import lightsheetReducer from "./slices/LightsheetSlice";
import zarrinitialZarrReducer from "./slices/OmeZarrTileStreamSlice";
import stresstestReducer from "./slices/StresstestSlice";
import stormReducer from "./slices/STORMSlice";
import focusLockReducer from "./slices/FocusLockSlice";
import demoReducer from "./slices/DemoSlice";
import mazeGameReducer from "./slices/MazeGameSlice";
import themeReducer from "./slices/ThemeSlice";
import languageReducer from "./slices/LanguageSlice";
import uiPreferencesReducer from "./slices/UIPreferencesSlice";
import notificationReducer from "./slices/NotificationSlice";
import autofocusReducer from "./slices/AutofocusSlice";
import opticalFlowReducer from "./slices/OpticalFlowSlice";
import socketDebugReducer from "./slices/SocketDebugSlice";
import appManagerReducer from "./slices/appManagerSlice";
import canOtaReducer from "./slices/canOtaSlice";
import usbFlashReducer from "./slices/usbFlashSlice";
import holoReducer from "./slices/HoloSlice";
import offAxisHoloReducer from "./slices/OffAxisHoloSlice";
import michelsonReducer from "./slices/MichelsonSlice";
import dpcReducer from "./slices/dpcSlice";
import laserReducer from "./slices/LaserSlice";
import vizarrViewerReducer from "./slices/VizarrViewerSlice";
import compositeAcquisitionReducer from "./slices/CompositeAcquisitionSlice";
import experimentUIReducer from "./slices/ExperimentUISlice";
import galvoScannerReducer from "./slices/GalvoScannerSlice";
import flimLabsReducer from "./slices/FlimLabsSlice";
import focusMapReducer from "./slices/FocusMapSlice";
import overviewRegistrationReducer from "./slices/OverviewRegistrationSlice";
import frame3DViewerReducer from "./slices/Frame3DViewerSlice";
import storageReducer from "./slices/StorageSlice";
import goniometerReducer from "./slices/GoniometerSlice";
import detectorParametersReducer from "./slices/DetectorParametersSlice";
import backendCapabilitiesReducer from "./slices/BackendCapabilitiesSlice";
import stageMapReducer from "./slices/StageMapSlice";
import arkitektReducer from "./slices/ArkitektSlice";
import onboardingReducer from "./slices/OnboardingSlice";
import homingReducer from "./slices/HomingSlice";
import firmwareUpdateReducer from "./slices/FirmwareUpdateSlice";
import i2cReducer from "./slices/I2CSensorSlice";
import aufgabenReducer from "./slices/AufgabenSlice";

//#####################################################################################
// Nested persist config for liveStreamState
// Only persist settings, not live data like stats or histogram
const liveStreamPersistConfig = {
  key: "liveStreamState",
  storage,
  whitelist: [
    "minVal",
    "maxVal",
    "gamma",
    "imageFormat", // Persist selected format (binary/jpeg/webrtc)
    "streamSettings", // Persist all stream settings
    "isLegacyBackend",
    "backendCapabilities",
  ],
  // Don't persist: histogramX, histogramY, showHistogram, zoom, translateX, translateY, stats
};

//#####################################################################################
// Nested persist config for liveViewState
// Persists user preferences only. isSnapping/snapStartedAt describe a request
// that is in flight *right now* — restoring them after a reload would leave the
// UI stuck showing a snap-progress bar for a snap that no longer exists. The
// long-exposure flags are re-read from the backend on mount for the same reason.
const liveViewPersistConfig = {
  key: "liveViewState",
  storage,
  whitelist: [
    "showPositionController",
    "snapFormat",
    "recordFormat",
    "lastCapturePath",
  ],
};

//#####################################################################################
// Nested persist config for lightsheetState
// Persist axis configuration and camera state for 3D viewer
const lightsheetPersistConfig = {
  key: "lightsheet",
  storage,
  whitelist: [
    "axisConfig", // Persist axis offsets, scales, and invert flags
    "cameraState", // Persist 3D viewer camera position and zoom
    "experimentName", // Persist last used experiment name
    "storageFormat", // Persist last used storage format
    "scanMode", // Persist last used scan mode
  ],
  // Don't persist: stagePositions, scanStatus, vtkImagePrimary, isRunning
};

//#####################################################################################
// Nested persist config for focusMap state
// Persist the UI states and the focus-map settings (on/off, grid, fit), like
// every other run setting; not transient data like results or computing flags.
// "Enable Focus Mapping" used to fall back to off on every page reload, and a
// tissue scan then ran without its focus map (FRAME, 2026-11-28).
const focusMapPersistConfig = {
  key: "focusMap",
  storage,
  stateReconciler: autoMergeLevel2, // settings added later keep their defaults
  whitelist: [
    "ui", // Persist accordion expand/collapse states (showManualPoints, showMeasuredPoints, showOverlayOnWellplate)
    "config",
  ],
  // Don't persist: results, manualPoints (those are session-specific)
};

//#####################################################################################
// Nested persist config for Frame 3D digital twin viewer
// Persist axis mapping and camera state so user configuration is remembered
const frame3DViewerPersistConfig = {
  key: "frame3DViewer",
  storage,
  whitelist: [
    "axisConfig", // Persist axis offsets, scales, invert flags, and axis mappings
    "cameraState", // Persist 3D viewer camera position and target
    "visibility", // Persist visibility toggles
  ],
};

//#####################################################################################
// Nested persist config for aufgabenState
// Keep the job being edited across reloads; catalogue, validation and run
// status are re-read from the backend.
const aufgabenPersistConfig = {
  key: "aufgaben",
  storage,
  whitelist: ["job"],
};

//#####################################################################################
// Combine reducers
const rootReducer = combineReducers({
  connectionSettingsState: connectionSettingsReducer,
  webSocketState: webSocketReducer,
  experimentState: experimentReducer,
  experimentStatusState: experimentStatusReducer,
  liveStreamState: persistReducer(liveStreamPersistConfig, liveStreamReducer), // Nested persist
  tileStreamState: tileStreamReducer,
  parameterRangeState: parameterRangeReducer,
  wellSelectorState: wellSelectorReducer,
  objectiveState: objectiveReducer,
  position: positionReducer,
  homing: homingReducer, // runtime-only frame-homing progress (not persisted)
  firmwareUpdate: firmwareUpdateReducer, // runtime-only firmware-check prompt (not persisted)
  LEDMatrixState: LEDMatrixReducer,
  experimentWorkflowState: experimentStateReducer,
  liveViewState: persistReducer(liveViewPersistConfig, liveViewReducer), // Nested persist
  widgetState: widgetReducer,
  lepmon: lepmonReducer,
  uc2State: uc2Reducer,
  flowStop: flowStopReducer,
  lightsheet: persistReducer(lightsheetPersistConfig, lightsheetReducer), // Nested persist for axis config
  omeZarrState: zarrinitialZarrReducer,
  stresstestState: stresstestReducer,
  storm: stormReducer,
  focusLockState: focusLockReducer,
  demoState: demoReducer,
  mazeGameState: mazeGameReducer,
  themeState: themeReducer,
  languageState: languageReducer,
  uiPreferencesState: uiPreferencesReducer,
  notification: notificationReducer,
  autofocusState: autofocusReducer,
  opticalFlowState: opticalFlowReducer,
  socketDebugState: socketDebugReducer,
  appManager: appManagerReducer,
  canOtaState: canOtaReducer,
  usbFlash: usbFlashReducer,
  holoState: holoReducer,
  offAxisHoloState: offAxisHoloReducer,
  michelsonState: michelsonReducer,
  dpc: dpcReducer,
  laserState: laserReducer,
  vizarrViewerState: vizarrViewerReducer,
  compositeAcquisitionState: compositeAcquisitionReducer,
  experimentUI: experimentUIReducer,
  galvoScannerState: galvoScannerReducer,
  flimLabsState: flimLabsReducer,
  focusMap: persistReducer(focusMapPersistConfig, focusMapReducer), // Nested persist for UI accordion states
  overviewRegistrationState: overviewRegistrationReducer,
  frame3DViewer: persistReducer(
    frame3DViewerPersistConfig,
    frame3DViewerReducer,
  ),
  storageState: storageReducer,
  goniometerState: goniometerReducer,
  detectorParametersState: detectorParametersReducer,
  backendCapabilities: backendCapabilitiesReducer,
  stageMapState: stageMapReducer, // runtime-only stage map tiles (not persisted)
  arkitektState: arkitektReducer, // runtime-only Arkitekt connection + remote-call log
  onboardingState: onboardingReducer,
  i2cState: i2cReducer,
  aufgabenState: persistReducer(aufgabenPersistConfig, aufgabenReducer), // job draft persisted
});

//#####################################################################################
// Persist configuration with whitelist and blacklist
// Note: After changing something in a slice, clear the browser cache.
const persistConfig = {
  key: "root",
  storage, //<--storage type
  // Stored copies of changed defaults are updated by persistMigrations.js
  version: PERSIST_VERSION,
  migrate: createMigrate(migrations, { debug: false }),
  whitelist: [
    "connectionSettingsState",
    "parameterRangeState",
    "experimentState",
    "wellSelectorState",
    "position", // Persist step sizes
    "themeState",
    "languageState", // Persist the UI language choice
    "uiPreferencesState", // Persist touch mode / on-screen keypad choice
    "mazeGameState",
    "appManager", // Persist user's app preferences
    "onboardingState", // Persist the "intro tour was done" flag (first-run UX)
    // liveStreamState and liveViewState use nested persist configs above
  ],
  //blacklist: ['webSocketState'],  // Do not persist these
};

//#####################################################################################
// Persisted reducer
const persistedReducer = persistReducer(persistConfig, rootReducer);

//#####################################################################################
// NOTE: there is deliberately no cross-tab state sync here.
// A "storage" listener used to replace whole slices (experimentState,
// wellSelectorState, position) with another tab's copy whenever redux-persist
// wrote — which is on nearly every state change. Two open tabs therefore
// overwrote each other's point lists continuously, which is what made a second
// tab (or a second laptop) lose the operator's selections. Each tab now owns
// its own state; persistence to localStorage is unaffected.

//#####################################################################################
// Create the Redux store
// Disable expensive development middlewares for high-frequency WebSocket updates
const store = configureStore({
  reducer: persistedReducer,
  middleware: (getDefaultMiddleware) =>
    getDefaultMiddleware({
      // Disable serializable check - our state contains some non-serializable data
      // and this check is very slow with frequent WebSocket dispatches
      serializableCheck: false,
      // Disable immutable check - this is also slow with large state updates
      immutableCheck: false,
    }),
});

//#####################################################################################
// Persistor setup for Redux-Persist
export const persistor = persistStore(store);

// Export the store
export default store;

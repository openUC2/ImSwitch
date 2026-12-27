import { createSlice } from "@reduxjs/toolkit";

// Define the initial state
const initialLiveStreamState = {
  // Settings only: what changes with every picture is in LiveFrameSlice.js
  minVal: 0,
  maxVal: 255, // Default to 8-bit range for JPEG streaming
  gamma: 1.0, // New: gamma correction
  imageFormat: "jpeg", // Track image format (jpeg, binary, etc.) - default to JPEG
  pixelSize: null,
  fovX: 0,
  fovY: 0, 
  // Backend capability detection
  isLegacyBackend: false,
  backendCapabilities: {
    binaryStreaming: true,
    webglSupported: true
  },
  // Persistent stream settings
  streamSettings: {
    current_compression_algorithm: "jpeg",
    binary: {
      enabled: false,
      compression: { algorithm: "lz4", level: 0 },
      subsampling: { factor: 4 },
      throttle_ms: 100,
      bitdepth_in: 12,
      pixfmt: "GRAY16"
    },
    jpeg: {
      enabled: true,
      quality: 85,
      subsampling: { factor: 1 },
      throttle_ms: 100,
    },
    webrtc: {
      enabled: false,
      max_width: 1280,
      throttle_ms: 33,
      subsampling_factor: 1
    }
  },
  // Per-detector settings: { detectorName: { protocol, subsampling_factor, ... } }
  perDetectorSettings: {},
  // Crop settings (applied before subsampling, shared across all formats)
  cropSize: 0, // 0 = no crop (full FOV), >0 = quadratic crop around center
  // The part of the camera frame that is shown, in camera pixels (comes with every frame):
  // {x, y, width, height, sensorWidth, sensorHeight, subsampling}
  view: null,
  streamDetector: null, // the camera the frames come from
  // Brightness (hooks/useLiveStream.js), in camera counts. Raw frames use minVal/maxVal, which
  // followRaw keeps at the image's own range; the 8-bit streams use what the server says
  // (serverLevels in LiveFrameSlice.js).
  followRaw: true,
  showHistogram: false,
  // Alignment aid: per-cell sharpness of the live frame (utils/sharpnessMap.js)
  showSharpnessMap: false,
  // View transform state (optional - can be local to component)
  zoom: 1.0,
  translateX: 0,
  translateY: 0,
};

// Create slice
const liveStreamSlice = createSlice({
  name: "liveStreamState",
  initialState: initialLiveStreamState,
  reducers: {
    setMinVal: (state, action) => {
      state.minVal = action.payload;
    },

    setMaxVal: (state, action) => {
      state.maxVal = action.payload;
    },

    setImageFormat: (state, action) => {
      state.imageFormat = action.payload;
    },

    setStreamSettings: (state, action) => {
      state.streamSettings = { ...state.streamSettings, ...action.payload };
      // Update imageFormat based on current compression algorithm
      if (action.payload.current_compression_algorithm) {
        state.imageFormat = action.payload.current_compression_algorithm;
      }
    },

    setGamma: (state, action) => {
      state.gamma = action.payload;
    },

    setIsLegacyBackend: (state, action) => {
      state.isLegacyBackend = action.payload;
      // Automatically disable binary streaming for legacy backends
      if (action.payload) {
        state.backendCapabilities.binaryStreaming = false;
        state.backendCapabilities.webglSupported = false;
      }
    },

    setBackendCapabilities: (state, action) => {
      state.backendCapabilities = { ...state.backendCapabilities, ...action.payload };
    },

    setZoom: (state, action) => {
      state.zoom = action.payload;
    },

    setTranslate: (state, action) => {
      state.translateX = action.payload.x;
      state.translateY = action.payload.y;
    },

    setPixelSize: (state, action) => {
      state.pixelSize = action.payload;
    },


    setFollowRaw: (state, action) => {
      state.followRaw = Boolean(action.payload);
    },

    // Frame metadata: {view, detector}; dispatched only when it changed
    setFrameView: (state, action) => {
      const { view, detector } = action.payload;
      state.view = view;
      state.streamDetector = detector ?? state.streamDetector;
      // Several apps multiply a click on the image with the subsampling they find here
      const settings = state.streamSettings[state.imageFormat];
      if (settings && view) {
        settings.subsampling = { factor: view.subsampling };
        settings.subsampling_factor = view.subsampling;
      }
    },

    // The transport of the live view, and everything that depends on it
    setFormat: (state, action) => {
      const format = action.payload;
      state.imageFormat = format;
      state.streamSettings.current_compression_algorithm = format;
      for (const name of ["binary", "jpeg", "mjpeg", "webrtc"]) {
        if (state.streamSettings[name]) state.streamSettings[name].enabled = name === format;
      }
      state.backendCapabilities.binaryStreaming = format === "binary";
      state.backendCapabilities.webglSupported = format === "binary";
    },

    setShowHistogram: (state, action) => {
      state.showHistogram = action.payload;
    },

    setShowSharpnessMap: (state, action) => {
      state.showSharpnessMap = action.payload;
    },

    setCropSize: (state, action) => {
      state.cropSize = action.payload;
    },

    setPerDetectorSettings: (state, action) => {
      state.perDetectorSettings = action.payload;
    },

    updateDetectorSettings: (state, action) => {
      const { detectorName, settings } = action.payload;
      state.perDetectorSettings[detectorName] = {
        ...(state.perDetectorSettings[detectorName] || {}),
        ...settings,
      };
    },

    resetState: () => {
      return { ...initialLiveStreamState }; // Reset to initial state
    },
  },
});

// Export actions from slice
export const {
  setMinVal,
  setMaxVal,
  setImageFormat,
  setStreamSettings,
  setGamma,
  setIsLegacyBackend,
  setBackendCapabilities,
  setZoom,
  setTranslate,
  setPixelSize,
  setFovY,
  setFollowRaw,
  setFrameView,
  setFormat,
  setShowHistogram,
  setShowSharpnessMap,
  setCropSize,
  setPerDetectorSettings,
  updateDetectorSettings,
  resetState,
} = liveStreamSlice.actions;

// Selector helper
export const getLiveStreamState = (state) => state.liveStreamState;

// Export reducer from slice
export default liveStreamSlice.reducer;

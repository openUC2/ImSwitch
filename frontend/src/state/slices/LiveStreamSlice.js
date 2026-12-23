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

    resetState: (state) => {
      console.log("resetState");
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

import { createSlice } from "@reduxjs/toolkit";

import { resetState, setFormat, setShowSharpnessMap } from "./LiveStreamSlice";

/**
 * What changes with every picture of the live stream: its number, the rate, the
 * latency, its histogram, a copy of the newest JPEG.
 *
 * Kept apart from the stream's settings (LiveStreamSlice): nearly every panel of
 * Live View reads those, and all of them were drawn again for each picture.
 * Read it in small components only.
 */
const initialState = {
  image: null, // base64 of a recent JPEG; the canvas gets every frame by itself
  stats: {
    fps: 0,
    bps: 0, // bits per second
    compressionRatio: 0,
    latency_ms: 0,
    avg_latency_ms: 0,
    frameCount: 0,
    currentFrameId: null,
  },
  histogram: null, // {counts, from, to, top}, in camera counts
  // Levels the server uses for the 8-bit streams, in camera counts: {low, high, auto}
  serverLevels: null,
  sharpnessGrid: null, // { cols, rows, values }
};

const liveFrameSlice = createSlice({
  name: "liveFrame",
  initialState,
  reducers: {
    /** {image, frameId, latencyMs}: what is known of a frame */
    setFrame: (state, action) => {
      const { image, frameId, latencyMs } = action.payload;
      const { stats } = state;
      if (image !== undefined) state.image = image;
      if (frameId !== undefined) stats.currentFrameId = frameId;
      if (latencyMs !== undefined) {
        stats.latency_ms = latencyMs;
        stats.avg_latency_ms = stats.frameCount ? 0.1 * latencyMs + 0.9 * stats.avg_latency_ms : latencyMs;
        stats.frameCount += 1;
      }
    },
    /** {fps, bps, compressionRatio} */
    setStats: (state, action) => {
      Object.assign(state.stats, action.payload);
    },
    setHistogram: (state, action) => {
      state.histogram = action.payload;
    },
    setServerLevels: (state, action) => {
      state.serverLevels = action.payload;
    },
    setSharpnessGrid: (state, action) => {
      state.sharpnessGrid = action.payload;
    },
  },
  extraReducers: (builder) => {
    builder
      .addCase(setShowSharpnessMap, (state, action) => {
        if (!action.payload) state.sharpnessGrid = null;
      })
      .addCase(setFormat, (state) => {
        state.histogram = null; // of the old format
      })
      .addCase(resetState, () => initialState);
  },
});

export const { setFrame, setStats, setHistogram, setServerLevels, setSharpnessGrid } = liveFrameSlice.actions;

export const getLiveFrame = (state) => state.liveFrame ?? initialState;

export default liveFrameSlice.reducer;

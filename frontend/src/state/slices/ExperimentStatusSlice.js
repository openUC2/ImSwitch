import { createSlice } from "@reduxjs/toolkit";

// What ``status`` is (getExperimentStatus().status)
export const Status = Object.freeze({
  IDLE: "idle",
  RUNNING: "running",
  PAUSED: "paused",
  STOPPING: "stopping",
});

// Define the initial state
const initialExperimentStatusState = {
  status: "idle",
  // Why the last run ended early (getExperimentStatus().error), null when it did not
  error: null,
  // Background writer of the stitched images (getExperimentStatus().writer):
  // frames queued, areas still being written, waits for the writer / for RAM.
  writer: null,
  // Burst of the running or last run (getExperimentStatus().burst): frames, rate, lost frames.
  burst: null,
};

// Create slice
const experimentStatusSlice = createSlice({
  name: "experimentStatusState",
  initialState: initialExperimentStatusState,
  reducers: {
    setStatus: (state, action) => {
      state.status = action.payload;
    },
    setError: (state, action) => {
      state.error = action.payload || null;
    },
    setWriter: (state, action) => {
      state.writer = action.payload || null;
    },
    setBurst: (state, action) => {
      state.burst = action.payload || null;
    },
       
    //------------------------ state
    resetState: (state) => {
      console.log("resetState");
      return { ...initialExperimentStatusState };// Reset to initial state
    },
  },
});

// Export actions from slice
export const {
    setStatus,
    setError,
    setWriter,
    setBurst,

    resetState
} = experimentStatusSlice.actions;

// Selector helper
export const getExperimentStatusState = (state) => state.experimentStatusState;

// Export reducer from slice
export default experimentStatusSlice.reducer;

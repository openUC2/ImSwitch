import { createSlice } from "@reduxjs/toolkit";


// Define the initial state
const initialExperimentStatusState = {
  status: "idle",
  // Background writer of the stitched images (getExperimentStatus().writer):
  // frames queued, areas still being written, waits for the writer / for RAM.
  writer: null,
};

// Create slice
const experimentStatusSlice = createSlice({
  name: "experimentStatusState",
  initialState: initialExperimentStatusState,
  reducers: {
    setStatus: (state, action) => {
      state.status = action.payload;
    },
    setWriter: (state, action) => {
      state.writer = action.payload || null;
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
    setWriter,

    resetState
} = experimentStatusSlice.actions;

// Selector helper
export const getExperimentStatusState = (state) => state.experimentStatusState;

// Export reducer from slice
export default experimentStatusSlice.reducer;

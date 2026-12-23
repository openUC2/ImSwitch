import { createSlice } from "@reduxjs/toolkit";

//  Initial experiment state
const initialExperimentState = {
  status: "",
  stepId: 0,
  stepName: "",
  totalSteps: 0,
  // Tiles taken in the current (or last) run, {x, y, w, h} in stage µm, for
  // the plate map; ``scannedRun`` is the run folder they belong to.
  scannedTiles: [],
  // The scan's picture on the plate map (StageMapController.sigScanPictureUpdated):
  // rev counts up when it changed, bbox = [x0, y0, x1, y1] stage µm (null: none)
  scanPicture: { rev: 0, bbox: null },
  scannedRun: "",
};

const experimentStateSlice = createSlice({
  name: "experimentWorkflowState",
  initialState: initialExperimentState,
  reducers: {
    // The run's step: {status, stepId, stepName, totalSteps}; what is left out
    // keeps its value ("started" events do not carry the total). Called from the
    // WebSocketHandler through liveUpdates.js, a few times a second.
    setWorkflow: (state, action) => {
      Object.assign(state, action.payload);
    },
    // Tiles just taken (sigExperimentTileAcquired), oldest first
    addScannedTiles: (state, action) => {
      (action.payload || []).forEach((tile) => {
        if ((tile.run || "") !== state.scannedRun) {
          state.scannedRun = tile.run || "";
          state.scannedTiles = [];
        }
        state.scannedTiles.push({ x: tile.x, y: tile.y, w: tile.w, h: tile.h });
      });
    },
    clearScannedTiles: (state) => {
      state.scannedTiles = [];
      state.scannedRun = "";
    },
    setScanPicture: (state, action) => {
      const p = action.payload || {};
      state.scanPicture = { rev: Number(p.rev) || 0, bbox: p.bbox || null };
    },
    resetState: () => ({ ...initialExperimentState }),
  },
});

//  Export actions and reducer
export const {
  setWorkflow,
  addScannedTiles,
  clearScannedTiles,
  setScanPicture,
  resetState
} = experimentStateSlice.actions;

//  Selector helper
export const getExperimentState = (state) => state.experimentWorkflowState;

export default experimentStateSlice.reducer;

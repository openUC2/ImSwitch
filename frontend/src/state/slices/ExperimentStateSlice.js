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
    //  Called from the WebSocketHandler
    setStatus: (state, action) => {
      console.log("setStatus", action.payload);
      state.status = action.payload;
    },
    //  Called from the WebSocketHandler
    setStepID: (state, action) => {
      console.log("setStepID", action.payload);
      state.stepId = action.payload;
    },
    //  Called from the WebSocketHandler
    setStepName: (state, action) => {
      console.log("setStepName", action.payload);
      state.stepName = action.payload;
    },
    //  Called from the WebSocketHandler
    setTotalSteps: (state, action) => {
      console.log("setTotalSteps", action.payload);
      state.totalSteps = action.payload;
    },
    //  Called from the WebSocketHandler (sigExperimentTileAcquired)
    addScannedTile: (state, action) => {
      const tile = action.payload || {};
      if ((tile.run || "") !== state.scannedRun) {
        state.scannedRun = tile.run || "";
        state.scannedTiles = [];
      }
      state.scannedTiles.push({ x: tile.x, y: tile.y, w: tile.w, h: tile.h });
    },
    clearScannedTiles: (state) => {
      state.scannedTiles = [];
      state.scannedRun = "";
    },
    setScanPicture: (state, action) => {
      const p = action.payload || {};
      state.scanPicture = { rev: Number(p.rev) || 0, bbox: p.bbox || null };
    },
    resetState: (state) => {
      console.log("resetState");
      return { ...initialExperimentState }; // Reset to initial state
    },
  },
});

//  Export actions and reducer
export const {
  setStatus,
  setStepID,
  setStepName,
  setTotalSteps,
  addScannedTile,
  clearScannedTiles,
  setScanPicture,
  resetState
} = experimentStateSlice.actions;

//  Selector helper
export const getExperimentState = (state) => state.experimentWorkflowState;

export default experimentStateSlice.reducer;
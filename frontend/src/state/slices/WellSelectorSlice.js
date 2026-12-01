import { createSlice } from '@reduxjs/toolkit';

// Define the initial state for wellSelectorState
const initialWellSelectorState = {
  mode: 'single',          // string: could be 'default', 'select', 'edit', etc.
  overlapWidth: 0.0,          // float: size of the overlap between the rasters
  overlapHeight: 0.0,          // float: size of the overlap between the rasters
  showOverlap: false,          // bool: show overlap or not 
  showShape: false,          // bool: show shape or not
  showTissue: true,          // bool: tissue found by Detect tissue (plate map layer)
  showScanned: true,         // bool: tiles already taken in the run (plate map layer)
  showTrail: false,          // bool: the stage's path (plate map layer)
  brushErase: false,         // bool: the area brush erases instead of adding
  brushRadiusUm: 300,        // float: area brush radius in µm
  cameraTargetPosition: { x: 0.0, y: 0.0 },          // float: x position of the camera target 
  savedBoundingBox: null,          // object: bounding box of the selected wells
  // Area select settings
  areaSelectSnakescan: true,  // bool: snake pattern for area select (default on)
  areaSelectOverlap: 0.0,      // float: overlap percentage (0.0 = no overlap, 0.1 = 10% overlap)
  // Cup select settings
  cupSelectShape: 'circle',    // string: 'circle' or 'rectangle' for well select shape
  cupSelectOverlap: 0.0,       // float: overlap percentage (0.0 = no overlap, 0.1 = 10% overlap)
  // Move Camera mode speed settings (in µm/s)
  moveCameraSpeedXY: 20000,    // float: XY stage speed when clicking in MOVE_CAMERA mode
  moveCameraSpeedZ: 1000,      // float: Z stage speed when clicking in MOVE_CAMERA mode
  // Plates: the map turned round (0 | 180, from the setup) and what a picked
  // well becomes (plateLayout.wellPoint)
  mapRotationDeg: 0,           // 180: stage origin at the bottom right (FRAME seen from the front)
  wellScanMode: 'whole',       // 'centre' | 'grid' | 'whole'
  wellGridFields: 2,           // n for an n x n grid of fields around a well's centre
  wellCoverage: 100,           // % of a well's area a whole-well scan covers (Squid's coverage)
  wellCondition: '',           // optional condition label given to picked wells
};

// Create wellSelectorState slice
const wellSelectorSlice = createSlice({
  name: 'wellSelectorState',
  initialState: initialWellSelectorState,
  reducers: {
    setMode: (state, action) => {
        console.log("setMode");
        state.mode = action.payload;
    },
    setOverlapWidth: (state, action) => {
        console.log("setOverlapWidth");
        state.overlapWidth = action.payload;
        if(isNaN(state.overlapWidth)){
            state.overlapWidth = 0;
        }
    },
    setOverlapHeight: (state, action) => {
        console.log("setOverlapHeight");
        state.overlapHeight = action.payload;
    },
    setMouseDownFlag: (state, action) => {
        console.log("setMouseDownFlag");
        state.mouseDownFlag = action.payload;
    },
    setShowOverlap: (state, action) => {
        console.log("setShowOverlap");
        state.showOverlap = action.payload;	
    },
    setShowShape: (state, action) => {
        console.log("setShowShape");
        state.showShape = action.payload;	
    },
    // Plate map layers; persisted states from before these existed read as the defaults.
    setShowTissue: (state, action) => {
      state.showTissue = action.payload;
    },
    setShowScanned: (state, action) => {
      state.showScanned = action.payload;
    },
    setShowTrail: (state, action) => {
      state.showTrail = action.payload;
    },
    setBrushErase: (state, action) => {
      state.brushErase = Boolean(action.payload);
    },
    setBrushRadiusUm: (state, action) => {
      const r = Number(action.payload);
      if (r > 0) state.brushRadiusUm = r;
    },
    setCameraTargetPosition: (state, action) => {
        console.log("setCameraTargetPosition");
        state.cameraTargetPosition = action.payload;	
    },
    resetState: (state) => {
        console.log("resetState");
        return { ...initialWellSelectorState }; // Reset to initial state
    },
    setSavedBoundingBox: (state, action) => {
      state.savedBoundingBox = action.payload;
    },
    setAreaSelectSnakescan: (state, action) => {
      console.log("setAreaSelectSnakescan");
      state.areaSelectSnakescan = action.payload;
    },
    setAreaSelectOverlap: (state, action) => {
      console.log("setAreaSelectOverlap");
      state.areaSelectOverlap = action.payload;
      if(isNaN(state.areaSelectOverlap)){
        state.areaSelectOverlap = 0;
      }
    },
    setCupSelectShape: (state, action) => {
      console.log("setCupSelectShape");
      state.cupSelectShape = action.payload;
    },
    setCupSelectOverlap: (state, action) => {
      console.log("setCupSelectOverlap");
      state.cupSelectOverlap = action.payload;
      if(isNaN(state.cupSelectOverlap)){
        state.cupSelectOverlap = 0;
      }
    },
    setMoveCameraSpeedXY: (state, action) => {
      const v = parseFloat(action.payload);
      state.moveCameraSpeedXY = isNaN(v) || v <= 0 ? 20000 : v;
    },
    setMoveCameraSpeedZ: (state, action) => {
      const v = parseFloat(action.payload);
      state.moveCameraSpeedZ = isNaN(v) || v <= 0 ? 1000 : v;
    },
    setMapRotationDeg: (state, action) => {
      state.mapRotationDeg = Number(action.payload) === 180 ? 180 : 0;
    },
    setWellScanMode: (state, action) => {
      state.wellScanMode = ["centre", "grid", "whole"].includes(action.payload)
        ? action.payload
        : "whole";
    },
    setWellGridFields: (state, action) => {
      const n = Math.round(Number(action.payload));
      state.wellGridFields = Number.isFinite(n) ? Math.max(1, Math.min(50, n)) : 2;
    },
    setWellCondition: (state, action) => {
      state.wellCondition = String(action.payload ?? "");
    },
    setWellCoverage: (state, action) => {
      const c = Number(action.payload);
      state.wellCoverage = Number.isFinite(c) ? Math.max(1, Math.min(100, c)) : 100;
    },
  },
});

// Export actions from  slice
export const { 
  setMode, 
  setOverlapWidth,
  setOverlapHeight,
  setShowOverlap,
  setShowShape,
  setShowTissue,
  setShowScanned,
  setShowTrail,
  setBrushErase,
  setBrushRadiusUm,
  setCameraTargetPosition,
  resetState,
  setSavedBoundingBox,
  setAreaSelectSnakescan,
  setAreaSelectOverlap,
  setCupSelectShape,
  setCupSelectOverlap,
  setMoveCameraSpeedXY,
  setMoveCameraSpeedZ,
  setMapRotationDeg,
  setWellScanMode,
  setWellGridFields,
  setWellCondition,
  setWellCoverage,
} = wellSelectorSlice.actions;

// Selector helper
export const getWellSelectorState = (state) => state.wellSelectorState;

// Export reducer from  slice
export default wellSelectorSlice.reducer;

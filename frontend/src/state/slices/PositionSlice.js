// redux/positionSlice.js
import { createSlice } from "@reduxjs/toolkit";

export const DEFAULT_SPEED = 20000; // of the jog buttons, steps/s

// Define initial state for position
const initialPosition = {
  x: 0,
  y: 0,
  z: 0,
  a: 0,
  extra: {}, // axes beyond X/Y/Z/A, e.g. {B: 12, C: 0}
  stepSizes: {
    X: 100,
    Y: 100,
    Z: 10,
    A: 10,
  },
  globalSpeed: DEFAULT_SPEED,
};

// Create position slice
const positionSlice = createSlice({
  name: "position",
  initialState: initialPosition,
  reducers: {
    setPosition: (state, action) => {
      state.x = action.payload.x ?? state.x;
      state.y = action.payload.y ?? state.y;
      state.z = action.payload.z ?? state.z;
      state.a = action.payload.a ?? state.a;
      if (action.payload.extra) state.extra = { ...state.extra, ...action.payload.extra };
    },
    setStepSize: (state, action) => {
      const { axis, value } = action.payload;
      if (
        state.stepSizes[axis] !== undefined &&
        typeof value === "number" &&
        value > 0
      ) {
        state.stepSizes[axis] = value;
      }
    },
    setGlobalSpeed: (state, action) => {
      if (action.payload > 0) state.globalSpeed = action.payload;
    },
    setAllStepSizes: (state, action) => {
      state.stepSizes = { ...state.stepSizes, ...action.payload };
    },
  },
});

// Export actions from position slice
export const { setPosition, setStepSize, setGlobalSpeed, setAllStepSizes } =
  positionSlice.actions;

// Selector helper
export const getPositionState = (state) => state.position;

// Export reducer from position slice
export default positionSlice.reducer;

// LaserSlice.js - Redux slice for laser state management via WebSocket callbacks
import { createSlice } from '@reduxjs/toolkit';

/**
 * LaserSlice manages laser state received from WebSocket signals (sigUpdateLaserPower).
 * 
 * Signal format:
 * {
 *   "p0": {
 *     "635": {       // laser name/wavelength
 *       "power": 10000,
 *       "enabled": true
 *     }
 *   }
 * }
 * 
 * State structure:
 * {
 *   lasers: {
 *     "635": { power: 10000, enabled: true },
 *     "488": { power: 5000, enabled: false },
 *     ...
 *   }
 * }
 */

const EDITING_MS = 2000; // an edit reaches the server 0.3 s after the last key, and comes back

const initialState = {
  // Map of laser name -> { power, enabled }
  lasers: {},
};

const laserSlice = createSlice({
  name: 'laserState',
  initialState,
  reducers: {
    /**
     * Update a single laser's state (power and/or enabled).
     * @param {Object} action.payload - { laserName: string, power?: number, enabled?: boolean }
     */
    setLaserState: (state, action) => {
      const { laserName, power, enabled } = action.payload;
      if (!state.lasers[laserName]) {
        state.lasers[laserName] = { power: 0, enabled: false };
      }
      
      if (power !== undefined) {
        state.lasers[laserName].power = power;
      }
      if (enabled !== undefined) {
        state.lasers[laserName].enabled = enabled;
      }
    },
    
    /**
     * What the server says about some lights: { "laserName": { power, enabled }, ... }.
     * A power that is being typed or dragged here stays as it is.
     */
    setLasersState: {
      prepare: (lasers) => ({ payload: { lasers, at: Date.now() } }),
      reducer: (state, action) => {
        const { lasers, at } = action.payload;
        Object.entries(lasers).forEach(([laserName, { power, enabled }]) => {
          const laser = (state.lasers[laserName] ??= { power: 0, enabled: false });
          if (power !== undefined && !(at - laser.editedAt < EDITING_MS)) laser.power = power;
          if (enabled !== undefined) laser.enabled = enabled;
        });
      },
    },

    /**
     * The user changes a power: { laserName: string, power: number }
     */
    setLaserPower: {
      prepare: (edit) => ({ payload: { ...edit, at: Date.now() } }),
      reducer: (state, action) => {
        const { laserName, power, at } = action.payload;
        const laser = (state.lasers[laserName] ??= { power: 0, enabled: false });
        laser.power = power;
        laser.editedAt = at;
      },
    },

    /**
     * Set laser enabled state only.
     * @param {Object} action.payload - { laserName: string, enabled: boolean }
     */
    setLaserEnabled: (state, action) => {
      const { laserName, enabled } = action.payload;
      
      if (!state.lasers[laserName]) {
        state.lasers[laserName] = { power: 0, enabled: false };
      }
      state.lasers[laserName].enabled = enabled;
    },
    
    /**
     * Reset all laser states.
     */
    resetState: () => {
      return { ...initialState };
    },
  },
});

// Export actions
export const {
  setLaserState,
  setLasersState,
  setLaserPower,
  setLaserEnabled,
  resetState,
} = laserSlice.actions;

// Selectors
export const getLaserState = (state) => state.laserState;
export const getLasers = (state) => state.laserState.lasers;
export const getLaserByName = (laserName) => (state) => state.laserState.lasers[laserName];

// Export reducer
export default laserSlice.reducer;

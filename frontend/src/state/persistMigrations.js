// Migrations of the persisted redux state (redux-persist `createMigrate`).
//
// The root state is persisted in the browser, so a changed default in a slice
// reaches only browsers that never stored that slice. A migration brings the
// stored copies along once, when PERSIST_VERSION goes up.
import { wellLayoutDevelopment } from "../axon/WellSelectorUtils.js";

export const PERSIST_VERSION = 5;

const cloneLayout = (layout) => ({
  ...layout,
  wells: Array.isArray(layout?.wells) ? layout.wells.map((w) => ({ ...w })) : [],
});

// Entries equal to the old automatic fill (100 ms, gain 0) were never chosen by
// anyone: null keeps the camera's current value instead.
const keepCamera = (values, oldDefault) =>
  Array.isArray(values) ? values.map((v) => (v === oldDefault ? null : v)) : [];

export const migrations = {
  // 2026-11-30, FRAME tests: snake pattern on, the 4-slide Heidstar holder
  // instead of the empty plate, and channels without an exposure/gain of their
  // own take the camera's.
  1: (state) => {
    if (!state) return state;
    const next = { ...state };
    const exp = state.experimentState;
    if (exp) {
      const pv = exp.parameterValue || {};
      const layoutName = exp.wellLayout?.name;
      next.experimentState = {
        ...exp,
        wellLayout:
          !layoutName || layoutName === "Blank" || layoutName === "Default"
            ? cloneLayout(wellLayoutDevelopment)
            : exp.wellLayout,
        parameterValue: {
          ...pv,
          is_snakescan: true,
          exposureTimes: keepCamera(pv.exposureTimes, 100),
          gains: keepCamera(pv.gains, 0),
        },
      };
    }
    if (state.wellSelectorState) {
      next.wellSelectorState = { ...state.wellSelectorState, areaSelectSnakescan: true };
    }
    return next;
  },
  // 2026-11-30, second FRAME test: the XY scan speed defaults to 80000; a
  // stored 0 ("this instrument", 20000 without a setup value) becomes 80000.
  2: (state) => {
    const exp = state?.experimentState;
    if (!exp || Number(exp.parameterValue?.speed) > 0) return state;
    return {
      ...state,
      experimentState: { ...exp, parameterValue: { ...exp.parameterValue, speed: 80000 } },
    };
  },
  // 2026-11-30: save without the resolution pyramid by default for now (the
  // finalize step of a large scan); it was on by default until today.
  3: (state) => {
    const exp = state?.experimentState;
    if (!exp?.parameterValue) return state;
    return {
      ...state,
      experimentState: { ...exp, parameterValue: { ...exp.parameterValue, ome_pyramid: false } },
    };
  },
  // 2026-11-30: the shading reference on glass is opt-in; "Detect tissue" used
  // to switch it on by itself, so a stored "on" is switched off once.
  4: (state) => {
    const exp = state?.experimentState;
    if (!exp?.parameterValue?.flatField) return state;
    return {
      ...state,
      experimentState: { ...exp, parameterValue: { ...exp.parameterValue, flatField: false } },
    };
  },
  // 2026-12-27: the stream settings (format, pixels sent, rate) get a button at the live image.
  5: (state) => {
    const items = state?.uiPreferencesState?.liveQuickItems;
    if (!Array.isArray(items) || items.includes("stream")) return state;
    return { ...state, uiPreferencesState: { ...state.uiPreferencesState, liveQuickItems: [...items, "stream"] } };
  },
};

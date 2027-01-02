// The bar said "No positions" and "3/16 channels" until a step was opened, and a step that was
// switched off still ran its Z stack or its focus map.
import experimentReducer from "../../state/slices/ExperimentSlice";
import experimentUIReducer, {
  DIMENSIONS, setDimensionEnabled, setZFocusMode, Z_FOCUS_MODES,
} from "../../state/slices/ExperimentUISlice";
import focusMapReducer from "../../state/slices/FocusMapSlice";
import objectiveReducer from "../../state/slices/ObjectiveSlice";
import { english } from "../../i18n";
import { isStepOn, stepSummaries, zParameters, zPlanesOf } from "./experimentSteps";
import { DEFAULT_PACE, FOCUS_S, roundSeconds, STROBED_IMAGE_S } from "./scanDuration";
import { computeSummary } from "./ExperimentSummary";

const first = (reducer) => reducer(undefined, { type: "init" });
const ranges = {
  illuSources: ["LED", "Laser 488", "Laser 635"],
  syntheticChannels: [{ name: "DPC", kind: "dpc" }],
};
const place = (n, extra = {}) => ({ id: n, name: n, x: 1000 * Number(n), y: 0, shape: "", ...extra });

const state = (params = {}, pointList = []) => {
  const experiment = first(experimentReducer);
  return {
    experiment: { ...experiment, pointList, parameterValue: { ...experiment.parameterValue, ...params } },
    experimentUI: first(experimentUIReducer),
    parameterRange: ranges,
    objective: first(objectiveReducer),
    focusMap: first(focusMapReducer),
  };
};
const said = (s) => stepSummaries(s, english);

describe("what stands under a step", () => {
  test("the positions, also those left out of the scan", () => {
    expect(said(state())[DIMENSIONS.POSITIONS]).toBe("only the current place");
    expect(said(state({}, [place("1")]))[DIMENSIONS.POSITIONS]).toBe("1 position");
    expect(said(state({}, [place("1"), place("2", { excluded: true })]))[DIMENSIONS.POSITIONS]).toBe("1 of 2 positions");
  });

  test("the channels by their names", () => {
    const channels = (...on) => said(state({ channelEnabledForExperiment: on }))[DIMENSIONS.CHANNELS];
    expect(channels()).toBe("No channels selected");
    expect(channels(true, false, false, true)).toBe("LED, DPC");
    expect(channels(true, true, true)).toBe("3 channels");
  });

  test("the objective in place, the formats, the Z mode", () => {
    const s = state({ ome_write_zarr: true, ome_write_tiff: false, ome_write_individual_tiffs: false, ome_write_stitched_tiff: true,
      zStackMode: "range", zStackMin: -10, zStackMax: 10, zStackStepSize: 5 });
    s.objective = { ...s.objective, objectivName: "20x Nikon" };
    s.experimentUI = experimentUIReducer(s.experimentUI, setZFocusMode(Z_FOCUS_MODES.Z_STACK));
    expect(said(s)[DIMENSIONS.OBJECTIVE]).toBe("20x Nikon");
    expect(said(s)[DIMENSIONS.OUTPUT]).toBe("OME-Zarr, OME-TIFF");
    expect(said(s)[DIMENSIONS.Z_FOCUS]).toBe("Z-Stack (5 planes)");
  });
});

describe("a step that is off", () => {
  test("keeps its Z stack and autofocus out of the run", () => {
    const params = { zStack: true, autoFocus: true };
    expect(zParameters(params, false)).toEqual({ zStack: false, autoFocus: false });
    expect(zParameters(params, true)).toEqual({ zStack: true, autoFocus: true });
  });

  test("the focus map is on when its own switch is, which outlives a reload", () => {
    const { experimentUI, focusMap } = state();
    expect(isStepOn(DIMENSIONS.FOCUS_MAP, experimentUI, { ...focusMap.config, enabled: true })).toBe(true);
    const opened = experimentUIReducer(experimentUI, setDimensionEnabled({ dimension: DIMENSIONS.FOCUS_MAP, enabled: true }));
    expect(isStepOn(DIMENSIONS.FOCUS_MAP, opened, { ...focusMap.config, enabled: false })).toBe(false);
  });
});

test("picked slices count as they are, as the microscope takes them", () => {
  const range = { zStackMin: 0, zStackMax: 10, zStackStepSize: 2, zStackOffsets: [1, 5, 9] };
  expect(zPlanesOf({ ...range, zStackMode: "individual" })).toBe(3);
  expect(zPlanesOf({ ...range, zStackMode: "range" })).toBe(6);
  expect(zPlanesOf({ ...range, zStackMode: "individual", zStackOffsets: [] })).toBe(6);
});

describe("the duration", () => {
  // FRAME, 2026-12-23: 1118 fields at 20x with 20 ms took 523.7 s
  const pace = { images: 1118, moveS: 0.1789, imageS: 0.2895, exposureMs: 20 };

  test("is that of the scan it was measured in", () => {
    expect(roundSeconds({ fields: 1118, planes: 1, exposuresMs: [20] }, pace)).toBeCloseTo(523.7, 0);
  });

  test("grows with exposure, planes and autofocus", () => {
    const one = { fields: 10, planes: 1, exposuresMs: [20] };
    const s = (more, p = pace) => roundSeconds({ ...one, ...more }, p);
    expect(s({ exposuresMs: [520] }) - s({})).toBeCloseTo(5, 6);
    expect(s({ planes: 3 }) - s({})).toBeCloseTo(10 * 2 * pace.imageS, 6);
    expect(s({ focusEvery: 4 }) - s({})).toBe(3 * FOCUS_S);
    expect(s({ exposuresMs: [null] })).toBeCloseTo(s({}), 6);
    expect(s({}, null)).toBeCloseTo(10 * (DEFAULT_PACE.moveS + DEFAULT_PACE.imageS), 6);
    expect(s({ fixedImageS: 0.14, exposuresMs: [500, 500] })).toBeCloseTo(10 * (pace.moveS + 0.28), 6);
  });

  const summary = ({ params = {}, points = [place("1"), place("2")], ui = (u) => u, focusMap = null } = {}) => {
    const s = state({ channelEnabledForExperiment: [true, false, false, false], exposureTimes: [20, 900, 900, 20], ...params }, points);
    return computeSummary({
      experimentState: s.experiment, experimentUI: ui(s.experimentUI), parameterRange: ranges,
      objectiveState: { fovX: 400, fovY: 300, pixelsize: 1 }, wellSelectorState: { areaSelectOverlap: 0 },
      focusMap, pace,
    });
  };

  test("leaves out lights that are off and a Z stack whose step is off", () => {
    const params = { zStack: true, zStackMode: "range", zStackMin: 0, zStackMax: 10, zStackStepSize: 1 };
    expect(summary({ params }).seconds).toBeCloseTo(2 * (pace.moveS + pace.imageS), 6);
    const on = (u) => experimentUIReducer(
      experimentUIReducer(u, setZFocusMode(Z_FOCUS_MODES.Z_STACK)),
      setDimensionEnabled({ dimension: DIMENSIONS.Z_FOCUS, enabled: true }));
    expect(summary({ params, ui: on })).toMatchObject({ zPlanes: 11, totalImages: 22 });
  });

  test("counts four images for a DPC pattern", () => {
    expect(summary({ params: { channelEnabledForExperiment: [false, false, false, true] } }))
      .toMatchObject({ channels: 1, totalImages: 8 });
  });

  test("an empty list is one field at the current place", () => {
    expect(summary({ points: [] })).toMatchObject({ positions: 1, totalImages: 1 });
    expect(summary({ points: [place("1", { excluded: true })] })).toMatchObject({ positions: 0, totalImages: 0 });
  });

  test("includes the focus map", () => {
    const map = first(focusMapReducer);
    const manual = { ...map, config: { ...map.config, enabled: true, use_manual_map: true },
      manualPoints: [{ x: 0, y: 0 }, { x: 1, y: 0, z: 5 }, { x: 2, y: 0 }] };
    const focused = summary({ focusMap: manual });
    expect(focused.focusPoints).toBe(2);
    expect(focused.seconds - summary().seconds).toBeCloseTo(2 * FOCUS_S, 6);
    // not in performance mode, unless a pattern of the LED matrix rules that mode out
    const fast = { performanceMode: true, performanceTPreMs: 90, performanceTPostMs: 50 };
    expect(summary({ focusMap: manual, params: fast }))
      .toMatchObject({ focusPoints: 0, seconds: expect.closeTo(2 * (pace.moveS + 0.14), 6) });
    // the stage waits for a long exposure
    expect(summary({ params: { ...fast, exposureTimes: [200] } }).seconds).toBeCloseTo(2 * (pace.moveS + 0.29), 6);
    // strobed it has the focus map's heights and the stage does not stop; two lights cannot be strobed
    const strobed = { ...fast, performanceStrobe: true };
    expect(summary({ focusMap: manual, params: strobed }))
      .toMatchObject({ focusPoints: 2, seconds: expect.closeTo(2 * FOCUS_S + 2 * STROBED_IMAGE_S, 6) });
    const two = { channelEnabledForExperiment: [true, true, false, false] };
    expect(summary({ params: { ...strobed, ...two } }).seconds).toBeCloseTo(summary({ params: two }).seconds, 6);
    const pattern = { ...fast, channelEnabledForExperiment: [false, false, false, true] };
    expect(summary({ focusMap: manual, params: pattern }).focusPoints).toBe(2);
  });
});

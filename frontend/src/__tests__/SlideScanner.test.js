/**
 * Slide Scanner app against a mocked backend: without an overview camera the
 * overview is a prescan of the ticked slides with the widest objective; when it
 * ends the sections are searched, planned, and Scan starts the planned run.
 */
import React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import positionReducer from "../state/slices/PositionSlice";
import stageMapReducer, * as stageMapSlice from "../state/slices/StageMapSlice";
import experimentReducer from "../state/slices/ExperimentStateSlice";
import languageReducer from "../state/slices/LanguageSlice";
import wellSelectorReducer from "../state/slices/WellSelectorSlice";
import { APP_REGISTRY, isAppAvailableForControllers } from "../constants/appRegistry";

jest.mock("../axon/LiveViewControlWrapper", () => () => <div data-testid="live-view" />);
jest.mock("../utils/liveDetector", () => ({ switchLiveDetector: () => Promise.resolve() }));
jest.mock("../backendapi/apiObjectiveControllerMoveToObjective", () => () => Promise.resolve());
jest.mock("../backendapi/apiLaserControllerSetLaserActive", () => () => Promise.resolve());
jest.mock("../backendapi/apiLaserControllerSetLaserValue", () => () => Promise.resolve());
jest.mock("../backendapi/apiAutofocusControllerDoAutofocusBackground", () => () => Promise.resolve());
jest.mock("../backendapi/apiExperimentControllerGetExperimentRuns", () => () =>
  Promise.resolve({ runs: [] }));
jest.mock("../backendapi/apiExperimentControllerGetExperimentStatus", () => () =>
  Promise.resolve({ status: "idle" }));
jest.mock("../backendapi/apiExperimentControllerPauseWorkflow", () => () => Promise.resolve());
jest.mock("../backendapi/apiExperimentControllerResumeExperiment", () => () => Promise.resolve());
jest.mock("../backendapi/apiExperimentControllerStopExperiment", () => () => Promise.resolve());
const mockPlateMapRotation = jest.fn();
jest.mock("../backendapi/apiExperimentControllerGetPlateMapRotation", () => () =>
  mockPlateMapRotation());

const SLOTS = [1, 2, 3, 4].map((k) => ({
  slot: k, x: 18400 + 30000 * (k - 1), y: 40600, width: 27000, height: 74000,
}));
const INFO = {
  tray: { name: "Heidstar 4x Histosample", slots: SLOTS },
  camera: "WidefieldCamera",
  objectives: {
    current: 1,
    slots: [
      { slot: 0, name: "4x", magnification: 4, fov: { x: 3000, y: 2200 } },
      { slot: 1, name: "20x", magnification: 20, fov: { x: 600, y: 450 } },
    ],
  },
  lights: [{ name: "LED", min: 0, max: 1023 }],
  rgb: true,
  overviewCamera: { name: null, calibrated: false },
};
const REGION = {
  id: "tissue1", areaMm2: 12.5, outlines: [[[10000, 20000], [14000, 20000], [14000, 26000]]],
  bounds: { minX: 10000, maxX: 14000, minY: 20000, maxY: 26000 },
  focusPoints: [{ x: 12000, y: 23000 }], tiles: [{ x: 12000, y: 23000, iX: 0, iY: 0 }],
};
const PLAN = {
  experiment: {},
  slides: [{ slot: 1, name: "K-0412 HE", fields: 120, seconds: 80, bytes: 2e8, sections: [] }],
  total: { sections: 1, fields: 120, seconds: 95, bytes: 2e8 },
};

const mockScanner = {
  apiSlideScannerGetInfo: jest.fn(), apiSlideScannerPlan: jest.fn(), apiSlideScannerStart: jest.fn(),
  apiSlideScannerCaptureTray: jest.fn(), apiSlideScannerSnapOverview: jest.fn(),
  apiSlideScannerCalibrateOverview: jest.fn(), apiSlideScannerSetOverviewLight: jest.fn(),
  apiSlideScannerCalibrateWithStage: jest.fn(), apiSlideScannerStopCalibration: jest.fn(),
  apiSlideScannerCalibrationState: jest.fn(() => Promise.resolve({ running: false })),
};
const mockStageMap = {
  apiStageMapStartPrescan: jest.fn(), apiStageMapStopPrescan: jest.fn(),
  apiStageMapDetectTissue: jest.fn(), apiStageMapGetScanPicture: jest.fn(),
  apiStageMapGotoPosition: jest.fn(),
};
jest.mock("../backendapi/apiSlideScannerController", () => mockScanner);
jest.mock("../backendapi/apiStageMapController", () => mockStageMap);

beforeEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
  mockPlateMapRotation.mockResolvedValue({ degrees: 0 });
  mockScanner.apiSlideScannerGetInfo.mockResolvedValue(INFO);
  mockScanner.apiSlideScannerPlan.mockResolvedValue(PLAN);
  mockScanner.apiSlideScannerStart.mockResolvedValue({ run: { status: "running" } });
  mockStageMap.apiStageMapStartPrescan.mockResolvedValue({ success: true, lines: 40 });
  mockStageMap.apiStageMapDetectTissue.mockResolvedValue({
    success: true,
    slides: [{ id: "slot1", name: "K-0412 HE", regions: [REGION], blank: { x: 20000, y: 70000 },
      ink: [], warnings: [], tissueMm2: 12.5 }],
    overview: { image: "AAAA", bounds: { minX: 4900, maxX: 31900, minY: 3600, maxY: 77600 } },
  });
});

const SlideScanner = require("../components/slidescanner/SlideScanner.jsx").default;

test("overview by prescan, sections found and planned, Scan starts that plan", async () => {
  const store = configureStore({
    reducer: {
      position: positionReducer, stageMapState: stageMapReducer,
      experimentWorkflowState: experimentReducer, languageState: languageReducer,
    },
  });
  render(<Provider store={store}><SlideScanner /></Provider>);

  await screen.findByText(/fast prescan with the 4x objective/);
  fireEvent.change(screen.getAllByPlaceholderText("Slide name")[0], { target: { value: "K-0412 HE" } });
  fireEvent.click(screen.getByText("Take overview"));

  // slot 1 only (ticked by default), swept with the 4x
  await waitFor(() => expect(mockStageMap.apiStageMapStartPrescan).toHaveBeenCalled());
  expect(mockStageMap.apiStageMapStartPrescan.mock.calls[0][0]).toMatchObject({
    minX: 4900, maxX: 31900, minY: 3600, maxY: 77600, dy: 1980, objectiveSlot: 0,
  });
  act(() => { store.dispatch(stageMapSlice.setStatus({ prescanRunning: true })); });
  act(() => { store.dispatch(stageMapSlice.setStatus({ prescanRunning: false })); });

  // the sections are searched with the field of the 20x that scans
  await waitFor(() => expect(mockStageMap.apiStageMapDetectTissue).toHaveBeenCalled());
  expect(mockStageMap.apiStageMapDetectTissue.mock.calls[0][0]).toMatchObject({
    slides: [{ id: "slot1", name: "K-0412 HE" }], fovX: 600, fovY: 450,
  });
  await waitFor(() => expect(mockScanner.apiSlideScannerPlan).toHaveBeenCalled());
  const request = mockScanner.apiSlideScannerPlan.mock.calls.at(-1)[0];
  expect(request.slides[0]).toMatchObject({ slot: 1, name: "K-0412 HE", blank: { x: 20000, y: 70000 } });
  expect(request.slides[0].sections[0]).toMatchObject({ id: "tissue1", tiles: REGION.tiles });
  expect(request.profile.objectiveSlot).toBe(1);

  fireEvent.click(await screen.findByText("Scan 1 slide(s)"));
  expect(mockScanner.apiSlideScannerStart).toHaveBeenCalledWith(request);
  await screen.findByText("Scan 1 slide(s)"); // back once the start has answered
});

test("the tray map turns round with the plate map, its labels upright", async () => {
  mockPlateMapRotation.mockResolvedValue({ degrees: 180 });
  const store = configureStore({
    reducer: {
      position: positionReducer, stageMapState: stageMapReducer,
      experimentWorkflowState: experimentReducer, languageState: languageReducer,
      wellSelectorState: wellSelectorReducer,
    },
  });
  render(<Provider store={store}><SlideScanner /></Provider>);

  // slots 1-4 with 2 mm around them: x 2900-123900, y 1600-79600
  await waitFor(() =>
    expect(screen.getByTestId("tray-drawing").getAttribute("transform")).toBe("rotate(180 63400 40600)"));
  // slot 1's name is read above its top left corner as seen: the slot's (maxX, maxY) corner
  const label = screen.getByText("SLOT 1");
  expect(label.getAttribute("x")).toBe("31900");
  expect(label.getAttribute("transform")).toBe(`rotate(180 31900 ${label.getAttribute("y")})`);
  expect(Number(label.getAttribute("y"))).toBeGreaterThan(77600);
});

test("the light for overview pictures is chosen and its intensity set", async () => {
  const strip = { name: "Overview strip", min: 0, max: 255 };
  const withLight = (light, lightChanged = false) => ({
    ...INFO,
    overviewLights: [...INFO.lights, strip],
    overviewCamera: { name: "ObservationCamera", calibrated: true, source: "stage motion", light, lightChanged },
  });
  const setLight = mockScanner.apiSlideScannerSetOverviewLight.mockResolvedValue({});
  mockScanner.apiSlideScannerGetInfo.mockResolvedValue(withLight(null));
  const store = configureStore({
    reducer: {
      position: positionReducer, stageMapState: stageMapReducer,
      experimentWorkflowState: experimentReducer, languageState: languageReducer,
    },
  });
  render(<Provider store={store}><SlideScanner /></Provider>);

  const choice = await screen.findByTitle(/while the overview camera takes pictures/);
  expect(choice.value).toBe("");
  expect(screen.queryByLabelText("Intensity of the overview light")).toBeNull();
  mockScanner.apiSlideScannerGetInfo.mockResolvedValue(withLight({ name: strip.name, value: 255 }, true));
  fireEvent.change(choice, { target: { value: strip.name } });
  expect(setLight).toHaveBeenLastCalledWith({ name: strip.name, value: 255 });

  const intensity = await screen.findByLabelText("Intensity of the overview light");
  expect(intensity.value).toBe("255");
  screen.getByText(/white reference was taken in another light/);
  fireEvent.change(intensity, { target: { value: "120" } });
  expect(setLight).toHaveBeenCalledTimes(1);      // sent when the field is left
  fireEvent.blur(intensity);
  expect(setLight).toHaveBeenLastCalledWith({ name: strip.name, value: 120 });
  await waitFor(() => expect(mockScanner.apiSlideScannerGetInfo).toHaveBeenCalledTimes(3));
});

test("the app is listed only with its controllers", () => {
  const app = APP_REGISTRY.slideScanner;
  expect(app.pluginId).toBe("SlideScanner");
  expect(isAppAvailableForControllers(app, ["ExperimentController", "StageMapController"])).toBe(false);
  expect(
    isAppAvailableForControllers(app, [
      "SlideScannerController", "ExperimentController", "StageMapController",
    ]),
  ).toBe(true);
});

/**
 * Slide Scanner app against a mocked backend: without an overview camera the
 * overview is a prescan of the ticked slides with the widest objective; when it
 * ends the sections are searched, planned, and Scan starts the planned run.
 */
import React from "react";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import positionReducer from "../state/slices/PositionSlice";
import stageMapReducer, * as stageMapSlice from "../state/slices/StageMapSlice";
import experimentReducer, * as experimentStateSlice from "../state/slices/ExperimentStateSlice";
import acquisitionReducer from "../state/slices/ExperimentSlice";
import languageReducer from "../state/slices/LanguageSlice";
import storageReducer, { setStorageSnapshot } from "../state/slices/StorageSlice";
import wellSelectorReducer from "../state/slices/WellSelectorSlice";
import { OPEN_APP_EVENT } from "../utils/openApp";
import { APP_REGISTRY, isAppAvailableForControllers } from "../constants/appRegistry";

jest.mock("uuid", () => ({ v4: () => "id" })); // jsdom has no crypto
jest.mock("../axon/LiveViewControlWrapper", () => () => <div data-testid="live-view" />);
jest.mock("../utils/liveDetector", () => ({ switchLiveDetector: () => Promise.resolve() }));
jest.mock("../backendapi/apiObjectiveControllerMoveToObjective", () => () => Promise.resolve());
jest.mock("../backendapi/apiLaserControllerSetLaserActive", () => () => Promise.resolve());
jest.mock("../backendapi/apiLaserControllerSetLaserValue", () => () => Promise.resolve());
const mockStopAutofocus = jest.fn();
jest.mock("../backendapi/apiAutofocusControllerFindSample", () => ({
  apiAutofocusControllerStopAutofocus: () => mockStopAutofocus(),
}));
const mockSetDrive = jest.fn();
jest.mock("../backendapi/apiStorageControllerSetActivePath", () => (...args) => mockSetDrive(...args));
const mockRuns = jest.fn();
jest.mock("../backendapi/apiExperimentControllerGetExperimentRuns", () => () => mockRuns());
const mockStatus = jest.fn();
jest.mock("../backendapi/apiExperimentControllerGetExperimentStatus", () => () => mockStatus());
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
  apiSlideScannerFocusSlide: jest.fn(),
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
  mockRuns.mockResolvedValue({ runs: [] });
  mockStatus.mockResolvedValue({ status: "idle" });
  mockStopAutofocus.mockResolvedValue({});
  mockSetDrive.mockResolvedValue({});
  mockScanner.apiSlideScannerGetInfo.mockResolvedValue(INFO);
  mockScanner.apiSlideScannerPlan.mockResolvedValue(PLAN);
  mockScanner.apiSlideScannerStart.mockResolvedValue({ run: { status: "running" } });
  mockStageMap.apiStageMapStartPrescan.mockResolvedValue({ success: true, lines: 40 });
  mockStageMap.apiStageMapGotoPosition.mockResolvedValue({});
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

  fireEvent.click(await screen.findByText("Scan 1 slide"));
  expect(mockScanner.apiSlideScannerStart).toHaveBeenCalledWith(request);
  await screen.findByText("Scan 1 slide"); // back once the start has answered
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

// -- one slide: its focus, a live look, what of it is scanned ------------------------------------
/** The app after an overview of slot 1 that found one section. */
async function withSection() {
  window.sessionStorage.setItem("slideScanner.found", JSON.stringify({
    1: { sections: [{ ...REGION, enabled: true }], blank: null, ink: [], warnings: [] },
  }));
  window.sessionStorage.setItem("slideScanner.overview", JSON.stringify({
    image: "AAAA", bounds: { minX: 4900, maxX: 31900, minY: 3600, maxY: 77600 },
  }));
  const store = configureStore({
    reducer: {
      position: positionReducer, stageMapState: stageMapReducer, storageState: storageReducer,
      experimentWorkflowState: experimentReducer, experimentState: acquisitionReducer,
      languageState: languageReducer,
    },
  });
  render(<Provider store={store}><SlideScanner /></Provider>);
  await screen.findByText("Scan 1 slide", {}, { timeout: 5000 }); // the Pi is slow when other tests run
  return store;
}
const row = (n) => within(screen.getByTestId(`slide-${n}`));
const lastPlan = () => mockScanner.apiSlideScannerPlan.mock.calls.at(-1)[0];

test("Focus in a slide's row measures on its tissue and the scan starts there", async () => {
  await withSection();
  mockScanner.apiSlideScannerFocusSlide.mockResolvedValue({ z: 5512.4, objectiveSlot: 1 });
  fireEvent.click(row(1).getByText("Focus"));
  row(1).getByText("Focusing on this slide…");
  expect(mockScanner.apiSlideScannerFocusSlide.mock.calls[0][0]).toMatchObject({
    x: 12000, y: 23000, profile: { objectiveSlot: 1 },
  });
  await row(1).findByText(/In focus at Z 5 512 µm/);
  await waitFor(() => expect(lastPlan().slides[0].focus).toEqual({ z: 5512.4, objectiveSlot: 1 }));
  fireEvent.click(row(1).getByText("Forget"));
  await waitFor(() => expect(lastPlan().slides[0].focus).toBeNull());

  // nothing sharp: the reason stands in the row; while it searches it can be stopped
  let refuse;
  mockScanner.apiSlideScannerFocusSlide.mockReturnValue(new Promise((_, no) => { refuse = no; }));
  fireEvent.click(row(1).getByText("Focus"));
  fireEvent.click(row(1).getByText("Stop"));
  expect(mockStopAutofocus).toHaveBeenCalled();
  await act(async () => refuse({ response: { data: { detail: "The autofocus was stopped." } } }));
  row(1).getByText("The autofocus was stopped.");
});

test("Live in a slide's row drives there and shows it; one button leads back", async () => {
  await withSection();
  fireEvent.click(row(2).getByText("Live")); // nothing found there: its middle
  expect(mockStageMap.apiStageMapGotoPosition).toHaveBeenLastCalledWith(48400, 40600);
  screen.getByTestId("live-view");
  fireEvent.click(screen.getByLabelText("Go to slot 1"));
  expect(mockStageMap.apiStageMapGotoPosition).toHaveBeenLastCalledWith(12000, 23000);
  fireEvent.click(screen.getByText("‹ Slides and settings"));
  expect(screen.queryByTestId("live-view")).toBeNull();
  await screen.findByText("Scan 1 slide");
});

test("the ROI of a slide switches between the tissue, own areas and all of it", async () => {
  await withSection();
  const roi = screen.getByLabelText("What of slot 1 is scanned");
  expect(screen.getByTestId("section-1-tissue1").dataset.on).toBe("true");
  fireEvent.change(roi, { target: { value: "whole" } });
  screen.getByTestId("whole-1");
  expect(screen.getByTestId("section-1-tissue1").dataset.on).toBe("false");
  await waitFor(() => expect(lastPlan().slides[0].sections.map((s) => s.id)).toEqual(["whole"]));
  fireEvent.change(roi, { target: { value: "own" } });
  row(1).getByText("no area drawn yet");
  screen.getByText(/Nothing to scan on the ticked slides/);
  expect(screen.getByText("Scan", { selector: "button" }).disabled).toBe(true);
  fireEvent.change(roi, { target: { value: "tissue" } });
  await waitFor(() => expect(lastPlan().slides[0].sections.map((s) => s.id)).toEqual(["tissue1"]));
});

test("an area is drawn on the map and deleted again", async () => {
  // jsdom has no layout and no pointer events: 1 px = 100 µm of the drawing
  window.PointerEvent = window.PointerEvent || window.MouseEvent;
  const svg = window.SVGSVGElement.prototype;
  svg.getScreenCTM = () => ({ inverse: () => null });
  svg.createSVGPoint = () => ({
    matrixTransform() { return { x: this.x * 100, y: this.y * 100 }; },
  });
  try {
    await withSection();
    const map = screen.getByTestId("tray-drawing").ownerSVGElement;
    const drag = (from, to) => {
      fireEvent.pointerDown(map, { clientX: from[0], clientY: from[1], button: 0 });
      fireEvent.pointerMove(map, { clientX: to[0], clientY: to[1] });
      fireEvent.pointerUp(map, { clientX: to[0], clientY: to[1] });
      fireEvent.click(map); // the browser's click at the end of a drag chooses nothing
    };
    drag([500, 300], [550, 340]); // not drawing yet: nothing
    fireEvent.click(screen.getByText("Draw an area"));
    drag([500, 300], [550, 340]); // on slot 2: x 34900-61900 µm
    screen.getByTestId("section-2-area1");
    await waitFor(() => expect(lastPlan().slides.map((s) => s.slot)).toEqual([1, 2])); // ticked with it
    expect(lastPlan().slides[1].sections[0].bounds).toEqual({
      minX: 50000, maxX: 55000, minY: 30000, maxY: 34000,
    });
    drag([330, 300], [550, 340]); // from between two slides
    screen.getByText("Start on a slide to draw an area.");
    fireEvent.click(screen.getByLabelText("Delete area A"));
    expect(screen.queryByTestId("section-2-area1")).toBeNull();
  } finally {
    delete svg.getScreenCTM;
    delete svg.createSVGPoint;
  }
});

test("the drive to save to is chosen here; a scan that does not fit is announced", async () => {
  const store = await withSection();
  const GB = 1e9;
  const drives = (active) => ({
    active_path: active,
    storage_devices: [
      { path: "/data", label: "SD card", is_internal: true, usage: { free: 1.1 * GB, total: 60 * GB } },
      { path: "/media/UC2", label: "UC2", usage: { free: 53 * GB, total: 57 * GB } },
      { path: "/media/old", label: "old", writable: false, usage: { free: 9 * GB, total: 9 * GB } },
    ],
  });
  act(() => { store.dispatch(setStorageSnapshot(drives("/data"))); });
  const save = screen.getByLabelText("Save to");
  expect([...save.options].map((o) => [o.textContent, o.disabled])).toEqual([
    ["Internal storage · 1.1 GB free", false], ["UC2 · 53.0 GB free", false], ["old · 9.0 GB free", true],
  ]);
  screen.getByText(/takes about 200 MB; only 1.1 GB are free/);
  fireEvent.change(save, { target: { value: "/media/UC2" } });
  expect(mockSetDrive).toHaveBeenCalledWith("/media/UC2", true);
  act(() => { store.dispatch(setStorageSnapshot(drives("/media/UC2"))); });
  expect(screen.queryByText(/takes about/)).toBeNull();
  await waitFor(() => expect(save.disabled).toBe(false));
});

test("the areas go on to the multi-dimensional acquisition", async () => {
  const store = await withSection();
  const opened = jest.fn();
  window.addEventListener(OPEN_APP_EVENT, opened);
  fireEvent.click(screen.getByText("open these areas in Multi-dimensional acquisition"));
  window.removeEventListener(OPEN_APP_EVENT, opened);
  expect(opened.mock.calls[0][0].detail).toEqual({ id: "wellSelector" });
  const { pointList, wellLayout } = store.getState().experimentState;
  expect(wellLayout.name).toBe("Heidstar 4x Histosample");
  expect(pointList.map((p) => p.name)).toEqual(["Slide 1_tissue1"]);
});

test("a finished scan leads to its images", async () => {
  const store = await withSection();
  mockRuns.mockResolvedValue({ runs: [{ id: "r", dir: "/r", images: [{ name: "K.zarr", path: "/r/K.zarr" }] }] });
  mockStatus.mockResolvedValue({ status: "running" });
  fireEvent.click(screen.getByText("Scan 1 slide"));
  await screen.findByText("Pause");
  act(() => { store.dispatch(experimentStateSlice.addScannedTiles([{ x: 12000, y: 23000, w: 600, h: 450 }])); });
  screen.getByText("Scanning 1 %");
  screen.getByTestId("scanned");
  // its image is written in the background: the panel says so until it is there
  mockRuns.mockClear();
  mockRuns.mockResolvedValue({ runs: [{ id: "r", dir: "/r", images: [] }] });
  mockStatus.mockResolvedValue({ status: "idle", writer: { stitchedPending: 1 } });
  await screen.findByText("Your scan is finished", {}, { timeout: 5000 });
  await waitFor(() => expect(mockRuns).toHaveBeenCalled());
  screen.getByText(/still being written/);
  expect(screen.queryByText("See the image")).toBeNull();
  mockRuns.mockResolvedValue({ runs: [{ id: "r", dir: "/r", images: [{ name: "K.zarr", path: "/r/K.zarr" }] }] });
  mockStatus.mockResolvedValue({ status: "idle", writer: { stitchedPending: 0 } });
  await screen.findByText("See the image", {}, { timeout: 5000 });
  expect(screen.queryByText(/still being written/)).toBeNull();
}, 20000);

test("a scan that ended early says why; what it took can be opened, by the slides' names", async () => {
  await withSection();
  const image = (area) => ({ name: `${area}.zarr`, path: `/r/${area}.zarr`, area });
  mockRuns.mockResolvedValue({ runs: [{ id: "r", dir: "/r", images: [image("Slide 1"), image("Slide 2")] }] });
  mockStatus.mockResolvedValue({ status: "running" });
  fireEvent.click(screen.getByText("Scan 1 slide"));
  await screen.findByText("Pause");
  mockStatus.mockResolvedValue({ status: "idle", error: "Move stage: no answer" });
  await screen.findByText("The scan ended early", {}, { timeout: 5000 });
  screen.getByText("Move stage: no answer");
  await screen.findByRole("button", { name: "Slide 1" });
  screen.getByRole("button", { name: "Slide 2" });
}, 15000);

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

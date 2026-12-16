import { configureStore } from "@reduxjs/toolkit";
import liveViewReducer, * as liveViewSlice from "../state/slices/LiveViewSlice.js";
import liveStreamReducer from "../state/slices/LiveStreamSlice.js";
import apiGetActiveStreams from "../backendapi/apiLiveViewControllerGetActiveStreams";
import apiStartLiveView from "../backendapi/apiLiveViewControllerStartLiveView";
import apiStopLiveView from "../backendapi/apiLiveViewControllerStopLiveView";
import apiGetDetectorNames from "../backendapi/apiSettingsControllerGetDetectorNames";
import {
  isSelectedDetectorFrame,
  stopLiveStreams,
  switchLiveDetector,
  syncLiveDetector,
} from "./liveDetector";

jest.mock("../backendapi/apiLiveViewControllerGetActiveStreams", () => jest.fn());
jest.mock("../backendapi/apiLiveViewControllerStartLiveView", () => jest.fn());
jest.mock("../backendapi/apiLiveViewControllerStopLiveView", () => jest.fn());
jest.mock("../backendapi/apiSettingsControllerGetDetectorNames", () => jest.fn());

// A backend that answers after a tick, so that switches can overlap.
let streaming;
const tick = () => new Promise((r) => setTimeout(r, 0));
beforeEach(() => {
  streaming = new Set(["Widefield"]);
  apiGetActiveStreams.mockImplementation(async () => {
    await tick();
    return { active_streams: [...streaming].map((detector) => ({ detector })) };
  });
  apiStopLiveView.mockImplementation(async (name) => {
    await tick();
    streaming.delete(name);
    return { status: "success" };
  });
  apiStartLiveView.mockImplementation(async (name, protocol) => {
    await tick();
    if (streaming.has(name)) return { status: "already_running" };
    streaming.add(name);
    return { status: "success", params: { protocol } };
  });
});

const makeStore = () => {
  const store = configureStore({
    reducer: { liveViewState: liveViewReducer, liveStreamState: liveStreamReducer },
  });
  store.dispatch(liveViewSlice.setDetectors(["Widefield", "Observation", "Third"]));
  store.dispatch(liveViewSlice.setIsStreamRunning(true));
  return store;
};

test("only the selected camera's frames reach the live view", () => {
  const store = makeStore();
  store.dispatch(liveViewSlice.setActiveTab(1));
  const state = store.getState();
  expect(isSelectedDetectorFrame(state, { detector_name: "Observation" })).toBe(true);
  expect(isSelectedDetectorFrame(state, { detector_name: "Widefield" })).toBe(false);
  expect(isSelectedDetectorFrame(state, {})).toBe(true); // unnamed frame
  store.dispatch(liveViewSlice.setDetectors([])); // camera list not loaded yet
  expect(isSelectedDetectorFrame(store.getState(), { detector_name: "Widefield" })).toBe(true);
});

test("quick clicks leave exactly the last chosen camera streaming", async () => {
  const store = makeStore();
  const { dispatch, getState } = store;
  const first = switchLiveDetector(dispatch, getState, "Observation");
  await tick(); // the first switch is under way when the next clicks come
  const others = [
    switchLiveDetector(dispatch, getState, "Third"),
    switchLiveDetector(dispatch, getState, "Observation"),
  ];
  await Promise.all([first, ...others]);

  expect([...streaming]).toEqual(["Observation"]);
  expect(getState().liveViewState.activeTab).toBe(1);
  expect(getState().liveViewState.isStreamRunning).toBe(true);
});

test("a switch while nothing streams only changes the selection", async () => {
  const store = makeStore();
  streaming.clear();
  store.dispatch(liveViewSlice.setIsStreamRunning(false));
  await switchLiveDetector(store.dispatch, store.getState, "Observation");
  expect(streaming.size).toBe(0);
  expect(apiStartLiveView).not.toHaveBeenCalled();
  expect(store.getState().liveViewState.activeTab).toBe(1);
});

test("stop right after a switch: no camera streams afterwards", async () => {
  const store = makeStore();
  const switching = switchLiveDetector(store.dispatch, store.getState, "Observation");
  const stopping = stopLiveStreams(store.dispatch);
  await Promise.all([switching, stopping]);
  expect(streaming.size).toBe(0);
  expect(store.getState().liveViewState.isStreamRunning).toBe(false);
});

test("a sync does not undo a switch the backend has not caught up with", async () => {
  const store = makeStore(); // Widefield streams and is selected
  apiGetDetectorNames.mockResolvedValue(["Widefield", "Observation", "Third"]);
  let answer;
  apiGetActiveStreams.mockImplementationOnce(
    () => new Promise((resolve) => (answer = resolve)),
  );
  const syncing = syncLiveDetector(store.dispatch, store.getState);
  while (!answer) await tick(); // the sync is asking the backend ...
  const switching = switchLiveDetector(store.dispatch, store.getState, "Observation");
  answer({ active_streams: [{ detector: "Widefield" }] }); // ... which still streams Widefield
  await Promise.all([syncing, switching]);

  expect(store.getState().liveViewState.activeTab).toBe(1);
  expect([...streaming]).toEqual(["Observation"]);
});

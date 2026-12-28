// "It should tell me somewhere: okay, now it starts", and at the end "your imaging is finished, do
// you want to see your result?" (user feedback 2026-12-22). In every app, and only what is true.
import React from "react";
import { act, render } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";

import RunNotifier from "./RunNotifier";
import experimentStateReducer, { setWorkflow } from "../state/slices/ExperimentStateSlice";
import experimentStatusReducer from "../state/slices/ExperimentStatusSlice";
import languageReducer from "../state/slices/LanguageSlice";
import notificationReducer from "../state/slices/NotificationSlice";

const mockStatus = jest.fn();
const mockRuns = jest.fn();
jest.mock("../backendapi/apiExperimentControllerGetExperimentStatus.js", () => () => mockStatus());
jest.mock("../backendapi/apiExperimentControllerGetExperimentRuns", () => () => mockRuns());

const zarr = { name: "x_Slide-2.ome.zarr", path: "/ExperimentController/r1/x_Slide-2.ome.zarr", area: "Slide-2" };
let store;
const status = (state, more = {}) => mockStatus.mockResolvedValue({ status: state, writer: null, error: null, ...more });
const toasts = () => store.getState().notification.notifications.map((n) => n.message);
const wait = async (ms) => {
  for (let i = 0; i < ms; i += 1000) {
    await act(async () => { jest.advanceTimersByTime(1000); }); // eslint-disable-line no-loop-func
  }
};
const open = async (props) => {
  store = configureStore({
    reducer: {
      experimentStatusState: experimentStatusReducer,
      experimentWorkflowState: experimentStateReducer,
      languageState: languageReducer,
      notification: notificationReducer,
    },
  });
  render(<Provider store={store}><RunNotifier {...props} /></Provider>);
  await wait(1000);
};
// a run started from another screen: its steps arrive over the websocket
const steps = (stepId) => act(() => { store.dispatch(setWorkflow({ stepId, stepName: "Move", totalSteps: 9 })); });

beforeEach(() => {
  jest.useFakeTimers();
  mockRuns.mockResolvedValue({ runs: [{ id: "r1", dir: "/ExperimentController/r1", running: false, images: [zarr] }] });
  status("idle");
});
afterEach(() => jest.useRealTimers());

const run = async () => {
  await open();
  steps(1);
  status("running");
  await wait(3000);
};

test("says that it started and offers the image at the end", async () => {
  await run();
  expect(toasts()).toEqual(["Imaging started."]);
  status("idle");
  await wait(3000);
  expect(toasts()).toEqual(["Imaging started.", "Your imaging is finished. Do you want to see the result?"]);
  expect(store.getState().notification.notifications[1]).toMatchObject({
    image: { url: zarr.path, fileName: "Slide-2" }, persist: true, type: "success",
  });
});

test("asks nothing while nothing runs", async () => {
  await open();
  await wait(30000);
  expect(mockStatus).toHaveBeenCalledTimes(1);
  expect(toasts()).toEqual([]);
});

test("a stitched image still being written is offered when it is there", async () => {
  await run();
  status("idle", { writer: { stitchedPending: 1 } });
  await wait(3000);
  expect(toasts()[1]).toMatch(/still being written/);
  await wait(9000);
  expect(toasts()).toHaveLength(2);
  status("idle", { writer: { stitchedPending: 0 } });
  await wait(3000);
  expect(toasts()[2]).toBe("Your imaging is finished. Do you want to see the result?");
});

test("without an image it offers the files", async () => {
  mockRuns.mockResolvedValue({ runs: [{ id: "r1", dir: "/ExperimentController/r1", running: false, images: [] }] });
  await run();
  status("idle");
  await wait(3000);
  expect(store.getState().notification.notifications[1]).toMatchObject({
    message: "Your imaging is finished.", folder: "/ExperimentController/r1",
  });
});

test("a stopped run is not called finished", async () => {
  await run();
  status("stopping");
  await wait(3000);
  status("idle");
  await wait(6000);
  expect(toasts()).toEqual(["Imaging started."]);
});

test("a run that failed says why", async () => {
  await run();
  status("stopping", { error: "Move stage: no answer" });
  await wait(3000);
  status("idle", { error: "Move stage: no answer" });
  await wait(3000);
  expect(toasts()).toEqual(["Imaging started.", "Imaging ended early. Move stage: no answer"]);
  expect(store.getState().notification.notifications[1]).toMatchObject({ type: "error", persist: true });
});

test("opened in the middle of a run it only reports the end", async () => {
  status("running");
  await open();
  await wait(6000);
  expect(toasts()).toEqual([]);
  status("idle");
  await wait(3000);
  expect(toasts()).toEqual(["Your imaging is finished. Do you want to see the result?"]);
});

test("a pause is neither a start nor an end", async () => {
  await run();
  status("paused");
  await wait(3000);
  status("running");
  await wait(3000);
  expect(toasts()).toEqual(["Imaging started."]);
});

test("quiet where the open app shows the run itself", async () => {
  status("running");
  await open({ quiet: true });
  status("idle", { writer: { stitchedPending: 1 } });
  await wait(3000);
  status("idle");
  await wait(3000);
  expect(toasts()).toEqual([]);
});

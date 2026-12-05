import React from "react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import liveViewReducer, * as liveViewSlice from "../state/slices/LiveViewSlice.js";
import liveStreamReducer from "../state/slices/LiveStreamSlice.js";
import apiGetDetectorNames from "../backendapi/apiSettingsControllerGetDetectorNames";
import apiGetActiveStreams from "../backendapi/apiLiveViewControllerGetActiveStreams";
import apiStartLiveView from "../backendapi/apiLiveViewControllerStartLiveView";
import apiStopLiveView from "../backendapi/apiLiveViewControllerStopLiveView";
import DetectorStreamToggle from "./DetectorStreamToggle";

jest.mock("../backendapi/apiSettingsControllerGetDetectorNames", () => jest.fn());
jest.mock("../backendapi/apiLiveViewControllerGetActiveStreams", () => jest.fn());
jest.mock("../backendapi/apiLiveViewControllerStartLiveView", () => jest.fn());
jest.mock("../backendapi/apiLiveViewControllerStopLiveView", () => jest.fn());

let streaming;
beforeEach(() => {
  streaming = new Set(["ObservationCamera"]);
  apiGetDetectorNames.mockResolvedValue(["WidefieldCamera", "ObservationCamera"]);
  apiGetActiveStreams.mockImplementation(async () => ({
    active_streams: [...streaming].map((detector) => ({ detector })),
  }));
  apiStopLiveView.mockImplementation(async (name) => {
    streaming.delete(name);
    return { status: "success" };
  });
  apiStartLiveView.mockImplementation(async (name) => {
    streaming.add(name);
    return { status: "success", params: {} };
  });
});

const showToggle = () => {
  const store = configureStore({
    reducer: { liveViewState: liveViewReducer, liveStreamState: liveStreamReducer },
  });
  render(
    <Provider store={store}>
      <DetectorStreamToggle label="Camera:" />
    </Provider>,
  );
  return store;
};

test("loads the cameras, follows the streaming one, and switches the stream", async () => {
  const store = showToggle();
  // On its own it loads the camera list and selects what the backend streams.
  await waitFor(() => expect(store.getState().liveViewState.activeTab).toBe(1));
  expect(screen.getByText("Camera:")).toBeTruthy();

  fireEvent.click(screen.getByText("WidefieldCamera"));
  await waitFor(() => expect([...streaming]).toEqual(["WidefieldCamera"]));
  expect(store.getState().liveViewState.activeTab).toBe(0);
  expect(store.getState().liveViewState.isStreamRunning).toBe(true);
});

test("hidden with one camera", async () => {
  apiGetDetectorNames.mockResolvedValue(["WidefieldCamera"]);
  const store = showToggle();
  await waitFor(() =>
    expect(store.getState().liveViewState.detectors).toEqual(["WidefieldCamera"]),
  );
  expect(screen.queryByText("WidefieldCamera")).toBeNull();
  expect(liveViewSlice.getLiveViewState(store.getState()).activeTab).toBe(0);
});

import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import "@testing-library/jest-dom";
import connection from "../state/slices/ConnectionSettingsSlice";
import detector, { normalizeParameters } from "../state/slices/DetectorParametersSlice";
import liveStream, * as stream from "../state/slices/LiveStreamSlice";
import liveView, { setDetectors } from "../state/slices/LiveViewSlice";
import uiPreferences, { getUIPreferences } from "../state/slices/UIPreferencesSlice";
import setDetectorStreamParameters from "../backendapi/apiLiveViewControllerSetDetectorStreamParameters";
import setDetectorROI from "../backendapi/apiSettingsControllerSetDetectorROI";
import LiveViewQuickBar from "./LiveViewQuickBar";

jest.mock("../backendapi/apiLiveViewControllerSetDetectorStreamParameters", () => jest.fn());
jest.mock("../backendapi/apiSettingsControllerSetDetectorROI", () => jest.fn());
jest.mock("./DetectorParameters", () => () => null);
jest.mock("./IlluminationController", () => () => null);
jest.mock("./StreamSettings", () => () => "stream settings shown");

const VIEW = { x: 0, y: 0, width: 3000, height: 3000, sensorWidth: 3000, sensorHeight: 3000, subsampling: 4 };

const open = (preloadedState) => {
  setDetectorStreamParameters.mockResolvedValue({});
  setDetectorROI.mockResolvedValue({});
  const store = configureStore({
    reducer: {
      connectionSettingsState: connection, detectorParametersState: detector,
      liveStreamState: liveStream, liveViewState: liveView, uiPreferencesState: uiPreferences,
    },
    preloadedState,
  });
  store.dispatch(setDetectors(["cam"]));
  store.dispatch(stream.setFrameView({ view: VIEW, detector: "cam" }));
  render(<Provider store={store}><LiveViewQuickBar /></Provider>);
  return store;
};

test("the user chooses what is in the bar", async () => {
  const store = open();
  expect(screen.getByRole("button", { name: "Auto" })).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Choose the controls" }));
  fireEvent.click(screen.getByText("Set black and white once from the image"));
  expect(getUIPreferences(store.getState()).liveQuickItems).not.toContain("auto");
  await waitFor(() => expect(screen.queryByText("Auto", { selector: "button" })).toBeNull());
});

test("a browser that stored its preferences before the bar existed gets the usual one", () => {
  open({ uiPreferencesState: { uiScale: 1.1 } });
  expect(screen.getByRole("button", { name: "Auto" })).toBeInTheDocument();
});

test("a detail window is cut from the middle of the field", async () => {
  open();
  fireEvent.click(screen.getByRole("button", { name: "Detail window" }));
  fireEvent.click(screen.getByText("512 × 512 px, full resolution"));
  await waitFor(() => expect(setDetectorStreamParameters).toHaveBeenCalledWith(
    "cam", expect.objectContaining({ crop_size: 512 }),
  ));
});

test("the detail window goes up to the sensor's size, and the stream settings open on the image", () => {
  open();
  fireEvent.click(screen.getByRole("button", { name: "Detail window" }));
  expect(screen.getByText("2048 × 2048 px")).toBeInTheDocument(); // sent with fewer pixels
  expect(screen.queryByText(/^4096/)).toBeNull(); // the sensor has 3000
  fireEvent.keyDown(screen.getByRole("menu"), { key: "Escape" });
  fireEvent.click(screen.getByRole("button", { name: "Stream settings" }));
  expect(screen.getByText("stream settings shown")).toBeInTheDocument();
});

test("a camera that reads out only a part of its sensor says so, and goes back with one click", async () => {
  const store = open();
  expect(screen.queryByText(/^Camera:/)).toBeNull();
  store.dispatch(normalizeParameters({ region: { frameStart: [0, 0], shape: [512, 512], fullShape: [3000, 3000] } }));
  expect(await screen.findByText("Camera: 512 × 512 px")).toBeInTheDocument();
  fireEvent.click(screen.getByTestId("CancelIcon"));
  await waitFor(() => expect(setDetectorROI).toHaveBeenCalledWith(null));
});

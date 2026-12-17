// The WellPlate app's "Slides from above": calibrate with the stage, take the tray picture,
// put it on the plate map.
import React from "react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";

import overviewReducer, { getOverviewRegistrationState } from "../state/slices/OverviewRegistrationSlice";

const mockScanner = {
  apiSlideScannerGetInfo: jest.fn(), apiSlideScannerCaptureTray: jest.fn(),
  apiSlideScannerCalibrateWithStage: jest.fn(), apiSlideScannerCalibrationState: jest.fn(),
  apiSlideScannerStopCalibration: jest.fn(),
};
const mockOverlay = jest.fn();
jest.mock("../backendapi/apiSlideScannerController", () => mockScanner);
jest.mock("../backendapi/apiGetOverviewOverlayData.js", () => ({ __esModule: true, default: () => mockOverlay() }));

const TrayOverviewPanel = require("../axon/TrayOverviewPanel").default;
const camera = (more) => ({ overviewCamera: { name: "ObservationCamera", calibrated: true, anchored: true, ...more } });
const open = () => {
  const store = configureStore({ reducer: { overviewRegistrationState: overviewReducer } });
  render(<Provider store={store}><TrayOverviewPanel /></Provider>);
  return store;
};

beforeEach(() => {
  window.localStorage.clear();
  mockScanner.apiSlideScannerGetInfo.mockResolvedValue(camera());
  mockScanner.apiSlideScannerCalibrationState.mockResolvedValue({ running: false });
});

test("Take overview puts the slides on the plate map", async () => {
  mockScanner.apiSlideScannerCaptureTray.mockResolvedValue({ shots: 6, seconds: 14.2, shown: 0.93 });
  mockOverlay.mockResolvedValue({ slides: { 1: { slotId: "1", source: "tray overview", updatedAt: "2026-12-17T10:00:00" } } });
  const store = open();
  fireEvent.click(await screen.findByText("Take overview"));
  await screen.findByText(/Taken from 6 stage positions in 14 s\. 7 % of the slides/);
  expect(mockScanner.apiSlideScannerCaptureTray).toHaveBeenCalledWith([1, 2, 3, 4]);
  const state = getOverviewRegistrationState(store.getState());
  expect(state.overlayEnabled).toBe(true);
  expect(state.overlayData.slides[1].source).toBe("tray overview");
  screen.getByText(/Last taken 2026-12-17 10:00:00/);
});

test("without a calibration it offers one and follows it", async () => {
  jest.useFakeTimers();
  mockScanner.apiSlideScannerGetInfo.mockResolvedValue(camera({ calibrated: false }));
  mockScanner.apiSlideScannerCalibrateWithStage.mockResolvedValue({ running: true, step: "frames", done: 0, total: 30 });
  open();
  fireEvent.click(await screen.findByText("Calibrate with the stage"));
  expect(screen.getByText("Take overview").closest("button").disabled).toBe(true);
  await screen.findByText("Stop calibration");
  mockScanner.apiSlideScannerGetInfo.mockResolvedValue(camera({ anchored: false }));
  mockScanner.apiSlideScannerCalibrationState.mockResolvedValue({ running: false, step: "done", result: { rmsUm: 54.6 } });
  await act(async () => { jest.advanceTimersByTime(1100); });
  await screen.findByText("Calibrated: 55 µm rms over the picture.");
  await waitFor(() => expect(screen.getByText("Take overview").closest("button").disabled).toBe(false));
  screen.getByText(/its place on the map is not/);
  jest.useRealTimers();
});

test("a setup without an overview camera shows nothing", async () => {
  mockScanner.apiSlideScannerGetInfo.mockResolvedValue({ overviewCamera: { name: null, calibrated: false } });
  open();
  await waitFor(() => expect(mockScanner.apiSlideScannerGetInfo).toHaveBeenCalled());
  expect(screen.queryByText("Slides from above")).toBeNull();
});

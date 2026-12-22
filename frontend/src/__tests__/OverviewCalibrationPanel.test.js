// The WellPlate app's Overview tab: calibrate the overview camera with the stage, and say what
// keeps an overview from being taken. The plate map's "New overview" takes the picture.
import React from "react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";

import overviewReducer, { getOverviewRegistrationState } from "../state/slices/OverviewRegistrationSlice";
import notificationReducer from "../state/slices/NotificationSlice";

const mockScanner = {
  apiSlideScannerGetInfo: jest.fn(), apiSlideScannerCaptureTray: jest.fn(),
  apiSlideScannerCalibrateWithStage: jest.fn(), apiSlideScannerCalibrationState: jest.fn(),
  apiSlideScannerStopCalibration: jest.fn(), apiSlideScannerAlignOverview: jest.fn(),
};
const mockOverlay = jest.fn();
jest.mock("../backendapi/apiSlideScannerController", () => mockScanner);
jest.mock("../backendapi/apiGetOverviewOverlayData.js", () => ({ __esModule: true, default: () => mockOverlay() }));

const OverviewCalibrationPanel = require("../axon/OverviewCalibrationPanel").default;
const TrayOverviewButton = require("../axon/TrayOverviewButton").default;
const camera = (more) => ({ overviewCamera: { name: "ObservationCamera", calibrated: true, anchored: true, problems: [], ...more } });
const open = (ui) => {
  const store = configureStore({
    reducer: { overviewRegistrationState: overviewReducer, notification: notificationReducer },
  });
  render(<Provider store={store}>{ui}</Provider>);
  return store;
};

beforeEach(() => {
  window.localStorage.clear();
  mockScanner.apiSlideScannerGetInfo.mockResolvedValue(camera());
  mockScanner.apiSlideScannerCalibrationState.mockResolvedValue({ running: false });
});

test("New overview on the plate map puts slides 1-4 on it", async () => {
  mockScanner.apiSlideScannerCaptureTray.mockResolvedValue({ shots: 6, seconds: 14.2, shown: 0.93 });
  mockOverlay.mockResolvedValue({ slides: { 1: { slotId: "1", source: "tray overview", updatedAt: "2026-12-17T10:00:00" } } });
  const store = open(<TrayOverviewButton />);
  fireEvent.click(await screen.findByText("New overview"));
  await waitFor(() => expect(store.getState().notification.notifications.length).toBe(1));
  expect(mockScanner.apiSlideScannerCaptureTray).toHaveBeenCalledWith([1, 2, 3, 4]);
  const note = store.getState().notification.notifications[0];
  expect(note.type).toBe("warning");
  expect(note.message).toMatch(/Overview taken from 6 stage positions in 14 s\. 7 % of the slides/);
  const state = getOverviewRegistrationState(store.getState());
  expect(state.overlayEnabled).toBe(true);
  expect(state.overlayData.slides[1].source).toBe("tray overview");
});

test("New overview says why the microscope refused", async () => {
  mockScanner.apiSlideScannerCaptureTray.mockRejectedValue({ response: { data: { detail: "Move Z to 0 µm first." } } });
  const store = open(<TrayOverviewButton />);
  fireEvent.click(await screen.findByText("New overview"));
  await waitFor(() => expect(store.getState().notification.notifications.length).toBe(1));
  expect(store.getState().notification.notifications[0]).toMatchObject({ type: "error", message: "Move Z to 0 µm first." });
});

test("New overview waits for a calibration", async () => {
  mockScanner.apiSlideScannerGetInfo.mockResolvedValue(camera({ calibrated: false }));
  open(<TrayOverviewButton />);
  expect((await screen.findByText("New overview")).closest("button").disabled).toBe(true);
});

test("the Overview tab calibrates and follows the run", async () => {
  jest.useFakeTimers();
  mockScanner.apiSlideScannerGetInfo.mockResolvedValue(camera({ calibrated: false }));
  mockScanner.apiSlideScannerCalibrateWithStage.mockResolvedValue({ running: true, step: "frames", done: 0, total: 30 });
  open(<OverviewCalibrationPanel />);
  fireEvent.click(await screen.findByText("Calibrate with the stage"));
  await screen.findByText("Stop calibration");
  mockScanner.apiSlideScannerGetInfo.mockResolvedValue(
    camera({ anchored: false, source: "stage motion", timestamp: "2026-12-17T22:43:18", rmsUm: 60.2, size: [1280, 800], z: 0 }),
  );
  mockScanner.apiSlideScannerCalibrationState.mockResolvedValue({ running: false, step: "done", result: { rmsUm: 54.6 } });
  await act(async () => { jest.advanceTimersByTime(1100); });
  await screen.findByText(/Calibrated: 55 µm rms over the picture/);
  await screen.findByText("Calibrated 2026-12-17 22:43:18 with the stage: 60 µm rms, 1280 x 800 px, at Z 0 µm.");
  screen.getByText("Calibrate again");
  screen.getByText(/its place on the map is not/);
  jest.useRealTimers();
});

test("the Overview tab names what keeps an overview from being taken", async () => {
  mockScanner.apiSlideScannerGetInfo.mockResolvedValue(
    camera({ problems: ["The overview camera sends 640 x 480 px, its calibration was taken at 1280 x 800 px."] }),
  );
  open(<OverviewCalibrationPanel />);
  await screen.findByText(/sends 640 x 480 px/);
});

test("a setup without an overview camera shows neither", async () => {
  mockScanner.apiSlideScannerGetInfo.mockResolvedValue({ overviewCamera: { name: null, calibrated: false } });
  open(<><OverviewCalibrationPanel /><TrayOverviewButton /></>);
  await waitFor(() => expect(mockScanner.apiSlideScannerGetInfo).toHaveBeenCalledTimes(2));
  expect(screen.queryByText("Overview camera")).toBeNull();
  expect(screen.queryByText("New overview")).toBeNull();
});

test("New overview takes only the slides chosen, and remembers them", async () => {
  mockScanner.apiSlideScannerCaptureTray.mockResolvedValue({ shots: 3, seconds: 7, shown: 1 });
  mockOverlay.mockResolvedValue({ slides: {} });
  const store = open(<TrayOverviewButton />);
  fireEvent.click(await screen.findByLabelText("Choose the slides"));
  fireEvent.click(screen.getByText("Slide 3"));
  fireEvent.click(screen.getByText("Slide 4"));
  fireEvent.keyDown(screen.getByRole("menu"), { key: "Escape" });
  fireEvent.click(await screen.findByText("New overview: slides 1, 2"));
  await waitFor(() => expect(store.getState().notification.notifications.length).toBe(1));
  expect(mockScanner.apiSlideScannerCaptureTray).toHaveBeenCalledWith([1, 2]);
  expect(store.getState().notification.notifications[0].message).toBe(
    "Overview of slides 1, 2 taken from 3 stage positions in 7 s.",
  );
  expect(JSON.parse(window.localStorage.getItem("wp2-overviewSlides"))).toEqual([1, 2]);
});

test("the last slide chosen stays chosen", async () => {
  open(<TrayOverviewButton />);
  fireEvent.click(await screen.findByLabelText("Choose the slides"));
  [1, 2, 3, 4].forEach((n) => fireEvent.click(screen.getByText(`Slide ${n}`)));
  await screen.findByText("New overview: slide 4");
});

test("Line up moves the overview onto the microscope's pictures", async () => {
  mockScanner.apiSlideScannerAlignOverview.mockResolvedValue({ shiftX: 2254, shiftY: 2333, score: 0.98, reference: "last scan" });
  mockOverlay.mockResolvedValue({ slides: { 1: { slotId: "1" } } });
  const store = open(<OverviewCalibrationPanel />);
  fireEvent.click(await screen.findByText("Line up with the microscope"));
  await screen.findByText(
    "The overview was 3.2 mm off the microscope's last scan and now lies on it (moved X +2.25 mm, Y +2.33 mm). New overviews are placed the same way.",
  );
  expect(getOverviewRegistrationState(store.getState()).overlayEnabled).toBe(true);
});

test("Line up says why it did not move the overview", async () => {
  mockScanner.apiSlideScannerAlignOverview.mockRejectedValue({
    response: { data: { detail: "There is no picture from the microscope yet: prescan or scan a part of a slide." } },
  });
  open(<OverviewCalibrationPanel />);
  fireEvent.click(await screen.findByText("Line up with the microscope"));
  await screen.findByText(/no picture from the microscope yet/);
});

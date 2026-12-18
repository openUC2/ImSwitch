import React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import "@testing-library/jest-dom";
import connection from "../../state/slices/ConnectionSettingsSlice";
import detector from "../../state/slices/DetectorParametersSlice";
import laser, { setLaserState } from "../../state/slices/LaserSlice";
import liveStream from "../../state/slices/LiveStreamSlice";
import parameterRange, { setIlluSources } from "../../state/slices/ParameterRangeSlice";
import { OPEN_FILE_MANAGER_EVENT } from "../../utils/openInFileManager";
import * as api from "../../backendapi/apiSTORMReconController";
import { regionValue } from "./CameraRegion";
import { loadItems } from "./SystemLoad";
import STORMController from "./STORMController";

jest.mock("react-chartjs-2", () => ({ Line: () => null }));
jest.mock("../../utils/chartSetup", () => ({}));
jest.mock("../../axon/LiveViewControlWrapper", () => () => <div>live picture</div>);
jest.mock("../DetectorParameters", () => () => null);
jest.mock("../FocusSlider", () => () => null);
jest.mock("../IlluminationController", () => () => null);
jest.mock("../touch/TouchStagePanel", () => () => null);
jest.mock("./WebSMLMPanel", () => ({ optics }) => <div data-testid="websmlm">{`offset ${optics.offset}`}</div>);
jest.mock("../../backendapi/apiLiveViewControllerSetDetectorStreamParameters", () => jest.fn());
jest.mock("../../backendapi/apiSTORMReconController");

const REGION = { frameStart: [1240, 1240], shape: [512, 512], fullShape: [3000, 3000] };
const IDLE = { isReconstructing: false, recording: null, analysis: null, webSMLM: {} };
const PARAMETERS = { fit: "mle", remove_static: false, threshold: 5, psf_sigma_px: 1.3 };
const RUN = {
  name: "20261217_storm", folder: "/STORMController/20261217_storm", stack: "20261217_storm.ome.tiff",
  table: "/STORMController/20261217_storm/20261217_storm_locs.csv", frames: 10000,
  localizations: 52000, quality: null, picture: null,
};

const open = async (status = IDLE) => {
  window.localStorage.clear();
  jest.clearAllMocks();
  api.apiSTORMGetStatus.mockResolvedValue(status);
  api.apiSTORMGetParameters.mockResolvedValue({
    parameters: PARAMETERS, schema: { properties: {} }, pixelSizeNm: 280,
    exposureMs: 100, croppable: true, region: REGION,
  });
  api.apiSTORMStart.mockResolvedValue({});
  api.apiSTORMSetRegion.mockResolvedValue({});
  api.apiSTORMReanalyse.mockResolvedValue({});
  api.apiSTORMRestoreRegion.mockResolvedValue({});
  api.apiSTORMListRuns.mockResolvedValue([RUN]);
  api.apiSTORMImageUrl.mockReturnValue("about:blank");
  const store = configureStore({ reducer: {
    connectionSettingsState: connection, detectorParametersState: detector, laserState: laser,
    liveStreamState: liveStream, parameterRangeState: parameterRange,
  } });
  store.dispatch(setIlluSources(["640", "405"]));
  store.dispatch(setLaserState({ laserName: "640", power: 120, enabled: true }));
  const view = render(<Provider store={store}><STORMController /></Provider>);
  await screen.findByText(/^Reads /);
  return { ...view, store };
};
const click = async (name) => fireEvent.click(await screen.findByRole("button", { name }));
const acquisition = () => api.apiSTORMStart.mock.calls[0][0].acquisition_parameters;

test("the camera region is read from the camera, changed around its middle and given back", async () => {
  const { unmount } = await open();
  expect(screen.getByRole("button", { name: "512²" })).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByText(/^Reads 512 × 512 of 3000 × 3000 px/)).toBeInTheDocument();
  expect(screen.getByRole("img", { name: "Camera region on the sensor" })).toBeInTheDocument();
  await click("256²");
  expect(api.apiSTORMSetRegion).toHaveBeenLastCalledWith(256, 256, 1368, 1368);
  expect(api.apiSTORMRestoreRegion).not.toHaveBeenCalled();
  unmount();
  expect(api.apiSTORMRestoreRegion).toHaveBeenCalledTimes(1);
  expect(regionValue({ ...REGION, shape: [3000, 3000] })).toBe("full");
  expect(regionValue({ ...REGION, shape: [600, 512] })).toBeNull();
});

test("a run switches the lights off at the end and leaves the focus alone, unless told otherwise", async () => {
  await open();
  await click("Record and localize");
  await waitFor(() => expect(api.apiSTORMStart).toHaveBeenCalled());
  expect(acquisition()).toMatchObject({ lights_off_after: true, focus: null, process_locally: true });
});

test("nobody localizes: only records, always saves, shows the live view", async () => {
  await open();
  await click("Nobody");
  expect(screen.queryByRole("button", { name: "Reconstruction" })).toBeNull();
  expect(screen.queryByLabelText("Save")).toBeNull();
  await click("Record");
  await waitFor(() => expect(api.apiSTORMStart).toHaveBeenCalled());
  expect(api.apiSTORMStart.mock.calls[0][0].save_enabled).toBe(true);
  expect(acquisition().process_locally).toBe(false);
  expect(screen.getByText("live picture")).toBeInTheDocument();
});

test("webSMLM alone: ImSwitch only records, webSMLM has its own tab", async () => {
  await open();
  expect(screen.queryByTestId("websmlm")).toBeNull();
  await click("Both");
  expect(screen.getByTestId("websmlm")).not.toBeVisible();
  expect(screen.getByRole("button", { name: "Reconstruction" })).toBeInTheDocument();
  fireEvent.click(screen.getAllByRole("button", { name: "webSMLM" })[0]);
  fireEvent.click(screen.getAllByRole("button", { name: "webSMLM" })[1]);
  expect(screen.getByTestId("websmlm")).toBeVisible();
  expect(screen.queryByRole("button", { name: "Reconstruction" })).toBeNull();
  await click("Record");
  await waitFor(() => expect(api.apiSTORMStart).toHaveBeenCalled());
  expect(acquisition().process_locally).toBe(false);
});

test("a page opened during a webSMLM run shows it with the camera offset", async () => {
  await open({ ...IDLE, isReconstructing: true, offsetAdu: 51 });
  await waitFor(() => expect(screen.getByTestId("websmlm")).toHaveTextContent("offset 51"));
});

test("the run folder opens in the File Manager", async () => {
  const opened = jest.fn();
  window.addEventListener(OPEN_FILE_MANAGER_EVENT, opened);
  await open({ ...IDLE, data_directory: "/data/STORMController/a", data_folder: "/STORMController/a" });
  await click("Show in File Manager");
  expect(opened.mock.calls[0][0].detail.path).toBe("/STORMController/a");
});

test("frames to test with: only the ticked lights, then a setting is tried on the same frames", async () => {
  await open();
  const answer = (parameters) => ({
    parameters, frames: 5, frame: 0, perFrame: 12, photons: 900, precisionNm: 14, sigmaPx: 1.3,
    offsetAdu: 100, brightest: 4000, notes: ["Only a few blinks."], picture: "data:,",
    histograms: { photons: null, precisionNm: null, sigmaPx: null },
  });
  api.apiSTORMSnapTest.mockResolvedValue(answer({ ...PARAMETERS, threshold: 7 }));
  api.apiSTORMFitTest.mockImplementation(async (p) => answer(p));
  api.apiSTORMSetParameters.mockImplementation(async (parameters) => ({ parameters }));
  await click("Set up with test frames");
  await click("Take test frames");
  expect(api.apiSTORMSnapTest).toHaveBeenCalledWith({ lights: { 640: 120 }, frames: 5, exposure_time: null });
  expect(await screen.findByText("Threshold (× noise): 7")).toBeInTheDocument();
  expect(screen.getByText("Only a few blinks.")).toBeInTheDocument();
  fireEvent.change(screen.getByRole("slider", { name: "Threshold (× noise)" }), { target: { value: 9 } });
  await waitFor(() => expect(api.apiSTORMFitTest).toHaveBeenLastCalledWith({ ...PARAMETERS, threshold: 9 }, 0));
  const use = screen.getByRole("button", { name: "Use these settings" });
  await waitFor(() => expect(use).toBeEnabled());
  fireEvent.click(use);
  expect(api.apiSTORMSetParameters).toHaveBeenCalledWith({ ...PARAMETERS, threshold: 9 });
});

test("a recording is localized again in webSMLM", async () => {
  await open();
  await click("Recordings");
  expect(await screen.findByText("20261217_storm")).toBeInTheDocument();
  await click("Localize again");
  fireEvent.click(screen.getByText("webSMLM, in this browser"));
  await waitFor(() => expect(api.apiSTORMReanalyse).toHaveBeenCalledWith({
    path: RUN.folder, process_locally: false, websmlm: true,
  }));
  expect(screen.getByTestId("websmlm")).toBeInTheDocument();
});

test("the load says how long the disk lasts", () => {
  const system = { cpuPercent: 97, memoryPercent: 40, memoryFreeMB: 4096, temperatureC: null, diskFreeGB: 12 };
  const items = loadItems(system, 20e6); // 20 MB/s: 12 GB last 10 min
  expect(items.map(([label, , tooMuch]) => [label, tooMuch])).toEqual([
    ["CPU 97 %", true], ["Memory 40 %", false], ["Disk 12 GB free, full in 10 min", true],
  ]);
  expect(loadItems(null)).toEqual([]);
});

test("asks for a USB 3 drive when the recordings go to the SD card or USB 2", () => {
  const base = { cpuPercent: 10, memoryPercent: 40, memoryFreeMB: 4096, diskFreeGB: 100 };
  const warning = (diskKind) => loadItems({ ...base, diskKind }).find(([label]) => label.startsWith("Recording to"));
  expect(warning("sdcard")).toEqual(["Recording to the SD card", expect.stringContaining("USB 3"), true]);
  expect(warning("usb2")[0]).toBe("Recording to USB 2");
  expect(warning("usb3")).toBeUndefined();
  expect(warning(null)).toBeUndefined();
});

test("says when a run would stay dark", async () => {
  const { store } = await open();
  expect(screen.queryByText("No light is on.")).not.toBeInTheDocument();
  act(() => { store.dispatch(setLaserState({ laserName: "640", enabled: false })); });
  expect(screen.getByText("No light is on.")).toBeInTheDocument();
});

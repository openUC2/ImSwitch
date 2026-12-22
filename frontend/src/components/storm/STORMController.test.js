import React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import "@testing-library/jest-dom";
import connection from "../../state/slices/ConnectionSettingsSlice";
import detector from "../../state/slices/DetectorParametersSlice";
import liveStream, { setMaxVal } from "../../state/slices/LiveStreamSlice";
import { OPEN_FILE_MANAGER_EVENT } from "../../utils/openInFileManager";
import * as api from "../../backendapi/apiSTORMReconController";
import setStreamParameters from "../../backendapi/apiLiveViewControllerSetStreamParameters";
import getStreamParameters from "../../backendapi/apiLiveViewControllerGetStreamParameters";
import STORMController, { regionValue } from "./STORMController";

jest.mock("react-chartjs-2", () => ({ Line: () => null }));
jest.mock("../../utils/chartSetup", () => ({}));
jest.mock("../../axon/LiveViewControlWrapper", () => () => <div>live picture</div>);
jest.mock("../DetectorParameters", () => () => null);
jest.mock("../IlluminationController", () => () => null);
jest.mock("./WebSMLMPanel", () => ({ optics }) => <div data-testid="websmlm">{`offset ${optics.offset}`}</div>);
jest.mock("../../backendapi/apiSettingsControllerSetDetectorROI", () => jest.fn());
jest.mock("../../backendapi/apiLiveViewControllerSetStreamParameters", () => jest.fn());
jest.mock("../../backendapi/apiLiveViewControllerGetStreamParameters", () => jest.fn());
jest.mock("../../backendapi/apiSTORMReconController");

const REGION = { frameStart: [1240, 1240], shape: [512, 512], fullShape: [3000, 3000] };
const IDLE = { isReconstructing: false, recording: null, analysis: null, webSMLM: {} };

const open = async (status = IDLE) => {
  api.apiSTORMGetStatus.mockResolvedValue(status);
  api.apiSTORMGetParameters.mockResolvedValue({
    parameters: { fit: "mle", remove_static: false }, schema: { properties: {} }, pixelSizeNm: 280,
    exposureMs: 100, croppable: true, region: REGION,
  });
  api.apiSTORMStart.mockResolvedValue({});
  getStreamParameters.mockResolvedValue({});
  setStreamParameters.mockResolvedValue({});
  api.apiSTORMImageUrl.mockReturnValue("about:blank");
  const store = configureStore({ reducer: {
    connectionSettingsState: connection, detectorParametersState: detector, liveStreamState: liveStream,
  } });
  await act(async () => { render(<Provider store={store}><STORMController /></Provider>); });
  return store;
};
const click = (name) => act(async () => { fireEvent.click(screen.getByRole("button", { name })); });

test("the camera region is read from the camera and drawn in the live view", async () => {
  await open();
  expect(screen.getByRole("button", { name: "512²" })).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByText("Reads 512 × 512 of 3000 × 3000 px")).toBeInTheDocument();
  await click("Live view");
  expect(screen.getByRole("img", { name: "Active camera region" })).toBeInTheDocument();
  expect(regionValue({ ...REGION, shape: [3000, 3000] })).toBe("full");
  expect(regionValue({ ...REGION, shape: [600, 512] })).toBeNull();
});

test("webSMLM alone: ImSwitch only records, webSMLM has its own tab", async () => {
  await open();
  expect(screen.queryByTestId("websmlm")).toBeNull();
  await click("Both");
  expect(screen.getByTestId("websmlm")).not.toBeVisible();
  expect(screen.getByRole("button", { name: "Reconstruction" })).toBeInTheDocument();
  await act(async () => {
    fireEvent.click(screen.getAllByRole("button", { name: "webSMLM" })[0]);
  });
  expect(screen.getByTestId("websmlm")).toBeVisible();
  expect(screen.queryByRole("button", { name: "Reconstruction" })).toBeNull();
  await click("Record");
  expect(api.apiSTORMStart.mock.calls[0][0].acquisition_parameters.process_locally).toBe(false);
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

test("auto contrast is done by the server and resets the display range", async () => {
  const store = await open();
  store.dispatch(setMaxVal(3));
  await click("Live view");
  await act(async () => { fireEvent.click(screen.getByLabelText("Auto contrast")); });
  expect(setStreamParameters).toHaveBeenCalledWith("jpeg", { auto_contrast: true });
  expect(store.getState().liveStreamState.maxVal).toBe(255);
});

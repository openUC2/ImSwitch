import React from "react";
import { act, render, screen, fireEvent, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import FirmwareUpdatePrompt from "./FirmwareUpdatePrompt";
import firmwareUpdate from "../state/slices/FirmwareUpdateSlice";
import apiPrompt from "../backendapi/apiUC2ConfigControllerGetFirmwareUpdatePrompt";
import apiStatus from "../backendapi/apiUC2ConfigControllerGetFirmwareUpdateStatus";
import apiRestart from "../backendapi/apiUC2ConfigControllerRestartImSwitch";
import apiSerial from "../backendapi/apiUC2ConfigControllerSetSerialConfig";
import apiUpdate from "../backendapi/apiUC2ConfigControllerUpdateFirmwareToFit";

jest.mock("../backendapi/apiUC2ConfigControllerGetFirmwareUpdatePrompt");
jest.mock("../backendapi/apiUC2ConfigControllerGetFirmwareUpdateStatus");
jest.mock("../backendapi/apiUC2ConfigControllerRestartImSwitch");
jest.mock("../backendapi/apiUC2ConfigControllerSetSerialConfig");
jest.mock("../backendapi/apiUC2ConfigControllerUpdateFirmwareToFit");
jest.mock("./FirmwareUpdateDialog", () => ({ message, onClose }) => (
  <div>
    update dialog: {message}
    <button onClick={onClose}>close the update</button>
  </div>
));

const show = (result) => {
  apiPrompt.mockResolvedValue(result);
  const store = configureStore({
    reducer: {
      firmwareUpdate,
      connectionSettingsState: () => ({ ip: "h", apiPort: 1 }),
      canOtaState: () => ({ updateProgress: {} }),
      usbFlash: () => ({ flashProgress: 40, flashMessage: "Writing" }),
    },
  });
  render(<Provider store={store}><FirmwareUpdatePrompt /></Provider>);
};
const problem = (solution, message, automatic = null) => ({
  updates_available: 0,
  problem: { solution, message, automatic },
});
const { location } = window;
beforeEach(() => {
  jest.useFakeTimers();
  delete window.location;
  window.location = { reload: jest.fn() };
});
afterEach(() => {
  jest.useRealTimers();
  window.location = location;
});
const nextPoll = () => act(async () => jest.advanceTimersByTime(2000));

test("asks nothing when everything is fine", async () => {
  show({ updates_available: 0 });
  await waitFor(() => expect(apiPrompt).toHaveBeenCalled());
  expect(screen.queryByRole("dialog")).toBeNull();
});

test("asks before a firmware that does not fit is updated, and then shows how far it is", async () => {
  apiStatus.mockResolvedValue({ state: "idle", steps: [] });
  show(problem("update", "The firmware does not fit."));
  const update = await screen.findByRole("button", { name: "Update now" });
  expect(screen.getByText(/does not fit this ImSwitch/)).toBeInTheDocument();
  expect(screen.queryByText("The firmware does not fit.")).toBeNull(); // for scripts, with their ways to flash
  expect(apiUpdate).not.toHaveBeenCalled();

  apiUpdate.mockRejectedValueOnce(new Error("Network Error"));
  fireEvent.click(update);
  expect(await screen.findByText("The update did not start: Network Error")).toBeInTheDocument();

  apiUpdate.mockResolvedValue(problem("update", "The firmware does not fit.", { state: "waiting" }));
  fireEvent.click(update);
  expect(await screen.findByText("Starting in a few seconds…")).toBeInTheDocument();
});

test("opens the update dialog for other ways, once, and then asks for a restart", async () => {
  show(problem("update", "The firmware does not fit."));
  fireEvent.click(await screen.findByRole("button", { name: "Other ways…" }));
  expect(await screen.findByText("update dialog: The firmware does not fit.")).toBeInTheDocument();
  apiPrompt.mockResolvedValue(problem("restart", "Connected now."));
  fireEvent.click(screen.getByText("close the update"));
  await nextPoll();
  expect(await screen.findByText("Connected now.")).toBeInTheDocument();
  expect(screen.queryByText(/update dialog/)).toBeNull();

  apiRestart.mockResolvedValue({});
  fireEvent.click(screen.getByRole("button", { name: "Restart ImSwitch" }));
  expect(apiRestart).toHaveBeenCalled();

  expect(window.location.reload).not.toHaveBeenCalled();
  apiPrompt.mockResolvedValue({ updates_available: 0 }); // it is back, with its stage
  await nextPoll();
  expect(window.location.reload).toHaveBeenCalledTimes(1);
});

test("an update that was closed leaves a note that opens it again", async () => {
  show(problem("update", "The firmware does not fit."));
  fireEvent.click(await screen.findByRole("button", { name: "Not now" }));
  await nextPoll();
  await waitFor(() => expect(screen.queryByRole("button", { name: "Update now" })).toBeNull());
  expect(screen.getByText(/The microscope needs a new firmware/)).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Show" }));
  expect(screen.getByRole("button", { name: "Update now" })).toBeInTheDocument();
});

test("follows the update that starts by itself; when it fails the user takes over", async () => {
  apiStatus.mockResolvedValue({ state: "idle", steps: [] });
  show(problem("update", "The firmware does not fit.", { state: "waiting" }));
  expect(await screen.findByText("Starting in a few seconds…")).toBeInTheDocument();

  apiStatus.mockResolvedValue({ state: "running", message: "Updating master…", steps: [
    { connection: "usb", canId: 1, deviceTypeStr: "master", status: "running", to_version: "v3" }] });
  apiPrompt.mockResolvedValue(problem("update", "The firmware does not fit.", { state: "running" }));
  await nextPoll();
  expect(screen.getByText("master (USB master)")).toBeInTheDocument();
  expect(screen.getByText("Writing")).toBeInTheDocument();

  fireEvent.click(screen.getByRole("button", { name: "Hide (keeps running)" }));
  await waitFor(() => expect(screen.queryByText("Writing")).toBeNull());
  expect(screen.getByText(/gets a new firmware. Keep power/)).toBeInTheDocument();

  apiPrompt.mockResolvedValue(problem("update", "The firmware does not fit.",
                                      { state: "failed", message: "No server." }));
  await nextPoll();
  expect(screen.getByText("update dialog: The firmware does not fit. No server.")).toBeInTheDocument();
});

test("says that no board is there", async () => {
  show(problem(null, "No board on /dev/ttyUSB7."));
  expect(await screen.findByText("No board on /dev/ttyUSB7.")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Restart ImSwitch" })).toBeNull();
});

test("searches all ports for the board, keeps that in the setup and then asks for a restart", async () => {
  show(problem(null, "This computer has no serial port COM7, which the setup names."));
  const search = await screen.findByRole("button", { name: "Search all ports" });
  apiSerial.mockResolvedValueOnce({ connected: false, message: "No UC2 board found." });
  fireEvent.click(search);
  expect(await screen.findByText("No UC2 board found.")).toBeInTheDocument();

  apiSerial.mockResolvedValueOnce({ connected: true, message: "" });
  fireEvent.click(screen.getByRole("button", { name: "Search all ports" }));
  await waitFor(() => expect(screen.queryByText("No UC2 board found.")).toBeNull());
  expect(apiSerial.mock.calls).toEqual([["auto"], ["auto"]]);
  apiPrompt.mockResolvedValue(problem("restart", "Connected now."));
  await nextPoll();
  expect(await screen.findByRole("button", { name: "Restart ImSwitch" })).toBeInTheDocument();
});

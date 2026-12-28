import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import FirmwareUpdatePrompt from "./FirmwareUpdatePrompt";
import firmwareUpdate from "../state/slices/FirmwareUpdateSlice";
import apiPrompt from "../backendapi/apiUC2ConfigControllerGetFirmwareUpdatePrompt";
import apiRestart from "../backendapi/apiUC2ConfigControllerRestartImSwitch";

jest.mock("../backendapi/apiUC2ConfigControllerGetFirmwareUpdatePrompt");
jest.mock("../backendapi/apiUC2ConfigControllerRestartImSwitch");
jest.mock("./FirmwareUpdateDialog", () => ({ message, onClose }) => (
  <div>
    update dialog: {message}
    <button onClick={onClose}>close the update</button>
  </div>
));

const show = (result) => {
  apiPrompt.mockResolvedValue(result);
  const store = configureStore({
    reducer: { firmwareUpdate, connectionSettingsState: () => ({ ip: "h", apiPort: 1 }) },
  });
  render(<Provider store={store}><FirmwareUpdatePrompt /></Provider>);
};
const problem = (solution, message) => ({ updates_available: 0, problem: { solution, message } });

test("asks nothing when everything is fine", async () => {
  show({ updates_available: 0 });
  await waitFor(() => expect(apiPrompt).toHaveBeenCalled());
  expect(screen.queryByRole("dialog")).toBeNull();
});

test("opens the update for a firmware that does not fit, once, and then asks for a restart", async () => {
  show(problem("update", "The firmware does not fit."));
  expect(await screen.findByText("update dialog: The firmware does not fit.")).toBeInTheDocument();
  apiPrompt.mockResolvedValue(problem("restart", "Connected now."));
  fireEvent.click(screen.getByText("close the update"));
  expect(await screen.findByText("Connected now.")).toBeInTheDocument();
  expect(screen.queryByText(/update dialog/)).toBeNull();

  apiRestart.mockResolvedValue({});
  fireEvent.click(screen.getByRole("button", { name: "Restart ImSwitch" }));
  expect(apiRestart).toHaveBeenCalled();
});

test("an update that was closed does not come back", async () => {
  show(problem("update", "The firmware does not fit."));
  fireEvent.click(await screen.findByText("close the update"));
  await waitFor(() => expect(apiPrompt).toHaveBeenCalledTimes(2));
  expect(screen.queryByText(/update dialog/)).toBeNull();
});

test("says that no board is there", async () => {
  show(problem(null, "No board on /dev/ttyUSB7."));
  expect(await screen.findByText("No board on /dev/ttyUSB7.")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Restart ImSwitch" })).toBeNull();
});

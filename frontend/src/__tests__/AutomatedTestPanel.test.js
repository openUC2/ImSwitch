// The automated hardware tests of the Acceptance Test app: what starts, and what asks first.
import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import AutomatedTestPanel from "../components/AutomatedTestPanel";
import * as api from "../backendapi/apiAcceptanceTestControllerAutomatedTests";
import { OPEN_FILE_MANAGER_EVENT } from "../utils/openInFileManager";

jest.mock("../backendapi/apiAcceptanceTestControllerAutomatedTests");

const TESTS = [
  { name: "board_link", checks: "The board answers.", effects: [] },
  { name: "motor_axis_move", checks: "Each axis moves.", effects: ["MOVES REAL HARDWARE (10 µm)."] },
  { name: "silent", checks: "Something.", effects: null },
];

beforeEach(() => {
  api.apiGetAutomatedTests.mockResolvedValue(TESTS);
  api.apiGetAutomatedTestStatus.mockResolvedValue({ state: "idle", log: [], hasReport: false, reportsFolder: "" });
  api.apiStartAutomatedTests.mockResolvedValue({ success: true });
});

test("the risks stand at the top, also when the backend does not answer", async () => {
  api.apiGetAutomatedTests.mockRejectedValue(new Error("Network Error"));
  render(<AutomatedTestPanel />);
  expect(await screen.findByText(/Could not load the tests/)).toBeTruthy();
  const risks = screen.getByText("Automated tests carry risks").closest("[role=alert]");
  expect(risks.textContent).toMatch(/move the stage.*damage the sample.*lasers.*etc\..*emergency stop button/);
  expect(risks.querySelector("button")).toBeNull(); // it cannot be closed
});

test("only tests that only read are chosen at first, and start at once", async () => {
  render(<AutomatedTestPanel />);
  fireEvent.click(await screen.findByRole("button", { name: "Start 1 test" }));
  await waitFor(() => expect(api.apiStartAutomatedTests).toHaveBeenCalledWith(["board_link"]));
});

test.each([
  ["motor_axis_move", "MOVES REAL HARDWARE (10 µm)."],
  ["silent", "Does not say what it does to the microscope"],
])("%s asks before it starts", async (name, effect) => {
  render(<AutomatedTestPanel />);
  fireEvent.click(await screen.findByText(name));
  fireEvent.click(screen.getByRole("button", { name: "Start 2 tests" }));
  expect(await screen.findByText(effect)).toBeTruthy();
  expect(api.apiStartAutomatedTests).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Start" }));
  await waitFor(() => expect(api.apiStartAutomatedTests).toHaveBeenCalledWith(["board_link", name]));
});

const CALIBRATION = {
  name: "frame_calibration", checks: "It runs.",
  effects: ["NEEDS the plate in the holder.", "MOVES REAL HARDWARE: homes."] };

test.each([
  ["Start with calibration", ["board_link", "motor_axis_move", "silent", "frame_calibration"]],
  ["Start without calibration", ["board_link", "motor_axis_move", "silent"]],
])("Select all warns of the stage and the plate, then: %s", async (button, started) => {
  api.apiGetAutomatedTests.mockResolvedValue([...TESTS, CALIBRATION]);
  render(<AutomatedTestPanel />);
  await screen.findByText("frame_calibration");
  fireEvent.click(screen.getByRole("button", { name: "Select all" }));
  expect(await screen.findByText("These tests move the stage.")).toBeTruthy();
  expect(screen.getByText("frame_calibration NEEDS the plate in the holder.")).toBeTruthy();
  expect(api.apiStartAutomatedTests).not.toHaveBeenCalled();

  fireEvent.click(screen.getByRole("button", { name: button }));
  await waitFor(() => expect(api.apiStartAutomatedTests).toHaveBeenCalledWith(started));
  // the list shows what was started
  expect(screen.getByLabelText("frame_calibration").checked).toBe(started.includes("frame_calibration"));
});

test("Cancel starts nothing and keeps the choice", async () => {
  api.apiGetAutomatedTests.mockResolvedValue([...TESTS, CALIBRATION]);
  render(<AutomatedTestPanel />);
  await screen.findByText("frame_calibration");
  fireEvent.click(screen.getByRole("button", { name: "Select all" }));
  fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));
  expect(await screen.findByRole("button", { name: "Start 4 tests" })).toBeTruthy();
  expect(api.apiStartAutomatedTests).not.toHaveBeenCalled();
});

test("only the calibration chosen: there is nothing to start without it", async () => {
  api.apiGetAutomatedTests.mockResolvedValue([CALIBRATION]);
  render(<AutomatedTestPanel />);
  await screen.findByText("frame_calibration");
  fireEvent.click(screen.getByRole("button", { name: "Select all" }));
  expect(await screen.findByRole("button", { name: "Start with calibration" })).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Start without calibration" })).toBeNull();
});

test("Select none after Select all", async () => {
  api.apiGetAutomatedTests.mockResolvedValue(TESTS.slice(0, 1));
  render(<AutomatedTestPanel />);
  fireEvent.click(await screen.findByRole("button", { name: "Select none" }));
  expect(screen.getByRole("button", { name: "Start 0 tests" }).disabled).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "Select all" }));  // only reads: nothing to warn of
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(screen.getByRole("button", { name: "Start 1 test" })).toBeTruthy();
});

test("Test history opens the folder of all runs, once there is one", async () => {
  const opened = jest.fn();
  const onOpen = (e) => opened(e.detail.path);
  window.addEventListener(OPEN_FILE_MANAGER_EVENT, onOpen);
  const { unmount } = render(<AutomatedTestPanel />);
  await screen.findByRole("button", { name: "Start 1 test" });
  expect(screen.queryByRole("button", { name: "Test history" })).toBeNull();
  unmount();

  api.apiGetAutomatedTestStatus.mockResolvedValue({
    state: "idle", log: [], hasReport: true, reportsFolder: "/AcceptanceTest" });
  render(<AutomatedTestPanel />);
  fireEvent.click(await screen.findByRole("button", { name: "Test history" }));
  expect(opened).toHaveBeenCalledWith("/AcceptanceTest");
  window.removeEventListener(OPEN_FILE_MANAGER_EVENT, onOpen);
});

test("shows why a run was refused", async () => {
  api.apiStartAutomatedTests.mockResolvedValue({ success: false, error: "Not started: a recording is running" });
  render(<AutomatedTestPanel />);
  fireEvent.click(await screen.findByRole("button", { name: "Start 1 test" }));
  expect(await screen.findByText("Not started: a recording is running")).toBeTruthy();
});

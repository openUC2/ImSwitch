import React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";

import ExperimentDesigner from "./ExperimentDesigner";
import * as experimentSlice from "../../state/slices/ExperimentSlice";
import { setStatus, Status } from "../../state/slices/ExperimentStatusSlice";
import store from "../../state/store";

jest.mock("uuid", () => ({ v4: () => "id" })); // jsdom has no crypto
const mockStart = jest.fn();
jest.mock("../../backendapi/apiExperimentControllerStartWellplateExperiment", () => () => mockStart());
jest.mock("../../middleware/fetchExperimentControllerGetExperimentStatus", () => () => {});
const mockRefusal = "A burst cannot be paused, only stopped";
jest.mock("../../backendapi/createAxiosInstance", () => () => ({
  get: (url) => (/pauseWorkflow|resumeExperiment/.test(url)
    ? Promise.resolve({ data: { status: "error", message: mockRefusal } })
    : Promise.reject(new Error("no server"))),
}));
// the steps and the lines around the start button have tests of their own
jest.mock("./PositionsDimension", () => () => null);
jest.mock("./DimensionBar", () => () => null);
jest.mock("./LastScanBar", () => ({ ...jest.requireActual("./LastScanBar"), __esModule: true, default: () => null }));
jest.mock("./RunProgress", () => () => null);

test("says why a scan runs in normal mode although performance mode was chosen", async () => {
  jest.spyOn(console, "log").mockImplementation(() => {});
  render(<Provider store={store}><ExperimentDesigner /></Provider>);
  act(() => {
    store.dispatch(experimentSlice.setChannelEnabledForExperiment([true]));
    store.dispatch(experimentSlice.setOmeWriteZarr(true));
  });
  for (const note of [null, "This scan runs in normal mode, not in performance mode: …"]) {
    mockStart.mockResolvedValue({ status: "running", mode: "normal", note });
    act(() => { store.dispatch(setStatus(Status.IDLE)); });
    fireEvent.click(await screen.findByRole("button", { name: "Start" }));
    await waitFor(() => expect(store.getState().experimentStatusState.status).toBe(Status.RUNNING));
    const warnings = store.getState().notification.notifications.filter((n) => n.type === "warning");
    expect(warnings.map((n) => [n.message, n.persist])).toEqual(note ? [[note, true]] : []);
  }
});

test("a refused pause or resume says why, and the run stays what it is", async () => {
  jest.spyOn(console, "log").mockImplementation(() => {});
  render(<Provider store={store}><ExperimentDesigner /></Provider>);
  for (const [status, icon, name] of [[Status.RUNNING, "PauseIcon", "Pause"], [Status.PAUSED, "RestartAltIcon", "Resume"]]) {
    act(() => { store.dispatch(setStatus(status)); });
    fireEvent.click(screen.getByTestId(icon));
    expect(await screen.findByText(`${name} Experiment failed: ${mockRefusal}`)).toBeInTheDocument();
    expect(store.getState().experimentStatusState.status).toBe(status);
  }
});

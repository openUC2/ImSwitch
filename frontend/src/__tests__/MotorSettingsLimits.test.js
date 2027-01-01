// Motor Settings: its limits, which the toast of a refused move opens at the axis; speeds and microsteps.
import React from "react";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import notificationReducer, { setNotification } from "../state/slices/NotificationSlice";
import MotorSettingsController from "../components/MotorSettingsController";

jest.mock("../components/objective/useObjectiveGuard.js", () => () => ({
  guard: { active: true, limit: { z: 10246.25, name: "20x Nikon" } },
}));
const mockApi = { get: jest.fn(), post: jest.fn() };
jest.mock("../backendapi/createAxiosInstance", () => () => mockApi);

const axis = (limits) => ({ motion: {}, homing: {}, limits });
const settings = () => ({
  global: {},
  axes: { X: axis({ enabled: true }), Y: axis({}), Z: axis({ enabled: false }) },
});

const show = (props) => {
  const store = configureStore({
    reducer: { uc2State: (s = { backendConnected: true }) => s,
      connectionSettingsState: (s = {}) => s },
  });
  return render(<Provider store={store}><MotorSettingsController {...props} /></Provider>);
};

beforeEach(() => {
  mockApi.get.mockResolvedValue({ data: settings() });
  mockApi.post.mockResolvedValue({ data: { success: true } });
});

test("a refused move carries its axis to the toast", () => {
  const state = notificationReducer(undefined, setNotification({ message: "refused", type: "warning", limitAxis: "Z" }));
  expect(state.notifications[0].limitAxis).toBe("Z");
});

test.each([["Z", "Z"], [undefined, "X"]])("asked for the limits of %s it opens at %s", async (limitsAxis, shown) => {
  show({ limitsAxis });
  expect(await screen.findByRole("tab", { name: shown })).toHaveAttribute("aria-selected", "true");
  const note = screen.queryByText(/^Towards the sample Z stops at 10,246 µm. The 20x Nikon sets that/);
  if (shown === "Z") expect(note).toBeInTheDocument();
  else expect(note).toBeNull();
});

test("speeds are in mm/s on the page and in motor steps/s for the backend", async () => {
  const withSpeed = settings();
  withSpeed.axes.X.motion = { stepSize: 0.3125, maxSpeed: 80000, speed: 20000, acceleration: 1000000 };
  mockApi.get.mockResolvedValue({ data: withSpeed });
  show();
  const field = await screen.findByLabelText("Max Speed");
  expect(field.value).toBe("25");
  expect(screen.getByLabelText("Acceleration").value).toBe("312.5");
  fireEvent.change(field, { target: { value: "12.5" } });
  fireEvent.blur(field);
  fireEvent.click(screen.getAllByRole("button", { name: /save/i })[0]);
  await waitFor(() => expect(mockApi.post).toHaveBeenCalled());
  expect(JSON.stringify(mockApi.post.mock.calls)).toContain('"maxSpeed":40000,"speed":20000');
});

test("twice the microsteps: one step goes half as far", async () => {
  const withStep = settings();
  withStep.axes.X.motion = { stepSize: 0.3125 };
  mockApi.get.mockImplementation(async (url) => ({
    data: /TMC/i.test(url) ? { success: true, settings: { msteps: 16 } } : withStep,
  }));
  show();
  fireEvent.click(await screen.findByRole("tab", { name: /TMC/i }));
  fireEvent.mouseDown(await screen.findByText("16"));
  fireEvent.click(within(await screen.findByRole("listbox")).getByText("32"));
  fireEvent.click(screen.getAllByRole("tab", { name: "X" })[0]);
  expect((await screen.findByLabelText("Step Size (µm per motor step)")).value).toBe("0.15625");
});

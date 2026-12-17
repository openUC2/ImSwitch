// The limits in Motor Settings: the toast of a refused move opens them at its axis, and the
// focus ceiling of Z can be changed there.
import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import notificationReducer, { setNotification } from "../state/slices/NotificationSlice";
import MotorSettingsController from "../components/MotorSettingsController";

const mockApi = { get: jest.fn(), post: jest.fn() };
jest.mock("../backendapi/createAxiosInstance", () => () => mockApi);

const axis = (limits) => ({ motion: {}, homing: {}, limits });
const settings = () => ({
  global: {},
  axes: { X: axis({ enabled: true }), Y: axis({}), Z: axis({ enabled: false, focusCeiling: 11885.9, zTowardSign: 1 }) },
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

test("opens at the limits of Z, where the focus ceiling is raised or removed", async () => {
  show({ limitsAxis: "Z" });
  const field = await screen.findByLabelText(/Focus ceiling/);
  expect(field).toHaveValue(11885.9);
  expect(screen.getByText(/Z moves above it are refused/)).toBeVisible();
  fireEvent.change(field, { target: { value: "13000" } });
  fireEvent.click(screen.getByRole("button", { name: /save/i }));
  await waitFor(() => expect(mockApi.post).toHaveBeenCalledTimes(1));
  const [url, body] = mockApi.post.mock.calls[0];
  expect(url).toContain("axis=Z");
  expect(body.limits.focusCeiling).toBe(13000);
  await screen.findByText(/saved successfully/);
  fireEvent.change(screen.getByLabelText(/Focus ceiling/), { target: { value: "" } });
  fireEvent.click(screen.getByRole("button", { name: /save/i }));
  await waitFor(() => expect(mockApi.post).toHaveBeenCalledTimes(2));
  expect(mockApi.post.mock.calls[1][1].limits.focusCeiling).toBeNull();
});

test("without an axis it opens at the first one, which has no focus ceiling", async () => {
  show();
  expect(await screen.findByRole("tab", { name: "X" })).toHaveAttribute("aria-selected", "true");
  expect(screen.queryByLabelText(/Focus ceiling/)).toBeNull();
});

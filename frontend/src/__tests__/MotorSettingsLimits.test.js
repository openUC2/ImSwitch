// The limits in Motor Settings: the toast of a refused move opens them at its axis.
import React from "react";
import { render, screen } from "@testing-library/react";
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

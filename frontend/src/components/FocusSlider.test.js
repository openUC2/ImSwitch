import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import "@testing-library/jest-dom";
import objectiveState from "../state/slices/ObjectiveSlice";
import position, { setPosition } from "../state/slices/PositionSlice";
import { apiGetObjectiveGuard } from "../backendapi/apiObjectiveGuard";
import getPositions from "../backendapi/apiPositionerControllerGetPositions";
import movePositioner from "../backendapi/apiPositionerControllerMovePositioner";
import movePositionerXYZ from "../backendapi/apiPositionerControllerMovePositionerXYZ";
import FocusSlider, { focusWindow } from "./FocusSlider";
import { windowAt } from "./RegionMap";

const mockGet = jest.fn();
jest.mock("../backendapi/apiObjectiveGuard", () => ({ apiGetObjectiveGuard: jest.fn() }));
jest.mock("../backendapi/createAxiosInstance", () => () => ({ get: mockGet }));
jest.mock("../backendapi/apiPositionerControllerGetPositions", () => jest.fn());
jest.mock("../backendapi/apiPositionerControllerMovePositioner", () => jest.fn());
jest.mock("../backendapi/apiPositionerControllerMovePositionerXYZ", () => jest.fn());
jest.mock("../utils/useTravelLimits", () => ({
  __esModule: true,
  default: () => ({ limits: { Z: { min: 0, max: 1020, enabled: true } } }),
  useStageMotionLock: () => ({ locked: false, reasons: [] }),
}));

const open = (guard = null) => {
  jest.clearAllMocks();
  window.localStorage.clear();
  mockGet.mockResolvedValue({ data: { stage: { X: 0.5, Z: 0.3125 } } });
  getPositions.mockResolvedValue({ stage: { X: 0, Y: 0, Z: 1000 } });
  apiGetObjectiveGuard.mockResolvedValue(guard);
  movePositioner.mockResolvedValue({});
  movePositionerXYZ.mockResolvedValue({});
  const store = configureStore({ reducer: { position, objectiveState } });
  render(<Provider store={store}><FocusSlider /></Provider>);
  return store;
};

test("the slider reaches around the focus, within the travel limits", () => {
  expect(focusWindow(1000, 50, { min: 0, max: 1020, enabled: true })).toEqual([950, 1020]);
  expect(focusWindow(1000, 50, { min: 0, max: 1020, enabled: false })).toEqual([950, 1050]);
});

test("towards the sample it ends at the Z limit of the lenses", async () => {
  const guard = (over) => ({ active: true, zTowardSample: "positive", limit: { z: 1010 }, ...over });
  const travel = { min: 0, max: 1020, enabled: true };
  expect(focusWindow(1000, 50, travel, guard())).toEqual([950, 1010]);
  expect(focusWindow(1000, 50, travel, guard({ zTowardSample: "negative", limit: { z: 990 } }))).toEqual([990, 1020]);
  expect(focusWindow(1000, 50, travel, guard({ active: false }))).toEqual([950, 1020]);
  open(guard());
  await waitFor(() => expect(screen.getByRole("slider", { name: "Focus position" })).toHaveAttribute("aria-valuemax", "1010"));
});

test("it is off until the position is known, then moves once, when the handle is let go", async () => {
  open();
  const slider = screen.getByRole("slider", { name: "Focus position" });
  expect(slider).toBeDisabled();
  await waitFor(() => expect(slider).toBeEnabled());
  expect(slider).toHaveAttribute("aria-valuemax", "1020");
  expect(movePositionerXYZ).not.toHaveBeenCalled();
  fireEvent.change(slider, { target: { value: 990 } });
  await waitFor(() => expect(movePositionerXYZ).toHaveBeenCalledTimes(1));
  expect(movePositionerXYZ).toHaveBeenCalledWith(expect.objectContaining({ z: 990, isAbsolute: true }));
});

test("the window goes along when something else moves the focus", async () => {
  const store = open();
  const slider = screen.getByRole("slider", { name: "Focus position" });
  await waitFor(() => expect(slider).toBeEnabled());
  store.dispatch(setPosition({ z: 600 }));
  await waitFor(() => expect(slider).toHaveAttribute("aria-valuemax", "650"));
  expect(movePositionerXYZ).not.toHaveBeenCalled();
});

test("at the finest range an arrow is one step of the motor", async () => {
  open();
  await waitFor(() => expect(screen.getByRole("slider", { name: "Focus position" })).toBeEnabled());
  fireEvent.mouseDown(screen.getByRole("combobox", { name: "Range of the focus slider" }));
  fireEvent.click(await screen.findByRole("option", { name: "± 10" }));
  fireEvent.click(await screen.findByRole("button", { name: "Focus up" }));
  expect(movePositioner).toHaveBeenLastCalledWith({ axis: "Z", dist: 0.3125 });
});

test("a window stays inside the field of the camera", () => {
  expect(windowAt(100, 1500, [512, 512], [3000, 3000])).toEqual([0, 1244]);
  expect(windowAt(2990, 2990, [512, 512], [3000, 3000])).toEqual([2488, 2488]);
});

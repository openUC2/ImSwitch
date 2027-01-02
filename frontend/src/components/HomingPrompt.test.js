import React from "react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import HomingPrompt, { homingNeeded } from "./HomingPrompt";
import homing, { setHomingState } from "../state/slices/HomingSlice";
import language from "../state/slices/LanguageSlice";
import apiStart from "../backendapi/apiPositionerControllerStartFrameHoming";
import apiCancel from "../backendapi/apiPositionerControllerCancelFrameHoming";
import apiState from "../backendapi/apiPositionerControllerGetFrameHomingState";

jest.mock("../backendapi/apiPositionerControllerStartFrameHoming");
jest.mock("../backendapi/apiPositionerControllerCancelFrameHoming");
jest.mock("../backendapi/apiPositionerControllerGetFrameHomingState");

let store;
const handlers = { onDismiss: jest.fn(), onClose: jest.fn(), onDetails: jest.fn() };
const show = () => {
  store = configureStore({ reducer: { homing, languageState: language } });
  render(
    <Provider store={store}>
      <HomingPrompt open {...handlers} />
    </Provider>,
  );
};
const report = (state) => act(() => void store.dispatch(setHomingState(state)));

beforeEach(() => {
  apiStart.mockResolvedValue({ success: true });
  apiCancel.mockResolvedValue({ success: true });
  apiState.mockResolvedValue({});
});

test("homes here, shows how far it is, and closes when it is done", async () => {
  show();
  fireEvent.click(screen.getByRole("button", { name: "Home now" }));
  await screen.findByRole("button", { name: "Stop" });
  report({ active: true, phase: "homing_x", message: "Homing X axis" });
  expect(screen.getByText("Homing X axis")).toBeTruthy();
  expect(handlers.onClose).not.toHaveBeenCalled();
  report({ active: false, phase: "done", message: "Frame homing complete" });
  await waitFor(() => expect(handlers.onClose).toHaveBeenCalledTimes(1));
});

test("can be stopped, and tried again without the old result in the way", async () => {
  show();
  fireEvent.click(screen.getByRole("button", { name: "Home now" }));
  report({ active: true, phase: "homing_z", message: "Homing Z axis" });
  fireEvent.click(await screen.findByRole("button", { name: "Stop" }));
  expect(apiCancel).toHaveBeenCalled();
  report({ active: false, phase: "cancelled", cancelled: true, message: "Frame homing cancelled" });
  await screen.findByText("Frame homing cancelled");

  fireEvent.click(screen.getByRole("button", { name: "Home now" }));
  await screen.findByRole("button", { name: "Stop" });
  expect(screen.queryByText("Frame homing cancelled")).toBeNull();
});

test("a stage that cannot home says so, and the user can go on", async () => {
  apiStart.mockResolvedValue({ success: false, error: "Frame homing not supported" });
  show();
  fireEvent.click(screen.getByRole("button", { name: "Home now" }));
  await screen.findByText("Frame homing not supported");
  fireEvent.click(screen.getByRole("button", { name: "Continue without homing" }));
  expect(handlers.onDismiss).toHaveBeenCalled();
});

test("asks after a start, but not when the board says that every axis was homed", () => {
  expect(homingNeeded({ homed: {} })).toBe(true);
  expect(homingNeeded({ homed: { X: true, Y: true, Z: false } })).toBe(true);
  expect(homingNeeded({ homed: { X: true, Y: true, Z: null } })).toBe(true); // the board does not say
  expect(homingNeeded({ homed: { X: true, Y: true, Z: true } })).toBe(false);
  expect(homingNeeded({ homed: { Z: false }, homingRecommendationDismissed: true })).toBe(false);
});

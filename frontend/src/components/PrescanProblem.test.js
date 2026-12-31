import React from "react";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import PrescanProblem from "./PrescanProblem.jsx";
import stageMapReducer, { setStatus } from "../state/slices/StageMapSlice";
import { apiStageMapGetParams, apiStageMapSetParams } from "../backendapi/apiStageMapController";

jest.mock("../backendapi/apiStageMapController", () => ({
  apiStageMapCalibrateStrobe: jest.fn(),
  apiStageMapGetParams: jest.fn(),
  apiStageMapSetParams: jest.fn(),
}));

const page = () => {
  const store = configureStore({ reducer: { stageMapState: stageMapReducer } });
  render(<Provider store={store}><PrescanProblem /></Provider>);
  return (status) => act(() => { store.dispatch(setStatus(status)); });
};

test("a missing trigger cable is said, and one press lets the computer trigger", async () => {
  apiStageMapGetParams.mockResolvedValue({ strobeWindowMs: 30 });
  apiStageMapSetParams.mockResolvedValue({});
  const say = page();
  expect(screen.queryByRole("alert")).toBeNull();
  say({ prescanRunning: false, lastError: "Trigger cable missing: the board's trigger does not reach the camera." });
  expect(screen.getByRole("alert").textContent).toMatch(/Trigger cable missing/);
  fireEvent.click(screen.getByText("Trigger by the computer"));
  await screen.findByText(/Start the prescan again/);
  expect(apiStageMapSetParams).toHaveBeenCalledWith({ strobeWindowMs: 40, strobeSoftwareTrigger: true });
  say({ prescanRunning: true, lastError: "" });
  expect(screen.queryByRole("alert")).toBeNull();
});

test("another problem is shown without that button", () => {
  page()({ prescanRunning: false, lastError: "Prescan failed: no camera" });
  expect(screen.getByRole("alert").textContent).toMatch(/no camera/);
  expect(screen.queryByText("Trigger by the computer")).toBeNull();
});

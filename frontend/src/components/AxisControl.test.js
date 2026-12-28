import React from "react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import AxisControl from "./AxisControl";
import position from "../state/slices/PositionSlice";
import language from "../state/slices/LanguageSlice";
import apiPositions from "../backendapi/apiPositionerControllerGetPositions";

jest.mock("../backendapi/apiPositionerControllerGetPositions");

const show = async (stage) => {
  apiPositions.mockResolvedValue(stage);
  global.fetch = jest.fn(() => Promise.resolve({ json: () => ({}) }));
  render(
    <Provider store={configureStore({ reducer: { position, languageState: language } })}>
      <AxisControl hostIP="http://scope" hostPort={8001} />
    </Provider>,
  );
  await waitFor(() => expect(apiPositions).toHaveBeenCalled());
};

test("a stage without an A axis (MiniFrame) shows none and stops only what it has", async () => {
  await show({ ESP32Stage: { X: 1, Y: 2, Z: 3 } });
  fireEvent.click(await screen.findByRole("button", { name: /stop all/i }));
  await waitFor(() => expect(global.fetch).toHaveBeenCalledTimes(3));
  expect(screen.queryByText("A Axis")).toBeNull();
  expect(global.fetch.mock.calls.map(([url]) => /axis=(\w)/.exec(url)[1])).toEqual(["X", "Y", "Z"]);
});

test("a FRAME shows its A axis", async () => {
  await show({ ESP32Stage: { X: 1, Y: 2, Z: 3, A: 0 } });
  expect(await screen.findByText("A Axis")).toBeTruthy();
});

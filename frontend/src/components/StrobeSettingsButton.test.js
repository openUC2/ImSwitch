import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import StrobeSettingsButton from "./StrobeSettingsButton.jsx";
import stageMapReducer from "../state/slices/StageMapSlice";
import { apiStageMapGetParams, apiStageMapSetParams } from "../backendapi/apiStageMapController";

jest.mock("../backendapi/apiStageMapController", () => ({
  apiStageMapCalibrateStrobe: jest.fn(),
  apiStageMapGetParams: jest.fn(),
  apiStageMapSetParams: jest.fn(),
}));

test("the trigger by the computer gets an exposure window of at least 40 ms", async () => {
  apiStageMapGetParams.mockResolvedValue({ strobeWindowMs: 30, strobeWidthUs: 20, strobeSoftwareTrigger: false });
  apiStageMapSetParams.mockResolvedValue({});
  render(
    <Provider store={configureStore({ reducer: { stageMapState: stageMapReducer } })}>
      <StrobeSettingsButton />
    </Provider>
  );
  fireEvent.click(screen.getByRole("button"));
  const box = await screen.findByLabelText("The computer triggers the camera");
  expect(box.checked).toBe(false);
  fireEvent.click(box);
  expect(apiStageMapSetParams).toHaveBeenCalledWith({ strobeWindowMs: 40, strobeWidthUs: 20, strobeSoftwareTrigger: true });
  await waitFor(() => expect(screen.getByLabelText(/Exposure window/).value).toBe("40"));
  expect(box.checked).toBe(true);
});

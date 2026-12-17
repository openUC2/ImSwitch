import React from "react";
import { render, screen } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import "@testing-library/jest-dom";
import detector from "../state/slices/DetectorParametersSlice";
import liveStream from "../state/slices/LiveStreamSlice";
import objective from "../state/slices/ObjectiveSlice";
import LiveViewComponent from "./LiveViewComponent";

beforeAll(() => {
  global.ResizeObserver = class { observe() {} disconnect() {} };
});

test("says that it waits until the first frame is there", () => {
  const store = configureStore({ reducer: {
    detectorParametersState: detector, liveStreamState: liveStream, objectiveState: objective,
  } });
  render(<Provider store={store}><LiveViewComponent overlayContent={<b>overlay</b>} /></Provider>);
  expect(screen.getByText("Loading image...")).toBeInTheDocument();
  expect(screen.getByText("overlay")).toBeInTheDocument();
});

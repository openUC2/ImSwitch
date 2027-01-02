import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import "@testing-library/jest-dom";
import detector from "../state/slices/DetectorParametersSlice";
import liveFrame, { setHistogram, setServerLevels } from "../state/slices/LiveFrameSlice";
import liveStream, * as stream from "../state/slices/LiveStreamSlice";
import liveView, { setDetectors } from "../state/slices/LiveViewSlice";
import setDetectorStreamParameters from "../backendapi/apiLiveViewControllerSetDetectorStreamParameters";
import DisplayRangeControl, { histogramPath } from "./DisplayRangeControl";

jest.mock("../backendapi/apiLiveViewControllerSetDetectorStreamParameters", () => jest.fn());

const counts = new Array(256).fill(0);
counts[64] = 900; // 100 + 64/256 * 400 = 200 counts
counts[192] = 100; // 400 counts

const open = (format) => {
  setDetectorStreamParameters.mockResolvedValue({});
  const store = configureStore({
    reducer: { detectorParametersState: detector, liveFrame, liveStreamState: liveStream, liveViewState: liveView },
  });
  store.dispatch(setDetectors(["cam"]));
  store.dispatch(stream.setFormat(format));
  store.dispatch(setHistogram({ counts, from: 100, to: 500, top: 4095 }));
  store.dispatch(setServerLevels({ low: 0, high: 4095, auto: false }));
  render(<Provider store={store}><DisplayRangeControl /></Provider>);
  return store;
};
const click = (name) => fireEvent.click(screen.getByRole("button", { name }));
const sent = (params) => waitFor(() =>
  expect(setDetectorStreamParameters).toHaveBeenLastCalledWith("cam", params));

test("JPEG: the levels are set on the server, in camera counts", async () => {
  open("jpeg");
  click("Auto");
  await sent({ auto_contrast: false, window_low: 200, window_high: 402 });
  expect(screen.getByLabelText("Black")).toHaveValue("200");
  fireEvent.click(screen.getByLabelText("Follow"));
  await sent({ auto_contrast: true });
  click("Full");
  await sent({ auto_contrast: false, window_low: null, window_high: null });
});

test("raw: the browser sets the levels, the server is not asked", () => {
  const store = open("binary");
  expect(store.getState().liveStreamState.followRaw).toBe(true); // raw is never black at first
  click("Auto");
  const { minVal, maxVal, followRaw } = store.getState().liveStreamState;
  expect([minVal, maxVal, followRaw]).toEqual([200, 402, false]);
  expect(setDetectorStreamParameters).not.toHaveBeenCalled();
});

test("the histogram is drawn down to the axis", () => {
  expect(histogramPath([0, 1], false)).toBe("M0,72 L64,72.0 L192,0.0 L256,72 Z");
});

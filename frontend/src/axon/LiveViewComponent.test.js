import { configureStore } from "@reduxjs/toolkit";
import { act, render, screen } from "@testing-library/react";
import { Provider } from "react-redux";

import detectorParametersReducer from "../state/slices/DetectorParametersSlice";
import languageReducer from "../state/slices/LanguageSlice";
import liveFrameReducer from "../state/slices/LiveFrameSlice";
import liveStreamReducer, { setFrameView } from "../state/slices/LiveStreamSlice";
import objectiveReducer from "../state/slices/ObjectiveSlice";
import LiveViewComponent from "./LiveViewComponent";

const show = (objective) => {
  const store = configureStore({
    reducer: {
      liveStreamState: liveStreamReducer, liveFrame: liveFrameReducer,
      objectiveState: objectiveReducer, languageState: languageReducer,
      detectorParametersState: detectorParametersReducer,
    },
    preloadedState: { objectiveState: { ...objectiveReducer(undefined, { type: "" }), ...objective } },
  });
  // the server says with the frames what they show: here the whole sensor, pixel by pixel
  store.dispatch(setFrameView({ view: { x: 0, y: 0, width: 100, height: 75, sensorWidth: 100, sensorHeight: 75, subsampling: 1 } }));
  render(<Provider store={store}><LiveViewComponent /></Provider>);
};

/** A JPEG frame as WebSocketHandler hands it over; decoded it is 100 x 75 px. */
const frame = async () => {
  await act(async () => {
    window.dispatchEvent(new CustomEvent("uc2:jpeg-frame", { detail: { image: btoa("jpeg") } }));
    await new Promise((done) => setTimeout(done, 50));
  });
};

beforeEach(() => {
  global.createImageBitmap = async () => ({ width: 100, height: 75, close() {} });
  global.ResizeObserver = class { observe() {} disconnect() {} };
  jest.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({ drawImage() {}, getImageData: () => ({ data: [] }), putImageData() {} });
  // shown 500 px wide, and zoomed twice by the shell around it
  jest.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(500);
  jest.spyOn(Element.prototype, "getBoundingClientRect").mockReturnValue({ width: 1000, height: 750, left: 0, top: 0 });
});
afterEach(() => {
  delete global.createImageBitmap;
  delete global.ResizeObserver;
  jest.restoreAllMocks();
});

test("says that it waits until the first picture arrives", async () => {
  show({ fovX: 400 });
  screen.getByText("Loading image...");
  await frame();
  expect(screen.queryByText("Loading image...")).toBe(null);
});

test("the scale bar is right, also in a zoomed picture", async () => {
  show({ fovX: 400 }); // µm over 500 px: 100 px are 80 µm
  await frame();
  expect(screen.getByText("50 µm").previousSibling).toHaveStyle({ width: "62.5px" });
});

test("no scale bar without a known field of view", async () => {
  show({ fovX: 0, pixelsize: 0 });
  await frame();
  expect(screen.queryByText(/µm/)).toBe(null);
});

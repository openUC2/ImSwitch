// Histogram and levels in the live stream state
import { configureStore } from "@reduxjs/toolkit";
import liveStream, * as stream from "../state/slices/LiveStreamSlice.js";

const HISTOGRAM = { counts: [1, 2, 3], from: 0, to: 255, top: 255 };
const open = () => configureStore({ reducer: { liveStreamState: liveStream } });
const state = (store) => store.getState().liveStreamState;

test("there is no histogram before the first frame and after a reset", () => {
  const store = open();
  expect(state(store).histogram).toBeNull();
  store.dispatch(stream.setHistogram(HISTOGRAM));
  store.dispatch(stream.setShowHistogram(true));
  expect(state(store).histogram).toEqual(HISTOGRAM);
  store.dispatch(stream.resetState());
  expect(state(store).histogram).toBeNull();
  expect(state(store).showHistogram).toBe(false);
});

test("another format drops the histogram of the old one and keeps the stream settings", () => {
  const store = open();
  store.dispatch(stream.setHistogram(HISTOGRAM));
  store.dispatch(stream.setFormat("binary"));
  const s = state(store);
  expect(s.imageFormat).toBe("binary");
  expect(s.histogram).toBeNull();
  expect(s.backendCapabilities.webglSupported).toBe(true);
  expect(s.streamSettings.binary.enabled).toBe(true);
  expect(s.streamSettings.jpeg.enabled).toBe(false);
  expect(s.streamSettings.binary.subsampling.factor).toBe(4);
});

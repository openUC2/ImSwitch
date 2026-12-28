// What comes with every picture (LiveFrameSlice) and the settings of the stream (LiveStreamSlice)
import { configureStore } from "@reduxjs/toolkit";
import liveFrameReducer, * as frames from "../state/slices/LiveFrameSlice.js";
import liveStreamReducer, * as stream from "../state/slices/LiveStreamSlice.js";

const HISTOGRAM = { counts: [1, 2, 3], from: 0, to: 255, top: 255 };

describe("what changes with every picture", () => {
  let store;
  const frame = () => frames.getLiveFrame(store.getState());
  const settings = () => stream.getLiveStreamState(store.getState());

  beforeEach(() => {
    store = configureStore({ reducer: { liveStreamState: liveStreamReducer, liveFrame: liveFrameReducer } });
  });

  test("does not touch the settings of the stream, which every panel reads", () => {
    const before = settings();
    store.dispatch(frames.setFrame({ image: "abc", frameId: 7, latencyMs: 40 }));
    store.dispatch(frames.setStats({ fps: 12, bps: 0 }));
    store.dispatch(frames.setHistogram(HISTOGRAM));
    store.dispatch(frames.setServerLevels({ low: 3, high: 90, auto: true }));
    expect(settings()).toBe(before);
    expect(frame().image).toBe("abc");
    expect(frame().stats).toMatchObject({ currentFrameId: 7, fps: 12, latency_ms: 40, avg_latency_ms: 40, frameCount: 1 });
    expect(frame().histogram).toEqual(HISTOGRAM);
    expect(frame().serverLevels).toEqual({ low: 3, high: 90, auto: true });
  });

  test("a frame without a picture or a time keeps the last ones", () => {
    store.dispatch(frames.setFrame({ image: "abc", frameId: 7, latencyMs: 40 }));
    store.dispatch(frames.setFrame({ frameId: 8 }));
    store.dispatch(frames.setFrame({ frameId: 9, latencyMs: 140 }));
    expect(frame().image).toBe("abc");
    expect(frame().stats).toMatchObject({ currentFrameId: 9, latency_ms: 140, avg_latency_ms: 50, frameCount: 2 });
  });

  test("is forgotten when the stream is reset, the sharpness map when it is hidden", () => {
    expect(frame().histogram).toBeNull();
    store.dispatch(frames.setHistogram(HISTOGRAM));
    store.dispatch(stream.setShowHistogram(true));
    store.dispatch(stream.setShowSharpnessMap(true));
    store.dispatch(frames.setSharpnessGrid({ cols: 1, rows: 1, values: [1] }));
    store.dispatch(stream.setShowSharpnessMap(false));
    expect(frame().sharpnessGrid).toBe(null);
    store.dispatch(stream.resetState());
    expect(frame().histogram).toBeNull();
    expect(settings().showHistogram).toBe(false);
  });

  test("another format drops the histogram of the old one and keeps the stream settings", () => {
    store.dispatch(frames.setHistogram(HISTOGRAM));
    store.dispatch(stream.setFormat("binary"));
    expect(frame().histogram).toBeNull();
    const s = settings();
    expect(s.imageFormat).toBe("binary");
    expect(s.backendCapabilities.webglSupported).toBe(true);
    expect(s.streamSettings.binary.enabled).toBe(true);
    expect(s.streamSettings.jpeg.enabled).toBe(false);
    expect(s.streamSettings.binary.subsampling.factor).toBe(4);
  });
});

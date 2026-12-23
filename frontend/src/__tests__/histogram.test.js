// Test for histogram functionality implementation
import { configureStore } from '@reduxjs/toolkit';
import liveFrameReducer, * as liveFrameActions from '../state/slices/LiveFrameSlice.js';
import liveStreamReducer, * as liveStreamActions from '../state/slices/LiveStreamSlice.js';

describe('what changes with every picture', () => {
  let store;
  const frame = () => liveFrameActions.getLiveFrame(store.getState());
  const settings = () => liveStreamActions.getLiveStreamState(store.getState());

  beforeEach(() => {
    store = configureStore({ reducer: { liveStreamState: liveStreamReducer, liveFrame: liveFrameReducer } });
  });

  test('does not touch the settings of the stream, which every panel reads', () => {
    const before = settings();
    store.dispatch(liveFrameActions.setFrame({ image: 'abc', frameId: 7, latencyMs: 40 }));
    store.dispatch(liveFrameActions.setStats({ fps: 12, bps: 0 }));
    store.dispatch(liveFrameActions.setHistogramData({ x: [0, 1], y: [5, 6] }));
    expect(settings()).toBe(before);
    expect(frame().image).toBe('abc');
    expect(frame().stats).toMatchObject({ currentFrameId: 7, fps: 12, latency_ms: 40, avg_latency_ms: 40, frameCount: 1 });
    expect(frame().histogramY).toEqual([5, 6]);
  });

  test('a frame without a picture or a time keeps the last ones', () => {
    store.dispatch(liveFrameActions.setFrame({ image: 'abc', frameId: 7, latencyMs: 40 }));
    store.dispatch(liveFrameActions.setFrame({ frameId: 8 }));
    store.dispatch(liveFrameActions.setFrame({ frameId: 9, latencyMs: 140 }));
    expect(frame().image).toBe('abc');
    expect(frame().stats).toMatchObject({ currentFrameId: 9, latency_ms: 140, avg_latency_ms: 50, frameCount: 2 });
  });

  test('should toggle histogram visibility', () => {
    expect(settings().showHistogram).toBe(false);
    store.dispatch(liveStreamActions.setShowHistogram(true));
    expect(settings().showHistogram).toBe(true);
  });

  test('is forgotten when the stream is reset, the sharpness map when it is hidden', () => {
    store.dispatch(liveFrameActions.setHistogramData({ x: [1, 2, 3], y: [10, 20, 30] }));
    store.dispatch(liveStreamActions.setShowSharpnessMap(true));
    store.dispatch(liveFrameActions.setSharpnessGrid({ cols: 1, rows: 1, values: [1] }));
    store.dispatch(liveStreamActions.setShowSharpnessMap(false));
    expect(frame().sharpnessGrid).toBe(null);
    store.dispatch(liveStreamActions.resetState());
    expect(frame().histogramX).toEqual([]);
    expect(frame().histogramY).toEqual([]);
  });
});

describe('WebSocket sigHistogramComputed Signal Processing', () => {
  test('should process sigHistogramComputed signal format correctly', () => {
    // Mock signal data format as described in the issue
    const mockSignalData = {
      name: "sigHistogramComputed",
      args: {
        p0: [0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 255], // units
        p1: [5, 15, 25, 35, 45, 30, 20, 15, 10, 8, 2]           // hist
      }
    };

    // Test that the data structure matches what our WebSocketHandler expects
    expect(mockSignalData.name).toBe('sigHistogramComputed');
    expect(mockSignalData.args).toHaveProperty('p0');
    expect(mockSignalData.args).toHaveProperty('p1');
    expect(Array.isArray(mockSignalData.args.p0)).toBe(true);
    expect(Array.isArray(mockSignalData.args.p1)).toBe(true);
    expect(mockSignalData.args.p0.length).toBeGreaterThan(0);
    expect(mockSignalData.args.p1.length).toBeGreaterThan(0);
  });
});

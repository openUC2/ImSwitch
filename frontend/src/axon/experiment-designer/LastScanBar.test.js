import { runStartLabel, durationLabel, lastScanSummary } from "./LastScanBar";

const now = new Date(2026, 10, 28, 21, 30);

test("a run of today shows its start time, an older one its date too", () => {
  expect(runStartLabel("20261128_205443", now)).toBe("20:54");
  expect(runStartLabel("20261127_090102", now)).toBe("2026-11-27 09:01");
  expect(runStartLabel("custom", now)).toBe("custom");
});

test("durations read in seconds, minutes or hours", () => {
  expect(durationLabel(32.1)).toBe("32 s");
  expect(durationLabel(347)).toBe("5.8 min");
  expect(durationLabel(4320)).toBe("1 h 12 min");
  expect(durationLabel(undefined)).toBe("");
});

test("the summary counts frames from the timing and the images", () => {
  const run = {
    id: "20261128_205443",
    wallS: 32.13,
    sPerFrame: 0.4525,
    images: [{ name: "a.ome.zarr", path: "/ExperimentController/x/a.ome.zarr", kind: "zarr" }],
  };
  expect(lastScanSummary(run, now)).toBe("20:54 · 71 frames in 32 s · 1 image");
  expect(lastScanSummary({ id: "20261128_205154", images: [] }, now)).toBe("20:51");
});

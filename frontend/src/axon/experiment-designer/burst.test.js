import { burstOf, timeParameters } from "./burst";

const params = { timeLapsePeriod: 0, numberOfImages: 5000 };

test("period 0 is a burst of frames, of a duration or until stopped", () => {
  expect(burstOf(params, true, 10)).toEqual({ stop: "frames", frames: 5000, seconds: 50 });
  expect(burstOf({ ...params, burstStop: "duration", burstDurationS: 30 }, true, 10))
    .toEqual({ stop: "duration", frames: 3000, seconds: 30 });
  expect(burstOf({ ...params, burstStop: "manual" }, true, 10).frames).toBeNull();
  expect(burstOf({ ...params, numberOfImages: 1 }, true, 10)).toBeNull();
  expect(burstOf({ ...params, timeLapsePeriod: 1, burstStop: "manual" }, true, 10)).toBeNull();
});

test("a switched-off Time tab sends a single time point", () => {
  const manual = { ...params, burstStop: "manual" };
  expect(timeParameters(manual, true)).toMatchObject({ numberOfImages: 5000, burstStop: "manual" });
  expect(timeParameters(manual, false)).toMatchObject({ numberOfImages: 1, burstStop: "frames" });
  expect(timeParameters({ ...manual, timeLapsePeriod: 2 }, true).burstStop).toBe("frames");
});

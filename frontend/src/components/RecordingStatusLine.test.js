import { recordingLines } from "./RecordingStatusLine";

const status = {
  running: true, received: 12345, target: null, targetSeconds: null, seconds: 60, fps: 205.4,
  lostCamera: 0, lostDisk: 0, lossless: true, queueFill: 0.01, error: null,
};
const texts = (change) => recordingLines({ ...status, ...change }).map((l) => l.text);

test("one line while every frame arrives, nothing without a recording", () => {
  expect(recordingLines(null)).toEqual([]);
  expect(texts({ running: false, received: 0 })).toEqual([]);
  expect(texts({})).toEqual(["12,345 frames · 205 fps · none lost"]);
  expect(texts({ target: 20000 })[0]).toContain("of 20,000");
});

test("lost frames, a slow disk and a polled camera are named", () => {
  const all = texts({ lostCamera: 3, lostDisk: 2, lossless: false, queueFill: 0.8, error: "disk full" });
  expect(all).toHaveLength(6);
  expect(all[0]).not.toContain("none lost");
  expect(all[1]).toContain("3 frames lost by the camera");
  expect(all[2]).toContain("2 frames lost because the disk");
  expect(all[5]).toBe("disk full");
});

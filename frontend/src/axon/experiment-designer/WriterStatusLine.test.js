import { writerLines } from "./WriterStatusLine";

test("says nothing while the writer keeps up", () => {
  expect(writerLines(null)).toEqual([]);
  expect(writerLines({ stitchedPending: 0, waitedForWriterS: 0.4, waitedForMemoryS: 0, errors: [] })).toEqual([]);
});

test("names the areas being written, the memory wait and the time lost", () => {
  const texts = writerLines({
    waitingForMemory: true, reserveMB: 512, framesQueued: 7,
    stitchedPending: 2, writing: "run_0_0_slide_0_A",
    waitedForWriterS: 12, waitedForMemoryS: 90, errors: ["area3: disk full"],
  }).map((l) => l.text);
  expect(texts).toEqual([
    "Imaging waits: free memory is below the 512 MB reserve until the writer catches up (7 frames queued).",
    "7 frames wait in memory to be written to disk.",
    "Writing 2 stitched images in the background (now run_0_0_slide_0_A). You can start the next run meanwhile.",
    "Imaging waited 12 s for the writer and 2 min for free memory in this run.",
    "Stitched image failed: area3: disk full",
  ]);
});

test("says how far the stitched image is and when the disk held the stage", () => {
  const lines = writerLines({
    framesQueued: 120, queuedMB: 2270, stitchedPending: 1, writing: "Area_1",
    writingProgress: 0.43, waitedForDiskS: 75, waitedForWriterS: 0, waitedForMemoryS: 0, errors: [],
  });
  expect(lines.map((l) => l.text)).toEqual([
    "120 frames (2.2 GB) wait in memory to be written to disk.",
    "Writing 1 stitched image in the background (now Area_1, 43 %). You can start the next run meanwhile.",
    "Imaging waited 1 min for the disk in this run.",
    "The disk is slower than the camera, so the stage waits. Fewer outputs (one format) or a USB SSD as data folder keep it moving.",
  ]);
  expect(lines[3].color).toBe("warning.main");
});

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
    "Writing 2 stitched images in the background (now run_0_0_slide_0_A).",
    "Imaging waited 12 s for the writer and 2 min for free memory in this run.",
    "Stitched image failed: area3: disk full",
  ]);
});

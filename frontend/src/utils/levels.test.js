import { autoLevels, followLevels, histogramOf } from "./levels";

// a dim 12-bit image: black level 100 to 119, a few bright pixels
const dim = Uint16Array.from({ length: 90000 }, (_, i) => (i % 3000 === 7 ? 900 : 100 + (i % 20)));

test("a dim image fills the histogram and Auto finds its levels", () => {
  const h = histogramOf(dim);
  expect(h.top).toBe(1023);
  expect(h.from).toBeLessThanOrEqual(100);
  expect(h.counts.reduce((a, b) => a + b)).toBe(90000);
  expect(autoLevels(h)).toEqual([100, 119]);
  expect(histogramOf(new Uint16Array(0))).toBeNull();
});

test("the histogram spans levels set outside the data", () => {
  expect(histogramOf(dim, [10, 1000]).from).toBe(0);
  expect(histogramOf(dim, [0, 65535]).to).toBeLessThanOrEqual(1023); // the full range does not count
});

test("Auto from the server's histogram, which comes without levels", () => {
  const counts = new Array(256).fill(0);
  counts[10] = 5000; // 100 to 102 counts
  counts[20] = 5000; // 120 to 122
  const [low, high] = autoLevels({ counts, from: 80, to: 592, top: 4095 });
  expect(low).toBe(100);
  expect(high).toBe(122);
  expect(autoLevels({ counts: new Array(256).fill(0), from: 0, to: 255 })).toBeNull();
});

test("levels follow noise smoothly and a change of the light at once", () => {
  expect(followLevels([100, 200], [110, 220])).toEqual([103, 206]);
  expect(followLevels([100, 200], [3000, 3400])).toEqual([3000, 3400]);
});

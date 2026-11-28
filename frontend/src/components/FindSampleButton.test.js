import { stepCount, sparkline } from "./FindSampleButton.jsx";

test("the step count matches the backend's positions()", () => {
  expect(stepCount(5660, 8160, 50)).toBe(51);
  expect(stepCount(15315, 15465, 2)).toBe(76);
  expect(stepCount(0, 100, 30)).toBe(4);
  expect(stepCount(10, 0, 1)).toBe(0);
  expect(stepCount(0, 10, 0)).toBe(0);
});

test("the sparkline spans the window and puts the sharpest sample on top", () => {
  const curve = [
    { z: 0, score: 1, phase: "sweep" },
    { z: 50, score: 4, phase: "sweep" },
    { z: 100, score: 2, phase: "sweep" },
    { z: 48, score: 9, phase: "refine" },
    { z: 75, score: null, phase: "sweep" },
  ];
  const { points, x } = sparkline(curve, 0, 100, 200, 50);
  expect(points).toBe("0.0,37.0 100.0,1.0 200.0,25.0");
  expect(x(25)).toBe(50);
});

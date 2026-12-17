import { umPerCameraPixel } from "./liveScale";

const objective = { fovX: 600, pixelsize: 0.2 };

test("a camera region does not change how large a pixel is", () => {
  const region = { sensorWidth: 512 };
  expect(umPerCameraPixel(objective, [3000, 3000], region)).toBeCloseTo(0.2);
  expect(umPerCameraPixel(objective, [1500, 1500], region)).toBeCloseTo(0.4); // 2x2 binned
});

test("without the size of the sensor: the frame's, else the objective's pixel size", () => {
  expect(umPerCameraPixel(objective, undefined, { sensorWidth: 3000 })).toBeCloseTo(0.2);
  expect(umPerCameraPixel({ pixelsize: 0.11 }, undefined, null)).toBe(0.11);
  expect(umPerCameraPixel({}, undefined, null)).toBeNull();
});

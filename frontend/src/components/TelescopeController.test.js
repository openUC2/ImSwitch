// The jog pad's reading of a drag (TelescopeController.jsx): the backend takes the angle
// counter-clockwise from the right, with up at 90 degrees.
import { padVector } from "./TelescopeController.jsx";

test("the drag's direction is the angle, counter-clockwise from the right", () => {
  expect(padVector(50, 0, 1).angle).toBeCloseTo(0);
  expect(padVector(0, 50, 1).angle).toBeCloseTo(90); // up
  expect(padVector(-50, 0, 1).angle).toBeCloseTo(180);
  expect(padVector(0, -50, 1).angle).toBeCloseTo(270); // down
});

test("the drag's length is the speed, with nothing in the middle", () => {
  expect(padVector(5, 0, 1).speed).toBe(0); // inside the dead zone
  expect(padVector(70, 0, 0.3).speed).toBeCloseTo(0.3); // at the rim: the fastest allowed
  expect(padVector(500, 0, 0.3).speed).toBeCloseTo(0.3); // beyond the rim
  const half = padVector(35, 0, 1).speed;
  expect(half).toBeGreaterThan(0.3);
  expect(half).toBeLessThan(0.5);
});

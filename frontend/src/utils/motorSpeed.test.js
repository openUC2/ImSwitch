import { speedText, toMmPerS, toStepsPerS } from "./motorSpeed";

const t = (text) => text;

test("motor steps/s and mm/s of a FRAME axis (0.3125 µm per step)", () => {
  expect(toMmPerS(80000, 0.3125)).toBe(25);
  expect(toStepsPerS(25, 0.3125)).toBe(80000);
  expect(toMmPerS(103001, 0.3125)).toBe(32.19);
  expect(toStepsPerS(0, 0.3125)).toBe(1); // a speed of 0 is refused by the stage
});

test("what is shown, also where the step size is not known", () => {
  expect(speedText(t, 20000, 0.3125)).toBe("6.25 mm/s");
  expect(speedText(t, 1000000, 0.3125, "s²")).toBe("312.5 mm/s²");
  expect(speedText(t, 20000, undefined)).toBe("20,000 steps/s");
  expect(speedText(t, 0, 0.3125)).toBe("0 mm/s");
});

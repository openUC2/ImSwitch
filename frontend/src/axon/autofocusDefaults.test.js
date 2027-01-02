import { autofocusForObjective, autofocusHint } from "./autofocusDefaults";

test("the autofocus step follows the depth of field of the objective", () => {
  const x4 = autofocusForObjective({ magnification: 4, NA: 0.1 });
  expect(Math.round(x4.dof)).toBe(61);
  expect(x4).toMatchObject({ step: 25, range: 300 });
  const x20 = autofocusForObjective({ magnification: 20, NA: 0.75 });
  expect(x20.dof).toBeCloseTo(1.14, 2);
  expect(x20).toMatchObject({ step: 0.5, range: 10 });
  expect(autofocusHint({ magnification: 20, NA: 0.75 }, x20)).toBe(
    "20x/0.75: depth of field 1.1 µm, so ±10 µm in 0.5 µm steps.",
  );
});

test("without a known objective there is no suggestion", () => {
  expect(autofocusForObjective({ magnification: 0, NA: 0 })).toBeNull();
  expect(autofocusForObjective()).toBeNull();
});

import {
  objectiveChoices,
  lowestMagnificationSlot,
  slotFieldOfView,
  prescanLight,
} from "./prescanSettings.js";

const frame = {
  currentObjective: 1,
  fovX: 409.5,
  fovY: 273.0,
  availableObjectivesNames: ["No Name", "20x Nikon"],
  availableObjectiveMagnifications: [4, 20],
  availableObjectivePixelSizes: [0.5962, 0.1333],
  slotConfigured: [true, true],
};

test("objective choices are labelled by magnification and name", () => {
  expect(objectiveChoices(frame)).toEqual([
    { slot: 0, label: "4x", magnification: 4 },
    { slot: 1, label: "20x Nikon", magnification: 20 },
  ]);
  expect(lowestMagnificationSlot(frame)).toBe(0);
  expect(lowestMagnificationSlot({})).toBeNull();
});

test("an unconfigured slot is not offered", () => {
  const state = { ...frame, slotConfigured: [false, true] };
  expect(objectiveChoices(state).map((c) => c.slot)).toEqual([1]);
});

test("the prescan objective's field, not the current one's, spaces the lines", () => {
  const { fovX, fovY } = slotFieldOfView(frame, 0);
  expect(fovY).toBeCloseTo(273.0 * (0.5962 / 0.1333), 1); // ~1221 µm at 4x
  expect(fovX).toBeCloseTo(409.5 * (0.5962 / 0.1333), 1);
  expect(slotFieldOfView(frame, 1)).toEqual({ fovX: 409.5, fovY: 273.0 });
  const noPixelSizes = { ...frame, availableObjectivePixelSizes: [0, 0] };
  expect(slotFieldOfView(noPixelSizes, 0).fovY).toBeCloseTo(273.0 * 5, 6);
});

test("the prescan light is the run's first enabled, lit channel", () => {
  const pv = { illuIntensities: [0, 800, 300], channelEnabledForExperiment: [true, true, true] };
  expect(prescanLight(pv, ["Laser", "LED", "UV"])).toEqual({ illumination: "LED", intensity: 800 });
  const off = { illuIntensities: [500], channelEnabledForExperiment: [false] };
  expect(prescanLight(off, ["LED"])).toEqual({});
  expect(prescanLight({}, undefined)).toEqual({});
});

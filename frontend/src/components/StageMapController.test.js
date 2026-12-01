import { viewSigns } from "./StageMapController";

// The Stage Map turns with the plate map: on a stage whose origin is at the
// front right the plate map is turned round, and the Stage Map has to show
// the same picture, or a tile appears on the opposite side of the screen.
describe("Stage Map orientation", () => {
  test("x right and y down by default", () => {
    expect(viewSigns({})).toEqual({ xs: 1, ys: 1 });
  });

  test("a flipped Y points up", () => {
    expect(viewSigns({ flipY: true })).toEqual({ xs: 1, ys: -1 });
  });

  test("turned round with the plate map, both axes reverse", () => {
    expect(viewSigns({ turn: true })).toEqual({ xs: -1, ys: -1 });
    expect(viewSigns({ turn: true, flipY: true })).toEqual({ xs: -1, ys: 1 });
  });
});

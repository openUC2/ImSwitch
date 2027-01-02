import { generateGridForBounds, keepGridOnFields, plannedPointsForAreas } from "./plannedFocusGrid";

// 7 x 7 raster of 1 mm fields; `keep` says which ones are scanned
const raster = (keep) => {
  const out = [];
  for (let iY = 0; iY < 7; iY++) {
    for (let iX = 0; iX < 7; iX++) {
      if (keep(iX, iY)) out.push({ x: 1000 * iX, y: 1000 * iY, iX, iY });
    }
  }
  return out;
};
const bounds = { minX: 0, maxX: 6000, minY: 0, maxY: 6000 };
const grid = generateGridForBounds(bounds, 3, 3, false);

describe("focus points of a hand-drawn area lie inside it", () => {
  // The same example as test_focus_points_stay_on_the_scanned_fields (backend):
  // the preview and the measurement must agree.
  const round = raster((x, y) => (x - 3) ** 2 + (y - 3) ** 2 <= 10);

  test("a round area: no point in the empty corners, all on inner fields", () => {
    expect(keepGridOnFields(grid, round)).toEqual([
      [2000, 1000], [3000, 1000], [4000, 1000],
      [1000, 3000], [3000, 3000], [5000, 3000],
      [1000, 4000], [3000, 5000], [5000, 4000],
    ]);
  });

  test("a filled rectangle keeps its grid", () => {
    expect(keepGridOnFields(grid, raster(() => true))).toEqual(grid);
  });

  test("a strip one field wide uses its own fields, each once", () => {
    expect(keepGridOnFields(grid, raster((x, y) => x === y))).toEqual([
      [0, 0], [1000, 1000], [3000, 3000], [4000, 4000], [6000, 6000],
    ]);
  });

  test("the plan of an area uses its fields", () => {
    const planned = plannedPointsForAreas(
      [{ areaId: "a", areaName: "A", bounds, positions: round }], [],
      { rows: 3, cols: 3, add_margin: false },
    );
    const fields = new Set(round.map((p) => `${p.x}|${p.y}`));
    expect(planned).toHaveLength(9);
    planned.forEach((p) => expect(fields.has(`${p.x}|${p.y}`)).toBe(true));
  });
});

import {
  SBS_HEIGHT_UM,
  SBS_WIDTH_UM,
  farWell,
  fieldGridPositions,
  layoutPickerValue,
  plateLayoutToWellLayout,
  turnCanvasPoint,
  wellPoint,
  coverageScale,
} from "./plateLayout";

// A 2 x 3 corner of a plate as getPlateLayout sends it (stage µm)
const backend = {
  name: "Corning 384 Well Plate",
  labwareLoadName: "corning_384_wellplate_112ul_flat",
  width: 127760,
  height: 85480,
  firstWell: "A1",
  placement: { a1: [115630, 76490], angle_deg: 180, calibrated: false },
  wells: [
    { id: "A1", x: 115630, y: 76490, shape: "circle", radius: 1650, row: 0, col: 0 },
    { id: "A2", x: 111130, y: 76490, shape: "circle", radius: 1650, row: 0, col: 1 },
    { id: "A3", x: 106630, y: 76490, shape: "circle", radius: 1650, row: 0, col: 2 },
    { id: "B1", x: 115630, y: 71990, shape: "circle", radius: 1650, row: 1, col: 0 },
    { id: "B2", x: 111130, y: 71990, shape: "circle", radius: 1650, row: 1, col: 1 },
    { id: "B3", x: 106630, y: 71990, shape: "rectangle", width: 3000, height: 2000, row: 1, col: 2 },
  ],
};

describe("plate layouts from the backend", () => {
  test("keep stage µm, the plate and its placement", () => {
    const layout = plateLayoutToWellLayout(backend);
    expect(layout.labwareLoadName).toBe("corning_384_wellplate_112ul_flat");
    expect(layout.wells[0]).toMatchObject({ id: "A1", name: "A1", x: 115630, shape: "circle", radius: 1650 });
    expect(layout.wells[5]).toMatchObject({ shape: "rectangle", width: 3000, height: 2000 });
    expect(layout.placement.angle_deg).toBe(180);
    expect(layoutPickerValue(layout)).toBe("labware:corning_384_wellplate_112ul_flat");
    expect(layoutPickerValue({ name: "Blank" })).toBe("Blank");
  });

  test("a small labware still gets a plate-sized map", () => {
    const slide = plateLayoutToWellLayout({ ...backend, width: 75500, height: 25500 });
    expect([slide.width, slide.height]).toEqual([SBS_WIDTH_UM, SBS_HEIGHT_UM]);
  });

  test("the far well is the last of the first row", () => {
    expect(farWell(plateLayoutToWellLayout(backend))).toBe("B3");
    const firstRow = plateLayoutToWellLayout({ ...backend, wells: backend.wells.slice(0, 3) });
    expect(farWell(firstRow)).toBe("A3");
  });
});

describe("what a well becomes", () => {
  const well = plateLayoutToWellLayout(backend).wells[0];

  test("its centre", () => {
    const p = wellPoint(well, { mode: "centre", z: 12, condition: "DMSO", loadName: "plate" });
    expect(p).toMatchObject({ x: 115630, y: 76490, z: 12, shape: "", wellId: "A1", name: "A1",
      conditionLabel: "DMSO", labwareLoadName: "plate", areaType: "well" });
    expect(p.fieldGrid).toBeUndefined();
  });

  test("a grid of fields around the centre", () => {
    expect(wellPoint(well, { mode: "grid", grid: 3 }).fieldGrid).toEqual({ nx: 3, ny: 3 });
    expect(wellPoint(well, { mode: "grid", grid: 1 }).fieldGrid).toBeUndefined();
  });

  test("the whole well, round or square", () => {
    expect(wellPoint(well, { mode: "whole" })).toMatchObject({ shape: "circle", circleRadiusX: 1650 });
    expect(wellPoint(well, { mode: "whole", cupShape: "rectangle" })).toMatchObject({
      shape: "rectangle", rectPlusX: 1650, rectMinusY: 1650 });
    const slot = plateLayoutToWellLayout(backend).wells[5];
    expect(wellPoint(slot, { mode: "whole" })).toMatchObject({ shape: "rectangle", rectPlusX: 1500, rectPlusY: 1000 });
  });
});

describe("coverage", () => {
  // Squid's well coverage: a centred share of the well's area, so the radius
  // (or each half side) shrinks with the square root of the share.
  const round = { id: "A1", x: 0, y: 0, shape: "circle", radius: 1650 };
  const square = { id: "A1", x: 0, y: 0, shape: "rectangle", width: 3400, height: 3400 };

  test("100 % is the whole well", () => {
    expect(wellPoint(round, { mode: "whole", coverage: 100 })).toMatchObject({ circleRadiusX: 1650 });
    expect(coverageScale()).toBe(1);
  });

  test("a quarter of the area is half the radius", () => {
    expect(wellPoint(round, { mode: "whole", coverage: 25 })).toMatchObject({
      circleRadiusX: 825, circleRadiusY: 825 });
    expect(wellPoint(square, { mode: "whole", coverage: 25 })).toMatchObject({
      shape: "rectangle", rectPlusX: 850, rectMinusY: 850 });
  });

  test("stays between 1 and 100 %", () => {
    expect(coverageScale(400)).toBe(1);
    expect(coverageScale(0.01)).toBeCloseTo(0.1);
    expect(wellPoint(round, { mode: "centre", coverage: 25 }).circleRadiusX).toBeUndefined();
  });
});

describe("field grids", () => {
  test("are centred on the well, row by row", () => {
    const pts = fieldGridPositions({ x: 100, y: 200, fieldGrid: { nx: 2, ny: 2 } }, 10, 20);
    expect(pts).toEqual([
      { x: 95, y: 190, iX: 0, iY: 0 },
      { x: 105, y: 190, iX: 1, iY: 0 },
      { x: 95, y: 210, iX: 0, iY: 1 },
      { x: 105, y: 210, iX: 1, iY: 1 },
    ]);
    const odd = fieldGridPositions({ x: 0, y: 0, fieldGrid: { nx: 3, ny: 3 } }, 5, 5);
    expect(odd).toHaveLength(9);
    expect(odd[4]).toEqual({ x: 0, y: 0, iX: 1, iY: 1 });
    expect(fieldGridPositions({ x: 0, y: 0 }, 5, 5)).toEqual([]);
  });

  test("are tiled by the scan with the field of view at scan time", () => {
    // eslint-disable-next-line global-require
    const { calculateScanCoordinates } = require("./CoordinateCalculator");
    const experimentState = {
      pointList: [{ id: "w", name: "B2", x: 5000, y: 6000, z: 0, shape: "", wellId: "B2",
        labwareLoadName: "plate", conditionLabel: "DMSO", fieldGrid: { nx: 2, ny: 2 } }],
      parameterValue: { is_snakescan: false, overlapWidth: 0.1, overlapHeight: 0.1 },
      wellLayout: { wells: [] },
    };
    const scan = calculateScanCoordinates(experimentState, { fovX: 1000, fovY: 500 }, {});
    expect(scan.scanAreas).toHaveLength(1);
    const area = scan.scanAreas[0];
    expect(area).toMatchObject({ wellId: "B2", areaType: "well", labwareLoadName: "plate",
      conditionLabel: "DMSO" });
    const xs = [...new Set(area.positions.map((p) => p.x))].sort((a, b) => a - b);
    const ys = [...new Set(area.positions.map((p) => p.y))].sort((a, b) => a - b);
    expect(xs).toEqual([4550, 5450]);    // 900 µm apart: 1000 µm field, 10 % overlap
    expect(ys).toEqual([5775, 6225]);
  });
});

test("a turned map turns its points back", () => {
  const p = { x: 30, y: 40 };
  expect(turnCanvasPoint(p, 800, 500, 180)).toEqual({ x: 770, y: 460 });
  expect(turnCanvasPoint(turnCanvasPoint(p, 800, 500, 180), 800, 500, 180)).toEqual(p);
  expect(turnCanvasPoint(p, 800, 500, 0)).toBe(p);
});

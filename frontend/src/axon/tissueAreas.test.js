import { replacedByTissue, slideSlots, tissueAreaPoints } from "./tissueAreas";
import { wellLayoutDevelopment, isRectInsideRect, isCircleInsideRect } from "./WellSelectorUtils";
import { plannedPointsForAreas } from "./experiment-designer/plannedFocusGrid";
import { loopsBounds, tissueScanArea } from "./areaBrush";

// Prescan strips over slots 2 and 3 of the Heidstar layout (x 34900..91900).
const strips = Array.from({ length: 10 }, (_, i) => ({
  x: 63400,
  y: 3600 + 7400 * i + 3700,
  widthUm: 57000,
  heightUm: 7400,
}));

describe("tissue areas from detectTissue", () => {
  test("only the slide slots the prescan covers are searched", () => {
    const slots = slideSlots(wellLayoutDevelopment, strips);
    expect(slots.map((s) => s.id)).toEqual(["Slide2", "Slide3"]);
    expect(slots[0]).toMatchObject({ minX: 34900, maxX: 61900, minY: 3600, maxY: 77600 });
    expect(slideSlots(wellLayoutDevelopment, [])).toEqual([]);
  });

  test("every region becomes one freehand area with its outline, tiles and focus points", () => {
    const res = {
      slides: [
        {
          id: "Slide2",
          name: "Slide2",
          ink: [{ polygon: [], areaMm2: 2 }],
          blank: { x: 50000, y: 60000, clearanceUm: 3000 },
          warnings: ["No clear glass on this slide for the flat-field reference."],
          regions: [
            {
              id: "tissue1",
              bounds: { minX: 40000, maxX: 44000, minY: 20000, maxY: 23000 },
              scanPolygon: [[39000, 19000], [45000, 19000], [45000, 24000], [39000, 24000]],
              outlines: [[[40000, 20000], [44000, 20000], [44000, 23000]]],
              focusPoints: [{ x: 42000, y: 21500 }],
            },
          ],
        },
      ],
    };
    const { points, ink, blank, warnings } = tissueAreaPoints(res, {
      fovX: 1830, fovY: 1220, overlap: 0.1, z: 7300, stamp: 1,
    });
    expect(ink).toBe(1);
    expect(blank).toEqual({ x: 50000, y: 60000 });
    expect(warnings).toEqual([]);                       // the glass warning is not news here
    expect(points).toHaveLength(1);
    const p = points[0];
    expect(p).toMatchObject({ name: "Slide2_tissue1", areaType: "free_scan", z: 7300, x: 42000, y: 21500 });
    expect(p.groupId).toBe(p.areaId);                   // one scan area, id = groupId
    expect(p.areaId.startsWith("tissue_")).toBe(true);
    // The scan outline is the tissue grown for this field (400 µm + 0.71 of a
    // 1647 µm step), not the backend's outline for the objective in the beam.
    const reach = 400 + 0.71 * 1830 * 0.9;
    const b = loopsBounds(p.polygons);
    expect(b.minX).toBeCloseTo(40000 - reach, -2);
    expect(b.maxY).toBeCloseTo(23000 + reach, -2);
    expect(p.neighborPointList.length).toBeGreaterThan(4);
    expect(p.focusPoints).toEqual([{ x: 42000, y: 21500 }]);
    // the tissue itself, for the plate map (the scan polygon adds a margin)
    expect(p.tissueOutlines).toEqual([
      [{ x: 40000, y: 20000 }, { x: 44000, y: 20000 }, { x: 44000, y: 23000 }],
    ]);
  });

  test("tissue replaces earlier tissue areas and the slide-wide selection, nothing else", () => {
    const slot = { minX: 34900, maxX: 61900, minY: 3600, maxY: 77600 };
    const list = [
      { areaId: "tissue_Slide2_1_5", x: 1, y: 1 },                                  // earlier tissue
      { x: 48400, y: 40600, rectPlusX: 13000, rectMinusX: 13000, rectPlusY: 36000, rectMinusY: 36000 },
      { x: 48400, y: 40600, wellMode: "center_only" },                             // the slide as a well
      { x: 45000, y: 30000 },                                                        // a point the user set
      { x: 10000, y: 30000, rectPlusX: 13000, rectMinusX: 13000, rectPlusY: 36000, rectMinusY: 36000 },
    ];
    expect(replacedByTissue(list, [slot])).toEqual([0, 1, 2]);
    // one area drawn over two slides (its centre between them) goes as well
    const slot3 = { minX: 64900, maxX: 91900, minY: 3600, maxY: 77600 };
    const overBoth = { x: 63400, y: 40600, rectPlusX: 28500, rectMinusX: 28500, rectPlusY: 37000, rectMinusY: 37000 };
    expect(replacedByTissue([overBoth], [slot, slot3])).toEqual([0]);
  });

  test("the focus plan uses an area's own points instead of a grid over its bounds", () => {
    const areas = [
      { areaId: "tissue_A", areaName: "A", bounds: { minX: 0, maxX: 1000, minY: 0, maxY: 1000 } },
      { areaId: "area_1", areaName: "B", bounds: { minX: 0, maxX: 1000, minY: 0, maxY: 1000 } },
    ];
    const pointList = [{ groupId: "tissue_A", focusPoints: [{ x: 10, y: 20 }, { x: 30, y: 40 }] }];
    const planned = plannedPointsForAreas(areas, pointList, { rows: 2, cols: 2, add_margin: false });
    expect(planned.filter((p) => p.groupId === "tissue_A")).toEqual([
      { x: 10, y: 20, groupId: "tissue_A", groupName: "A" },
      { x: 30, y: 40, groupId: "tissue_A", groupName: "A" },
    ]);
    expect(planned.filter((p) => p.groupId === "area_1")).toHaveLength(4);
  });
});

describe("scan areas keep the group id of a single freehand point", () => {
  test("a tissue area's scan area is called by its groupId", () => {
    // eslint-disable-next-line global-require
    const { calculateScanCoordinates } = require("./CoordinateCalculator");
    const polygon = [{ x: 0, y: 0 }, { x: 4000, y: 0 }, { x: 4000, y: 3000 }, { x: 0, y: 3000 }];
    const experimentState = {
      pointList: [{ id: "p1", x: 2000, y: 1500, z: 0, name: "Slide2_tissue1", shape: "",
                    areaId: "tissue_Slide2_1_9", groupId: "tissue_Slide2_1_9", polygon,
                    neighborPointList: [] }],
      parameterValue: { is_snakescan: true },
      wellLayout: { wells: [] },
    };
    const scan = calculateScanCoordinates(experimentState, { fovX: 1000, fovY: 1000 },
                                          { areaSelectOverlap: 0 });
    expect(scan.scanAreas.map((a) => a.areaId)).toEqual(["tissue_Slide2_1_9"]);
  });
});

describe("the WELL tool selects a slide by a click inside it", () => {
  test("a click (no drag) inside a rectangular well selects it, like a round one", () => {
    // slide 2 of the Heidstar layout: centre 48400 / 40600, 27 x 74 mm
    expect(isRectInsideRect(48400, 40600, 27000, 74000, 45000, 30000, 45000, 30000)).toBe(true);
    expect(isCircleInsideRect(0, 0, 3000, 100, 100, 100, 100)).toBe(true);
    // a drag across part of it, without one of its corners, selects it too
    expect(isRectInsideRect(48400, 40600, 27000, 74000, 40000, 30000, 56000, 50000)).toBe(true);
    // a click beside it does not
    expect(isRectInsideRect(48400, 40600, 27000, 74000, 63000, 30000, 63000, 30000)).toBe(false);
  });
});

// A 2 x 2 mm piece of tissue at (x0, y0), as detectTissue returns a region.
const region = (id, x0, y0) => ({
  id,
  bounds: { minX: x0, maxX: x0 + 2000, minY: y0, maxY: y0 + 2000 },
  scanPolygon: [[x0 - 3000, y0 - 3000], [x0 + 5000, y0 - 3000], [x0 + 5000, y0 + 5000], [x0 - 3000, y0 + 5000]],
  outlines: [[[x0, y0], [x0 + 2000, y0], [x0 + 2000, y0 + 2000], [x0, y0 + 2000]]],
  focusPoints: [{ x: x0 + 1000, y: y0 + 1000 }],
});
const AT_4X = { fovX: 1831.5, fovY: 1221, overlap: 0, stamp: 1 };
const AT_20X = { fovX: 370.8, fovY: 247.2, overlap: 0, stamp: 1 };

describe("detected regions are scanned with the margin of the objective that scans", () => {
  test("a region found with the 4x in the beam keeps ~0.7 mm, not ~1.7 mm, at 20x", () => {
    const res = { slides: [{ id: "Slide2", name: "Slide2", regions: [region("t1", 40000, 20000)] }] };
    const at4x = tissueAreaPoints(res, AT_4X).points[0];
    const at20x = tissueScanArea(at4x, AT_20X);           // the objective changed
    expect(loopsBounds(at4x.polygons).minX).toBeCloseTo(40000 - (400 + 0.71 * 1831.5), -2);
    expect(loopsBounds(at20x.polygons).minX).toBeCloseTo(40000 - (400 + 0.71 * 370.8), -2);
    expect(at20x.tissueOutlines).toEqual(at4x.tissueOutlines);
    expect(tissueScanArea(at20x, AT_20X)).toBe(at20x);     // already grown for this field
  });

  test("regions whose scan outlines meet become one area", () => {
    // 3.2 mm apart: two regions for the backend (merge 3 mm), but the 4x
    // step grows their outlines into each other; the 20x one does not.
    const res = {
      slides: [{ id: "Slide2", name: "Slide2", regions: [region("t1", 40000, 20000), region("t2", 45200, 20000)] }],
    };
    const at4x = tissueAreaPoints(res, AT_4X).points;
    expect(at4x).toHaveLength(1);
    expect(at4x[0].name).toBe("Slide2_tissue1");
    expect(at4x[0].tissueOutlines).toHaveLength(2);
    expect(at4x[0].focusPoints).toHaveLength(2);
    expect(tissueAreaPoints(res, AT_20X).points).toHaveLength(2);
  });
});

describe("overlapping areas are scanned as one, each field once", () => {
  const square = (x0, y0, s) => [
    { x: x0, y: y0 }, { x: x0 + s, y: y0 }, { x: x0 + s, y: y0 + s }, { x: x0, y: y0 + s },
  ];
  const tissue = (name, x0) => ({
    id: name, name, x: x0 + 1000, y: 1000, z: 0, shape: "", areaType: "free_scan",
    areaId: `tissue_${name}`, groupId: `tissue_${name}`,
    tissueOutlines: [square(x0, 0, 2000)], polygon: square(x0 - 3000, -3000, 8000), neighborPointList: [],
  });

  test("two tissue areas grown into each other and a rectangle over one of them", () => {
    // eslint-disable-next-line global-require
    const { calculateScanCoordinates } = require("./CoordinateCalculator");
    const rect = {
      id: "r", name: "Drawn", x: 6300, y: 1000, z: 0, shape: "rectangle",
      rectPlusX: 1500, rectMinusX: 1500, rectPlusY: 1000, rectMinusY: 1000,
    };
    const single = { id: "s", name: "Single", x: 50000, y: 0, z: 0, shape: "" };
    const experimentState = {
      pointList: [tissue("A", 0), tissue("B", 2500), rect, single],
      parameterValue: { is_snakescan: true },
      wellLayout: { wells: [] },
    };
    const scan = calculateScanCoordinates(experimentState, { fovX: 400, fovY: 300 }, { areaSelectOverlap: 0 });
    expect(scan.metadata.joinedAreas.map((g) => g.names)).toEqual([["A", "B", "Drawn"]]);
    expect(scan.scanAreas.map((a) => a.areaName).sort()).toEqual(["A", "Single"]);
    const joined = scan.scanAreas.find((a) => a.areaName === "A");
    const keys = joined.positions.map((p) => `${p.x.toFixed(3)}|${p.y.toFixed(3)}`);
    expect(new Set(keys).size).toBe(keys.length);           // no field twice
    // Every field each area would take alone is covered by a field of the joined one.
    const alone = tissueScanArea(tissue("B", 2500), { fovX: 400, fovY: 300, overlap: 0 }).neighborPointList;
    alone.forEach((p) => {
      expect(joined.positions.some((q) => Math.abs(q.x - p.x) <= 200 && Math.abs(q.y - p.y) <= 150)).toBe(true);
    });
  });

  test("areas that do not overlap stay apart", () => {
    // eslint-disable-next-line global-require
    const { calculateScanCoordinates } = require("./CoordinateCalculator");
    const experimentState = {
      pointList: [tissue("A", 0), tissue("B", 9000)],
      parameterValue: { is_snakescan: true },
      wellLayout: { wells: [] },
    };
    const scan = calculateScanCoordinates(experimentState, { fovX: 400, fovY: 300 }, { areaSelectOverlap: 0 });
    expect(scan.metadata.joinedAreas).toBeUndefined();
    expect(scan.scanAreas).toHaveLength(2);
  });
});

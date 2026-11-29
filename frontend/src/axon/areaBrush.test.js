import {
  insideLoops,
  loopArea,
  loopsBounds,
  regionLoops,
  brushTarget,
  createMask,
  maskFromLoops,
  paintDisc,
  paintSegment,
  dilate,
  maskLoops,
  maskIsEmpty,
  openMask,
  areaMask,
  brushedArea,
  tissueScanArea,
  loopsOverlap,
  absorbOverlapping,
  mergeAreas,
  mergeOverlappingAreas,
  joinOverlappingAreas,
} from "./areaBrush.js";
import {
  generateAreasScanPositions,
  generateLoopsScanPositions,
  regionScanPositions,
} from "./WellSelectorUtils.js";

const square = (x0, y0, s) => [
  { x: x0, y: y0 },
  { x: x0 + s, y: y0 },
  { x: x0 + s, y: y0 + s },
  { x: x0, y: y0 + s },
];
const count = (mask) => mask.data.reduce((n, v) => n + v, 0);

test("loops follow the even-odd rule", () => {
  const loops = [square(0, 0, 100), square(40, 40, 20)];
  expect(insideLoops({ x: 10, y: 10 }, loops)).toBe(true);
  expect(insideLoops({ x: 50, y: 50 }, loops)).toBe(false); // in the hole
  expect(insideLoops({ x: 150, y: 50 }, loops)).toBe(false);
  expect(loopArea(square(0, 0, 100))).toBe(10000);
});

test("a rectangle or circle area is brushed as its outline", () => {
  const rect = { x: 100, y: 50, shape: "rectangle", rectPlusX: 20, rectMinusX: 20, rectPlusY: 10, rectMinusY: 10 };
  expect(loopsBounds(regionLoops(rect))).toEqual({ minX: 80, minY: 40, maxX: 120, maxY: 60 });
  const circle = { x: 0, y: 0, shape: "circle", circleRadiusX: 50, circleRadiusY: 50 };
  expect(regionLoops(circle)[0].length).toBe(64);
  expect(regionLoops({ x: 0, y: 0, shape: "" })).toEqual([]);
});

test("a stroke edits the area it starts in, or the nearest within reach", () => {
  const list = [{ polygon: square(0, 0, 1000) }, { polygon: square(2000, 0, 1000) }];
  expect(brushTarget(list, { x: 500, y: 500 })).toBe(0);
  expect(brushTarget(list, { x: 2500, y: 500 })).toBe(1);
  expect(brushTarget(list, { x: 1100, y: 500 })).toBe(-1);
  expect(brushTarget(list, { x: 1100, y: 500 }, 200)).toBe(0);
  expect(brushTarget(list, { x: 1900, y: 500 }, 200)).toBe(1);
});

test("a square rasterizes to its cells and traces back to itself", () => {
  const mask = maskFromLoops([square(0, 0, 200)], 20);
  expect(count(mask)).toBe(100);
  const loops = maskLoops(mask);
  expect(loops).toHaveLength(1);
  expect(loopArea(loops[0])).toBeCloseTo(40000, -2);
  expect(loopsBounds(loops)).toEqual({ minX: 0, minY: 0, maxX: 200, maxY: 200 });
});

test("adding outside the mask grows it; erasing a hole leaves two loops", () => {
  let mask = maskFromLoops([square(0, 0, 1000)], 20);
  mask = paintDisc(mask, 1100, 500, 150, 1); // a bump over the right edge
  expect(insideLoops({ x: 1200, y: 500 }, maskLoops(mask))).toBe(true);
  mask = paintDisc(mask, 500, 500, 150, 0); // a hole in the middle
  const loops = maskLoops(mask);
  expect(loops).toHaveLength(2);
  expect(insideLoops({ x: 500, y: 500 }, loops)).toBe(false);
  expect(insideLoops({ x: 200, y: 200 }, loops)).toBe(true);
  // A dab clear of the area is a piece of its own, still the same area.
  expect(maskLoops(paintDisc(mask, 1500, 500, 100, 1))).toHaveLength(3);
});

test("a fast drag paints a gapless stroke", () => {
  const mask = paintSegment(createMask({ minX: 0, minY: 0, maxX: 2000, maxY: 200 }, 20), { x: 100, y: 100 }, { x: 1900, y: 100 }, 50, 1);
  const loops = maskLoops(mask);
  expect(loops).toHaveLength(1);
  expect(insideLoops({ x: 1000, y: 100 }, loops)).toBe(true);
});

test("cells that only touch at a corner trace as two loops", () => {
  const mask = createMask({ minX: 0, minY: 0, maxX: 80, maxY: 80 }, 20);
  const at = (c, r) => { mask.data[r * mask.w + c] = 1; };
  [[0, 0], [1, 0], [0, 1], [1, 1], [2, 2], [3, 2], [2, 3], [3, 3]].forEach(([c, r]) => at(c, r));
  expect(maskLoops(mask)).toHaveLength(2);
});

test("growing by r reaches r and not further", () => {
  const mask = maskFromLoops([square(0, 0, 200)], 20);
  const grown = dilate(mask, 100);
  const loops = maskLoops(grown);
  expect(insideLoops({ x: 100, y: -80 }, loops)).toBe(true);
  expect(insideLoops({ x: 100, y: -130 }, loops)).toBe(false);
  expect(insideLoops({ x: -60, y: -60 }, loops)).toBe(true); // corner: 85 µm away
  expect(insideLoops({ x: -90, y: -90 }, loops)).toBe(false); // corner: 127 µm away
});

test("several loops tile with the even-odd rule", () => {
  const loops = [square(0, 0, 1000), square(400, 400, 200)];
  const tiles = generateLoopsScanPositions(loops, 100, 100, 0);
  expect(tiles.some((t) => t.x === 500 && t.y === 500)).toBe(false);
  expect(tiles.some((t) => t.x === 100 && t.y === 100)).toBe(true);
  expect(regionScanPositions({ polygons: loops }, 100, 100, 0)).toEqual(tiles);
  expect(regionScanPositions({ polygon: loops[0] }, 100, 100, 0).length).toBe(tiles.length + 4);
});

const tissueArea = () => ({
  id: "a",
  name: "Slot1_tissue1",
  x: 500,
  y: 500,
  z: 15400,
  areaType: "free_scan",
  areaId: "tissue_Slot1_1_1",
  polygon: square(-400, -400, 1800),
  tissueOutlines: [square(0, 0, 1000)],
  focusPoints: [{ x: 200, y: 200 }, { x: 800, y: 800 }],
});
const fov = { fovX: 400, fovY: 270, overlap: 0 };

test("erasing tissue shrinks the scan area and drops focus points there", () => {
  const point = tissueArea();
  let mask = areaMask(point);
  mask = paintSegment(mask, { x: 700, y: -100 }, { x: 700, y: 1100 }, 400, 0); // x 300..1100
  const out = brushedArea(point, mask, { ...fov, tissue: true });
  const tissue = loopsBounds(out.tissueOutlines);
  expect(tissue.maxX).toBeLessThanOrEqual(320); // the eraser's edge, to a cell
  expect(out.focusPoints).toEqual([{ x: 200, y: 200 }]);
  // The scan outline is the tissue grown by 400 µm + 0.71 of a 400 µm step.
  expect(loopsBounds(out.polygons).maxX).toBeCloseTo(tissue.maxX + 400 + 0.71 * 400, -2);
  expect(out.neighborPointList.length).toBeGreaterThan(0);
  expect(out.neighborPointList.every((t) => t.z === 15400)).toBe(true);
  expect(out.areaId).toBe(point.areaId);
});

test("erasing up to the tissue edge leaves no sliver to hold the scan outline", () => {
  const point = tissueArea();
  // A vertical stroke whose edge falls exactly on the tissue's right edge (x 1000).
  const mask = paintSegment(areaMask(point), { x: 500, y: -200 }, { x: 500, y: 1200 }, 500, 0);
  expect(maskIsEmpty(mask)).toBe(true);
  const half = paintSegment(areaMask(point), { x: 750, y: -200 }, { x: 750, y: 1200 }, 250, 0);
  const out = brushedArea(point, half, { ...fov, tissue: true });
  expect(out.tissueOutlines).toHaveLength(1);
  expect(loopsBounds(out.tissueOutlines).maxX).toBe(500);
  expect(loopsBounds(out.polygons).maxX).toBeCloseTo(500 + 400 + 0.71 * 400, -2);
});

test("an eraser that just misses the edge leaves no sliver after the clean-up", () => {
  const point = tissueArea();
  // The stroke's edge stops 20 µm short of the tissue edge (x 1000): one cell column stays.
  const mask = paintSegment(areaMask(point), { x: 480, y: -200 }, { x: 480, y: 1200 }, 500, 0);
  expect(maskLoops(mask)).toHaveLength(1);
  openMask(mask, { minX: -20, minY: -700, maxX: 980, maxY: 1700 });
  expect(maskIsEmpty(mask)).toBe(true);
});

test("the clean-up stays inside the stroke's box", () => {
  const mask = createMask({ minX: 0, minY: 0, maxX: 2000, maxY: 400 }, 20);
  paintSegment(mask, { x: 100, y: 200 }, { x: 600, y: 200 }, 15, 1); // a thin line, left
  paintSegment(mask, { x: 1400, y: 200 }, { x: 1900, y: 200 }, 15, 1); // and one on the right
  openMask(mask, { minX: 1300, minY: 0, maxX: 2000, maxY: 400 });
  const loops = maskLoops(mask);
  expect(loops).toHaveLength(1);
  expect(loopsBounds(loops).maxX).toBeLessThan(700);
});

test("erasing everything removes the area", () => {
  const point = tissueArea();
  const mask = paintDisc(areaMask(point), 500, 500, 2000, 0);
  expect(maskIsEmpty(mask)).toBe(true);
  expect(brushedArea(point, mask, { ...fov, tissue: true })).toBeNull();
});

test("a hand-drawn area is brushed without a margin", () => {
  const point = { id: "b", x: 500, y: 500, z: 0, polygon: square(0, 0, 1000), neighborPointList: [] };
  const mask = paintDisc(areaMask(point), 1000, 500, 200, 1);
  const out = brushedArea(point, mask, { ...fov, tissue: false });
  expect(loopsBounds(out.polygons).maxX).toBeCloseTo(1200, -2);
  expect(out.tissueOutlines).toBeUndefined();
});

// --------------------------------------------------------------------------- //
// Overlapping areas
// --------------------------------------------------------------------------- //
const FIELD_20X = { fovX: 400, fovY: 300, overlap: 0 };
const tissueOf = (name, loops) => ({ name, z: 0, shape: "", tissueOutlines: loops, focusPoints: [] });

test("overlap is ground in common, not touching outlines or a piece in a hole", () => {
  const a = [square(0, 0, 100)];
  expect(loopsOverlap(a, [square(50, 50, 100)])).toBe(true);
  expect(loopsOverlap(a, [square(100, 0, 100)])).toBe(false); // edge to edge
  expect(loopsOverlap(a, [square(200, 0, 100)])).toBe(false);
  expect(loopsOverlap([square(0, 0, 300), square(100, 100, 100)], [square(120, 120, 60)])).toBe(false);
  expect(loopsOverlap(a, [square(0, 0, 100)])).toBe(true);   // the same area twice
});

test("painting one tissue area into another joins them: one area, both tissues", () => {
  const a = tissueScanArea(tissueOf("A", [square(0, 0, 1000)]), FIELD_20X);
  const b = tissueScanArea(tissueOf("B", [square(1200, 0, 1000)]), FIELD_20X);
  const far = tissueScanArea(tissueOf("Far", [square(9000, 0, 1000)]), FIELD_20X);
  const list = [a, b, far];
  // A grown by a stroke towards B: their outlines (0.68 mm reach each) now meet.
  const { area, absorbed } = absorbOverlapping(list, 0, a, FIELD_20X);
  expect(absorbed).toEqual([1]);
  expect(area.name).toBe("A");
  expect(loopsBounds(area.tissueOutlines)).toMatchObject({ minX: 0, maxX: 2200 });
  const keys = area.neighborPointList.map((p) => `${p.x}|${p.y}`);
  expect(new Set(keys).size).toBe(keys.length);
  expect(mergeOverlappingAreas(list, FIELD_20X).map((p) => p.name)).toEqual(["A", "Far"]);
});

test("a drawn area over tissue is not merged on the map but tiled together at Start", () => {
  const tissue = tissueScanArea(tissueOf("T", [square(0, 0, 1000)]), FIELD_20X);
  const drawn = { name: "D", x: 1500, y: 500, z: 0, shape: "rectangle", rectPlusX: 800, rectMinusX: 800, rectPlusY: 500, rectMinusY: 500 };
  expect(mergeAreas(tissue, [drawn], FIELD_20X)).toBeNull();
  const { points, joined } = joinOverlappingAreas([tissue, drawn], FIELD_20X);
  expect(points).toHaveLength(1);
  expect(joined).toEqual([{ name: "T", names: ["T", "D"], tiles: points[0].neighborPointList.length }]);
  expect(points[0].polygon).toBeUndefined();          // the run takes these tiles as they are
  const keys = points[0].neighborPointList.map((p) => `${p.x}|${p.y}`);
  expect(new Set(keys).size).toBe(keys.length);
});

test("the union grid tiles one area exactly like the loop tiler", () => {
  const loops = [square(0, 0, 2000), square(500, 500, 400)];
  expect(generateAreasScanPositions([loops], 400, 300, 0.1)).toEqual(generateLoopsScanPositions(loops, 400, 300, 0.1));
});

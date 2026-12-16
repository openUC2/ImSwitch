// Rows unchecked in the position list stay in the list but are not scanned:
// not in the scan areas, the tile count, the joined areas or the focus points.
import { calculateScanCoordinates, isScanned, scannedPoints } from "./CoordinateCalculator";
import { computePlannedFocusPoints } from "./experiment-designer/plannedFocusGrid";
import { computeSummary } from "./experiment-designer/ExperimentSummary";
import reducer, { setPointList, setPointsExcluded } from "../state/slices/ExperimentSlice";

const square = (x0, y0, s) => [
  { x: x0, y: y0 }, { x: x0 + s, y: y0 }, { x: x0 + s, y: y0 + s }, { x: x0, y: y0 + s },
];
const tissue = (name, x0, extra = {}) => ({
  id: name, name, x: x0 + 1000, y: 1000, z: 0, shape: "", areaType: "free_scan",
  areaId: `tissue_${name}`, groupId: `tissue_${name}`,
  tissueOutlines: [square(x0, 0, 2000)], polygon: square(x0 - 3000, -3000, 8000), neighborPointList: [],
  ...extra,
});
const rect = (name, x, extra = {}) => ({
  id: name, name, x, y: 0, z: 0, shape: "rectangle",
  rectPlusX: 1000, rectMinusX: 1000, rectPlusY: 500, rectMinusY: 500, ...extra,
});
const single = (name, x, extra = {}) => ({ id: name, name, x, y: 0, z: 0, shape: "", ...extra });

const scan = (pointList) =>
  calculateScanCoordinates(
    { pointList, parameterValue: { is_snakescan: true }, wellLayout: { wells: [] } },
    { fovX: 400, fovY: 300 },
    { areaSelectOverlap: 0 },
  );

describe("which rows are scanned", () => {
  test("a row without the flag is scanned, so lists stored before need no migration", () => {
    expect(isScanned({ x: 0, y: 0 })).toBe(true);
    expect(isScanned({ x: 0, y: 0, excluded: true })).toBe(false);
    expect(scannedPoints([single("a", 0), single("b", 1, { excluded: true })]).map((p) => p.id))
      .toEqual(["a"]);
    expect(scannedPoints(undefined)).toEqual([]);
  });

  test("an unchecked area is not in the scan areas or the tile count", () => {
    const all = scan([rect("R1", 0), rect("R2", 20000), single("P", 40000)]);
    const some = scan([rect("R1", 0), rect("R2", 20000, { excluded: true }), single("P", 40000)]);
    const r2Tiles = all.scanAreas.find((a) => a.areaName === "R2").positions.length;
    expect(some.scanAreas.map((a) => a.areaName).sort()).toEqual(["P", "R1"]);
    expect(some.metadata.totalPositions).toBe(all.metadata.totalPositions - r2Tiles);
  });

  test("nothing checked leaves nothing to scan", () => {
    const none = scan([rect("R1", 0, { excluded: true }), single("P", 40000, { excluded: true })]);
    expect(none.scanAreas).toEqual([]);
    expect(none.metadata.totalPositions).toBe(0);
  });

  test("an unchecked area overlapping a checked one is not joined into it", () => {
    expect(scan([tissue("A", 0), tissue("B", 2500)]).metadata.joinedAreas).toHaveLength(1);
    const out = scan([tissue("A", 0), tissue("B", 2500, { excluded: true })]);
    expect(out.metadata.joinedAreas).toBeUndefined();
    expect(out.scanAreas.map((a) => a.areaName)).toEqual(["A"]);
  });

  test("an unchecked copy does not take a checked row's place in the de-duplication", () => {
    const out = scan([single("P", 0, { excluded: true }), single("P2", 0)]);
    expect(out.scanAreas.map((a) => a.areaName)).toEqual(["P2"]);
  });

  test("the summary (positions, hence time and size) counts the checked rows only", () => {
    const summary = (pointList) =>
      computeSummary({
        experimentState: {
          pointList,
          parameterValue: { is_snakescan: true, exposureTimes: [100] },
          wellLayout: { wells: [] },
        },
        experimentUI: { dimensions: {} },
        parameterRange: {},
        objectiveState: { fovX: 400, fovY: 300, pixelsize: 1 },
        wellSelectorState: { areaSelectOverlap: 0 },
      });
    const all = summary([rect("R1", 0), rect("R2", 20000)]);
    const one = summary([rect("R1", 0), rect("R2", 20000, { excluded: true })]);
    expect(one.positions).toBe(all.positions / 2);
    expect(one.dataSizeMB).toBeCloseTo(all.dataSizeMB / 2, 6);
  });

  test("an unchecked area brings no focus points", () => {
    const pointList = [
      tissue("A", 0, { focusPoints: [{ x: 1000, y: 1000 }] }),
      tissue("B", 20000, { focusPoints: [{ x: 21000, y: 1000 }], excluded: true }),
    ];
    const planned = computePlannedFocusPoints(
      { pointList, parameterValue: { is_snakescan: true }, wellLayout: { wells: [] } },
      { fovX: 400, fovY: 300 },
      { areaSelectOverlap: 0 },
      { enabled: true, use_manual_map: false, rows: 3, cols: 3, add_margin: false },
    );
    expect(planned.map((p) => [p.x, p.y, p.groupId])).toEqual([[1000, 1000, "tissue_A"]]);
  });
});

describe("checking and unchecking rows (ExperimentSlice.setPointsExcluded)", () => {
  const withPoints = (points) =>
    reducer(reducer(undefined, { type: "init" }), setPointList(points));

  test("one row, then all rows, keeping every other field", () => {
    let state = withPoints([single("a", 0), rect("b", 100), single("c", 200)]);
    state = reducer(state, setPointsExcluded({ indices: [1], excluded: true }));
    expect(state.pointList.map(isScanned)).toEqual([true, false, true]);
    expect(state.pointList[1]).toMatchObject({ name: "b", shape: "rectangle", rectPlusX: 1000 });

    state = reducer(state, setPointsExcluded({ excluded: true }));
    expect(state.pointList.map(isScanned)).toEqual([false, false, false]);
  });

  test("checking a row again removes the flag, so the payload carries nothing new", () => {
    let state = withPoints([single("a", 0, { excluded: true }), single("b", 100, { excluded: true })]);
    state = reducer(state, setPointsExcluded({ excluded: false }));
    expect(state.pointList.map(isScanned)).toEqual([true, true]);
    state.pointList.forEach((p) => expect("excluded" in p).toBe(false));
  });
});

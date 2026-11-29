import reducer, { setPointList, shiftPointsZ } from "./ExperimentSlice.js";

const withPoints = (points) => reducer(reducer(undefined, { type: "init" }), setPointList(points));

test("an objective switch with Keep focus moves every position's Z with the stage", () => {
  const state = withPoints([
    {
      id: "a",
      x: 1,
      y: 2,
      z: 7206.9,
      neighborPointList: [
        { x: 1, y: 2, z: 7206.9 },
        { x: 3, y: 2, z: 7206.9 },
      ],
    },
  ]);
  const [p] = reducer(state, shiftPointsZ(17340.9 - 6960.0)).pointList; // 4x -> 20x stored foci

  expect(p.z).toBeCloseTo(17587.8, 6);
  expect(p.neighborPointList.map((n) => n.z)).toEqual([p.z, p.z]);
});

test("no shift leaves the positions alone", () => {
  const state = withPoints([{ id: "b", x: 0, y: 0, z: 100 }]);
  expect(reducer(state, shiftPointsZ(0))).toBe(state);
});

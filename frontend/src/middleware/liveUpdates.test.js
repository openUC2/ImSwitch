import { configureStore } from "@reduxjs/toolkit";
import experimentState, * as experimentStateSlice from "../state/slices/ExperimentStateSlice";
import position from "../state/slices/PositionSlice";
import createLiveUpdates from "./liveUpdates";

// A 20x scan reports a step six times, the position twice and a tile per field,
// up to a few hundred messages a second when the browser catches up.
const setup = () => {
  const store = configureStore({ reducer: { experimentWorkflowState: experimentState, position } });
  const dispatch = jest.fn(store.dispatch);
  return { store, dispatch, live: createLiveUpdates(dispatch, 100) };
};
const run = (store) => experimentStateSlice.getExperimentState(store.getState());

beforeEach(() => jest.useFakeTimers());
afterEach(() => jest.useRealTimers());

test("the first message shows at once, the rest of a burst in one go", () => {
  const { store, dispatch, live } = setup();
  live.step({ status: "started", step_id: 0, name: "Move to point 0" });
  expect(run(store).stepName).toBe("Move to point 0");
  const before = dispatch.mock.calls.length;

  for (let i = 1; i <= 300; i++) {
    live.step({ status: "completed", step_id: i, name: `Save frame ${i}`, total_step_number: 900 });
    live.position({ x: i, y: 2 * i });
    live.tile({ x: i, y: 0, w: 400, h: 300, run: "a" });
  }
  expect(dispatch.mock.calls.length).toBe(before); // nothing until the next flush
  jest.advanceTimersByTime(100);
  expect(dispatch.mock.calls.length - before).toBeLessThanOrEqual(4);

  expect(run(store)).toMatchObject({ stepId: 300, stepName: "Save frame 300", totalSteps: 900 });
  expect(run(store).scannedTiles).toHaveLength(300); // every tile is kept, the newest step and position win
  expect(store.getState().position).toMatchObject({ x: 300, y: 600 });
});

test("an axis reported alone does not lose the others of the same moment", () => {
  const { store, live } = setup();
  live.position({ x: 1 });
  live.position({ x: 5 });
  live.position({ y: 7 });
  live.position({ z: 9 });
  jest.advanceTimersByTime(100);
  expect(store.getState().position).toMatchObject({ x: 5, y: 7, z: 9 });
});

test("tiles of a new run replace those of the last one", () => {
  const { store, live } = setup();
  live.tile({ x: 0, y: 0, w: 1, h: 1, run: "a" });
  live.tile({ x: 1, y: 0, w: 1, h: 1, run: "a" });
  live.tile({ x: 2, y: 0, w: 1, h: 1, run: "b" });
  jest.advanceTimersByTime(100);
  expect(run(store).scannedTiles).toEqual([{ x: 2, y: 0, w: 1, h: 1 }]);
});

test("a step without a total keeps the total known", () => {
  const { store, live } = setup();
  live.step({ status: "completed", step_id: 3, name: "Save", total_step_number: 12 });
  live.step({ status: "started", step_id: 4, name: "Move" });
  jest.advanceTimersByTime(100);
  expect(run(store)).toMatchObject({ stepId: 4, stepName: "Move", totalSteps: 12 });
});

test("nothing arrives after it was stopped", () => {
  const { dispatch, live } = setup();
  live.position({ x: 1 });
  live.position({ x: 2 });
  live.stop();
  const before = dispatch.mock.calls.length;
  jest.advanceTimersByTime(1000);
  expect(dispatch.mock.calls.length).toBe(before);
});

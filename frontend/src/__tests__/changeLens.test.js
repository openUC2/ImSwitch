// Every lens keeps the exposure times and gains that were set for it in the acquisition.
import { configureStore } from "@reduxjs/toolkit";
import experimentReducer, * as experimentSlice from "../state/slices/ExperimentSlice";
import objectiveReducer from "../state/slices/ObjectiveSlice";
import notificationReducer from "../state/slices/NotificationSlice";
import changeLens from "../middleware/changeLens";

const status = (lens) => ({
  currentObjective: lens, availableObjectivesNames: ["4x", "20x"], availableObjectiveExposures: [2, 40],
});

test("a 20x does not get the exposure of the 4x, and the other way round", () => {
  jest.spyOn(console, "log").mockImplementation(() => {});
  const store = configureStore({
    reducer: { experimentState: experimentReducer, objectiveState: objectiveReducer, notificationState: notificationReducer },
  });
  const channels = () => {
    const { exposureTimes, gains } = store.getState().experimentState.parameterValue;
    return [exposureTimes, gains];
  };
  const messages = () => store.getState().notificationState.notifications.map((n) => n.message);

  store.dispatch(experimentSlice.setIlluminationIntensities([500, 0]));
  store.dispatch(experimentSlice.setExposureTimes([2, null]));
  store.dispatch(experimentSlice.setGains([5, null]));
  store.dispatch(changeLens(status(0)));           // the page opens: nothing changes
  store.dispatch(changeLens(status(0)));
  expect(channels()).toEqual([[2, null], [5, null]]);
  expect(messages()).toEqual([]);

  store.dispatch(changeLens(status(1)));           // nothing set for the 20x yet: the camera's
  expect(channels()).toEqual([[], []]);
  expect(messages()[0]).toMatch(/^20x: .*at 40 ms\. The 2 ms were set for the other lens/);

  store.dispatch(experimentSlice.setExposureTimes([55, null]));
  store.dispatch(changeLens(status(0)));
  expect(channels()).toEqual([[2, null], [5, null]]);
  store.dispatch(changeLens(status(1)));
  expect(channels()).toEqual([[55, null], []]);
  expect(messages()[2]).toBe("20x: the acquisition channels are back at the exposure set for this lens, 55 ms.");
});

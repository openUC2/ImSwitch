import { act, render, screen } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import experimentState, { setWorkflow } from "../../state/slices/ExperimentStateSlice";
import RunProgress from "./RunProgress";

const setup = (status) => {
  const store = configureStore({ reducer: { experimentWorkflowState: experimentState } });
  const view = (s) => (
    <Provider store={store}>
      <RunProgress status={s} />
    </Provider>
  );
  const { rerender } = render(view(status));
  return { store, show: (s) => rerender(view(s)) };
};

test("shows the step while a run goes on and nothing beside idle", () => {
  const { store, show } = setup("running");
  expect(screen.queryByRole("progressbar")).toBeNull(); // no step reported yet
  act(() => {
    store.dispatch(setWorkflow({ stepId: 4, stepName: "Save frame 1", totalSteps: 10 }));
  });
  expect(screen.getByText("Save frame 1")).toBeTruthy();
  expect(screen.getByText("5 / 10 steps")).toBeTruthy();
  expect(screen.getByRole("progressbar").getAttribute("aria-valuenow")).toBe("50");
  show("idle");
  expect(screen.queryByRole("progressbar")).toBeNull();
});

test("the last step is 100 %", () => {
  const { store } = setup("running");
  act(() => {
    store.dispatch(setWorkflow({ stepId: 9, stepName: "Close files", totalSteps: 10 }));
  });
  expect(screen.getByText("100%")).toBeTruthy();
});

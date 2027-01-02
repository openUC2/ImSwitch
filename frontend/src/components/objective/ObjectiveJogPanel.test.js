import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import ObjectiveJogPanel from "./ObjectiveJogPanel.jsx";
import states from "../../__tests__/fixtures/objectiveGuard.json";

const show = (guard, z) => {
  const props = { onJog: jest.fn(), onStepFocus: jest.fn().mockResolvedValue(), onUseCurrentFocus: jest.fn() };
  const store = configureStore({ reducer: { objectiveState: () => ({ guard }) } });
  render(
    <Provider store={store}>
      <ObjectiveJogPanel position={{ a: 0, z }} hasMotor {...props} />
    </Provider>,
  );
  return props;
};
const button = (name) => screen.getByRole("button", { name });

test("at the Z limit the stored focus goes on in small steps, and the picture's focus is stored", async () => {
  const { limit } = states.on;
  const props = show(states.on, limit.z);
  fireEvent.click(button("Move stored focus by +10 µm"));
  await waitFor(() => expect(button("Move stored focus by +10 µm")).toBeEnabled()); // one step at a time
  // the steps of Z come first, those of the stored focus last
  const hundreds = screen.getAllByRole("button", { name: "100" });
  fireEvent.click(hundreds[hundreds.length - 1]);
  fireEvent.click(button("Move stored focus by -100 µm"));
  await waitFor(() => expect(button("Move stored focus by -100 µm")).toBeEnabled());
  expect(props.onStepFocus.mock.calls).toEqual([[10], [-100]]);
  expect(props.onJog).not.toHaveBeenCalled();
  fireEvent.click(button("Use current"));
  expect(props.onUseCurrentFocus).toHaveBeenCalled();
});

test("the stored focus does not move while the lens is far away from it", () => {
  const { focus } = states.on.lenses[1];
  show(states.on, focus - 500);
  expect(button("Move stored focus by +10 µm")).toBeDisabled();
  expect(screen.getByText(/first go to Z/)).toBeInTheDocument();
});

test("without a lens in the beam or a stored focus there is nothing to step", () => {
  show({ ...states.on, slot: null }, 0);
  expect(screen.queryByText("Stored focus")).toBeNull();
});

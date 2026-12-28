import React from "react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import { fireEvent, render, screen } from "@testing-library/react";
import FunctionPanel from "./FunctionPanel";
import language from "../state/slices/LanguageSlice";

const show = () =>
  render(
    <Provider store={configureStore({ reducer: { languageState: language } })}>
      <FunctionPanel id="test" title="Autofocus" info="what it does">
        <input aria-label="range" defaultValue="100" />
      </FunctionPanel>
    </Provider>,
  );
const title = () => screen.getByRole("button", { name: "Autofocus" });

beforeEach(() => window.localStorage.clear());

test("a panel folds with a click on its title and stays folded in this browser", () => {
  const { unmount } = show();
  expect(title()).toHaveAttribute("aria-expanded", "true");
  fireEvent.click(title());
  expect(title()).toHaveAttribute("aria-expanded", "false");
  unmount();

  show();
  expect(title()).toHaveAttribute("aria-expanded", "false");
  expect(screen.queryByLabelText("range")).toBeNull(); // folded from the start: not even drawn
});

test("what is inside keeps its state while it is folded", () => {
  show();
  fireEvent.change(screen.getByLabelText("range"), { target: { value: "42" } });
  fireEvent.click(title());
  fireEvent.click(title());
  expect(screen.getByLabelText("range").value).toBe("42");
});

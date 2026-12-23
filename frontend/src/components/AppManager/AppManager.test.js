import React from "react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import { fireEvent, render, screen } from "@testing-library/react";
import AppManager from "./AppManager";
import appManager, { selectEnabledApps } from "../../state/slices/appManagerSlice";
import capabilities from "../../state/slices/BackendCapabilitiesSlice";
import language from "../../state/slices/LanguageSlice";

const show = (search) => {
  const store = configureStore({
    reducer: { appManager, backendCapabilities: capabilities, languageState: language },
    preloadedState: { backendCapabilities: { availableControllers: ["StageMapController"] } },
  });
  const open = jest.fn();
  render(
    <Provider store={store}>
      <AppManager onNavigateToApp={open} />
    </Provider>,
  );
  fireEvent.change(screen.getByRole("textbox"), { target: { value: search } }); // one card instead of forty
  return { store, open };
};

test("an app opens with a click; its checkbox says and sets whether it is in the side menu", () => {
  const { store, open } = show("Stage Map");
  const inMenu = screen.getByLabelText("Show in the side menu");
  expect(inMenu.checked).toBe(false);
  fireEvent.click(inMenu);
  expect(selectEnabledApps(store.getState())).toContain("stageMap");
  expect(inMenu.checked).toBe(true);

  fireEvent.click(screen.getByText("Stage Map"));
  expect(open).toHaveBeenCalledWith("StageMap");
});

test("an essential app cannot be taken out", () => {
  show("Main microscopy interface");
  expect(screen.getByLabelText("Always in the side menu").disabled).toBe(true);
});

test("the search is cleared with one click", () => {
  show("Stage Map");
  expect(screen.queryByText("Live View")).toBeNull();
  fireEvent.click(screen.getByLabelText("Clear the search"));
  expect(screen.getByText("Live View")).toBeTruthy();
  expect(screen.getByRole("textbox").value).toBe("");
});

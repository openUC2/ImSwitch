import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";

import DrawerHeader from "./DrawerHeader";
import languageReducer from "../../state/slices/LanguageSlice";

// "Is there a home button?" (user feedback 2026-12-22): the logo is one
test.each([true, false])("the logo leads to all apps (sidebar open: %s)", (sidebarVisible) => {
  const onHome = jest.fn();
  render(
    <Provider store={configureStore({ reducer: { languageState: languageReducer } })}>
      <DrawerHeader sidebarVisible={sidebarVisible} setSidebarVisible={() => {}} onHome={onHome} />
    </Provider>,
  );
  fireEvent.click(screen.getByRole("button", { name: "All apps" }));
  expect(onHome).toHaveBeenCalledTimes(1);
});

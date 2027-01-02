import React from "react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import languageState from "../state/slices/LanguageSlice";

// For tests: `render(<Thing />, { wrapper: WithLanguage })` gives a component that only
// translates (useT) the store it needs.
const store = configureStore({ reducer: { languageState } });

export default function WithLanguage({ children }) {
  return <Provider store={store}>{children}</Provider>;
}

import { Suspense } from "react";
import { render, screen } from "@testing-library/react";
import { Provider } from "react-redux";
import store from "../state/store";
import lazyPage from "../utils/lazyPage";

const show = (Page) => render(
  <Provider store={store}><Suspense fallback="loading"><Page /></Suspense></Provider>,
);

test("a page that cannot be loaded says so and does not take the app down", async () => {
  show(lazyPage(() => Promise.resolve({ default: () => "the page" })));
  expect(await screen.findByText("the page")).toBeInTheDocument();
  jest.spyOn(console, "error").mockImplementation(() => {});
  show(lazyPage(() => Promise.reject(new Error("Loading chunk 7 failed"))));
  expect(await screen.findByText(/could not be loaded/)).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Reload" })).toBeInTheDocument();
});

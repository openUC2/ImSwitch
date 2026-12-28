import { fireEvent, render, screen } from "@testing-library/react";
import { Provider } from "react-redux";
import store from "../state/store";
import FocusLockController from "../components/FocusLockController";

jest.mock("react-chartjs-2", () => ({
  Line: () => <div data-testid="focus-chart">Chart</div>,
}));

jest.mock("../context/WebSocketContext", () => ({
  useWebSocket: () => null,
}));

// no request leaves the test: a microscope may be listening on this computer
jest.mock("../backendapi/createAxiosInstance", () => () => {
  const pending = () => new Promise(() => {});
  return { get: pending, post: pending };
});
global.fetch = () => new Promise(() => {});

const show = () =>
  render(
    <Provider store={store}>
      <FocusLockController hostIP="http://localhost" hostPort="80" />
    </Provider>,
  );

test("shows the cameras, the measurement and the three focus modes", () => {
  show();
  for (const text of ["Focus Lock Controller", "Live Focus Monitoring", "Focus Lock Camera", "Focus Control Modes"])
    expect(screen.getByText(text)).toBeInTheDocument();
  expect(screen.getAllByRole("tab").map((tab) => tab.textContent)).toEqual([
    "Calibration", "Continuous Focus Lock", "One-Step Autofocus",
  ]);
});

test("neither measures nor locks when it is opened", () => {
  show();
  expect(screen.getByText("Measurement OFF")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("tab", { name: "Continuous Focus Lock" }));
  expect(screen.getByText("Focus Lock DISABLED")).toBeInTheDocument();
});

import { render, screen } from "@testing-library/react";
import { Provider } from "react-redux";
import store from "./state/store";
import App from "./App";

// drawn with canvas and WebGL, which jsdom has not
jest.mock("react-plotly.js", () => () => null);
jest.mock("./components/VizarrViewer", () => () => null);
// no request leaves the test: a microscope may be listening on this computer
jest.mock("./backendapi/createAxiosInstance", () => () => {
  const pending = () => new Promise(() => {});
  return { get: pending, post: pending };
});
jest.mock("socket.io-client", () => ({
  io: () => ({ on() {}, off() {}, emit() {}, close() {}, disconnect() {}, removeAllListeners() {} }),
}));
jest.mock("./middleware/WebSocketHandler", () => () => null);
global.fetch = () => new Promise(() => {});
global.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };

test("the app opens on the live view", async () => {
  render(
    <Provider store={store}>
      <App />
    </Provider>,
  );
  expect(await screen.findByText(/ImSwitch UI - Live View/i)).toBeInTheDocument();
});

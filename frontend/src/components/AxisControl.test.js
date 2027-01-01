import React from "react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import AxisControl from "./AxisControl";
import position from "../state/slices/PositionSlice";
import language from "../state/slices/LanguageSlice";
import apiPositions from "../backendapi/apiPositionerControllerGetPositions";

jest.mock("../backendapi/apiPositionerControllerGetPositions");
let mockMotorSteps = {}; // µm of one motor step of each axis
jest.mock("../backendapi/createAxiosInstance", () => () => ({ get: async () => ({ data: { ESP32Stage: mockMotorSteps } }) }));
beforeEach(() => { mockMotorSteps = {}; });

const show = async (stage, store = configureStore({ reducer: { position, languageState: language } })) => {
  apiPositions.mockResolvedValue(stage);
  global.fetch = jest.fn(() => Promise.resolve({ json: () => ({}) }));
  const view = render(
    <Provider store={store}>
      <AxisControl hostIP="http://scope" hostPort={8001} />
    </Provider>,
  );
  await waitFor(() => expect(apiPositions).toHaveBeenCalled());
  return { ...view, store };
};

test("a stage without an A axis (MiniFrame) shows none, and STOP ALL is one Stop", async () => {
  await show({ ESP32Stage: { X: 1, Y: 2, Z: 3 } });
  fireEvent.click(await screen.findByRole("button", { name: /stop all/i }));
  await waitFor(() => expect(global.fetch).toHaveBeenCalled());
  expect(screen.queryByText("A Axis")).toBeNull();
  expect(global.fetch.mock.calls.map(([url]) => url.split("/").pop())).toEqual(["stopAllAxes"]);
});

test("a FRAME shows its A axis", async () => {
  await show({ ESP32Stage: { X: 1, Y: 2, Z: 3, A: 0 } });
  expect(await screen.findByText("A Axis")).toBeTruthy();
});

test("the global speed is still there after leaving the page, and an emptied field keeps the last one", async () => {
  const stage = { ESP32Stage: { X: 1, Y: 2, Z: 3 } };
  const { unmount, store } = await show(stage);
  const type = (value) => {
    const field = screen.getByLabelText("Global Speed");
    fireEvent.change(field, { target: { value } });
    fireEvent.blur(field);
  };
  type("103001");
  type("");
  unmount();
  await show(stage, store);
  expect(screen.getByLabelText("Global Speed").value).toBe("103001");
  fireEvent.click(screen.getAllByTestId("AddIcon")[0]); // the plus of X
  await waitFor(() => expect(global.fetch.mock.calls.some(([url]) => url.includes("speed=103001"))).toBe(true));
});

test("a browser that stored the positions before the speed was kept starts with the default", async () => {
  const { globalSpeed, ...old } = position(undefined, { type: "@@INIT" });
  await show({ ESP32Stage: { X: 1, Y: 2, Z: 3 } }, configureStore({
    reducer: { position, languageState: language }, preloadedState: { position: old },
  }));
  expect(screen.getByLabelText("Global Speed").value).toBe("20000");
});

test("the speed is typed and shown in mm/s, the motors get steps/s", async () => {
  mockMotorSteps = { X: 0.3125, Y: 0.3125, Z: 0.3125 };
  const { store } = await show({ ESP32Stage: { X: 1, Y: 2, Z: 3 } });
  const field = screen.getByLabelText("Global Speed");
  await waitFor(() => expect(field.value).toBe("6.25")); // 20000 steps/s
  expect(screen.getByText("mm/s")).toBeTruthy();
  fireEvent.blur(field);
  expect(store.getState().position.globalSpeed).toBe(20000); // looked at, not changed
  fireEvent.change(field, { target: { value: "12,5" } });
  fireEvent.blur(field);
  expect(screen.getByText(/between 6.25 mm\/s and 23.44 mm\/s/)).toBeTruthy(); // the band that loses steps
  fireEvent.click(screen.getAllByTestId("AddIcon")[0]);
  await waitFor(() => expect(global.fetch.mock.calls.some(([url]) => url.includes("speed=40000"))).toBe(true));
});

test("an axis with another motor step says its own speed", async () => {
  mockMotorSteps = { X: 0.3125, Y: 0.3125, Z: 0.05 };
  await show({ ESP32Stage: { X: 1, Y: 2, Z: 3 } });
  expect(await screen.findByText("Z: 1 mm/s")).toBeTruthy();
});

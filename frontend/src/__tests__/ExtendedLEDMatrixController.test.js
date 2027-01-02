/**
 * LED matrix panels: one per matrix of the setup. A light strip is switched at once and by its
 * name; the lamp keeps its patterns; an older backend has one matrix without a name.
 */
import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import ledMatrixReducer from "../state/slices/LEDMatrixSlice";
import notificationReducer from "../state/slices/NotificationSlice";
import ExtendedLEDMatrixController from "../components/ExtendedLEDMatrixController.jsx";

const mockGet = jest.fn();
jest.mock("../backendapi/createAxiosInstance", () => () => ({ get: mockGet }));

const LAMP = { name: "ESP32 LEDMatrix", nLedsX: 8, nLedsY: 8, isStrip: false, rgb: null };
const STRIP = { name: "Overview strip", nLedsX: 41, nLedsY: 1, isStrip: true, rgb: [0, 0, 0] };

// the answers of the LEDMatrixController; returns the list of commands sent
const backend = ({ matrices, fail }) => {
  const sent = [];
  mockGet.mockImplementation(async (url) => {
    if (url.endsWith("/getLEDMatrices")) {
      if (!matrices) throw new Error("404");
      return { data: matrices };
    }
    if (fail) throw Object.assign(new Error("503"), { response: { data: { detail: fail } } });
    const [path, query] = url.split("?");
    sent.push({ path: path.split("/").at(-1), ...Object.fromEntries(new URLSearchParams(query)) });
    return { data: null };
  });
  return sent;
};
const show = () => {
  const store = configureStore({
    reducer: { LEDMatrixState: ledMatrixReducer, notificationState: notificationReducer },
  });
  render(<Provider store={store}><ExtendedLEDMatrixController /></Provider>);
  return store;
};

test("the strip is switched by its name, the lamp keeps its patterns", async () => {
  const sent = backend({ matrices: [LAMP, STRIP] });
  show();
  const strip = await screen.findByLabelText("Overview strip on");
  expect(strip.checked).toBe(false);
  fireEvent.click(strip);
  await waitFor(() => expect(strip.checked).toBe(true));
  expect(sent.at(-1)).toMatchObject({
    path: "setAllLED", ledMatrixName: "Overview strip", state: "1", getReturn: "true",
    intensity_r: "255", intensity_g: "255", intensity_b: "255",
  });
  fireEvent.click(strip);
  await waitFor(() => expect(strip.checked).toBe(false));
  expect(sent.at(-1)).toMatchObject({ ledMatrixName: "Overview strip", state: "0", intensity_r: "0" });

  expect(screen.getAllByRole("tab")).toHaveLength(4);             // the lamp's patterns, once
  fireEvent.click(screen.getByText("Set Halves"));
  await waitFor(() => expect(sent).toHaveLength(3));
  expect(sent.at(-1)).toMatchObject({ path: "setHalves", ledMatrixName: "ESP32 LEDMatrix" });
});

test("a strip that does not answer stays off and says why", async () => {
  backend({ matrices: [STRIP], fail: "Overview strip: the LED board at CAN node 31 did not switch." });
  const store = show();
  const strip = await screen.findByLabelText("Overview strip on");
  fireEvent.click(strip);
  await waitFor(() => expect(store.getState().notificationState.message).toMatch(/CAN node 31/));
  expect(strip.checked).toBe(false);
});

test("an older backend shows its one matrix", async () => {
  const sent = backend({});
  show();
  fireEvent.click(await screen.findByText("Set Halves"));
  await waitFor(() => expect(sent).toHaveLength(1));
  expect(sent[0].path).toBe("setHalves");
  expect(sent[0].ledMatrixName).toBeUndefined();
  screen.getByText("LED Matrix Controller");
});

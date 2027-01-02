import React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";

import OutputDimension from "./OutputDimension";
import { imageFormats } from "./experimentSteps";
import experimentReducer, * as experimentSlice from "../../state/slices/ExperimentSlice";
import experimentUIReducer from "../../state/slices/ExperimentUISlice";
import focusMapReducer, { setFocusMapEnabled } from "../../state/slices/FocusMapSlice";
import languageReducer from "../../state/slices/LanguageSlice";
import positionReducer from "../../state/slices/PositionSlice";

jest.mock("uuid", () => ({ v4: () => "id" })); // jsdom has no crypto
const mockParams = jest.fn();
jest.mock("../../backendapi/apiExperimentControllerGetCurrentExperimentParams", () => () => mockParams());

let store;
const params = () => store.getState().experimentState.parameterValue;
const flip = (name) => fireEvent.click(screen.getByRole("checkbox", { name }));
const show = () => render(<Provider store={store}><OutputDimension /></Provider>);

beforeEach(() => {
  mockParams.mockResolvedValue({ pixel_size_um: 0.12 });
  store = configureStore({
    reducer: {
      experimentState: experimentReducer,
      experimentUI: experimentUIReducer,
      focusMap: focusMapReducer,
      languageState: languageReducer,
      positionState: positionReducer,
    },
  });
});

test("OME-TIFF is one switch for the two settings that write one file", () => {
  show();
  act(() => { store.dispatch(experimentSlice.setOmeWriteTiff(true)); });
  expect(imageFormats(params(), (s) => s)).toEqual(["OME-TIFF"]);
  flip("OME-TIFF");
  expect(params()).toMatchObject({ ome_write_tiff: false, ome_write_stitched_tiff: false });
  screen.getByText("Nothing is chosen: the images would not be saved.");
  flip("OME-TIFF");
  expect(params()).toMatchObject({ ome_write_tiff: false, ome_write_stitched_tiff: true });
});

test("Ashlar brings the files it needs, the pixel size, and asks for an overlap", async () => {
  show();
  flip("Fine stitching (Ashlar)");
  await waitFor(() => expect(params().ashlar_pixel_size).toBe(0.12));
  expect(params().ome_write_individual_tiffs).toBe(true);
  screen.getByText("The fields do not overlap yet: set about 10 % in the Tiling step.");
  act(() => {
    store.dispatch(experimentSlice.setOverlapWidth(0.1));
    store.dispatch(experimentSlice.setOverlapHeight(0.1));
  });
  expect(screen.queryByText(/do not overlap yet/)).toBeNull();
});

test("performance mode names what it leaves out", () => {
  show();
  flip("Performance mode");
  expect(screen.queryByText(/Not used in performance mode/)).toBeNull();
  act(() => {
    store.dispatch(setFocusMapEnabled(true));
    store.dispatch(experimentSlice.setFlatField(true));
  });
  screen.getByText("Not used in performance mode: focus map, even brightness.");
});

test("a strobed scan uses the focus map, and its flash in place of the camera's times", () => {
  show();
  flip("Performance mode");
  act(() => { store.dispatch(setFocusMapEnabled(true)); });
  screen.getByLabelText("Camera trigger");
  fireEvent.mouseDown(screen.getByLabelText("At each field"));
  fireEvent.click(screen.getByRole("option", { name: /strobed scan/ }));
  expect(params()).toMatchObject({ performanceMode: true, performanceStrobe: true });
  expect(screen.queryByText(/Not used in performance mode/)).toBeNull();
  expect(screen.queryByLabelText("Camera trigger")).toBeNull();
  screen.getByRole("button", { name: "Strobe timing and calibration" });
});

test("a number can be cleared and typed again", () => {
  show();
  const field = screen.getByLabelText("Wait after each move");
  fireEvent.focus(field);
  fireEvent.change(field, { target: { value: "" } });
  expect(field.value).toBe("");
  fireEvent.change(field, { target: { value: "150" } });
  fireEvent.blur(field);
  expect(params().performanceTPreMs).toBe(150);
});

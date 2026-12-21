import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import "@testing-library/jest-dom";

import LedPanelSettings from "./LedPanelSettings.jsx";
import * as api from "../backendapi/apiLedPanelController";

jest.mock("../backendapi/apiLedPanelController", () => ({
  apiLedPanelGetStatus: jest.fn(),
  apiLedPanelGetState: jest.fn(),
  apiLedPanelSetMode: jest.fn(),
  apiLedPanelShowMessage: jest.fn(),
  apiLedPanelClearMessage: jest.fn(),
  apiLedPanelSetBrightness: jest.fn(),
  apiLedPanelSetAdvert: jest.fn(),
}));

const STATUS = {
  configured: true, enabled: true, auto: true, node: 32, brightness: 180,
  advert: { text: ["openUC2 FRAME"], url: "openuc2.com", scenes: ["logo", "ticker"] },
  connected: true, lastError: null, source: "experiment", messageLeftS: null,
  display: { mode: "status", title: "Plate 7", status: "Acquire tile", detail: "", progress: 40, level: "run" },
};

beforeEach(() => {
  jest.clearAllMocks();
  api.apiLedPanelGetStatus.mockResolvedValue(STATUS);
  api.apiLedPanelShowMessage.mockImplementation(async (note) => ({
    success: true, ...STATUS, source: "manual",
    display: { mode: "status", title: note.title, status: note.status, detail: "", progress: -1, level: note.level },
  }));
  api.apiLedPanelSetMode.mockImplementation(async (mode) => ({
    success: true, ...STATUS, auto: mode === "auto", source: null, display: { mode },
  }));
  api.apiLedPanelSetAdvert.mockResolvedValue({ success: true, ...STATUS });
});

test("shows what the panel shows and starts from the stored values", async () => {
  render(<LedPanelSettings />);
  expect(await screen.findByText("Plate 7")).toBeInTheDocument();
  expect(screen.getByText("Acquire tile")).toBeInTheDocument();
  expect(screen.getByText(/ImSwitch shows the experiment/)).toBeInTheDocument();
  await waitFor(() => expect(screen.getByLabelText(/Website/)).toHaveValue("openuc2.com"));
  expect(screen.getByLabelText(/Advert text/)).toHaveValue("openUC2 FRAME");
});

test("shows a message and switches the mode", async () => {
  render(<LedPanelSettings />);
  await screen.findByText("Plate 7");
  fireEvent.change(screen.getByLabelText(/Text \(scrolls/), { target: { value: "Demo at 3 pm" } });
  fireEvent.click(screen.getByRole("button", { name: "Show" }));
  await waitFor(() => expect(api.apiLedPanelShowMessage).toHaveBeenCalled());
  expect(api.apiLedPanelShowMessage.mock.calls[0][0]).toMatchObject({ status: "Demo at 3 pm", level: "info" });
  expect(await screen.findByText("Demo at 3 pm")).toBeInTheDocument();

  fireEvent.click(screen.getByRole("button", { name: "Test" }));
  await waitFor(() => expect(api.apiLedPanelSetMode).toHaveBeenCalledWith("test"));
});

test("saves the advert lines, website and scenes", async () => {
  render(<LedPanelSettings />);
  await waitFor(() => expect(screen.getByLabelText(/Website/)).toHaveValue("openuc2.com"));
  fireEvent.change(screen.getByLabelText(/Advert text/), { target: { value: "Line one\n\nLine two" } });
  fireEvent.click(screen.getByRole("button", { name: "Save advert" }));
  await waitFor(() => expect(api.apiLedPanelSetAdvert).toHaveBeenCalled());
  expect(api.apiLedPanelSetAdvert.mock.calls[0][0]).toEqual({
    text: ["Line one", "Line two"], url: "openuc2.com", scenes: ["logo", "ticker"],
  });
});

test("explains how to add a panel when the setup has none", async () => {
  api.apiLedPanelGetStatus.mockRejectedValue({ response: { status: 404 } });
  render(<LedPanelSettings />);
  expect(await screen.findByText(/This setup has no LED panel/)).toBeInTheDocument();
});

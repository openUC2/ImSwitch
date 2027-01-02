import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import "@testing-library/jest-dom";

import SiLA2Settings from "./SiLA2Settings.jsx";
import * as api from "../backendapi/apiSiLa2Controller";

jest.mock("../backendapi/apiSiLa2Controller", () => ({
  apiSiLa2GetSettings: jest.fn(),
  apiSiLa2SetSettings: jest.fn(),
  apiSiLa2GetStatus: jest.fn(),
  apiSiLa2ReleaseLock: jest.fn(),
}));

const SETTINGS = {
  enabled: true, cdkInstalled: true, running: true, error: "",
  uuid: "ea36431f-ea87-5cb4-a207-4a4c49e7ed22", addresses: ["192.168.1.42"],
  settings: {
    serverName: "FRAME 12", serverDescription: "d", serverHost: "0.0.0.0", serverPort: 50052,
    serverUUID: null, discovery: true, tls: false, certificateChain: null,
    cloudEndpoint: null, cloudPort: 443, handoverPositionName: "Stage",
  },
  privateKeySet: false,
};

beforeEach(() => {
  api.apiSiLa2GetSettings.mockResolvedValue(SETTINGS);
  api.apiSiLa2GetStatus.mockResolvedValue({
    running: true, state: "not ready", handover: "idle", locked: false,
    focusGuard: { zTowardSample: "positive", measured: true, zLimit: 10246.25, lens: "20x Nikon", retracted: 8746.25 },
    readiness: [{ Code: "focus guard not set", Message: "run the FRAME calibration" }],
  });
  api.apiSiLa2SetSettings.mockImplementation(async (body) => ({
    ...SETTINGS, settings: { ...SETTINGS.settings, serverName: body.serverName ?? "FRAME 12" },
    restarted: true, message: "Saved; the SiLA server restarted with them.",
  }));
});

test("shows the settings and the status, and saves only what changed", async () => {
  render(<SiLA2Settings />);
  const name = await screen.findByLabelText(/Server name/);
  expect(name).toHaveValue("FRAME 12");
  expect(await screen.findByText(/192.168.1.42:50052/)).toBeInTheDocument();
  expect(screen.getByText(/^10,246 µm at the present place, set by the 20x Nikon. Read only/)).toBeInTheDocument();
  expect(screen.getByText(/^8,746 µm. Clients see it as SafeFocusPosition/)).toBeInTheDocument();
  expect(await screen.findByText(/focus guard not set: run the FRAME calibration/)).toBeInTheDocument();

  fireEvent.change(name, { target: { value: "FRAME 13" } });
  fireEvent.click(screen.getByRole("button", { name: /Save and restart/ }));
  await waitFor(() => expect(api.apiSiLa2SetSettings).toHaveBeenCalled());
  expect(api.apiSiLa2SetSettings.mock.calls[0][0]).toEqual({ restart: true, serverName: "FRAME 13" });
  expect(await screen.findByText(/restarted with them/)).toBeInTheDocument();
});

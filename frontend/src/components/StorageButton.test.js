import { fireEvent, render, screen } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import storageState, { setStorageSnapshot } from "../state/slices/StorageSlice";
import connectionSettingsState from "../state/slices/ConnectionSettingsSlice";
import testWriteSpeed from "../backendapi/apiStorageControllerTestWriteSpeed";
import StorageButton from "./StorageButton";

jest.mock("../backendapi/apiStorageControllerTestWriteSpeed", () => ({ __esModule: true, default: jest.fn() }));
jest.mock("../backendapi/apiStorageControllerSetActivePath", () => ({ __esModule: true, default: jest.fn() }));

const usage = { free: 50e9, used: 10e9, total: 60e9, percent_used: 17 };
const devices = [
  { path: "/home/pi/data", label: "Internal Storage", is_internal: true, is_default: true, is_active: true, exists: true, writable: true, filesystem: "local", note: "", usage },
  { path: "/media/UC2", label: "UC2", exists: true, writable: false, filesystem: "ext4", note: "ImSwitch (pi) may not write to it.", usage },
  { path: "/media/STICK", label: "STICK", exists: true, writable: true, filesystem: "exfat", note: "", usage },
];

const openDialog = () => {
  const store = configureStore({ reducer: { storageState, connectionSettingsState } });
  store.dispatch(setStorageSnapshot({ active_path: "/home/pi/data", storage_devices: devices }));
  render(<Provider store={store}><StorageButton /></Provider>);
  fireEvent.click(screen.getByTitle("Storage Management"));
};

test("a drive ImSwitch may not write to is listed with the reason and cannot be selected", () => {
  openDialog();
  expect(screen.getByText("ImSwitch (pi) may not write to it.")).toBeTruthy();
  const select = screen.getAllByRole("button", { name: "SELECT" });
  expect(select.map((b) => b.disabled)).toEqual([true, false]);
  expect(screen.getAllByText("Test write speed")).toHaveLength(2); // the internal one and the stick
});

test("the write speed of a drive is measured and shown", async () => {
  testWriteSpeed.mockResolvedValue({ writeMBs: 25.3, imageMB: 18, imageS: 0.71, slowestImageS: 1.1 });
  openDialog();
  fireEvent.click(screen.getAllByText("Test write speed")[1]);
  expect(await screen.findByText(/25\.3 MB\/s: a camera image \(18 MB\) takes 0\.71 s/)).toBeTruthy();
  expect(testWriteSpeed).toHaveBeenCalledWith("/media/STICK");
});

test("a refused test says why", async () => {
  testWriteSpeed.mockRejectedValue({ response: { data: { detail: "Not now: an experiment is running." } } });
  openDialog();
  fireEvent.click(screen.getAllByText("Test write speed")[0]);
  expect(await screen.findByText("Speed test: Not now: an experiment is running.")).toBeTruthy();
});

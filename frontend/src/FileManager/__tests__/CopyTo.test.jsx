// "Copy to" in the File Manager: places the server copies to, and a folder of this computer.
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import CopyToAction from "../FileManager/Actions/CopyTo/CopyTo.action";
import { SelectionProvider, useSelection } from "../contexts/SelectionContext";
import { api } from "../api/api";
import { downloadUrl } from "../api/downloadFileAPI";
import { saveToFolder } from "../api/saveToFolder";
import * as server from "../../backendapi/apiStorageControllerUpload";
import { useEffect } from "react";

jest.mock("../../backendapi/apiStorageControllerUpload");

const NAS = { name: "Lab NAS", kind: "webdav", url: "https://nas/mic", user: "ana" };
const RUN = { name: "run 1", path: "/STORM/run 1", isDirectory: true };

const Select = ({ files, children }) => {
  const { setSelectedFiles } = useSelection();
  useEffect(() => setSelectedFiles(files), []); // eslint-disable-line react-hooks/exhaustive-deps
  return children;
};
const open = async (files = [RUN]) => {
  render(
    <SelectionProvider>
      <Select files={files}>
        <CopyToAction triggerAction={{ close: () => {} }} />
      </Select>
    </SelectionProvider>,
  );
  await screen.findByText("Add a NAS, a disk or Dropbox");
  await waitFor(() => expect(server.apiGetUploadStatus).toHaveBeenCalled());
};

beforeEach(() => {
  server.apiGetUploadTargets.mockResolvedValue([NAS]);
  server.apiGetUploadStatus.mockResolvedValue({ state: "idle" });
});
afterEach(() => {
  delete window.showDirectoryPicker;
});

it("copies the selection to the NAS and shows how far it is", async () => {
  const status = {
    state: "running", target: "Lab NAS", files: 4, filesDone: 1, skipped: 0, bytes: 4 * 1024 ** 3,
    bytesDone: 1024 ** 3, bytesPerSecond: 30 * 1024 ** 2, current: "STORM/run 1/a.tiff",
  };
  server.apiStartUpload.mockResolvedValue(status);
  await open();
  expect(await screen.findByRole("radio", { name: "Lab NAS" })).toBeChecked();
  server.apiGetUploadStatus.mockResolvedValue(status);
  fireEvent.click(screen.getByRole("button", { name: "Copy" }));
  expect(await screen.findByText(/1 of 4 files, 1.00 GB of 4.00 GB · 30.00 MB\/s · 2 min left/)).toBeInTheDocument();
  expect(server.apiStartUpload).toHaveBeenCalledWith("Lab NAS", ["/STORM/run 1"]);
  server.apiCancelUpload.mockResolvedValue({ ...status, state: "cancelled" });
  server.apiGetUploadStatus.mockResolvedValue({ ...status, state: "cancelled" });
  fireEvent.click(screen.getByRole("button", { name: "Stop" }));
  expect(await screen.findByText(/Stopped after 1 of 4 files/)).toBeInTheDocument();
});

it("adds a place, and keeps what the server says when it does not answer", async () => {
  await open([]);
  expect(screen.getByRole("button", { name: "Copy" })).toBeDisabled(); // nothing selected
  fireEvent.click(screen.getByText("Add a NAS, a disk or Dropbox"));
  fireEvent.change(screen.getByLabelText("Name"), { target: { value: "Cloud" } });
  fireEvent.change(screen.getByLabelText("Address"), { target: { value: "https://cloud/dav" } });
  fireEvent.change(screen.getByLabelText("Password"), { target: { value: "geheim" } });
  server.apiSetUploadTarget.mockRejectedValueOnce({ response: { data: { detail: "The server refuses" } } });
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  expect(await screen.findByText("The server refuses")).toBeInTheDocument();
  server.apiSetUploadTarget.mockResolvedValueOnce([{ name: "Cloud", kind: "webdav", url: "https://cloud/dav" }, NAS]);
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  expect(await screen.findByRole("radio", { name: "Cloud" })).toBeChecked();
  expect(server.apiSetUploadTarget).toHaveBeenLastCalledWith({
    kind: "webdav", verify: true, name: "Cloud", url: "https://cloud/dav", password: "geheim",
  });
});

it("escapes what is special in an address", () => {
  expect(downloadUrl("/STORM/50% #2/µ.tif")).toMatch(/\/download\/STORM\/50%25%20%232\/%C2%B5\.tif$/);
});

it("saves a folder file by file into a folder of this computer, without what is there", async () => {
  const written = {};
  const folder = (path) => ({
    name: path || "Data",
    getDirectoryHandle: async (name) => folder(`${path}${name}/`),
    getFileHandle: async (name) => ({
      getFile: async () => ({ size: name === "there.csv" ? 5 : 0 }),
      createWritable: async () => `${path}${name}`,
    }),
  });
  window.showDirectoryPicker = async () => folder("");
  jest.spyOn(api, "get").mockResolvedValue({
    data: [
      { path: "/STORM/run 1/a/x.tif", size: 3 },
      { path: "/STORM/run 1/there.csv", size: 5 },
    ],
  });
  // jsdom has no streams: the chunk goes through the counter into the "file"
  window.TransformStream = function (counter) {
    this.counter = counter;
  };
  window.fetch = jest.fn(async () => ({
    ok: true,
    body: {
      pipeThrough: ({ counter }) => ({
        pipeTo: async (target) => counter.transform({ byteLength: 3 }, { enqueue: (c) => (written[target] = c) }),
      }),
    },
  }));
  const seen = [];
  await act(() => saveToFolder([RUN], { onProgress: (s) => seen.push(s) }));
  expect(Object.keys(written)).toEqual(["run 1/a/x.tif"]);
  expect(seen.at(-1)).toMatchObject({ state: "done", files: 2, filesDone: 2, skipped: 1, bytes: 8, bytesDone: 8 });
});

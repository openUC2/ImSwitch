// The File Manager lists one folder and one page at a time (GET /FileManager/?path&offset&limit).
/* eslint-disable testing-library/no-container, testing-library/no-node-access */
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import FileManager from "../FileManager/FileManager";

// NavigationPane uses Object.groupBy (Node >= 21)
if (!Object.groupBy) {
  Object.groupBy = (items, keyOf) =>
    items.reduce((groups, item) => {
      (groups[keyOf(item)] ||= []).push(item);
      return groups;
    }, {});
}

beforeEach(() => {
  // a desktop screen
  window.matchMedia = (query) => ({
    matches: false,
    media: query,
    addEventListener: () => {},
    removeEventListener: () => {},
    addListener: () => {},
    removeListener: () => {},
  });
});

const PAGE = 200;
const folder = (path) => ({ name: path.split("/").pop(), isDirectory: true, path });
const file = (path) => ({ name: path.split("/").pop(), isDirectory: false, path, size: 1 });

// A server with "/big" (450 files) and "/runs" (one folder "/runs/a")
const server = {
  "": [folder("/big"), folder("/runs")],
  "/big": Array.from({ length: 450 }, (_, i) =>
    file(`/big/frame_${String(i).padStart(3, "0")}.tif`),
  ),
  "/runs": [folder("/runs/a")],
  "/runs/a": [file("/runs/a/img.png")],
};
const fakeListFolder = () =>
  jest.fn(async (path, offset) => {
    if (!server[path]) throw new Error("404");
    return { items: server[path].slice(offset, offset + PAGE), total: server[path].length };
  });

const renderFileManager = (listFolder, initialPath = "/") =>
  render(
    <FileManager
      files={[]}
      layout="list"
      onRefresh={() => {}}
      filePreviewPath="http://example.invalid/imswitch/api/"
      listFolder={listFolder}
      initialPath={initialPath}
    />,
  );

const rowCount = (container) => container.querySelectorAll(".files tbody tr").length;

it("shows a large folder a page at a time, the next one at the end of the list", async () => {
  const listFolder = fakeListFolder();
  const { container } = renderFileManager(listFolder, "/big");

  expect(await screen.findByText("200 of 450 shown")).toBeInTheDocument();
  await waitFor(() => expect(rowCount(container)).toBe(PAGE));
  expect(listFolder).toHaveBeenCalledWith("", 0);
  expect(listFolder).toHaveBeenCalledWith("/big", 0);

  // jsdom has no layout: every scroll is "at the end"
  fireEvent.scroll(container.querySelector(".files"));
  expect(await screen.findByText("400 of 450 shown")).toBeInTheDocument();

  fireEvent.click(screen.getByRole("button", { name: "Show more" }));
  await waitFor(() => expect(screen.queryByText(/ shown$/)).toBeNull());
  await waitFor(() => expect(rowCount(container)).toBe(450));
  expect(listFolder.mock.calls.filter(([path]) => path === "/big")).toEqual([
    ["/big", 0],
    ["/big", 200],
    ["/big", 400],
  ]);
}, 30000); // renders 600 rows: ~3 s alone, past the 5 s default in a full parallel run

it("lists a folder of the tree when it is unfolded", async () => {
  const listFolder = fakeListFolder();
  const { container } = renderFileManager(listFolder);
  const tree = container.querySelector(".navigation-pane");
  const runs = await within(tree).findByRole("button", { name: "runs" });
  expect(listFolder).not.toHaveBeenCalledWith("/runs", 0);

  fireEvent.click(runs.querySelector("span[aria-hidden]")); // the arrow
  expect(await within(tree).findByRole("button", { name: "a" })).toBeInTheDocument();
  expect(listFolder).toHaveBeenCalledWith("/runs", 0);
  expect(listFolder).not.toHaveBeenCalledWith("/runs/a", 0); // only when opened
});

it("opens a deep folder and lists the folders above it for the tree", async () => {
  const listFolder = fakeListFolder();
  renderFileManager(listFolder, "/runs/a/");
  expect(await screen.findByText("img.png")).toBeInTheDocument();
  expect(listFolder.mock.calls.map(([path]) => path).sort()).toEqual(["", "/runs", "/runs/a"]);
});

it("goes to the data folder when the folder asked for is gone", async () => {
  renderFileManager(fakeListFolder(), "/deleted");
  expect(await screen.findByText("big")).toBeInTheDocument();
  expect(document.querySelector(".breadcrumb")).toHaveTextContent("Home");
  expect(document.querySelector(".breadcrumb")).not.toHaveTextContent("deleted");
});

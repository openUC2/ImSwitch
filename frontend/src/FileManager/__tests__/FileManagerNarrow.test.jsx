// The responsive layout is classes on landmark-less containers (drawer, sheet) and jsdom
// has no CSS, so these checks look at the DOM directly.
/* eslint-disable testing-library/no-container, testing-library/no-node-access */
import { fireEvent, render, screen, within } from "@testing-library/react";
import FileManager from "../FileManager/FileManager";

// NavigationPane uses Object.groupBy (Node >= 21)
if (!Object.groupBy) {
  Object.groupBy = (items, keyOf) =>
    items.reduce((groups, item) => {
      (groups[keyOf(item)] ||= []).push(item);
      return groups;
    }, {});
}

// jsdom has no layout: answer the File Manager's media queries for a given screen
const setScreen = ({ width, coarse = false }) => {
  window.matchMedia = (query) => {
    const maxWidth = /max-width:\s*([\d.]+)px/.exec(query);
    const matches = maxWidth
      ? width <= parseFloat(maxWidth[1])
      : query.includes("pointer: coarse") && coarse;
    return {
      matches,
      media: query,
      addEventListener: () => {},
      removeEventListener: () => {},
      addListener: () => {},
      removeListener: () => {},
    };
  };
};

const files = [
  { name: "recordings", isDirectory: true, path: "/recordings" },
  { name: "2026-12-01", isDirectory: true, path: "/recordings/2026-12-01" },
  { name: "snaps", isDirectory: true, path: "/snaps" },
  {
    name: "a_very_long_acquisition_name_that_does_not_fit_on_a_phone.ome.tiff",
    isDirectory: false,
    path: "/a_very_long_acquisition_name_that_does_not_fit_on_a_phone.ome.tiff",
    size: 123456789,
    modifiedTime: 1764590000,
  },
  { name: "notes.txt", isDirectory: false, path: "/notes.txt", size: 2048 },
];

const renderFileManager = () =>
  render(
    <FileManager
      files={files.map((file) => ({ ...file }))} // renaming mutates the file objects
      layout="list"
      onRefresh={() => {}}
      filePreviewPath="http://example.invalid/imswitch/api/"
    />,
  );

describe("File Manager on a narrow screen", () => {
  beforeEach(() => setScreen({ width: 390, coarse: true }));

  it("hides the folder tree in a drawer that closes when a folder is picked", () => {
    const { container } = renderFileManager();
    const pane = container.querySelector(".navigation-pane");
    expect(pane).not.toHaveClass("open");
    expect(pane).not.toHaveAttribute("style");
    expect(container.querySelector(".sidebar-resize")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Show folders" }));
    expect(pane).toHaveClass("open");
    expect(container.querySelector(".fm-drawer-backdrop")).not.toBeNull();

    fireEvent.click(within(pane).getByText("snaps"));
    expect(pane).not.toHaveClass("open");
    expect(container.querySelector(".fm-drawer-backdrop")).toBeNull();
    expect(container.querySelector(".breadcrumb")).toHaveTextContent("snaps");
  });

  it("keeps the details closed until asked, then shows them as a sheet", () => {
    const { container } = renderFileManager();
    expect(container.querySelector(".metadata-pane-container")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Show details" }));
    expect(container.querySelector(".metadata-pane-container")).not.toBeNull();
    expect(container.querySelector(".folders-preview")).not.toHaveAttribute("style");
  });

  it("opens the row menu from the more button, fixed to the screen", () => {
    const { container } = renderFileManager();
    const buttons = screen.getAllByRole("button", { name: /^More actions for / });
    expect(buttons).toHaveLength(files.filter((f) => f.path.split("/").length === 2).length);

    fireEvent.click(screen.getByRole("button", { name: "More actions for notes.txt" }));
    const menu = container.querySelector(".fm-context-menu");
    expect(menu).toHaveClass("fm-context-menu-viewport");
    expect(within(menu).getByText("Rename")).toBeInTheDocument();
    expect(within(menu).getByText("Delete")).toBeInTheDocument();

    // The file is selected: the selection bar offers the details sheet
    expect(screen.getByRole("button", { name: "Show details" })).toBeInTheDocument();
    expect(container.querySelector(".fm-clear-selection")).toHaveTextContent("1 item selected");
  });
});

describe("File Manager on a desktop screen", () => {
  beforeEach(() => setScreen({ width: 1440 }));

  it("keeps the three-column layout without the touch additions", () => {
    const { container } = renderFileManager();
    expect(container.querySelector(".navigation-pane")).toHaveStyle({ width: "20%" });
    expect(container.querySelector(".sidebar-resize")).not.toBeNull();
    expect(container.querySelector(".metadata-pane-container")).not.toBeNull();
    expect(screen.queryByRole("button", { name: "Show folders" })).toBeNull();
    expect(screen.queryAllByRole("button", { name: /^More actions for / })).toHaveLength(0);
    expect(container.querySelector(".files")).toHaveClass("files list", { exact: true });
  });
});

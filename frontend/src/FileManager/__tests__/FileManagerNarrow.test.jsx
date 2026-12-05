// The responsive layout is classes on landmark-less containers (drawer, sheet) and jsdom
// has no layout, so these checks look at the DOM directly.
/* eslint-disable testing-library/no-container, testing-library/no-node-access */
import {
  fireEvent,
  render,
  screen,
  waitForElementToBeRemoved,
  within,
} from "@testing-library/react";
import { ThemeProvider } from "@mui/material/styles";
import FileManager from "../FileManager/FileManager";
import { makeAppTheme } from "../../themes/appTheme";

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

// theme: the app theme to render in (as App.jsx does); none = MUI's default theme
const renderFileManager = ({ theme, onDelete } = {}) => {
  const fileManager = (
    <FileManager
      files={files.map((file) => ({ ...file }))} // renaming mutates the file objects
      layout="list"
      onRefresh={() => {}}
      onDelete={onDelete}
      filePreviewPath="http://example.invalid/imswitch/api/"
      listFolder={() => new Promise(() => {})} // layout only: the folders stay as given
    />
  );
  return render(theme ? <ThemeProvider theme={theme}>{fileManager}</ThemeProvider> : fileManager);
};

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

  it("opens the row menu from the more button, fixed to the screen", async () => {
    const { container } = renderFileManager();
    const buttons = screen.getAllByRole("button", { name: /^More actions for / });
    expect(buttons).toHaveLength(files.filter((f) => f.path.split("/").length === 2).length);

    fireEvent.click(screen.getByRole("button", { name: "More actions for notes.txt" }));
    // A popover on the page (MUI's Menu), not inside the scrolling list: it is placed
    // in screen coordinates and kept inside the screen
    const menu = document.querySelector(".fm-context-menu");
    expect(menu.closest(".MuiPopover-root").parentElement).toBe(document.body);
    expect(within(menu).getByText("Rename")).toBeInTheDocument();
    expect(within(menu).getByText("Delete")).toBeInTheDocument();

    // The file is selected: with the menu closed, the selection bar offers the details sheet
    fireEvent.keyDown(screen.getByRole("menu"), { key: "Escape" });
    await waitForElementToBeRemoved(() => document.querySelector(".fm-context-menu"));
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
    const filesView = container.querySelector(".files");
    expect(filesView).toHaveClass("list");
    expect(within(filesView).getAllByRole("columnheader").map((th) => th.textContent)).toEqual([
      "",
      "Name",
      "Modified",
      "Size",
    ]);
  });

  it("asks before deleting, in a dialog", () => {
    const onDelete = jest.fn();
    renderFileManager({ onDelete });
    fireEvent.click(screen.getByText("notes.txt"));
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    const dialog = screen.getByRole("dialog");
    expect(dialog).toHaveTextContent('Are you sure you want to delete "notes.txt"?');

    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(onDelete).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Delete" }));
    expect(onDelete).toHaveBeenCalledWith([expect.objectContaining({ path: "/notes.txt" })]);
  });

  it("keeps the right-click menu inside the screen", () => {
    // jsdom has no layout: give the menu a size (jsdom's window is 1024 x 768)
    const size = (dimension, value) =>
      jest.spyOn(HTMLElement.prototype, dimension, "get").mockImplementation(function () {
        return this.classList.contains("fm-context-menu") ? value : 0;
      });
    const spies = [size("offsetWidth", 220), size("offsetHeight", 300)];
    try {
      renderFileManager();
      fireEvent.contextMenu(screen.getByText("notes.txt"), { clientX: 1000, clientY: 740 });
      const menu = document.querySelector(".fm-context-menu");
      const left = parseFloat(menu.style.left);
      const top = parseFloat(menu.style.top);
      expect(left).toBeGreaterThanOrEqual(0);
      expect(top).toBeGreaterThanOrEqual(0);
      expect(left + 220).toBeLessThanOrEqual(window.innerWidth);
      expect(top + 300).toBeLessThanOrEqual(window.innerHeight);
    } finally {
      spies.forEach((spy) => spy.mockRestore());
    }
  });
});

describe("File Manager in the app theme", () => {
  beforeEach(() => setScreen({ width: 1440 }));

  it.each([
    ["dark", true],
    ["light", false],
  ])("takes its colours from the %s theme", (_, dark) => {
    const theme = makeAppTheme({ dark });
    const { container } = renderFileManager({ theme });
    expect(container.querySelector(".file-explorer")).toHaveStyle({
      backgroundColor: theme.palette.background.paper,
      color: theme.palette.text.primary,
    });
    // A picked folder is marked with the theme's selected style, not a colour of its own
    const tree = container.querySelector(".navigation-pane");
    fireEvent.click(within(tree).getByText("snaps"));
    expect(within(tree).getByRole("button", { name: "snaps" })).toHaveClass("Mui-selected");
  });

  it("scales its fixed sizes with the UI size", () => {
    const detailsWidthAt = (uiScale) => {
      const { container, unmount } = renderFileManager({ theme: makeAppTheme({ uiScale }) });
      const { width } = container.querySelector(".metadata-pane-container").style;
      unmount();
      return width;
    };
    expect(detailsWidthAt(1)).toBe("280px");
    expect(detailsWidthAt(0.5)).toBe("140px");
  });
});

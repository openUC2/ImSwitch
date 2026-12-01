import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Box, Breadcrumbs, IconButton, Link, Menu, MenuItem, Tooltip } from "@mui/material";
import HomeOutlined from "@mui/icons-material/HomeOutlined";
import MoreHorizIcon from "@mui/icons-material/MoreHoriz";
import NavigateNextIcon from "@mui/icons-material/NavigateNext";
import { useFileNavigation } from "../../contexts/FileNavigationContext";
import { useLayout } from "../../contexts/LayoutContext";
import { useUiScale } from "../../hooks/useUiScale";

// The open folder's path. When it does not fit, the folders between Home and the
// open one fold into "…" (a menu), never the open folder itself: a long name is
// cut short instead.
const BreadCrumb = () => {
  const { currentPath, setCurrentPath } = useFileNavigation();
  const { isNarrow } = useLayout();
  const uiScale = useUiScale();
  const breadCrumbRef = useRef(null);
  const [width, setWidth] = useState(0);
  const [fold, setFold] = useState({ key: "", count: 0 });
  const [menuAnchor, setMenuAnchor] = useState(null);

  const folders = useMemo(() => {
    let path = "";
    return (currentPath ?? "").split("/").map((item) => ({
      name: item || "Home",
      path: item === "" ? item : (path += `/${item}`),
    }));
  }, [currentPath]);

  // Follow the width of the bar (columns dragged, window resized)
  useEffect(() => {
    const element = breadCrumbRef.current;
    if (!element || typeof ResizeObserver === "undefined") return undefined;
    const observer = new ResizeObserver(([entry]) =>
      setWidth(Math.round(entry.contentRect.width)),
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  // The whole path again when it or the room changes, then one more folder folded
  // per pass until the path fits (before the browser paints)
  const foldKey = `${currentPath}|${width}`;
  const folded = fold.key === foldKey ? fold.count : 0;
  const canFoldMore = folded < folders.length - 2;
  useLayoutEffect(() => {
    const list = breadCrumbRef.current?.querySelector("ol");
    if (list && canFoldMore && list.scrollWidth > list.clientWidth + 1) {
      setFold({ key: foldKey, count: folded + 1 });
    }
  }, [foldKey, folded, canFoldMore]);

  const hiddenFolders = folders.slice(1, 1 + folded);
  const visibleFolders = [folders[0], ...folders.slice(1 + folded)];
  const lastIndex = visibleFolders.length - 1;

  const switchPath = (path) => setCurrentPath(path);

  const crumbs = visibleFolders.map((folder, index) => (
    <Link
      key={folder.path || "home"}
      component="button"
      type="button"
      underline="hover"
      color={index === lastIndex ? "text.primary" : "text.secondary"}
      title={folder.name}
      onClick={() => switchPath(folder.path)}
      sx={{
        display: "flex",
        alignItems: "center",
        gap: 0.5,
        maxWidth: "100%",
        fontSize: "0.875rem",
        fontWeight: index === lastIndex ? 500 : 400,
      }}
    >
      {index === 0 && <HomeOutlined fontSize="small" />}
      <Box
        component="span"
        sx={{ minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
      >
        {folder.name}
      </Box>
    </Link>
  ));
  if (hiddenFolders.length > 0) {
    crumbs.splice(
      1,
      0,
      <Tooltip key="hidden-folders" title="Show more folders">
        <IconButton
          size="small"
          aria-label="Show more folders"
          aria-haspopup="menu"
          onClick={(e) => setMenuAnchor(e.currentTarget)}
          sx={{ p: 0.25 }}
        >
          <MoreHorizIcon fontSize="small" />
        </IconButton>
      </Tooltip>,
    );
  }

  return (
    <Box
      className="bread-crumb-container"
      sx={{
        flex: "none",
        display: "flex",
        alignItems: "center",
        minHeight: 40 * uiScale, // the height of the details pane's header beside it
        px: 1.5,
        borderBottom: 1,
        borderColor: "divider",
      }}
    >
      <Breadcrumbs
        ref={breadCrumbRef}
        className="breadcrumb"
        aria-label="Folder path"
        maxItems={Number.MAX_SAFE_INTEGER}
        separator={<NavigateNextIcon fontSize="small" />}
        sx={{
          flex: 1,
          minWidth: 0,
          color: "text.secondary",
          "& .MuiBreadcrumbs-ol": { flexWrap: "nowrap", overflow: "hidden" },
          "& .MuiBreadcrumbs-li": { flex: "none", minWidth: 0 },
          // Nothing left to fold: the open folder's name shrinks to an ellipsis
          "& .MuiBreadcrumbs-li:last-of-type": canFoldMore ? {} : { flexShrink: 1 },
          "& .MuiBreadcrumbs-separator": { mx: 0.25 },
        }}
      >
        {crumbs}
      </Breadcrumbs>
      <Menu
        anchorEl={menuAnchor}
        open={!!menuAnchor}
        onClose={() => setMenuAnchor(null)}
        MenuListProps={{ dense: !isNarrow }}
      >
        {hiddenFolders.map((folder) => (
          <MenuItem
            key={folder.path}
            onClick={() => {
              switchPath(folder.path);
              setMenuAnchor(null);
            }}
            sx={{ maxWidth: "80vw" }}
          >
            <Box
              component="span"
              sx={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
            >
              {folder.name}
            </Box>
          </MenuItem>
        ))}
      </Menu>
    </Box>
  );
};

export default BreadCrumb;

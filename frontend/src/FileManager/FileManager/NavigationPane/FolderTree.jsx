import { useEffect, useState } from "react";
import { Box, Collapse, List, ListItemButton, ListItemIcon, ListItemText } from "@mui/material";
import ChevronRightIcon from "@mui/icons-material/ChevronRight";
import FolderOpenOutlined from "@mui/icons-material/FolderOpenOutlined";
import FolderOutlined from "@mui/icons-material/FolderOutlined";
import { useFileNavigation } from "../../contexts/FileNavigationContext";
import { useFiles } from "../../contexts/FilesContext";
import { useLayout } from "../../contexts/LayoutContext";
import { useUiScale } from "../../hooks/useUiScale";

// One folder of the tree and, expanded, its subfolders. A click opens the folder;
// the arrow (or the right / left arrow key) expands and collapses it. A folder not
// listed yet gets an arrow too: expanding it lists it (a zarr store is not unfolded).
const FolderTree = ({ folder, depth = 0, onFolderSelect }) => {
  const [isOpen, setIsOpen] = useState(false);
  const { currentPath, setCurrentPath } = useFileNavigation();
  const { folders, loadFolder } = useFiles();
  const { isNarrow } = useLayout();
  const uiScale = useUiScale();
  const isActive = currentPath === folder.path;
  const unlisted = !folders[folder.path] && !folder.name.endsWith(".zarr");
  const hasChildren = folder.subDirectories.length > 0 || unlisted;

  const handleFolderSwitch = () => {
    setCurrentPath(folder.path);
    onFolderSelect?.(folder);
  };

  const expand = (open) => {
    if (open && unlisted) loadFolder(folder.path);
    setIsOpen(open);
  };

  const handleCollapseChange = (e) => {
    e.stopPropagation();
    expand(!isOpen);
  };

  const handleKeyDown = (e) => {
    if (!hasChildren) return;
    if (e.key === "ArrowRight" && !isOpen) expand(true);
    else if (e.key === "ArrowLeft" && isOpen) expand(false);
  };

  // Expand the folders above the open one, also when it was opened from the
  // list or the breadcrumb
  useEffect(() => {
    if (currentPath.startsWith(`${folder.path}/`)) setIsOpen(true);
  }, [currentPath, folder.path]);

  return (
    <>
      <ListItemButton
        selected={isActive}
        onClick={handleFolderSwitch}
        onKeyDown={handleKeyDown}
        aria-expanded={hasChildren ? isOpen : undefined}
        title={folder.name}
        sx={{
          pl: 0.5 + depth * 1.75,
          pr: 1,
          mx: 0.5,
          borderRadius: 1,
          minHeight: isNarrow ? 40 * uiScale : undefined,
        }}
      >
        <Box
          component="span"
          onClick={hasChildren ? handleCollapseChange : undefined}
          aria-hidden
          sx={{
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            alignSelf: "stretch",
            flex: "none",
            width: isNarrow ? "2rem" : "1.5rem",
            visibility: hasChildren ? "visible" : "hidden",
            color: "action.active",
          }}
        >
          <ChevronRightIcon
            fontSize="small"
            sx={(theme) => ({
              transform: isOpen ? "rotate(90deg)" : "none",
              transition: theme.transitions.create("transform", {
                duration: theme.transitions.duration.shortest,
              }),
            })}
          />
        </Box>
        <ListItemIcon sx={{ minWidth: 0, mr: 1 }}>
          {isOpen || isActive ? (
            <FolderOpenOutlined fontSize="small" />
          ) : (
            <FolderOutlined fontSize="small" />
          )}
        </ListItemIcon>
        <ListItemText
          primary={folder.name}
          primaryTypographyProps={{ noWrap: true }}
          sx={{ my: 0, minWidth: 0 }}
        />
      </ListItemButton>
      {hasChildren && (
        <Collapse in={isOpen} timeout="auto" unmountOnExit>
          <List dense disablePadding>
            {folder.subDirectories.map((item) => (
              <FolderTree
                key={item.path}
                folder={item}
                depth={depth + 1}
                onFolderSelect={onFolderSelect}
              />
            ))}
          </List>
        </Collapse>
      )}
    </>
  );
};

export default FolderTree;

import { useEffect, useRef, useState } from "react";
import {
  Box,
  Checkbox,
  IconButton,
  Portal,
  TableCell,
  TableRow,
  Typography,
} from "@mui/material";
import { alpha } from "@mui/material/styles";
import MoreVertIcon from "@mui/icons-material/MoreVert";
import FileIcon from "../../components/FileIcon";
import CreateFolderAction from "../Actions/CreateFolder/CreateFolder.action";
import RenameAction from "../Actions/Rename/Rename.action";
import { getDataSize } from "../../utils/getDataSize";
import { formatDate } from "../../utils/formatDate";
import { useFileNavigation } from "../../contexts/FileNavigationContext";
import { useSelection } from "../../contexts/SelectionContext";
import { useClipBoard } from "../../contexts/ClipboardContext";
import { useLayout } from "../../contexts/LayoutContext";
import { useUiScale } from "../../hooks/useUiScale";
import { columnSx } from "./FilesHeader";

// A tile's background when selected (+ hover): the same as MUI's selected table rows
const selectedBackground = (theme, hover = false) =>
  alpha(
    theme.palette.primary.main,
    theme.palette.action.selectedOpacity + (hover ? theme.palette.action.hoverOpacity : 0),
  );

// One file or folder: a table row in the list layout, a tile in the grid layout.
const FileItem = ({
  index,
  file,
  onCreateFolder,
  onRename,
  enableFilePreview,
  onFileOpen,
  selectedFileIndexes,
  triggerAction,
  handleContextMenu,
  setLastSelectedFile,
  showRowMenu = false,
}) => {
  const [fileSelected, setFileSelected] = useState(false);
  const [lastClickTime, setLastClickTime] = useState(0);
  const [isDropZone, setIsDropZone] = useState(false);
  const [tooltipPosition, setTooltipPosition] = useState(null);

  const { activeLayout, isNarrow, isTouch } = useLayout();
  const uiScale = useUiScale();
  const { setCurrentPath, currentPathFiles } = useFileNavigation();
  const { setSelectedFiles } = useSelection();
  const { clipBoard, handleCutCopy, setClipBoard, handlePasting } = useClipBoard();
  const dragIconRef = useRef(null);

  const isList = activeLayout === "list";
  const highlighted = fileSelected || !!file.isEditing;
  const isFileMoving =
    clipBoard?.isMoving &&
    clipBoard.files.find((f) => f.name === file.name && f.path === file.path);

  const handleFileAccess = () => {
    if (file.isDirectory) {
      setCurrentPath(file.path);
      setSelectedFiles([]);
    } else if (file.isImage) {
      triggerAction.show("imagePreview");
    } else {
      onFileOpen(file);
      enableFilePreview && triggerAction.show("previewFile");
    }
  };

  const handleFileRangeSelection = (shiftKey, ctrlKey) => {
    if (selectedFileIndexes.length > 0 && shiftKey) {
      let reverseSelection = false;
      let startRange = selectedFileIndexes[0];
      let endRange = index;

      // Reverse Selection
      if (startRange >= endRange) {
        const temp = startRange;
        startRange = endRange;
        endRange = temp;
        reverseSelection = true;
      }

      const filesRange = currentPathFiles.slice(startRange, endRange + 1);
      setSelectedFiles(reverseSelection ? filesRange.reverse() : filesRange);
    } else if (selectedFileIndexes.length > 0 && ctrlKey) {
      // Remove file from selected files if it already exists on CTRL + Click, other push it in selectedFiles
      setSelectedFiles((prev) => {
        const filteredFiles = prev.filter((f) => f.path !== file.path);
        if (prev.length === filteredFiles.length) {
          return [...prev, file];
        }
        return filteredFiles;
      });
    } else {
      setSelectedFiles([file]);
    }
  };

  const handleFileSelection = (e) => {
    e.stopPropagation();
    if (file.isEditing) return;

    handleFileRangeSelection(e.shiftKey, e.ctrlKey);

    const currentTime = new Date().getTime();
    if (currentTime - lastClickTime < 300) {
      handleFileAccess();
      return;
    }
    setLastClickTime(currentTime);
  };

  const handleOnKeyDown = (e) => {
    if (e.key === "Enter") {
      e.stopPropagation();
      setSelectedFiles([file]);
      handleFileAccess();
    }
  };

  const handleItemContextMenu = (e) => {
    e.stopPropagation();
    e.preventDefault();

    if (file.isEditing) return;

    if (!fileSelected) {
      setSelectedFiles([file]);
    }

    setLastSelectedFile(file);
    handleContextMenu(e, true);
  };

  // "More" button (touch screens have no right click): the same menu, opened under it
  const handleRowMenuClick = (e) => {
    e.stopPropagation();
    if (file.isEditing) return;

    if (!fileSelected) {
      setSelectedFiles([file]);
    }

    setLastSelectedFile(file);
    const anchor = e.currentTarget.getBoundingClientRect();
    handleContextMenu({ clientX: anchor.right, clientY: anchor.bottom, alignRight: true }, true);
  };

  const handleCheckboxChange = (e) => {
    if (e.target.checked) {
      setSelectedFiles((prev) => [...prev, file]);
    } else {
      setSelectedFiles((prev) =>
        prev.filter((f) => f.name !== file.name && f.path !== file.path),
      );
    }

    setFileSelected(e.target.checked);
  };

  const handleDragStart = (e) => {
    e.dataTransfer.setDragImage(dragIconRef.current, 30, 50);
    e.dataTransfer.effectAllowed = "copy";
    handleCutCopy(true);
  };

  const handleDragEnd = () => setClipBoard(null);

  const handleDragEnterOver = (e) => {
    e.preventDefault();
    if (fileSelected || !file.isDirectory) {
      e.dataTransfer.dropEffect = "none";
    } else {
      setTooltipPosition({ x: e.clientX, y: e.clientY + 12 });
      e.dataTransfer.dropEffect = "copy";
      setIsDropZone(true);
    }
  };

  const handleDragLeave = (e) => {
    // To stay in dragging state for the child elements of the target drop-zone
    if (!e.currentTarget.contains(e.relatedTarget)) {
      setIsDropZone(false);
      setTooltipPosition(null);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    if (fileSelected || !file.isDirectory) return;

    handlePasting(file);
    setIsDropZone(false);
    setTooltipPosition(null);
  };

  useEffect(() => {
    setFileSelected(selectedFileIndexes.includes(index));
  }, [selectedFileIndexes, index]);

  const nameEditor =
    file.isEditing &&
    (triggerAction.actionType === "createFolder" ? (
      <CreateFolderAction
        file={file}
        onCreateFolder={onCreateFolder}
        triggerAction={triggerAction}
      />
    ) : (
      <RenameAction file={file} onRename={onRename} triggerAction={triggerAction} />
    ));

  const checkbox = !file.isEditing && (
    <Checkbox
      size="small"
      className="fm-item-checkbox"
      checked={fileSelected}
      onChange={handleCheckboxChange}
      onClick={(e) => e.stopPropagation()}
      inputProps={{ "aria-label": `Select ${file.name}` }}
      sx={[
        // Compact under a mouse; touch layouts keep the theme's finger-sized box
        !isNarrow && !isTouch && { p: 0.5 },
        !isList && { position: "absolute", top: "0.125rem", left: "0.125rem" },
      ]}
    />
  );

  const rowMenuButton = showRowMenu && (
    <IconButton
      size="small"
      className="fm-row-menu-btn"
      title="More actions"
      aria-label={`More actions for ${file.name}`}
      aria-haspopup="menu"
      disabled={!!file.isEditing}
      onClick={handleRowMenuClick}
      // Enter on the button must not also open the file (row shortcut)
      onKeyDown={(e) => e.stopPropagation()}
      sx={isList ? undefined : { position: "absolute", top: "0.125rem", right: "0.125rem" }}
    >
      <MoreVertIcon fontSize="small" />
    </IconButton>
  );

  // While a selection is dragged over a folder: where it goes, next to the pointer.
  // The drag picture is drawn from the hidden icon below.
  const dragHelpers = (
    <>
      {tooltipPosition && (
        // In the page body: inside the list (a size container) "fixed" would be
        // relative to the list, not to the screen
        <Portal>
          <Box
            className="drag-move-tooltip"
            sx={{
              position: "fixed",
              top: tooltipPosition.y,
              left: tooltipPosition.x,
              zIndex: "tooltip",
              pointerEvents: "none",
              px: 1,
              py: 0.25,
              border: 1,
              borderColor: "divider",
              borderRadius: 1,
              bgcolor: "background.paper",
              color: "text.primary",
              typography: "caption",
              whiteSpace: "nowrap",
            }}
          >
            Move to <strong>{file.name}</strong>
          </Box>
        </Portal>
      )}
      <Box
        ref={dragIconRef}
        aria-hidden
        sx={{
          position: "absolute",
          top: -1000,
          left: -1000,
          display: "flex",
          p: 0.5,
          borderRadius: 1,
          bgcolor: "primary.main",
          color: "primary.contrastText",
        }}
      >
        <FileIcon file={file} size="3rem" sx={{ color: "inherit" }} />
      </Box>
    </>
  );

  const itemProps = {
    className: [
      "file-item-container",
      highlighted && "file-selected",
      isDropZone && "file-drop-zone",
      isFileMoving && "file-moving",
    ]
      .filter(Boolean)
      .join(" "),
    tabIndex: 0,
    title: file.name,
    onClick: handleFileSelection,
    onKeyDown: handleOnKeyDown,
    onContextMenu: handleItemContextMenu,
    draggable: fileSelected,
    onDragStart: handleDragStart,
    onDragEnd: handleDragEnd,
    onDragEnter: handleDragEnterOver,
    onDragOver: handleDragEnterOver,
    onDragLeave: handleDragLeave,
    onDrop: handleDrop,
  };

  const stateSx = {
    cursor: "default",
    outline: "none",
    // The checkbox shows on hover and when selected; always where there is no hover
    "& .fm-item-checkbox": {
      visibility: highlighted || isNarrow || isTouch ? "visible" : "hidden",
    },
    "&:hover .fm-item-checkbox, &:focus-within .fm-item-checkbox": { visibility: "visible" },
    "&:focus-visible": {
      outline: (theme) => `2px solid ${theme.palette.primary.main}`,
      outlineOffset: -2,
    },
    ...(isDropZone && {
      outline: (theme) => `1px dashed ${theme.palette.primary.main}`,
      outlineOffset: -1,
    }),
    ...(isFileMoving && { opacity: 0.5 }),
  };

  if (isList) {
    return (
      <TableRow
        hover
        selected={highlighted}
        {...itemProps}
        sx={[stateSx, isNarrow && { height: 44 * uiScale }]}
      >
        <TableCell padding="none" align="center">
          {checkbox}
        </TableCell>
        <TableCell sx={columnSx.name}>
          <Box sx={{ display: "flex", alignItems: "center", gap: 1, minWidth: 0 }}>
            <FileIcon file={file} thumbnail />
            {nameEditor || (
              <Box
                component="span"
                className="file-name"
                sx={{ minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
              >
                {file.name}
              </Box>
            )}
          </Box>
          {dragHelpers}
        </TableCell>
        <TableCell sx={{ ...columnSx.date, color: "text.secondary" }}>
          {formatDate(file.modifiedTime || file.updatedAt)}
        </TableCell>
        <TableCell align="right" sx={{ ...columnSx.size, color: "text.secondary" }}>
          {file?.size > 0 ? getDataSize(file.size) : ""}
        </TableCell>
        {showRowMenu && (
          <TableCell padding="none" align="center">
            {rowMenuButton}
          </TableCell>
        )}
      </TableRow>
    );
  }

  return (
    <Box
      {...itemProps}
      sx={[
        stateSx,
        (theme) => ({
          position: "relative",
          minWidth: 0,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          gap: 0.75,
          px: 1,
          pt: 1.75,
          pb: 1,
          borderRadius: 1,
          bgcolor: highlighted ? selectedBackground(theme) : "transparent",
          "&:hover": {
            bgcolor: highlighted ? selectedBackground(theme, true) : theme.palette.action.hover,
          },
        }),
      ]}
    >
      {checkbox}
      {rowMenuButton}
      <FileIcon file={file} size="3rem" thumbnail />
      {nameEditor ? (
        <Box sx={{ width: "100%" }}>{nameEditor}</Box>
      ) : (
        <Typography
          variant="body2"
          className="file-name"
          sx={{
            width: "100%",
            textAlign: "center",
            lineHeight: 1.3,
            overflowWrap: "anywhere",
            overflow: "hidden",
            display: "-webkit-box",
            WebkitLineClamp: 2,
            WebkitBoxOrient: "vertical",
          }}
        >
          {file.name}
        </Typography>
      )}
      {dragHelpers}
    </Box>
  );
};

export default FileItem;

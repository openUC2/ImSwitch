import {
  Box,
  Button,
  IconButton,
  Toolbar as MuiToolbar,
  ToggleButton,
  ToggleButtonGroup,
  Tooltip,
} from "@mui/material";
import AccountTreeOutlined from "@mui/icons-material/AccountTreeOutlined";
import CloseIcon from "@mui/icons-material/Close";
import ContentCopyOutlined from "@mui/icons-material/ContentCopyOutlined";
import ContentCutOutlined from "@mui/icons-material/ContentCutOutlined";
import ContentPasteOutlined from "@mui/icons-material/ContentPasteOutlined";
import CreateNewFolderOutlined from "@mui/icons-material/CreateNewFolderOutlined";
import DeleteOutlined from "@mui/icons-material/DeleteOutlined";
import DriveFileMoveOutlined from "@mui/icons-material/DriveFileMoveOutlined";
import DriveFileRenameOutlineOutlined from "@mui/icons-material/DriveFileRenameOutlineOutlined";
import FileDownloadOutlined from "@mui/icons-material/FileDownloadOutlined";
import FileUploadOutlined from "@mui/icons-material/FileUploadOutlined";
import GridViewOutlined from "@mui/icons-material/GridViewOutlined";
import InfoOutlined from "@mui/icons-material/InfoOutlined";
import RefreshOutlined from "@mui/icons-material/RefreshOutlined";
import ViewListOutlined from "@mui/icons-material/ViewListOutlined";
import { useFileNavigation } from "../../contexts/FileNavigationContext";
import { useSelection } from "../../contexts/SelectionContext";
import { useClipBoard } from "../../contexts/ClipboardContext";
import { useLayout } from "../../contexts/LayoutContext";
import { validateApiCallback } from "../../utils/validateApiCallback";

// One toolbar action: a text button with its icon, or (narrow screens) the icon
// alone with the label as tooltip and accessible name. `pressed` marks a toggle.
const ToolbarAction = ({ icon, label, onClick, iconOnly = false, pressed, ...props }) => {
  const toggle = pressed === undefined ? {} : { "aria-pressed": pressed };
  if (iconOnly) {
    return (
      <Tooltip title={label}>
        <IconButton
          size="small"
          aria-label={label}
          onClick={onClick}
          color={pressed ? "primary" : "default"}
          {...toggle}
          {...props}
        >
          {icon}
        </IconButton>
      </Tooltip>
    );
  }
  return (
    <Button
      size="small"
      startIcon={icon}
      onClick={onClick}
      sx={{ flex: "none", whiteSpace: "nowrap" }}
      {...toggle}
      {...props}
    >
      {label}
    </Button>
  );
};

// The left side scrolls sideways within the bar if its actions ever outgrow it
const actionsSx = {
  display: "flex",
  alignItems: "center",
  gap: 0.5,
  minWidth: 0,
  overflowX: "auto",
  scrollbarWidth: "none",
  "&::-webkit-scrollbar": { display: "none" },
};

const Toolbar = ({
  allowCreateFolder = true,
  allowUploadFile = true,
  onLayoutChange,
  onRefresh,
  triggerAction,
  showMetadataPane,
  onToggleMetadataPane,
  showFolderDrawer = false,
  onToggleFolderDrawer,
}) => {
  const { currentFolder } = useFileNavigation();
  const { selectedFiles, setSelectedFiles, handleDownload } = useSelection();
  const { clipBoard, setClipBoard, handleCutCopy, handlePasting } = useClipBoard();
  const { activeLayout, setActiveLayout, isNarrow, isPhone } = useLayout();

  const detailsTitle = showMetadataPane ? "Hide details" : "Show details";
  const hasSelection = selectedFiles.length > 0;

  const handleFilePasting = () => handlePasting(currentFolder);

  const handleDownloadItems = () => {
    handleDownload();
    setSelectedFiles([]);
  };

  const handleLayoutChange = (_, layout) => {
    if (!layout) return; // a click on the active view keeps it
    setActiveLayout(layout);
    onLayoutChange(layout);
  };

  const handleRefresh = () => {
    validateApiCallback(onRefresh, "onRefresh");
    setClipBoard(null);
  };

  return (
    <MuiToolbar
      variant="dense"
      disableGutters
      className={`toolbar${hasSelection ? " file-selected" : ""}`}
      sx={{ flex: "none", gap: 1, px: 1, bgcolor: hasSelection ? "action.hover" : undefined }}
    >
      {hasSelection ? (
        // Selected files: what can be done with them. Narrow screens show icons only.
        <>
          <Box sx={{ ...actionsSx, flex: 1 }}>
            <ToolbarAction
              iconOnly={isNarrow}
              icon={<ContentCutOutlined fontSize="small" />}
              label="Cut"
              onClick={() => handleCutCopy(true)}
            />
            <ToolbarAction
              iconOnly={isNarrow}
              icon={<ContentCopyOutlined fontSize="small" />}
              label="Copy"
              onClick={() => handleCutCopy(false)}
            />
            {clipBoard?.files?.length > 0 && (
              <ToolbarAction
                iconOnly={isNarrow}
                icon={<ContentPasteOutlined fontSize="small" />}
                label="Paste"
                onClick={handleFilePasting}
              />
            )}
            {selectedFiles.length === 1 && (
              <ToolbarAction
                iconOnly={isNarrow}
                icon={<DriveFileRenameOutlineOutlined fontSize="small" />}
                label="Rename"
                onClick={() => triggerAction.show("rename")}
              />
            )}
            <ToolbarAction
              iconOnly={isNarrow}
              icon={<FileDownloadOutlined fontSize="small" />}
              label="Download"
              onClick={handleDownloadItems}
            />
            <ToolbarAction
              iconOnly={isNarrow}
              icon={<DriveFileMoveOutlined fontSize="small" />}
              label="Copy to"
              onClick={() => triggerAction.show("copyTo")}
            />
            <ToolbarAction
              iconOnly={isNarrow}
              icon={<DeleteOutlined fontSize="small" />}
              label="Delete"
              onClick={() => triggerAction.show("delete")}
            />
            {/* Narrow screens: the details sheet is closed by default, open it from here */}
            {isNarrow && (
              <ToolbarAction
                iconOnly
                icon={<InfoOutlined fontSize="small" />}
                label={detailsTitle}
                onClick={onToggleMetadataPane}
                pressed={!!showMetadataPane}
              />
            )}
          </Box>
          <Tooltip title="Clear selection">
            <Button
              size="small"
              color="inherit"
              className="fm-clear-selection"
              endIcon={<CloseIcon fontSize="small" />}
              onClick={() => setSelectedFiles([])}
              sx={{
                flex: "none",
                whiteSpace: "nowrap",
                // Phones: the count without its words
                "& .fm-selected-label": { display: { xs: "none", sm: "inline" } },
              }}
            >
              <span>
                {selectedFiles.length}
                <span className="fm-selected-label">
                  {" "}
                  item{selectedFiles.length > 1 && "s"} selected
                </span>
              </span>
            </Button>
          </Tooltip>
        </>
      ) : (
        <>
          <Box sx={{ ...actionsSx, flex: 1 }}>
            {/* Narrow screens: the folder tree is a drawer, opened from here */}
            {isNarrow && onToggleFolderDrawer && (
              <Tooltip title={showFolderDrawer ? "Hide folders" : "Show folders"}>
                <IconButton
                  size="small"
                  aria-label={showFolderDrawer ? "Hide folders" : "Show folders"}
                  aria-expanded={showFolderDrawer}
                  color={showFolderDrawer ? "primary" : "default"}
                  onClick={onToggleFolderDrawer}
                >
                  <AccountTreeOutlined fontSize="small" />
                </IconButton>
              </Tooltip>
            )}
            {allowCreateFolder && (
              <ToolbarAction
                iconOnly={isPhone}
                icon={<CreateNewFolderOutlined fontSize="small" />}
                label="New folder"
                onClick={() => triggerAction.show("createFolder")}
              />
            )}
            {allowUploadFile && (
              <ToolbarAction
                iconOnly={isPhone}
                icon={<FileUploadOutlined fontSize="small" />}
                label="Upload"
                onClick={() => triggerAction.show("uploadFile")}
              />
            )}
            <ToolbarAction
              iconOnly={isPhone}
              icon={<DriveFileMoveOutlined fontSize="small" />}
              label="Copy to"
              onClick={() => triggerAction.show("copyTo")}
            />
            {!!clipBoard && (
              <ToolbarAction
                iconOnly={isPhone}
                icon={<ContentPasteOutlined fontSize="small" />}
                label="Paste"
                onClick={handleFilePasting}
              />
            )}
          </Box>
          <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, flex: "none" }}>
            <ToolbarAction
              iconOnly
              icon={<InfoOutlined fontSize="small" />}
              label={detailsTitle}
              onClick={onToggleMetadataPane}
              pressed={!!showMetadataPane}
            />
            <ToggleButtonGroup
              size="small"
              exclusive
              value={activeLayout}
              onChange={handleLayoutChange}
              aria-label="View"
            >
              <Tooltip title="List">
                <ToggleButton value="list" aria-label="List view" sx={{ p: 0.75 }}>
                  <ViewListOutlined fontSize="small" />
                </ToggleButton>
              </Tooltip>
              <Tooltip title="Grid">
                <ToggleButton value="grid" aria-label="Grid view" sx={{ p: 0.75 }}>
                  <GridViewOutlined fontSize="small" />
                </ToggleButton>
              </Tooltip>
            </ToggleButtonGroup>
            <ToolbarAction
              iconOnly
              icon={<RefreshOutlined fontSize="small" />}
              label="Refresh"
              onClick={handleRefresh}
            />
          </Box>
        </>
      )}
    </MuiToolbar>
  );
};

export default Toolbar;

import { useEffect, useState } from "react";
import { Backdrop, Box, CircularProgress, Paper } from "@mui/material";
import { alpha } from "@mui/material/styles";
import Toolbar from "./Toolbar/Toolbar";
import NavigationPane from "./NavigationPane/NavigationPane";
import BreadCrumb from "./BreadCrumb/BreadCrumb";
import FileList from "./FileList/FileList";
import MetadataPane from "./MetadataPane/MetadataPane";
import Actions from "./Actions/Actions";
import { FilesProvider } from "../contexts/FilesContext";
import { listFolderAPI } from "../api/listFolderAPI";
import { FileNavigationProvider } from "../contexts/FileNavigationContext";
import { SelectionProvider } from "../contexts/SelectionContext";
import { ClipBoardProvider } from "../contexts/ClipboardContext";
import { LayoutProvider } from "../contexts/LayoutContext";
import { useTriggerAction } from "../hooks/useTriggerAction";
import { useColumnResize } from "../hooks/useColumnResize";
import {
  COARSE_POINTER_QUERY,
  NARROW_SCREEN_QUERY,
  PHONE_SCREEN_QUERY,
  useMediaQuery,
} from "../hooks/useMediaQuery";
import { useUiScale } from "../hooks/useUiScale";
import PropTypes from "prop-types";
import {
  dateStringValidator,
  urlValidator,
} from "../validators/propValidators";

// The drag handle on a column's edge (desktop): a line that turns the primary
// colour under the mouse and while dragged.
const ResizeHandle = ({ side, active, className, onMouseDown }) => {
  const uiScale = useUiScale();
  return (
    <Box
      className={className}
      onMouseDown={onMouseDown}
      sx={{
        position: "absolute",
        top: 0,
        bottom: 0,
        [side]: 0,
        zIndex: 1,
        width: 6 * uiScale,
        cursor: "col-resize",
        [side === "right" ? "borderRight" : "borderLeft"]: 1,
        borderColor: active ? "primary.main" : "divider",
        "&:hover": { borderColor: "primary.main" },
      }}
    />
  );
};

const FileManager = ({
  files,
  fileUploadConfig,
  isLoading,
  onCreateFolder,
  onFileUploading = () => {},
  onFileUploaded = () => {},
  onPaste,
  onRename,
  onDownload,
  onDelete = () => null,
  onLayoutChange = () => {},
  onRefresh,
  onFileOpen = () => {},
  onOpenWithVizarr = null,
  onOpenInNapari = null,
  onError = () => {},
  layout = "grid",
  enableFilePreview = true,
  maxFileSize,
  filePreviewPath,
  acceptedFileTypes,
  height = "100%",
  width = "100%",
  initialPath = "/",
  listFolder = listFolderAPI, // (path, offset) => { items, total }: one page of a folder
}) => {
  const triggerAction = useTriggerAction();
  const uiScale = useUiScale();
  const [showMetadataPane, setShowMetadataPane] = useState(true);
  const { containerRef, treeWidth, detailsWidth, dragging, startDragging } = useColumnResize({
    uiScale,
  });

  // Narrow screens (< 900 px) get one column: the folder tree is a drawer over the
  // list and the details a sheet under it, both closed until asked for. They keep
  // their own state, so the desktop layout comes back as it was.
  const isNarrow = useMediaQuery(NARROW_SCREEN_QUERY);
  const isPhone = useMediaQuery(PHONE_SCREEN_QUERY);
  const isTouch = useMediaQuery(COARSE_POINTER_QUERY);
  const [showFolderDrawer, setShowFolderDrawer] = useState(false);
  const [showDetailsSheet, setShowDetailsSheet] = useState(false);
  const folderDrawerOpen = isNarrow && showFolderDrawer;
  const detailsVisible = isNarrow ? showDetailsSheet : showMetadataPane;
  const setDetailsVisible = isNarrow ? setShowDetailsSheet : setShowMetadataPane;

  useEffect(() => {
    if (!isNarrow) setShowFolderDrawer(false);
  }, [isNarrow]);

  return (
    <Paper
      variant="outlined"
      component="section"
      className="file-explorer"
      aria-label="File Manager"
      onContextMenu={(e) => e.preventDefault()}
      style={{ height, width }}
      sx={{
        position: "relative",
        display: "flex",
        flexDirection: "column",
        minWidth: 0,
        maxWidth: "100%",
        overflow: "hidden",
        cursor: "default",
        userSelect: "none",
        // A double tap opens a file: no double-tap zoom, no long-press callout
        ...(isNarrow && { touchAction: "manipulation", WebkitTouchCallout: "none" }),
      }}
    >
      {isLoading && (
        <Box
          sx={{
            position: "absolute",
            inset: 0,
            zIndex: 6,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            bgcolor: (theme) => alpha(theme.palette.background.paper, 0.6),
          }}
        >
          <CircularProgress size={40 * uiScale} aria-label="Loading files" />
        </Box>
      )}
      <FilesProvider filesData={files} onError={onError} listFolder={listFolder}>
        <FileNavigationProvider initialPath={initialPath}>
          <SelectionProvider onDownload={onDownload}>
            <ClipBoardProvider onPaste={onPaste}>
              <LayoutProvider
                layout={layout}
                isNarrow={isNarrow}
                isPhone={isPhone}
                isTouch={isTouch}
              >
                <Toolbar
                  allowCreateFolder
                  allowUploadFile
                  onLayoutChange={onLayoutChange}
                  onRefresh={onRefresh}
                  triggerAction={triggerAction}
                  showMetadataPane={detailsVisible}
                  onToggleMetadataPane={() => setDetailsVisible((v) => !v)}
                  showFolderDrawer={folderDrawerOpen}
                  onToggleFolderDrawer={() => setShowFolderDrawer((v) => !v)}
                />
                <Box
                  ref={containerRef}
                  className="files-container"
                  sx={{
                    position: "relative",
                    flex: 1,
                    minHeight: 0,
                    display: "flex",
                    flexDirection: isNarrow ? "column" : "row",
                    borderTop: 1,
                    borderColor: "divider",
                  }}
                >
                  <Box
                    className={`navigation-pane${folderDrawerOpen ? " open" : ""}`}
                    style={isNarrow ? undefined : { width: `${treeWidth}%` }}
                    sx={
                      isNarrow
                        ? (theme) => ({
                            // A drawer over the list, from the left
                            position: "absolute",
                            top: 0,
                            bottom: 0,
                            left: 0,
                            zIndex: 5,
                            width: "min(85%, 20rem)",
                            display: "flex",
                            flexDirection: "column",
                            bgcolor: "background.paper",
                            borderRight: 1,
                            borderColor: "divider",
                            transform: "translateX(-100%)",
                            visibility: "hidden",
                            transition: theme.transitions.create(["transform", "visibility"], {
                              duration: theme.transitions.duration.shorter,
                            }),
                            "&.open": { transform: "none", visibility: "visible" },
                          })
                        : {
                            position: "relative",
                            flex: "none",
                            minWidth: 0,
                            display: "flex",
                            flexDirection: "column",
                          }
                    }
                  >
                    <NavigationPane
                      onFolderSelect={isNarrow ? () => setShowFolderDrawer(false) : undefined}
                    />
                    {/* No column resizing in the narrow layout: the tree is a drawer there */}
                    {!isNarrow && (
                      <ResizeHandle
                        side="right"
                        className={`sidebar-resize${dragging === "tree" ? " sidebar-dragging" : ""}`}
                        active={dragging === "tree"}
                        onMouseDown={startDragging("tree")}
                      />
                    )}
                  </Box>
                  {folderDrawerOpen && (
                    <Backdrop
                      open
                      className="fm-drawer-backdrop"
                      onClick={() => setShowFolderDrawer(false)}
                      sx={{ position: "absolute", zIndex: 4 }}
                    />
                  )}

                  <Box
                    className="folders-preview"
                    sx={{
                      flex: "1 1 auto",
                      minWidth: 0,
                      minHeight: 0,
                      display: "flex",
                      flexDirection: "column",
                    }}
                  >
                    <BreadCrumb />
                    <FileList
                      onCreateFolder={onCreateFolder}
                      onRename={onRename}
                      onFileOpen={onFileOpen}
                      onOpenWithVizarr={onOpenWithVizarr}
                      onOpenInNapari={onOpenInNapari}
                      onRefresh={onRefresh}
                      enableFilePreview={enableFilePreview}
                      triggerAction={triggerAction}
                    />
                  </Box>

                  {detailsVisible && (
                    <Box
                      className="metadata-pane-container"
                      style={isNarrow ? undefined : { width: detailsWidth }}
                      sx={
                        isNarrow
                          ? {
                              // A sheet docked under the list
                              flex: "none",
                              width: "100%",
                              height: { xs: "55%", sm: "45%" },
                              maxHeight: 420 * uiScale,
                              borderTop: 1,
                              borderColor: "divider",
                            }
                          : {
                              position: "relative",
                              flex: "none",
                              minWidth: 0,
                              pl: "1px", // room for the handle's line
                            }
                      }
                    >
                      {!isNarrow && (
                        <ResizeHandle
                          side="left"
                          className={`details-resize${dragging === "details" ? " sidebar-dragging" : ""}`}
                          active={dragging === "details"}
                          onMouseDown={startDragging("details")}
                        />
                      )}
                      <MetadataPane onClose={() => setDetailsVisible(false)} />
                    </Box>
                  )}
                </Box>

                <Actions
                  fileUploadConfig={fileUploadConfig}
                  onFileUploading={onFileUploading}
                  onFileUploaded={onFileUploaded}
                  onDelete={onDelete}
                  onRefresh={onRefresh}
                  maxFileSize={maxFileSize}
                  filePreviewPath={filePreviewPath}
                  acceptedFileTypes={acceptedFileTypes}
                  triggerAction={triggerAction}
                  onOpenWithVizarr={onOpenWithVizarr}
                  onOpenInNapari={onOpenInNapari}
                />
              </LayoutProvider>
            </ClipBoardProvider>
          </SelectionProvider>
        </FileNavigationProvider>
      </FilesProvider>
    </Paper>
  );
};

FileManager.displayName = "FileManager";

FileManager.propTypes = {
  files: PropTypes.arrayOf(
    PropTypes.shape({
      name: PropTypes.string.isRequired,
      isDirectory: PropTypes.bool.isRequired,
      path: PropTypes.string.isRequired,
      updatedAt: dateStringValidator,
      size: PropTypes.number,
    })
  ).isRequired,
  fileUploadConfig: PropTypes.shape({
    url: urlValidator,
    headers: PropTypes.objectOf(PropTypes.string),
  }),
  isLoading: PropTypes.bool,
  onCreateFolder: PropTypes.func,
  onFileUploading: PropTypes.func,
  onFileUploaded: PropTypes.func,
  onRename: PropTypes.func,
  onDelete: PropTypes.func,
  onPaste: PropTypes.func,
  onDownload: PropTypes.func,
  onLayoutChange: PropTypes.func,
  onRefresh: PropTypes.func,
  onFileOpen: PropTypes.func,
  onOpenWithVizarr: PropTypes.func,
  onOpenInNapari: PropTypes.func,
  onError: PropTypes.func,
  listFolder: PropTypes.func,
  layout: PropTypes.oneOf(["grid", "list"]),
  maxFileSize: PropTypes.number,
  enableFilePreview: PropTypes.bool,
  filePreviewPath: urlValidator,
  acceptedFileTypes: PropTypes.string,
  height: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
  width: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
};

export default FileManager;

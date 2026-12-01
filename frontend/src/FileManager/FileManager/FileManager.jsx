import { useEffect, useState } from "react";
import Loader from "../components/Loader/Loader";
import Toolbar from "./Toolbar/Toolbar";
import NavigationPane from "./NavigationPane/NavigationPane";
import BreadCrumb from "./BreadCrumb/BreadCrumb";
import FileList from "./FileList/FileList";
import MetadataPane from "./MetadataPane/MetadataPane";
import Actions from "./Actions/Actions";
import { FilesProvider } from "../contexts/FilesContext";
import { FileNavigationProvider } from "../contexts/FileNavigationContext";
import { SelectionProvider } from "../contexts/SelectionContext";
import { ClipBoardProvider } from "../contexts/ClipboardContext";
import { LayoutProvider } from "../contexts/LayoutContext";
import { useTriggerAction } from "../hooks/useTriggerAction";
import { useColumnResize } from "../hooks/useColumnResize";
import {
  COARSE_POINTER_QUERY,
  NARROW_SCREEN_QUERY,
  useMediaQuery,
} from "../hooks/useMediaQuery";
import PropTypes from "prop-types";
import {
  dateStringValidator,
  urlValidator,
} from "../validators/propValidators";
import "./FileManager.scss";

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
  height = "600px",
  width = "100%",
  initialPath = "/",
}) => {
  const triggerAction = useTriggerAction();
  const [showMetadataPane, setShowMetadataPane] = useState(true);
  const {
    containerRef,
    colSizes,
    isDragging,
    handleMouseMove,
    handleMouseUp,
    handleMouseDown,
  } = useColumnResize(20, 80);

  // Narrow screens (< 900 px) get one column: the folder tree is a drawer over the
  // list and the details a sheet under it, both closed until asked for. They keep
  // their own state, so the desktop layout comes back as it was.
  const isNarrow = useMediaQuery(NARROW_SCREEN_QUERY);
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
    <main
      className="file-explorer"
      onContextMenu={(e) => e.preventDefault()}
      style={{ height, width }}
    >
      <Loader isLoading={isLoading} />
      <FilesProvider filesData={files} onError={onError}>
        <FileNavigationProvider initialPath={initialPath}>
          <SelectionProvider onDownload={onDownload}>
            <ClipBoardProvider onPaste={onPaste}>
              <LayoutProvider layout={layout} isNarrow={isNarrow} isTouch={isTouch}>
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
                <section
                  ref={containerRef}
                  onMouseMove={handleMouseMove}
                  onMouseUp={handleMouseUp}
                  className="files-container"
                >
                  <div
                    className={`navigation-pane${folderDrawerOpen ? " open" : ""}`}
                    style={isNarrow ? undefined : { width: colSizes.col1 + "%" }}
                  >
                    <NavigationPane
                      onFolderSelect={isNarrow ? () => setShowFolderDrawer(false) : undefined}
                    />
                    {/* No column resizing in the narrow layout: the tree is a drawer there */}
                    {!isNarrow && (
                      <div
                        className={`sidebar-resize ${
                          isDragging ? "sidebar-dragging" : ""
                        }`}
                        onMouseDown={handleMouseDown}
                      />
                    )}
                  </div>
                  {folderDrawerOpen && (
                    <div
                      className="fm-drawer-backdrop"
                      onClick={() => setShowFolderDrawer(false)}
                    />
                  )}

                  <div
                    className="folders-preview"
                    style={
                      isNarrow
                        ? undefined
                        : {
                            width: showMetadataPane
                              ? `calc(${colSizes.col2}% - 280px)`
                              : colSizes.col2 + "%",
                          }
                    }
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
                  </div>

                  {detailsVisible && (
                    <div className="metadata-pane-container">
                      <MetadataPane
                        onClose={() => setDetailsVisible(false)}
                      />
                    </div>
                  )}
                </section>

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
    </main>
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
  layout: PropTypes.oneOf(["grid", "list"]),
  maxFileSize: PropTypes.number,
  enableFilePreview: PropTypes.bool,
  filePreviewPath: urlValidator,
  acceptedFileTypes: PropTypes.string,
  height: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
  width: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
};

export default FileManager;

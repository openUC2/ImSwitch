import { Box, Button, Table, TableBody, TableCell, TableRow, Typography } from "@mui/material";
import FileItem from "./FileItem";
import { useFileNavigation } from "../../contexts/FileNavigationContext";
import { useLayout } from "../../contexts/LayoutContext";
import ContextMenu from "../../components/ContextMenu";
import useFileList from "./useFileList";
import FilesHeader from "./FilesHeader";

const EMPTY_FOLDER = "This folder is empty.";
// Fetch the next page while the end of the list is this close (px)
const LOAD_AHEAD = 600;

const FileList = ({
  onCreateFolder,
  onRename,
  onFileOpen,
  onOpenWithVizarr,
  onOpenInNapari,
  onRefresh,
  enableFilePreview,
  triggerAction,
}) => {
  const { currentPathFiles, listing, loadMore } = useFileNavigation();
  const { activeLayout, isNarrow, isTouch } = useLayout();
  // No right click on a touch screen: every row gets a "more" button for the same menu
  const showRowMenu = isNarrow || isTouch;
  const isList = activeLayout === "list";

  const {
    emptySelecCtxItems,
    selecCtxItems,
    handleContextMenu,
    unselectFiles,
    visible,
    setVisible,
    setLastSelectedFile,
    selectedFileIndexes,
    clickPosition,
    isSelectionCtx,
  } = useFileList(
    onRefresh,
    enableFilePreview,
    triggerAction,
    onFileOpen,
    onOpenWithVizarr,
    onOpenInNapari,
  );

  const items = currentPathFiles?.map((file, index) => (
    <FileItem
      key={index}
      index={index}
      file={file}
      onCreateFolder={onCreateFolder}
      onRename={onRename}
      onFileOpen={onFileOpen}
      enableFilePreview={enableFilePreview}
      triggerAction={triggerAction}
      selectedFileIndexes={selectedFileIndexes}
      handleContextMenu={handleContextMenu}
      setLastSelectedFile={setLastSelectedFile}
      showRowMenu={showRowMenu}
    />
  ));
  const isEmpty = !(currentPathFiles?.length > 0);
  // a folder opened for the first time is empty until its first page arrives
  const emptyText = listing?.loading ? "Loading…" : EMPTY_FOLDER;
  // A folder is fetched a page at a time: the next one as the list is scrolled to its end
  const hasMore = !!listing && listing.loaded < listing.total;
  const handleScroll = (e) => {
    const { scrollHeight, scrollTop, clientHeight } = e.currentTarget;
    if (hasMore && scrollHeight - scrollTop - clientHeight < LOAD_AHEAD) loadMore();
  };

  return (
    <Box
      className={`files ${activeLayout}`}
      onContextMenu={handleContextMenu}
      onClick={unselectFiles}
      onScroll={handleScroll}
      sx={{
        position: "relative",
        flex: 1,
        minHeight: 0,
        overflow: "auto",
        overscrollBehavior: "contain",
        // The list's columns follow its own width (FilesHeader: columnSx)
        containerType: "inline-size",
      }}
    >
      {isList ? (
        <Table size="small" stickyHeader sx={{ tableLayout: "fixed" }}>
          <FilesHeader unselectFiles={unselectFiles} showRowMenu={showRowMenu} />
          <TableBody>
            {isEmpty ? (
              <TableRow>
                <TableCell
                  colSpan={showRowMenu ? 5 : 4}
                  align="center"
                  sx={{ py: 4, border: 0, color: "text.secondary" }}
                >
                  {emptyText}
                </TableCell>
              </TableRow>
            ) : (
              items
            )}
          </TableBody>
        </Table>
      ) : (
        <Box
          sx={{
            display: "grid",
            gridTemplateColumns: `repeat(auto-fill, minmax(${isNarrow ? "6.5rem" : "8.5rem"}, 1fr))`,
            alignContent: "start",
            gap: 0.75,
            p: 1,
          }}
        >
          {isEmpty ? (
            <Typography
              variant="body2"
              color="text.secondary"
              sx={{ gridColumn: "1 / -1", py: 4, textAlign: "center" }}
            >
              {emptyText}
            </Typography>
          ) : (
            items
          )}
        </Box>
      )}

      {hasMore && (
        <Box
          sx={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 1, py: 1.5 }}
        >
          <Typography variant="body2" color="text.secondary">
            {listing.loaded.toLocaleString()} of {listing.total.toLocaleString()} shown
          </Typography>
          <Button
            size="small"
            disabled={listing.loading}
            onClick={(e) => {
              e.stopPropagation(); // keep the selection
              loadMore();
            }}
          >
            Show more
          </Button>
        </Box>
      )}

      <ContextMenu
        items={isSelectionCtx ? selecCtxItems : emptySelecCtxItems}
        open={visible}
        onClose={() => setVisible(false)}
        position={clickPosition}
        isNarrow={isNarrow}
      />
    </Box>
  );
};

export default FileList;

import { Box, Checkbox, TableCell, TableHead, TableRow } from "@mui/material";
import { visuallyHidden } from "@mui/utils";
import { useSelection } from "../../contexts/SelectionContext";
import { useFileNavigation } from "../../contexts/FileNavigationContext";
import { useLayout } from "../../contexts/LayoutContext";

// Column widths of the list (rem: they follow the UI size with the text)
const CHECKBOX_COLUMN = "2.75rem";

// The list's columns, for the header and every row. The Modified column gives way
// to the names when the list is narrower than 30rem (a phone, or a desktop with
// the tree and details open); the details pane shows the date then.
export const columnSx = {
  name: { pl: 0.5, pr: 1, overflow: "hidden" },
  date: {
    width: "9.5rem",
    px: 1,
    whiteSpace: "nowrap",
    overflow: "hidden",
    textOverflow: "ellipsis",
    "@container (max-width: 30rem)": { display: "none" },
  },
  size: { width: "6rem", px: 1, whiteSpace: "nowrap" },
};

const FilesHeader = ({ unselectFiles, showRowMenu = false }) => {
  const { selectedFiles, setSelectedFiles } = useSelection();
  const { currentPathFiles } = useFileNavigation();
  const { isNarrow, isTouch } = useLayout();

  const allFilesSelected =
    currentPathFiles.length > 0 && selectedFiles.length === currentPathFiles.length;
  const someFilesSelected = selectedFiles.length > 0 && !allFilesSelected;

  const handleSelectAll = (e) => {
    if (e.target.checked) {
      setSelectedFiles(currentPathFiles);
    } else {
      unselectFiles();
    }
  };

  return (
    <TableHead>
      <TableRow
        sx={{
          // "Select all" shows on hover and while files are selected; always on
          // touch layouts, there is no hover to reveal it
          "& .fm-select-all": {
            visibility: isNarrow || isTouch || selectedFiles.length > 0 ? "visible" : "hidden",
          },
          "&:hover .fm-select-all": { visibility: "visible" },
          "& th": { whiteSpace: "nowrap" },
        }}
      >
        <TableCell padding="none" align="center" sx={{ width: CHECKBOX_COLUMN }}>
          <Checkbox
            size="small"
            className="fm-select-all"
            checked={allFilesSelected}
            indeterminate={someFilesSelected}
            onChange={handleSelectAll}
            // A click in the list clears the selection: not this one
            onClick={(e) => e.stopPropagation()}
            inputProps={{ "aria-label": "Select all" }}
            sx={isNarrow || isTouch ? undefined : { p: 0.5 }}
          />
        </TableCell>
        <TableCell sx={columnSx.name}>Name</TableCell>
        <TableCell sx={columnSx.date}>Modified</TableCell>
        <TableCell align="right" sx={columnSx.size}>
          Size
        </TableCell>
        {/* Above the rows' "more" buttons */}
        {showRowMenu && (
          <TableCell padding="none" sx={{ width: CHECKBOX_COLUMN }}>
            <Box component="span" sx={visuallyHidden}>
              Actions
            </Box>
          </TableCell>
        )}
      </TableRow>
    </TableHead>
  );
};

export default FilesHeader;

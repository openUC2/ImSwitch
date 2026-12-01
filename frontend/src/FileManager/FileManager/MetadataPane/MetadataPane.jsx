import { useEffect, useState } from "react";
import { Box, IconButton, Tooltip, Typography } from "@mui/material";
import CloseIcon from "@mui/icons-material/Close";
import { useSelection } from "../../contexts/SelectionContext";
import { useLayout } from "../../contexts/LayoutContext";
import { getFileManagerBaseUrl } from "../../api/api";
import { getDataSize } from "../../utils/getDataSize";
import { formatDate } from "../../utils/formatDate";
import FileIcon from "../../components/FileIcon";
import { DescriptionBlock, MetadataTable, metadataRows } from "../../components/MetadataTable";
import { useUiScale } from "../../hooks/useUiScale";

// Details of the one selected file: its picture, size and date, and for images
// the metadata the server reads from the file.
const MetadataPane = ({ onClose }) => {
  const { selectedFiles } = useSelection();
  const { isNarrow } = useLayout();
  const uiScale = useUiScale();
  const [metadata, setMetadata] = useState(null);
  const [loading, setLoading] = useState(false);
  const [thumbError, setThumbError] = useState(false);

  const file = selectedFiles.length === 1 ? selectedFiles[0] : null;

  useEffect(() => {
    if (!file) {
      setMetadata(null);
      return;
    }
    setThumbError(false);

    if (!file.isImage) {
      setMetadata(null);
      return;
    }

    let cancelled = false;
    setLoading(true);
    const url = `${getFileManagerBaseUrl()}/metadata${file.path}`;
    fetch(url)
      .then((r) => (r.ok ? r.json() : Promise.reject(r.statusText)))
      .then((data) => {
        if (!cancelled) setMetadata(data);
      })
      .catch(() => {
        if (!cancelled) setMetadata(null);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [file?.path]);

  const thumbUrl =
    file?.thumbnailPath && !thumbError
      ? `${getFileManagerBaseUrl()}${file.thumbnailPath}?size=512`
      : null;
  const rows = metadata ? metadataRows(metadata) : [];
  const modified = file ? formatDate(file.modifiedTime || file.updatedAt) : "";
  const info = file
    ? [file.size > 0 && getDataSize(file.size), modified, file.imageType?.toUpperCase()]
        .filter(Boolean)
        .join(" · ")
    : "";

  return (
    <Box
      className={`metadata-pane${file ? "" : " empty"}`}
      sx={{ height: "100%", display: "flex", flexDirection: "column", minHeight: 0 }}
    >
      <Box
        sx={{
          flex: "none",
          display: "flex",
          alignItems: "center",
          gap: 1,
          minHeight: (isNarrow ? 48 : 40) * uiScale,
          pl: 1.5,
          pr: 0.5,
          borderBottom: 1,
          borderColor: "divider",
        }}
      >
        <Typography
          variant="subtitle2"
          noWrap
          title={file?.name}
          sx={{ flex: 1, minWidth: 0, color: file ? "text.primary" : "text.secondary" }}
        >
          {file ? file.name : "Details"}
        </Typography>
        <Tooltip title="Close details">
          <IconButton size="small" aria-label="Close details" onClick={onClose}>
            <CloseIcon fontSize="small" />
          </IconButton>
        </Tooltip>
      </Box>

      <Box
        sx={{
          flex: 1,
          minHeight: 0,
          overflowY: "auto",
          p: 1.5,
          display: "flex",
          flexDirection: "column",
          gap: 1.5,
          userSelect: "text",
        }}
      >
        {!file ? (
          <Typography variant="body2" color="text.secondary" sx={{ m: "auto", textAlign: "center" }}>
            Select a file to view details
          </Typography>
        ) : (
          <>
            {thumbUrl ? (
              <Box
                sx={{
                  display: "flex",
                  justifyContent: "center",
                  p: 1,
                  border: 1,
                  borderColor: "divider",
                  borderRadius: 1,
                  bgcolor: "background.default",
                }}
              >
                <Box
                  component="img"
                  src={thumbUrl}
                  alt={file.name}
                  onError={() => setThumbError(true)}
                  sx={{
                    display: "block",
                    maxWidth: "100%",
                    maxHeight: (isNarrow ? 180 : 220) * uiScale,
                    objectFit: "contain",
                  }}
                />
              </Box>
            ) : (
              <Box sx={{ display: "flex", justifyContent: "center", py: 2 }}>
                <FileIcon file={file} size="4rem" sx={{ color: "text.disabled" }} />
              </Box>
            )}

            {info && (
              <Typography variant="caption" color="text.secondary">
                {info}
              </Typography>
            )}

            {loading && (
              <Typography variant="caption" color="text.secondary" sx={{ textAlign: "center" }}>
                Loading metadata...
              </Typography>
            )}

            {rows.length > 0 && <MetadataTable rows={rows} />}
            {metadata?.description && <DescriptionBlock value={metadata.description} />}

            {metadata && !loading && rows.length === 0 && !metadata.description && (
              <Typography variant="caption" color="text.secondary" sx={{ textAlign: "center" }}>
                No metadata available
              </Typography>
            )}
          </>
        )}
      </Box>
    </Box>
  );
};

export default MetadataPane;

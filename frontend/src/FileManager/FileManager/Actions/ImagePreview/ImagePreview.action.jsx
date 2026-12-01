import { useEffect, useState } from "react";
import { Box, Button, CircularProgress, DialogContent, Stack, Typography } from "@mui/material";
import ContentCopyOutlined from "@mui/icons-material/ContentCopyOutlined";
import FileDownloadOutlined from "@mui/icons-material/FileDownloadOutlined";
import LaunchOutlined from "@mui/icons-material/LaunchOutlined";
import OpenInNewOutlined from "@mui/icons-material/OpenInNewOutlined";
import ViewInArOutlined from "@mui/icons-material/ViewInArOutlined";
import { useSelection } from "../../../contexts/SelectionContext";
import { getFileManagerBaseUrl } from "../../../api/api";
import { getDataSize } from "../../../utils/getDataSize";
import FileIcon from "../../../components/FileIcon";
import { DescriptionBlock, MetadataTable, metadataRows } from "../../../components/MetadataTable";
import { useUiScale } from "../../../hooks/useUiScale";

const ImagePreviewAction = ({ onOpenWithVizarr, onOpenInNapari, triggerAction }) => {
  const { selectedFiles } = useSelection();
  const [isLoading, setIsLoading] = useState(true);
  const [hasError, setHasError] = useState(false);
  const [metadata, setMetadata] = useState(null);
  const [metaLoading, setMetaLoading] = useState(false);
  const uiScale = useUiScale();

  const file = selectedFiles[0];

  useEffect(() => {
    if (!file) return;
    let cancelled = false;
    setMetaLoading(true);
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
        if (!cancelled) setMetaLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [file?.path]);

  if (!file) return null;

  const base = getFileManagerBaseUrl();
  const thumbUrl = file.thumbnailPath ? `${base}${file.thumbnailPath}?size=1024` : null;
  const cleanPath = file.path.startsWith("/") ? file.path.slice(1) : file.path;
  const downloadUrl = `${base}/download/${cleanPath}`;

  const isZarr = /\.(zarr|tiff?)$/i.test(file.name || ""); // what the dataset viewer opens

  const handleDownload = () => {
    const link = document.createElement("a");
    link.href = downloadUrl;
    link.setAttribute("download", file.name);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const handleOpenInTab = () => {
    window.open(downloadUrl, "_blank");
  };

  const handleOpenInFiji = () => {
    const fijiUrl = `fiji://open?url=${encodeURIComponent(downloadUrl)}`;
    window.open(fijiUrl, "_self");
  };

  const handleOpenInVizarr = () => {
    if (onOpenWithVizarr) {
      onOpenWithVizarr(file);
      triggerAction.close();
    }
  };

  const handleOpenInNapari = () => {
    if (onOpenInNapari) {
      onOpenInNapari(file);
      triggerAction.close();
    }
  };

  const rows = metadata ? metadataRows(metadata) : [];
  const info = [file.imageType?.toUpperCase(), file.size > 0 && getDataSize(file.size)]
    .filter(Boolean)
    .join(" · ");

  return (
    <DialogContent sx={{ p: 1.5 }}>
      <Box
        sx={{
          display: "flex",
          flexDirection: { xs: "column", md: "row" },
          gap: 2,
          maxHeight: { md: "70dvh" },
        }}
      >
        <Box sx={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", gap: 1.5 }}>
          <Box
            sx={{
              position: "relative",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              minHeight: 200 * uiScale,
              maxHeight: "60dvh",
              overflow: "hidden",
              border: 1,
              borderColor: "divider",
              borderRadius: 1,
              bgcolor: "background.default",
            }}
          >
            {thumbUrl && !hasError ? (
              <>
                {isLoading && (
                  <CircularProgress size={40 * uiScale} sx={{ position: "absolute" }} />
                )}
                <Box
                  component="img"
                  src={thumbUrl}
                  alt={file.name}
                  onLoad={() => {
                    setIsLoading(false);
                    setHasError(false);
                  }}
                  onError={() => {
                    setIsLoading(false);
                    setHasError(true);
                  }}
                  sx={{
                    display: "block",
                    maxWidth: "100%",
                    maxHeight: "60dvh",
                    objectFit: "contain",
                    visibility: isLoading ? "hidden" : "visible",
                  }}
                />
              </>
            ) : (
              <Stack alignItems="center" spacing={1.5} sx={{ p: 5, color: "text.disabled" }}>
                <FileIcon file={file} size="4rem" sx={{ color: "inherit" }} />
                <Typography variant="body2">Preview not available</Typography>
              </Stack>
            )}
          </Box>

          <Stack direction="row" spacing={1} useFlexGap flexWrap="wrap">
            <Button
              size="small"
              variant="outlined"
              startIcon={<FileDownloadOutlined />}
              onClick={handleDownload}
            >
              Download
            </Button>
            <Button
              size="small"
              variant="outlined"
              startIcon={<OpenInNewOutlined />}
              onClick={handleOpenInTab}
            >
              Open in tab
            </Button>
            <Button
              size="small"
              variant="outlined"
              startIcon={<LaunchOutlined />}
              onClick={handleOpenInFiji}
            >
              Fiji
            </Button>
            {onOpenInNapari && (
              <Button
                size="small"
                variant="outlined"
                startIcon={<ContentCopyOutlined />}
                onClick={handleOpenInNapari}
              >
                napari
              </Button>
            )}
            {isZarr && onOpenWithVizarr && (
              <Button
                size="small"
                variant="outlined"
                startIcon={<ViewInArOutlined />}
                onClick={handleOpenInVizarr}
              >
                OME-Zarr Viewer
              </Button>
            )}
          </Stack>
        </Box>

        <Box
          sx={{
            width: { xs: "100%", md: 280 * uiScale },
            flex: "none",
            minHeight: 0,
            overflowY: { md: "auto" },
            display: "flex",
            flexDirection: "column",
            gap: 1,
            userSelect: "text",
          }}
        >
          <Typography variant="subtitle2" noWrap title={file.name}>
            {file.name}
          </Typography>
          {info && (
            <Typography variant="caption" color="text.secondary">
              {info}
            </Typography>
          )}
          {metaLoading && (
            <Typography variant="caption" color="text.secondary">
              Loading metadata...
            </Typography>
          )}
          {rows.length > 0 && <MetadataTable rows={rows} />}
          {metadata?.description && <DescriptionBlock value={metadata.description} />}
        </Box>
      </Box>
    </DialogContent>
  );
};

export default ImagePreviewAction;

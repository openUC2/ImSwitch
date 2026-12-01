import { useState } from "react";
import { Box, Button, CircularProgress, DialogContent, Stack, Typography } from "@mui/material";
import FileDownloadOutlined from "@mui/icons-material/FileDownloadOutlined";
import { getFileExtension } from "../../../utils/getFileExtension";
import { useSelection } from "../../../contexts/SelectionContext";
import { getDataSize } from "../../../utils/getDataSize";
import FileIcon from "../../../components/FileIcon";
import { useUiScale } from "../../../hooks/useUiScale";

const imageExtensions = ["jpg", "jpeg", "png"];
const videoExtensions = ["mp4", "mov", "avi"];
const audioExtensions = ["mp3", "wav", "m4a"];
const iFrameExtensions = ["txt", "pdf"];
const previewExtensions = [
  ...imageExtensions,
  ...videoExtensions,
  ...audioExtensions,
  ...iFrameExtensions,
];

const PreviewFileAction = ({ filePreviewPath }) => {
  const [isLoading, setIsLoading] = useState(true);
  const [hasError, setHasError] = useState(false);
  const { selectedFiles } = useSelection();
  const uiScale = useUiScale();
  const file = selectedFiles[0];
  const extension = getFileExtension(file.name)?.toLowerCase();
  const filePath = `${filePreviewPath}FileManager/download${file.path}`;
  const isPdf = extension === "pdf";

  const handleLoad = () => {
    setIsLoading(false);
    setHasError(false);
  };

  const handleError = () => {
    setIsLoading(false);
    setHasError(true);
  };

  const handleDownload = () => {
    window.location.href = filePath;
  };

  const unavailable = hasError || !previewExtensions.includes(extension);
  // Pictures and documents show once loaded (media players load themselves)
  const showsWhenLoaded =
    imageExtensions.includes(extension) || iFrameExtensions.includes(extension);

  return (
    <DialogContent sx={{ display: "flex", p: 1.5 }}>
      <Box
        className="file-previewer"
        sx={{
          position: "relative",
          flex: 1,
          minWidth: 0,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          // Phones show the preview full screen: it fills the dialog there
          height: {
            sm: isPdf ? "75dvh" : "60dvh",
            md: isPdf ? "85dvh" : "40dvh",
          },
        }}
      >
        {unavailable ? (
          <Stack alignItems="center" spacing={1.5} sx={{ textAlign: "center", p: 2 }}>
            <FileIcon file={file} size="4.5rem" sx={{ color: "text.disabled" }} />
            <Typography variant="subtitle1">
              Sorry! Preview is not available for this file.
            </Typography>
            <Typography variant="body2" color="text.secondary" sx={{ overflowWrap: "anywhere" }}>
              {file.name}
              {file.size > 0 && ` – ${getDataSize(file.size)}`}
            </Typography>
            <Button variant="outlined" startIcon={<FileDownloadOutlined />} onClick={handleDownload}>
              Download
            </Button>
          </Stack>
        ) : (
          <>
            {isLoading && showsWhenLoaded && (
              <CircularProgress size={40 * uiScale} sx={{ position: "absolute" }} />
            )}
            {imageExtensions.includes(extension) && (
              <Box
                component="img"
                src={filePath}
                alt="Preview Unavailable"
                onLoad={handleLoad}
                onError={handleError}
                sx={{
                  maxWidth: "100%",
                  maxHeight: "100%",
                  objectFit: "contain",
                  visibility: isLoading ? "hidden" : "visible",
                }}
              />
            )}
            {videoExtensions.includes(extension) && (
              <Box
                component="video"
                src={filePath}
                controls
                autoPlay
                sx={{ width: "100%", maxHeight: "100%" }}
              />
            )}
            {audioExtensions.includes(extension) && (
              <Box
                component="audio"
                src={filePath}
                controls
                autoPlay
                sx={{ width: { xs: "100%", sm: "60%" } }}
              />
            )}
            {iFrameExtensions.includes(extension) && (
              <Box
                component="iframe"
                title={file.name}
                src={filePath}
                onLoad={handleLoad}
                onError={handleError}
                sx={{
                  width: "100%",
                  height: "100%",
                  border: 0,
                  // Text files bring no background of their own: keep them readable
                  bgcolor: "common.white",
                  visibility: isLoading ? "hidden" : "visible",
                }}
              />
            )}
          </>
        )}
      </Box>
    </DialogContent>
  );
};

export default PreviewFileAction;

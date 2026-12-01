import { useEffect, useRef, useState } from "react";
import { Box, IconButton, LinearProgress, ListItem, Tooltip, Typography } from "@mui/material";
import CheckCircleOutline from "@mui/icons-material/CheckCircleOutline";
import CloseIcon from "@mui/icons-material/Close";
import ReplayIcon from "@mui/icons-material/Replay";
import FileIcon from "../../../components/FileIcon";
import { getDataSize } from "../../../utils/getDataSize";
import { useFiles } from "../../../contexts/FilesContext";
import { useUiScale } from "../../../hooks/useUiScale";

const UploadItem = ({
  index,
  fileData,
  setFiles,
  setIsUploading,
  fileUploadConfig,
  onFileUploaded,
  handleFileRemove,
}) => {
  const [uploadProgress, setUploadProgress] = useState(0);
  const [isUploaded, setIsUploaded] = useState(false);
  const [isCanceled, setIsCanceled] = useState(false);
  const [uploadFailed, setUploadFailed] = useState(false);
  const xhrRef = useRef();
  const { onError } = useFiles();
  const uiScale = useUiScale();

  const handleUploadError = (xhr) => {
    setUploadProgress(0);
    setIsUploading((prev) => ({
      ...prev,
      [index]: false,
    }));
    const error = {
      type: "upload",
      message: "Upload failed.",
      response: {
        status: xhr.status,
        statusText: xhr.statusText,
        data: xhr.response,
      },
    };

    setFiles((prev) =>
      prev.map((file, i) => {
        if (index === i) {
          return {
            ...file,
            error: error.message,
          };
        }
        return file;
      }),
    );

    setUploadFailed(true);

    onError(error, fileData.file);
  };

  const fileUpload = (fileData) => {
    if (!!fileData.error) return;

    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhrRef.current = xhr;
      setIsUploading((prev) => ({
        ...prev,
        [index]: true,
      }));

      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable) {
          const progress = Math.round((event.loaded / event.total) * 100);
          setUploadProgress(progress);
        }
      };

      xhr.onload = () => {
        setIsUploading((prev) => ({
          ...prev,
          [index]: false,
        }));
        if (xhr.status === 200 || xhr.status === 201) {
          setIsUploaded(true);
          onFileUploaded(xhr.response);
          resolve(xhr.response);
        } else {
          reject(xhr.statusText);
          handleUploadError(xhr);
        }
      };

      xhr.onerror = () => {
        reject(xhr.statusText);
        handleUploadError(xhr);
      };

      xhr.open("POST", fileUploadConfig?.url, true);
      const headers = fileUploadConfig?.headers;
      for (let key in headers) {
        xhr.setRequestHeader(key, headers[key]);
      }

      const formData = new FormData();
      const appendData = fileData?.appendData;
      for (let key in appendData) {
        appendData[key] && formData.append(key, appendData[key]);
      }
      formData.append("file", fileData.file);

      xhr.send(formData);
    });
  };

  useEffect(() => {
    // Prevent double uploads with strict mode
    if (!xhrRef.current) {
      fileUpload(fileData);
    }
  }, []);

  const handleAbortUpload = () => {
    if (xhrRef.current) {
      xhrRef.current.abort();
      setIsUploading((prev) => ({
        ...prev,
        [index]: false,
      }));
      setIsCanceled(true);
      setUploadProgress(0);
    }
  };

  const handleRetry = () => {
    if (fileData?.file) {
      setFiles((prev) =>
        prev.map((file, i) => {
          if (index === i) {
            return {
              ...file,
              error: false,
            };
          }
          return file;
        }),
      );
      fileUpload({ ...fileData, error: false });
      setIsCanceled(false);
      setUploadFailed(false);
    }
  };

  // File was removed by the user beacuse it was unsupported or exceeds file size limit.
  if (!!fileData.removed) {
    return null;
  }

  const status = isCanceled
    ? "Canceled"
    : fileData.error || (isUploaded ? "Completed" : `${uploadProgress}% done`);
  const stopLabel = fileData.error ? "Remove" : "Abort upload";

  return (
    <ListItem disableGutters divider sx={{ gap: 1.5, alignItems: "flex-start" }}>
      <FileIcon file={{ name: fileData.file?.name }} size="2rem" />
      <Box sx={{ flex: 1, minWidth: 0 }}>
        <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
          <Typography
            variant="body2"
            noWrap
            title={fileData.file?.name}
            sx={{ flex: 1, minWidth: 0 }}
          >
            {fileData.file?.name}
          </Typography>
          <Typography variant="caption" color="text.secondary" sx={{ flex: "none" }}>
            {getDataSize(fileData.file?.size)}
          </Typography>
          {isUploaded ? (
            <CheckCircleOutline color="success" fontSize="small" titleAccess="Uploaded" />
          ) : isCanceled || uploadFailed ? (
            <Tooltip title="Retry">
              <IconButton size="small" onClick={handleRetry}>
                <ReplayIcon fontSize="small" />
              </IconButton>
            </Tooltip>
          ) : (
            <Tooltip title={stopLabel}>
              <IconButton
                size="small"
                onClick={fileData.error ? () => handleFileRemove(index) : handleAbortUpload}
              >
                <CloseIcon fontSize="small" />
              </IconButton>
            </Tooltip>
          )}
        </Box>
        {!fileData.error && (
          <LinearProgress
            variant="determinate"
            value={uploadProgress}
            sx={{ my: 0.5, height: 4 * uiScale, borderRadius: 1 }}
          />
        )}
        <Typography
          variant="caption"
          color={isCanceled || fileData.error ? "error" : "text.secondary"}
        >
          {status}
        </Typography>
      </Box>
    </ListItem>
  );
};

export default UploadItem;

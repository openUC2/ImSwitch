import { useRef, useState } from "react";
import {
  Box,
  Button,
  CircularProgress,
  DialogContent,
  List,
  Typography,
} from "@mui/material";
import CloudUploadOutlined from "@mui/icons-material/CloudUploadOutlined";
import FileUploadOutlined from "@mui/icons-material/FileUploadOutlined";
import UploadItem from "./UploadItem";
import { useFileNavigation } from "../../../contexts/FileNavigationContext";
import { getFileExtension } from "../../../utils/getFileExtension";
import { getDataSize } from "../../../utils/getDataSize";
import { useFiles } from "../../../contexts/FilesContext";
import { useUiScale } from "../../../hooks/useUiScale";

const UploadFileAction = ({
  fileUploadConfig,
  maxFileSize,
  acceptedFileTypes,
  onFileUploading,
  onFileUploaded,
}) => {
  const [files, setFiles] = useState([]);
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState({});
  const { currentFolder, currentPathFiles } = useFileNavigation();
  const { onError } = useFiles();
  const fileInputRef = useRef(null);
  const uiScale = useUiScale();
  const hasFiles = files.length > 0;

  const checkFileError = (file) => {
    if (acceptedFileTypes) {
      const extError = !acceptedFileTypes.includes(getFileExtension(file.name));
      if (extError) return "File type is not allowed.";
    }

    const fileExists = currentPathFiles.some(
      (item) => item.name.toLowerCase() === file.name.toLowerCase() && !item.isDirectory,
    );
    if (fileExists) return "File already exists.";

    const sizeError = maxFileSize && file.size > maxFileSize;
    if (sizeError) return `Maximum upload size is ${getDataSize(maxFileSize, 0)}.`;
  };

  const setSelectedFiles = (selectedFiles) => {
    selectedFiles = selectedFiles.filter(
      (item) =>
        !files.some((fileData) => fileData.file.name.toLowerCase() === item.name.toLowerCase()),
    );

    if (selectedFiles.length > 0) {
      const newFiles = selectedFiles.map((file) => {
        const appendData = onFileUploading(file, currentFolder);
        const error = checkFileError(file);
        error && onError({ type: "upload", message: error }, file);
        return {
          file: file,
          appendData: appendData,
          ...(error && { error: error }),
        };
      });
      setFiles((prev) => [...prev, ...newFiles]);
    }
  };

  // Todo: Also validate allowed file extensions on drop
  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const droppedFiles = Array.from(e.dataTransfer.files);
    setSelectedFiles(droppedFiles);
  };

  const handleChooseFile = (e) => {
    const choosenFiles = Array.from(e.target.files);
    setSelectedFiles(choosenFiles);
  };

  const handleFileRemove = (index) => {
    setFiles((prev) => {
      const newFiles = prev.map((file, i) => {
        if (index === i) {
          return {
            ...file,
            removed: true,
          };
        }
        return file;
      });

      // If every file is removed, empty files array
      if (newFiles.every((file) => !!file.removed)) return [];

      return newFiles;
    });
  };

  const uploading = Object.values(isUploading).some((fileUploading) => fileUploading);

  return (
    <DialogContent>
      <Box sx={{ display: "flex", flexDirection: { xs: "column", md: "row" }, gap: 2 }}>
        <Box sx={{ width: { xs: "100%", md: hasFiles ? "40%" : "100%" }, flex: "none" }}>
          {/* Phones cannot drag files in: just the button there */}
          <Box
            onDrop={handleDrop}
            onDragOver={(e) => e.preventDefault()}
            onDragEnter={() => setIsDragging(true)}
            onDragLeave={() => setIsDragging(false)}
            sx={{
              display: { xs: "none", sm: "flex" },
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              gap: 1,
              height: { sm: "6rem", md: "13.75rem" },
              mb: 2,
              border: 2,
              borderStyle: "dashed",
              borderColor: isDragging ? "primary.main" : "divider",
              borderRadius: 1,
              bgcolor: "action.hover",
              color: "text.secondary",
              "&:hover": { borderColor: "primary.main" },
              // The drop events belong to the zone, not to its icon and text
              "& > *": { pointerEvents: "none" },
            }}
          >
            <CloudUploadOutlined sx={{ fontSize: "2rem" }} />
            <Typography variant="body2">Drag files to upload</Typography>
          </Box>
          <Box sx={{ display: "flex", justifyContent: "center" }}>
            <Button
              variant="outlined"
              startIcon={<FileUploadOutlined />}
              onClick={() => fileInputRef.current?.click()}
            >
              Choose File
            </Button>
            <input
              ref={fileInputRef}
              type="file"
              hidden
              onChange={handleChooseFile}
              multiple
              accept={acceptedFileTypes}
            />
          </Box>
        </Box>
        {hasFiles && (
          <Box sx={{ flex: 1, minWidth: 0 }}>
            <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
              <Typography variant="subtitle2">{uploading ? "Uploading" : "Completed"}</Typography>
              {uploading && <CircularProgress size={14 * uiScale} />}
            </Box>
            <List
              dense
              disablePadding
              sx={{ maxHeight: { xs: "40vh", md: "13.75rem" }, overflowY: "auto", mt: 1 }}
            >
              {files.map((fileData, index) => (
                <UploadItem
                  index={index}
                  key={index}
                  fileData={fileData}
                  setFiles={setFiles}
                  fileUploadConfig={fileUploadConfig}
                  setIsUploading={setIsUploading}
                  onFileUploaded={onFileUploaded}
                  handleFileRemove={handleFileRemove}
                />
              ))}
            </List>
          </Box>
        )}
      </Box>
    </DialogContent>
  );
};

export default UploadFileAction;

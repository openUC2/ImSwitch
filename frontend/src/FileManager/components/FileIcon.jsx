import { useEffect, useState } from "react";
import { Box } from "@mui/material";
import ArticleOutlined from "@mui/icons-material/ArticleOutlined";
import AudioFileOutlined from "@mui/icons-material/AudioFileOutlined";
import CodeOutlined from "@mui/icons-material/CodeOutlined";
import DataObjectOutlined from "@mui/icons-material/DataObjectOutlined";
import DescriptionOutlined from "@mui/icons-material/DescriptionOutlined";
import FolderOutlined from "@mui/icons-material/FolderOutlined";
import FolderZipOutlined from "@mui/icons-material/FolderZipOutlined";
import ImageOutlined from "@mui/icons-material/ImageOutlined";
import InsertDriveFileOutlined from "@mui/icons-material/InsertDriveFileOutlined";
import PictureAsPdfOutlined from "@mui/icons-material/PictureAsPdfOutlined";
import SlideshowOutlined from "@mui/icons-material/SlideshowOutlined";
import TableChartOutlined from "@mui/icons-material/TableChartOutlined";
import TerminalOutlined from "@mui/icons-material/TerminalOutlined";
import VideoFileOutlined from "@mui/icons-material/VideoFileOutlined";
import { getFileManagerBaseUrl } from "../api/api";

const ICONS_BY_TYPE = [
  [PictureAsPdfOutlined, ["pdf"]],
  [ImageOutlined, ["jpg", "jpeg", "png", "gif", "bmp", "tif", "tiff", "webp"]],
  [ArticleOutlined, ["txt", "md", "log"]],
  [DescriptionOutlined, ["doc", "docx"]],
  [VideoFileOutlined, ["mp4", "webm", "mov", "avi"]],
  [AudioFileOutlined, ["mp3", "m4a", "wav"]],
  [FolderZipOutlined, ["zip"]],
  [SlideshowOutlined, ["ppt", "pptx"]],
  [TableChartOutlined, ["xls", "xlsx", "csv"]],
  [TerminalOutlined, ["exe"]],
  [DataObjectOutlined, ["json", "xml"]],
  [
    CodeOutlined,
    ["html", "css", "js", "jsx", "ts", "tsx", "php", "py", "java", "cpp", "c", "sql", "svg"],
  ],
];
const ICONS = Object.fromEntries(
  ICONS_BY_TYPE.flatMap(([icon, extensions]) => extensions.map((ext) => [ext, icon])),
);

// The icon component for a file (or a { name } of a file being uploaded).
export const fileIconFor = (file) => {
  if (file?.isDirectory) return FolderOutlined;
  const name = file?.name ?? "";
  const extension = name.includes(".") ? name.split(".").pop().toLowerCase() : "";
  return ICONS[extension] ?? InsertDriveFileOutlined;
};

// A file's icon, or with `thumbnail` its picture when the server has one. `size`
// is a CSS length; rem follows the UI size.
const FileIcon = ({ file, size = "1.25rem", thumbnail = false, sx }) => {
  const [thumbError, setThumbError] = useState(false);

  // A list slot reused for another file tries that file's picture again
  useEffect(() => setThumbError(false), [file?.path]);

  if (thumbnail && file?.thumbnailPath && !thumbError) {
    return (
      <Box
        component="img"
        className="file-thumb"
        src={`${getFileManagerBaseUrl()}${file.thumbnailPath}?size=128`}
        alt=""
        loading="lazy"
        draggable={false}
        onError={() => setThumbError(true)}
        sx={{
          display: "block",
          flex: "none",
          width: size,
          height: size,
          objectFit: "cover",
          borderRadius: 0.5,
          bgcolor: "action.hover",
          ...sx,
        }}
      />
    );
  }

  const Icon = fileIconFor(file);
  return <Icon sx={{ flex: "none", fontSize: size, color: "action.active", ...sx }} />;
};

export default FileIcon;

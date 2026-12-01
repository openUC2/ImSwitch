import { useEffect, useState } from "react";
import { Box, List, Typography } from "@mui/material";
import FolderTree from "./FolderTree";
import { getParentPath } from "../../utils/getParentPath";
import { useFiles } from "../../contexts/FilesContext";

// onFolderSelect: called when a folder is picked (the narrow layout closes its drawer)
const NavigationPane = ({ onFolderSelect }) => {
  const [foldersTree, setFoldersTree] = useState([]);
  const { files } = useFiles();

  const createChildRecursive = (path, foldersStruct) => {
    if (!foldersStruct[path]) return []; // No children for this path (folder)

    return foldersStruct[path]?.map((folder) => {
      return {
        ...folder,
        subDirectories: createChildRecursive(folder.path, foldersStruct),
      };
    });
  };

  useEffect(() => {
    if (Array.isArray(files)) {
      const folders = files.filter((file) => file.isDirectory);
      // Grouping folders by parent path
      const foldersStruct = Object.groupBy(folders, ({ path }) => getParentPath(path));
      setFoldersTree(() => {
        const rootPath = "";
        return createChildRecursive(rootPath, foldersStruct);
      });
    }
  }, [files]);

  return (
    <Box className="sb-folders-list" sx={{ flex: 1, minHeight: 0, overflowY: "auto", py: 0.5 }}>
      {foldersTree?.length > 0 ? (
        <List dense disablePadding component="nav" aria-label="Folders">
          {foldersTree.map((folder) => (
            <FolderTree key={folder.path} folder={folder} onFolderSelect={onFolderSelect} />
          ))}
        </List>
      ) : (
        <Typography variant="body2" color="text.secondary" sx={{ p: 2, textAlign: "center" }}>
          Nothing here yet
        </Typography>
      )}
    </Box>
  );
};

export default NavigationPane;

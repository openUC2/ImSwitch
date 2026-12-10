import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { useFiles } from "./FilesContext";

const FileNavigationContext = createContext();

const folderNames = (path) => (path ?? "").split("/").filter(Boolean);

// Folder paths are "/a/b", the data folder is "" (also given as "/" or "a/b/")
const toFolderPath = (path) => {
  const names = folderNames(path);
  return names.length ? `/${names.join("/")}` : "";
};

// "/a/b" -> ["", "/a", "/a/b"]: the folder and the ones above it
const withParents = (path) => {
  const names = folderNames(path);
  return ["", ...names.map((_, i) => `/${names.slice(0, i + 1).join("/")}`)];
};

export const FileNavigationProvider = ({ children, initialPath }) => {
  const { files, folders, loadFolder } = useFiles();
  const [currentPath, setCurrentPath] = useState(() => toFolderPath(initialPath));
  const [currentPathFiles, setCurrentPathFiles] = useState([]);

  // A folder asked for from elsewhere ("Show in File Manager")
  useEffect(() => {
    setCurrentPath(toFolderPath(initialPath));
  }, [initialPath]);

  // The open folder and the ones above it (folder tree, breadcrumb) are listed once per
  // refresh; the others when they are opened
  useEffect(() => {
    withParents(currentPath).forEach((path) => {
      if (!folders[path]) loadFolder(path);
    });
  }, [currentPath, folders, loadFolder]);

  // A folder that cannot be listed (deleted, an old link): the data folder instead
  useEffect(() => {
    if (folders[currentPath]?.failed) setCurrentPath("");
  }, [currentPath, folders]);

  useEffect(() => {
    setCurrentPathFiles(files.filter((file) => file.path === `${currentPath}/${file.name}`));
  }, [files, currentPath]);

  // From its parent's listing, or from the path while that page is not loaded
  const currentFolder = useMemo(() => {
    if (!currentPath) return null;
    return (
      files.find((file) => file.path === currentPath) ?? {
        name: folderNames(currentPath).pop(),
        path: currentPath,
        _id: currentPath,
        isDirectory: true,
      }
    );
  }, [files, currentPath]);

  // { total, loaded, loading } of the open folder; loadMore fetches its next page
  const listing = folders[currentPath];
  const loadMore = useCallback(() => {
    if (listing && !listing.loading && listing.loaded < listing.total) {
      loadFolder(currentPath, listing.loaded);
    }
  }, [currentPath, listing, loadFolder]);

  return (
    <FileNavigationContext.Provider
      value={{
        currentPath,
        setCurrentPath,
        currentFolder,
        currentPathFiles,
        setCurrentPathFiles,
        listing,
        loadMore,
      }}
    >
      {children}
    </FileNavigationContext.Provider>
  );
};

export const useFileNavigation = () => useContext(FileNavigationContext);

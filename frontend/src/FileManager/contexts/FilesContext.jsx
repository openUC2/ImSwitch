import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { getParentPath } from "../utils/getParentPath";

const FilesContext = createContext();

const asList = (data) => (Array.isArray(data) ? data : []);

// A first page replaces what was known of the folder (entries may be gone); a further
// page adds to it, skipping entries already shown when the folder changed in between.
const mergeFolderPage = (files, path, items, offset) => {
  const kept = offset === 0 ? files.filter((file) => getParentPath(file.path) !== path) : files;
  const known = new Set(kept.map((file) => file.path));
  return [...kept, ...items.filter((file) => !known.has(file.path))];
};

// files: every entry listed so far, flat, by path. A folder is listed one page at a time
// when it is opened: listing the whole data folder at once took seconds with many files.
// folders[path] = { total, loaded, loading, failed } for each folder listed since the
// last refresh.
export const FilesProvider = ({ children, filesData, onError, listFolder }) => {
  const [files, setFiles] = useState(() => asList(filesData));
  const [folders, setFolders] = useState({});
  const shownData = useRef(filesData);
  const generation = useRef(0);

  // The app fetches again after every change (rename, delete, upload, refresh): list the
  // open folders again and drop answers still on the way.
  useEffect(() => {
    if (shownData.current === filesData) return;
    shownData.current = filesData;
    generation.current += 1;
    setFolders({});
  }, [filesData]);

  const loadFolder = useCallback(
    async (path, offset = 0) => {
      const listing = generation.current;
      setFolders((prev) => ({ ...prev, [path]: { ...prev[path], loading: true } }));
      try {
        const { items, total } = await listFolder(path, offset);
        if (listing !== generation.current) return;
        setFiles((prev) => mergeFolderPage(prev, path, items, offset));
        setFolders((prev) => ({
          ...prev,
          [path]: { total, loaded: offset + items.length, loading: false },
        }));
      } catch (error) {
        if (listing !== generation.current) return;
        // failed: the folder itself cannot be listed (a further page may be tried again)
        setFolders((prev) => ({
          ...prev,
          [path]: { ...prev[path], loading: false, failed: offset === 0 },
        }));
        onError?.({ type: "list", message: `Could not list ${path || "the data folder"}` }, null);
      }
    },
    [listFolder, onError],
  );

  return (
    <FilesContext.Provider value={{ files, folders, loadFolder, onError }}>
      {children}
    </FilesContext.Provider>
  );
};

export const useFiles = () => useContext(FilesContext);

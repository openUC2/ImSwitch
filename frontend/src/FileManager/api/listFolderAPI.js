import { api } from "./api";

// Entries per request: a folder with thousands of files is fetched (and drawn) in parts.
export const FOLDER_PAGE_SIZE = 200;

// One page of the entries directly in `path` ("" = the data folder), newest first.
// total: the number of entries in the folder (X-Total-Count header).
export const listFolderAPI = async (path, offset = 0, limit = FOLDER_PAGE_SIZE) => {
  const response = await api.get("/", { params: { path, offset, limit } });
  const items = Array.isArray(response.data) ? response.data : [];
  const total = Number(response.headers?.["x-total-count"]);
  return { items, total: Number.isFinite(total) ? total : offset + items.length };
};

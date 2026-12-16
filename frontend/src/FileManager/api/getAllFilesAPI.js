import { api } from "./api";
import { FOLDER_PAGE_SIZE } from "./listFolderAPI";

// The first page of the data folder; the File Manager lists every other folder itself
// when it is opened (listFolderAPI).
export const getAllFilesAPI = async () => {
  try {
    return await api.get("/", { params: { limit: FOLDER_PAGE_SIZE } });
  } catch (error) {
    return error;
  }
};

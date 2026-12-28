import createAxiosInstance from "./createAxiosInstance";

/**
 * How fast a storage device takes camera images (about 10 s; refused during a run)
 *
 * @param {string} path - ``path`` of a device in the storage status
 * @returns {Promise<Object>} {writeMBs, imageMB, imageS, slowestImageS, images, seconds}
 */
export default async function apiStorageControllerTestWriteSpeed(path) {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/StorageController/test_write_speed", {
    params: { path },
    timeout: 60000,
  });
  return response.data;
}

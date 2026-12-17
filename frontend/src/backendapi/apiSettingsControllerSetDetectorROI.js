// src/backendapi/apiSettingsControllerSetDetectorROI.js
import createAxiosInstance from "./createAxiosInstance";

// Read out the central size x size pixels of the sensor, or with size null all of it.
// Resolves to {status, frameStart, shape, fullShape}; rejects when the camera refuses.
const apiSettingsControllerSetDetectorROI = async (size) => {
  const axiosInstance = createAxiosInstance();
  const set = async (params) => {
    const { data } = await axiosInstance.get("/SettingsController/setDetectorROI", {
      params, paramsSerializer: { indexes: null },      // frameStart=1&frameStart=2
    });
    if (data.status !== "ok") throw new Error(data.error);
    return data;
  };
  const full = await set({ fullFrame: true });
  if (!size) return full;
  const [width, height] = full.fullShape;
  const shape = [Math.min(size, width), Math.min(size, height)];
  return set({ frameStart: [(width - shape[0]) >> 1, (height - shape[1]) >> 1], shape });
};

export default apiSettingsControllerSetDetectorROI;

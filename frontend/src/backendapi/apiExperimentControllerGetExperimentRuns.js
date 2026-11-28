// src/backendapi/apiExperimentControllerGetExperimentRuns.js
import createAxiosInstance from "./createAxiosInstance";

/**
 * The most recent experiment runs, newest first: `{runs: [{id, dir, name,
 * images: [{name, path, kind}], tiles, flatField, running, wallS, sPerFrame}]}`.
 * `dir` and image `path` are below the data folder, as the File Manager and the
 * OME-Zarr viewer take them.
 */
const apiExperimentControllerGetExperimentRuns = async (limit = 10) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/ExperimentController/getExperimentRuns", {
    params: { limit },
  });
  return response.data;
};

export default apiExperimentControllerGetExperimentRuns;

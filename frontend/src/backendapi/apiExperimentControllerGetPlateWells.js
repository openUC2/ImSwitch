// src/backendapi/apiExperimentControllerGetPlateWells.js
import createAxiosInstance from "./createAxiosInstance";

/**
 * GET /ExperimentController/getPlateWells
 * Typed wells ("A1, B2:D5, C, 12, all") -> { count, wells: [{ id, x, y }] } in stage µm.
 */
const apiExperimentControllerGetPlateWells = async (loadName, wells) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/ExperimentController/getPlateWells", {
    params: { load_name: loadName, wells },
  });
  return response.data;
};

export default apiExperimentControllerGetPlateWells;

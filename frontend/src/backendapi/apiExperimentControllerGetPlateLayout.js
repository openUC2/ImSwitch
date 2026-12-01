// src/backendapi/apiExperimentControllerGetPlateLayout.js
import createAxiosInstance from "./createAxiosInstance";

/**
 * GET /ExperimentController/getPlateLayout
 *
 * A plate type's wells in stage µm, where its measured (or default) placement
 * puts them: { name, labwareLoadName, width, height, firstWell,
 * mapRotationDeg, placement, wells: [{ id, x, y, shape, radius | width,
 * height, row, col }] }.
 *
 * @param {string} loadName Labware load name (getLabwareList).
 */
const apiExperimentControllerGetPlateLayout = async (loadName) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/ExperimentController/getPlateLayout", {
    params: { load_name: loadName },
  });
  return response.data;
};

export default apiExperimentControllerGetPlateLayout;

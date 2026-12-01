// src/backendapi/apiExperimentControllerSetPlatePlacement.js
import createAxiosInstance from "./createAxiosInstance";

/**
 * POST /ExperimentController/setPlatePlacement
 *
 * Places a plate type from wells the stage was centred over, or from three
 * points on one well's rim (stage µm). Returns the placement: { a1,
 * angle_deg, calibrated, method, wells, residual_um, spacing_scale,
 * firstWell, rimDiameterUm? }. A 422 carries the reason in detail.
 *
 * @param {object} body { load_name, wells: { A1: [x, y] }, rim_well?, rim_points? }
 */
const apiExperimentControllerSetPlatePlacement = async (body) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.post("/ExperimentController/setPlatePlacement", body);
  return response.data;
};

export default apiExperimentControllerSetPlatePlacement;

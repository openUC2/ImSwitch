import createAxiosInstance from "./createAxiosInstance";

/**
 * Tilt of the measured focus map read as the height difference of the FRAME's
 * two Z lifts (178 mm apart along Y). Moves nothing.
 * @param {object} [params] { group_id, liftSpacingMm, adjustPitchUm }
 */
const apiExperimentControllerGetZLiftLeveling = async (params = {}) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/ExperimentController/getZLiftLeveling", { params });
  return response.data;
};

export default apiExperimentControllerGetZLiftLeveling;

// src/backendapi/apiExperimentControllerSetPlateMapRotation.js
import createAxiosInstance from "./createAxiosInstance";

/**
 * GET /ExperimentController/setPlateMapRotation?degrees=0|180
 * Turns the plate map (saved in the setup). Moves nothing.
 */
const apiExperimentControllerSetPlateMapRotation = async (degrees) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/ExperimentController/setPlateMapRotation", {
    params: { degrees },
  });
  return response.data;
};

export default apiExperimentControllerSetPlateMapRotation;

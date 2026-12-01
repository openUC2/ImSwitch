// src/backendapi/apiExperimentControllerGetPlateMapRotation.js
import createAxiosInstance from "./createAxiosInstance";

/** GET /ExperimentController/getPlateMapRotation -> { degrees: 0 | 180 } */
const apiExperimentControllerGetPlateMapRotation = async () => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/ExperimentController/getPlateMapRotation");
  return response.data;
};

export default apiExperimentControllerGetPlateMapRotation;

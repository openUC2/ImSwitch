// src/backendapi/apiExperimentControllerResetPlatePlacement.js
import createAxiosInstance from "./createAxiosInstance";

/** GET /ExperimentController/resetPlatePlacement: forget a plate type's measured placement. */
const apiExperimentControllerResetPlatePlacement = async (loadName) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/ExperimentController/resetPlatePlacement", {
    params: { load_name: loadName },
  });
  return response.data;
};

export default apiExperimentControllerResetPlatePlacement;

import createAxiosInstance from "./createAxiosInstance";

/**
 * Start the collision-sensor contact probe (experimental; protective cap on
 * the objective). params: { axis, direction, stepUm, maxTravelUm, pushUm,
 * settleS, idleS, readsPerStep }. Moves the stage: ask the operator first.
 */
const apiUC2ConfigControllerStartCollisionProbe = async (params) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.post("/UC2ConfigController/startCollisionProbe", params);
  return response.data;
};

export default apiUC2ConfigControllerStartCollisionProbe;

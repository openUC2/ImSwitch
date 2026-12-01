import createAxiosInstance from "./createAxiosInstance";

const apiUC2ConfigControllerGetCollisionProbeStatus = async () => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/UC2ConfigController/getCollisionProbeStatus");
  return response.data;
};

export default apiUC2ConfigControllerGetCollisionProbeStatus;

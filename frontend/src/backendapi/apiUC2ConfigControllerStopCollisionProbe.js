import createAxiosInstance from "./createAxiosInstance";

const apiUC2ConfigControllerStopCollisionProbe = async () => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/UC2ConfigController/stopCollisionProbe");
  return response.data;
};

export default apiUC2ConfigControllerStopCollisionProbe;

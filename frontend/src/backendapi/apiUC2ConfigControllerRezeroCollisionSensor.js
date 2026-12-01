import createAxiosInstance from "./createAxiosInstance";

const apiUC2ConfigControllerRezeroCollisionSensor = async () => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/UC2ConfigController/rezeroCollisionSensor");
  return response.data;
};

export default apiUC2ConfigControllerRezeroCollisionSensor;

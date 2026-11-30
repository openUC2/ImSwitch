import createAxiosInstance from "./createAxiosInstance";

const apiUC2ConfigControllerGetCollisionProtectionOnStart = async () => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/UC2ConfigController/getCollisionProtectionOnStart");
  return response.data;
};

export default apiUC2ConfigControllerGetCollisionProtectionOnStart;

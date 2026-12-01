import createAxiosInstance from "./createAxiosInstance";

const apiUC2ConfigControllerResetAxisEncoder = async (axis, policy) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/UC2ConfigController/resetAxisEncoder", { params: { axis, policy } });
  return response.data;
};

export default apiUC2ConfigControllerResetAxisEncoder;

import createAxiosInstance from "./createAxiosInstance";

const apiUC2ConfigControllerGetAxisEncoderStatus = async (axis) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/UC2ConfigController/getAxisEncoderStatus", { params: { axis } });
  return response.data;
};

export default apiUC2ConfigControllerGetAxisEncoderStatus;

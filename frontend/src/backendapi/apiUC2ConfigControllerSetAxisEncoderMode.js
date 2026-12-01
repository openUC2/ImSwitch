import createAxiosInstance from "./createAxiosInstance";

const apiUC2ConfigControllerSetAxisEncoderMode = async (axis, mode) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/UC2ConfigController/setAxisEncoderMode", { params: { axis, mode } });
  return response.data;
};

export default apiUC2ConfigControllerSetAxisEncoderMode;

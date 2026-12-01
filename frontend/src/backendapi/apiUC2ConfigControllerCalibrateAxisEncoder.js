import createAxiosInstance from "./createAxiosInstance";

const apiUC2ConfigControllerCalibrateAxisEncoder = async (axis) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/UC2ConfigController/calibrateAxisEncoder", { params: { axis }, timeout: 90000 });
  return response.data;
};

export default apiUC2ConfigControllerCalibrateAxisEncoder;

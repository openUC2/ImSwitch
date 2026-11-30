import createAxiosInstance from "./createAxiosInstance";

const apiUC2ConfigControllerGetAxisEncoderEvents = async () => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/UC2ConfigController/getAxisEncoderEvents");
  return response.data;
};

export default apiUC2ConfigControllerGetAxisEncoderEvents;

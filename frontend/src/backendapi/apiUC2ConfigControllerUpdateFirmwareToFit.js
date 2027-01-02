// Flash every board whose firmware speaks an older protocol than ImSwitch, then restart
// ImSwitch. Returns at once, with the prompt that says how far it is.
import createAxiosInstance from "./createAxiosInstance";

const apiUC2ConfigControllerUpdateFirmwareToFit = async () => {
  const response = await createAxiosInstance().post("/UC2ConfigController/updateFirmwareToFit");
  return response.data;
};

export default apiUC2ConfigControllerUpdateFirmwareToFit;

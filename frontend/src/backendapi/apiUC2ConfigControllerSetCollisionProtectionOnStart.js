import createAxiosInstance from "./createAxiosInstance";

/** Arm the collision auto-stop at every ImSwitch start (experimental; saved in the setup). */
const apiUC2ConfigControllerSetCollisionProtectionOnStart = async (enabled) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get(
    "/UC2ConfigController/setCollisionProtectionOnStart",
    { params: { enabled } },
  );
  return response.data;
};

export default apiUC2ConfigControllerSetCollisionProtectionOnStart;

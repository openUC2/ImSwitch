import createAxiosInstance from "./createAxiosInstance";

/** Lift (true) or put back (false) the homing lock of a setup with an SLM/DMD; the homing status. */
const apiPositionerControllerSetHomingAllowed = async (allowed) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.post(
    "/PositionerController/setHomingAllowed",
    null,
    { params: { allowed } },
  );
  return response.data;
};

export default apiPositionerControllerSetHomingAllowed;

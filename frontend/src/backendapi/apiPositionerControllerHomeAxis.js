import createAxiosInstance from "./createAxiosInstance";

/** Home one axis of the first positioner; returns at once, the axis is still moving. */
const apiPositionerControllerHomeAxis = async (axis) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/PositionerController/homeAxis", {
    params: { axis, isBlocking: false },
  });
  return response.data;
};

export default apiPositionerControllerHomeAxis;

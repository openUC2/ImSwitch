// Move the stage to the stored transportation (locking) position. sampleRemoved: the user says
// that the sample is out, so the lens protection does not hold the move back.
import createAxiosInstance from "./createAxiosInstance";

const apiPositionerControllerMoveToTransportPosition = async ({
  positionerName = null,
  speed = 10000,
  isBlocking = true,
  sampleRemoved = false,
} = {}) => {
  const axiosInstance = createAxiosInstance();
  const params = { speed, isBlocking };
  if (sampleRemoved) params.sampleRemoved = true;
  if (positionerName) params.positionerName = positionerName;
  const response = await axiosInstance.get(
    "/PositionerController/moveToTransportPosition",
    { params },
  );
  return response.data;
};

export default apiPositionerControllerMoveToTransportPosition;

import createAxiosInstance from "./createAxiosInstance";

/**
 * Whether manual stage moves are refused now because a run drives the stage:
 * { locked: bool, reasons: ["an experiment drives the stage", ...] }.
 */
const apiPositionerControllerGetStageMotionLock = async () => {
  const response = await createAxiosInstance().get(
    "/PositionerController/getStageMotionLock",
  );
  return response.data;
};

export default apiPositionerControllerGetStageMotionLock;

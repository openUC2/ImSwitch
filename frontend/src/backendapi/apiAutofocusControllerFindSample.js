// src/backendapi/apiAutofocusControllerFindSample.js
import createAxiosInstance from "./createAxiosInstance";

/**
 * The Z window findSample would sweep now, for the objective in the beam
 * (µm, user frame): {zMin, zMax, step, nSteps, centre, focusZ, na, objective,
 * slot, currentZ, error}. Moves nothing.
 */
export const apiAutofocusControllerGetFindSampleDefaults = async () => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/AutofocusController/getFindSampleDefaults");
  return response.data;
};

/**
 * Start the coarse find-sample sweep: Z from zMin up to zMax (never above it)
 * in `step`, then a fine pass at the sharpest peaks. Missing values come from
 * the defaults above. `illumination`/`intensity` switch a light on for the
 * sweep only. Follow it in getAutofocusStatus().findSample; stop it with
 * stopAutofocus. Returns {status: "started"|"error", plan, message}.
 */
export const apiAutofocusControllerFindSample = async (params = {}) => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.post("/AutofocusController/findSample", null, {
    params,
  });
  return response.data;
};

/** {state, isRunning, currentZ, ..., findSample: {phase, curve, peaks, bestZ, message} | null} */
export const apiAutofocusControllerGetAutofocusStatus = async () => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/AutofocusController/getAutofocusStatus");
  return response.data;
};

export const apiAutofocusControllerStopAutofocus = async () => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/AutofocusController/stopAutofocus");
  return response.data;
};

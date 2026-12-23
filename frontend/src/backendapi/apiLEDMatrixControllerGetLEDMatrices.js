// ./backendapi/apiLEDMatrixControllerGetLEDMatrices.js
import createAxiosInstance from "./createAxiosInstance";

/**
 * The LED matrices of the setup: [{name, nLedsX, nLedsY, isStrip, rgb}].
 *
 * `isStrip`: one row of LEDs, without rings, circles or halves. `rgb`: the colour all LEDs show,
 * [0, 0, 0] = off, null = a pattern, or not known.
 */
const apiLEDMatrixControllerGetLEDMatrices = async () => {
  const response = await createAxiosInstance().get("/LEDMatrixController/getLEDMatrices");
  return response.data;
};

export default apiLEDMatrixControllerGetLEDMatrices;

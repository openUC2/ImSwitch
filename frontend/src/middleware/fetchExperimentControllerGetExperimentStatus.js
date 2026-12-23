import * as expermentStatusSlice from "../state/slices/ExperimentStatusSlice.js";
import apiGetExperimentStatus from "../backendapi/apiExperimentControllerGetExperimentStatus.js";

let asked = 0;

/** Milliseconds since the status was last asked for, by whichever part of the UI. */
export const statusAge = () => Date.now() - asked;

/** Ask what the experiment does and keep it in the store; resolves to true once it is there. */
const fetchExperimentControllerGetExperimentStatus = (dispatch) => {
  asked = Date.now();
  return apiGetExperimentStatus()
    .then((data) => {
      // Update Redux; the state last, who follows it reads the others
      dispatch(expermentStatusSlice.setWriter(data.writer));
      dispatch(expermentStatusSlice.setBurst(data.burst));
      dispatch(expermentStatusSlice.setError(data.error));
      dispatch(expermentStatusSlice.setStatus(data.status));
      return true;
    })
    .catch((err) => {
      console.error("Failed to fetch experiment parameters", err);
      return false;
    });
};

export default fetchExperimentControllerGetExperimentStatus;

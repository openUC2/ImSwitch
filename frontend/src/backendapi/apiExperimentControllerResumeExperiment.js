// src/backendapi/apiExperimentControllerResumeExperiment.js
import createAxiosInstance from "./createAxiosInstance";

// Resumes a paused run. As with the pause, 200 with {status: "error", message} is a rejection.
const apiExperimentControllerResumeExperiment = async () => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/ExperimentController/resumeExperiment");
  const data = response.data;
  if (data && data.status === "error") {
    throw new Error(data.message || "Experiment could not be resumed");
  }
  return data;
};

export default apiExperimentControllerResumeExperiment;

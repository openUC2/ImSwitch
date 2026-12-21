// src/backendapi/apiRecordingControllerGetRecordingStatus.js
import createAxiosInstance from "./createAxiosInstance";

// {is_recording, format, duration_seconds, frame_count, filepath, cameras: {name: frames, fps,
// lost frames, ... (BurstRecorder.status)}}; cameras stays filled after the recording
const apiRecordingControllerGetRecordingStatus = async () =>
  (await createAxiosInstance().get("/RecordingController/getRecordingStatus")).data;

export default apiRecordingControllerGetRecordingStatus;

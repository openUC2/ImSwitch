// The live view shows one camera at a time: the detector selected in
// liveViewState (detectors[activeTab]). WebSocketHandler drops the frames of
// any other running stream, and camera switches go through switchLiveDetector
// so that the backend ends up streaming just that camera.
import * as liveViewSlice from "../state/slices/LiveViewSlice.js";
import * as liveStreamSlice from "../state/slices/LiveStreamSlice.js";
import apiSettingsControllerGetDetectorNames from "../backendapi/apiSettingsControllerGetDetectorNames";
import apiLiveViewControllerStartLiveView from "../backendapi/apiLiveViewControllerStartLiveView";
import apiLiveViewControllerStopLiveView from "../backendapi/apiLiveViewControllerStopLiveView";
import apiLiveViewControllerGetActiveStreams from "../backendapi/apiLiveViewControllerGetActiveStreams";

/** Name of the camera the live view shows; null while the list is unknown. */
export const selectedLiveDetector = (state) => {
  const { detectors = [], activeTab = 0 } = state.liveViewState || {};
  return detectors[activeTab] || null;
};

/** Whether a stream frame belongs in the live view. A frame or a selection
 *  without a detector name passes, as before detectors were told apart. */
export const isSelectedDetectorFrame = (state, metadata) => {
  const selected = selectedLiveDetector(state);
  const source = metadata?.detector_name;
  return !selected || !source || source === selected;
};

const streamingDetectors = async () => {
  const resp = await apiLiveViewControllerGetActiveStreams();
  return (resp?.active_streams || []).map((s) => s.detector);
};

const selectDetector = (dispatch, getState, name) => {
  const idx = (getState().liveViewState.detectors || []).indexOf(name);
  if (idx >= 0) dispatch(liveViewSlice.setActiveTab(idx));
};

async function startDetector(dispatch, getState, name, params, protocolOverride) {
  const { imageFormat } = getState().liveStreamState;
  const protocol = protocolOverride || imageFormat || "jpeg";
  // Without params the server uses what it keeps for this camera. The browser used to send its
  // own copy, which put changes made elsewhere back to an older state with every start.
  const result = await apiLiveViewControllerStartLiveView(name, protocol, params);
  if (result?.status === "long_exposure") {
    // This camera's exposure is too long to stream; the UI offers Snap.
    dispatch(liveViewSlice.setIsStreamRunning(false));
    dispatch(
      liveViewSlice.setLongExposureInfo({
        exposureMs: result.exposureMs,
        thresholdMs: result.thresholdMs,
        isLongExposure: true,
      }),
    );
  } else if (result?.status === "error") {
    dispatch(liveViewSlice.setIsStreamRunning(false));
  } else if (result?.params) {
    dispatch(
      liveStreamSlice.updateDetectorSettings({
        detectorName: name,
        settings: result.params,
      }),
    );
  }
  return result;
}

// Switches and stops run one after another. A switch that a newer request
// overtakes before it starts its camera leaves the start to the newer one.
// Overlapping switches (quick clicks) used to leave both cameras streaming.
let queue = Promise.resolve();
let latest = 0;

const enqueue = (run) => {
  const job = queue.then(run);
  queue = job.catch(() => {});
  return job;
};

/**
 * Show camera `name` in the live view. It is selected at once, so the picker
 * and the frame filter follow immediately. If a stream runs (or `start` is
 * set) every other camera's stream is stopped and this one started; `params`
 * and `protocol` override its stream settings. Resolves with the start
 * result, or null when nothing had to start.
 */
export function switchLiveDetector(
  dispatch,
  getState,
  name,
  { start = false, params = null, protocol = null } = {},
) {
  const ticket = ++latest;
  selectDetector(dispatch, getState, name);
  return enqueue(async () => {
    if (ticket !== latest) return null;
    try {
      const streaming = await streamingDetectors();
      if (!start && !streaming.length && !getState().liveViewState.isStreamRunning) {
        return null; // nothing streams: only the selection changes
      }
      // Set before stopping, so a newer switch that takes over still restarts.
      dispatch(liveViewSlice.setIsStreamRunning(true));
      for (const other of streaming) {
        if (other !== name) await apiLiveViewControllerStopLiveView(other);
      }
      if (ticket !== latest || streaming.includes(name)) return null;
      return await startDetector(dispatch, getState, name, params, protocol);
    } catch (error) {
      dispatch(liveViewSlice.setIsStreamRunning(false));
      throw error;
    }
  });
}

/** Stop the live view: every camera's stream, after any switch still running.
 *  A switch that has not started its camera yet does not start it any more. */
export function stopLiveStreams(dispatch) {
  latest += 1;
  return enqueue(async () => {
    for (const name of await streamingDetectors()) {
      await apiLiveViewControllerStopLiveView(name);
    }
    dispatch(liveViewSlice.setIsStreamRunning(false));
  });
}

/** Load the camera list, then select the camera the backend streams if the
 *  selected one is not streaming (page load, or another browser switched).
 *  Runs after any switch still running; a switch asked for meanwhile wins,
 *  since the backend has not caught up with it yet. */
export async function syncLiveDetector(dispatch, getState) {
  const ticket = latest;
  const names = await apiSettingsControllerGetDetectorNames();
  const detectors = Array.isArray(names) ? names : [];
  if (detectors.join("|") !== (getState().liveViewState.detectors || []).join("|")) {
    dispatch(liveViewSlice.setDetectors(detectors));
  }
  return enqueue(async () => {
    const streaming = await streamingDetectors();
    const selected = selectedLiveDetector(getState());
    if (ticket === latest && streaming.length && !streaming.includes(selected)) {
      selectDetector(dispatch, getState, streaming[0]);
    }
    return streaming;
  });
}

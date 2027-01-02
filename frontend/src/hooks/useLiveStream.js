// What the user sets on the live view, in one place: the brightness levels, the detail window,
// the transport (JPEG or raw) and other stream parameters of the camera that is shown. The server
// keeps them per camera, also over a restart.
//
// JPEG, MJPEG and WebRTC get their 8 bits on the server, so their levels are set there; raw
// frames are windowed in the browser. The numbers are camera counts in both cases.
import { useCallback, useMemo } from "react";
import { useDispatch, useSelector, useStore } from "react-redux";
import * as liveStream from "../state/slices/LiveStreamSlice";
import { getLiveFrame, setServerLevels } from "../state/slices/LiveFrameSlice";
import { setIsStreamRunning } from "../state/slices/LiveViewSlice";
import { selectedLiveDetector } from "../utils/liveDetector";
import { autoLevels } from "../utils/levels";
import setDetectorStreamParameters from "../backendapi/apiLiveViewControllerSetDetectorStreamParameters";
import startLiveView from "../backendapi/apiLiveViewControllerStartLiveView";
import stopLiveView from "../backendapi/apiLiveViewControllerStopLiveView";

export const FULL_RANGE = 65535;

// While a handle or the detail window is dragged, only the latest value is sent, one at a time.
const waiting = {};
const sending = {};
async function send(detector, patch) {
  waiting[detector] = { ...waiting[detector], ...patch };
  if (sending[detector]) return;
  sending[detector] = true;
  try {
    while (waiting[detector]) {
      const next = waiting[detector];
      delete waiting[detector];
      await setDetectorStreamParameters(detector, next);
    }
  } catch {
    delete waiting[detector]; // logged by the wrapper; the next change tries again
  } finally {
    sending[detector] = false;
  }
}

/** Merge `patch` into the stream parameters of the shown camera (names of the backend). */
export function useStreamParameters() {
  const dispatch = useDispatch();
  const store = useStore();
  return useCallback(
    (patch) => {
      const state = store.getState();
      const detector = selectedLiveDetector(state) || state.liveStreamState.streamDetector;
      if (!detector) return Promise.resolve();
      dispatch(liveStream.updateDetectorSettings({ detectorName: detector, settings: patch }));
      return send(detector, patch);
    },
    [dispatch, store],
  );
}

export function useLiveLevels() {
  const dispatch = useDispatch();
  const setParameters = useStreamParameters();
  const { imageFormat, minVal, maxVal, followRaw } = useSelector(liveStream.getLiveStreamState);
  const serverLevels = useSelector((state) => getLiveFrame(state).serverLevels);
  const histogram = useSelector((state) => getLiveFrame(state).histogram);
  const raw = imageFormat === "binary";
  const [low, high] = raw
    ? [minVal || 0, maxVal || FULL_RANGE]
    : [serverLevels?.low ?? 0, serverLevels?.high ?? 255];
  const follow = raw ? Boolean(followRaw) : Boolean(serverLevels?.auto);

  const actions = useMemo(() => {
    const set = (lo, hi) => {
      const next = [Math.max(0, Math.round(lo)), Math.max(Math.round(hi), Math.round(lo) + 1)];
      if (raw) {
        dispatch(liveStream.setFollowRaw(false));
        dispatch(liveStream.setMinVal(next[0]));
        dispatch(liveStream.setMaxVal(next[1]));
      } else {
        dispatch(setServerLevels({ low: next[0], high: next[1], auto: false }));
        setParameters({ auto_contrast: false, window_low: next[0], window_high: next[1] });
      }
    };
    return {
      set,
      setFollow: (on) => {
        if (raw) return dispatch(liveStream.setFollowRaw(on));
        if (!on) return set(low, high); // hold what is shown
        dispatch(setServerLevels({ low, high, auto: true }));
        return setParameters({ auto_contrast: true });
      },
      full: (top) => {
        if (raw) return set(0, top || FULL_RANGE);
        dispatch(setServerLevels({ low: 0, high: top || 255, auto: false }));
        return setParameters({ auto_contrast: false, window_low: null, window_high: null });
      },
    };
  }, [raw, low, high, dispatch, setParameters]);

  const auto = useCallback(() => {
    const found = autoLevels(histogram);
    if (found) actions.set(found[0], found[1]);
    else if (!raw) actions.setFollow(true); // MJPEG and WebRTC come without a histogram
  }, [histogram, actions, raw]);

  return { low, high, follow, histogram, raw, auto, ...actions };
}

/** Start the live view of the selected camera, also with an exposure that is long for it. */
export function useStartLive() {
  const dispatch = useDispatch();
  const store = useStore();
  return useCallback(async () => {
    const state = store.getState();
    const result = await startLiveView(
      selectedLiveDetector(state) || null, state.liveStreamState.imageFormat || "jpeg", null, true,
    );
    if (result?.status === "error") throw new Error(result.message);
    dispatch(setIsStreamRunning(true));
  }, [dispatch, store]);
}

/** JPEG ↔ raw without stopping the camera. */
export function useSwitchFormat() {
  const dispatch = useDispatch();
  const store = useStore();
  return useCallback(
    async (format) => {
      const state = store.getState();
      const detector = selectedLiveDetector(state) || state.liveStreamState.streamDetector;
      if (state.liveViewState?.isStreamRunning && detector) {
        await stopLiveView(detector, false);
        const result = await startLiveView(detector, format);
        if (result?.status === "error") throw new Error(result.message);
      } else if (detector) {
        await setDetectorStreamParameters(detector, { protocol: format });
      }
      dispatch(liveStream.setFormat(format));
    },
    [dispatch, store],
  );
}

/** A window of the camera at full resolution, with `view` = what is shown (LiveStreamSlice). */
export function useDetailWindow() {
  const setParameters = useStreamParameters();
  const { view } = useSelector(liveStream.getLiveStreamState);
  const cropped = Boolean(view)
    && (view.width < view.sensorWidth || view.height < view.sensorHeight);
  const actions = useMemo(
    () => ({
      // size in camera pixels; x, y: its centre as a fraction of the camera frame
      open: (size, x = 0.5, y = 0.5) => setParameters({ crop_size: size, crop_x: x, crop_y: y }),
      move: (x, y) => setParameters({ crop_x: x, crop_y: y }),
      close: () => setParameters({ crop_size: 0, crop_x: 0.5, crop_y: 0.5 }),
    }),
    [setParameters],
  );
  return { view, cropped, ...actions };
}

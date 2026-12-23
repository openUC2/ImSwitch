// The overview camera's calibration with the stage: start, progress, stop. It runs on the
// microscope (SlideScannerController.calibrateOverviewWithStage), also when this page is
// closed; opening it again picks the run up.
import { useCallback, useEffect, useRef, useState } from "react";

import {
  apiSlideScannerCalibrateWithStage,
  apiSlideScannerCalibrationState,
  apiSlideScannerStopCalibration,
} from "../../backendapi/apiSlideScannerController";
import { errorText } from "./slideScanner";

const POLL_MS = 1000;

/** {state, start, stop}; state: {running, step, done, total, result, error}. `onDone(state)`
 *  once when a run seen running has ended. */
const useStageCalibration = (onDone) => {
  const [state, setState] = useState({ running: false });
  const done = useRef(onDone);
  done.current = onDone;

  useEffect(() => {
    let alive = true;
    apiSlideScannerCalibrationState()
      .then((s) => alive && s?.running && setState(s))
      .catch(() => {}); // an older backend without it
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    if (!state.running) return undefined;
    const timer = setInterval(() => {
      apiSlideScannerCalibrationState()
        .then((s) => {
          setState(s);
          if (!s.running) done.current?.(s);
        })
        .catch(() => {}); // the next poll
    }, POLL_MS);
    return () => clearInterval(timer);
  }, [state.running]);

  const start = useCallback(() => {
    setState({ running: true, step: "frames", done: 0, total: 0 });
    apiSlideScannerCalibrateWithStage({})
      .then(setState)
      .catch((e) => setState({ running: false, error: errorText(e, "") }));
  }, []);
  const stop = useCallback(() => {
    apiSlideScannerStopCalibration().catch(() => {});
  }, []);
  return { state, start, stop };
};

export default useStageCalibration;

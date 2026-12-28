// Says when imaging starts and when it is done, in whatever app is open, and offers the result.
// User feedback 2026-12-22: "that it tells me somewhere: okay, now it starts", and at the end "the
// thing popping up: your imaging is finished, do you want to see your result?".
import { useCallback, useEffect, useRef } from "react";
import { useDispatch, useSelector, useStore } from "react-redux";

import apiExperimentControllerGetExperimentRuns from "../backendapi/apiExperimentControllerGetExperimentRuns";
import { runImages } from "../axon/experiment-designer/LastScanBar";
import { useT } from "../i18n";
import fetchExperimentStatus, { statusAge } from "../middleware/fetchExperimentControllerGetExperimentStatus";
import { getExperimentState } from "../state/slices/ExperimentStateSlice";
import { getExperimentStatusState, Status } from "../state/slices/ExperimentStatusSlice";
import { setNotification } from "../state/slices/NotificationSlice";

const POLL_MS = 3000;

/** The toast for a finished run (null: none found): its image, else its folder. */
export function resultToast(run, t) {
  const image = runImages(run)[0];
  if (image) {
    return {
      message: t("Your imaging is finished. Do you want to see the result?"),
      type: "success",
      image: { url: image.path, fileName: image.area || image.name },
    };
  }
  return { message: t("Your imaging is finished."), type: "success", folder: run?.dir };
}

/** `quiet`: the open app shows the run itself (Slide Scanner). */
const RunNotifier = ({ quiet = false }) => {
  const t = useT();
  const dispatch = useDispatch();
  const store = useStore();
  const status = useSelector((state) => getExperimentStatusState(state).status);
  const writing = useSelector((state) => (getExperimentStatusState(state).writer?.stitchedPending || 0) > 0);

  const before = useRef(null); // the state last seen; null until the microscope answered once
  const stopped = useRef(false); // the run was stopped: its end is no news
  const owed = useRef(false); // finished, and its stitched image is not written yet
  const step = useRef(null);

  // Ask while a run goes on or its image is written, also when it was started from another
  // screen: its steps arrive here anyway. Nothing runs: nothing is asked.
  useEffect(() => {
    const poll = (first) => {
      const state = store.getState();
      const run = getExperimentStatusState(state);
      const { stepId, totalSteps } = getExperimentState(state);
      const now = `${stepId}/${totalSteps}`;
      const moved = step.current !== null && step.current !== now;
      step.current = now;
      const busy = run.status !== Status.IDLE || (run.writer?.stitchedPending || 0) > 0;
      if (!first && before.current !== null && !busy && !moved) return;
      if (!first && statusAge() < POLL_MS - 500) return; // the open app asked just now
      fetchExperimentStatus(dispatch).then((ok) => {
        if (ok && before.current === null) before.current = getExperimentStatusState(store.getState()).status;
      });
    };
    poll(true);
    const id = setInterval(() => poll(false), POLL_MS);
    return () => clearInterval(id);
  }, [dispatch, store]);

  const offerResult = useCallback(() => {
    apiExperimentControllerGetExperimentRuns(3)
      .then((res) => resultToast((res?.runs || []).find((run) => !run.running), t))
      .catch(() => ({ message: t("Your imaging is finished."), type: "success" }))
      .then((toast) => dispatch(setNotification(toast)));
  }, [dispatch, t]);

  useEffect(() => {
    const was = before.current;
    if (was === null || was === status) return;
    before.current = status;
    if (was === Status.IDLE) {
      stopped.current = status === Status.STOPPING;
      owed.current = false;
      if (!quiet) dispatch(setNotification({ message: t("Imaging started."), type: "info" }));
      return;
    }
    if (status === Status.STOPPING) stopped.current = true;
    if (status !== Status.IDLE) return;

    const { writer, error } = getExperimentStatusState(store.getState());
    if (error) {
      // a failing run says "stopping" on its way out, too
      if (!quiet) {
        dispatch(setNotification({
          message: t("Imaging ended early. {reason}", { reason: t(error) }), type: "error", persist: true,
        }));
      }
    } else if (stopped.current) {
      return;
    } else if ((writer?.stitchedPending || 0) > 0) {
      owed.current = true;
      if (!quiet) {
        dispatch(setNotification({
          message: t("Imaging finished. The stitched image is still being written; a message comes when it is ready."),
          type: "success",
          autoHideDuration: 10000,
        }));
      }
    } else if (!quiet) {
      offerResult();
    }
  }, [status, quiet, dispatch, offerResult, store, t]);

  useEffect(() => {
    if (writing || !owed.current) return;
    owed.current = false;
    if (!quiet) offerResult();
  }, [writing, quiet, offerResult]);

  return null;
};

export default RunNotifier;

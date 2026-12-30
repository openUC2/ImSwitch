// "Home the stage?" after a start of ImSwitch: homes here and now, on every stand.
import React, { useEffect, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import {
  Alert,
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogContentText,
  DialogTitle,
  LinearProgress,
} from "@mui/material";
import apiPositionerControllerCancelFrameHoming from "../backendapi/apiPositionerControllerCancelFrameHoming";
import apiPositionerControllerGetFrameHomingState from "../backendapi/apiPositionerControllerGetFrameHomingState";
import apiPositionerControllerStartFrameHoming from "../backendapi/apiPositionerControllerStartFrameHoming";
import { getHomingState, resetHomingState, setHomingState } from "../state/slices/HomingSlice";
import { useT } from "../i18n";
import { errorText } from "./slidescanner/slideScanner";

/** Whether to ask, from getHomingStatus. Not when the board says that every axis was homed: it keeps
 * that and the positions while ImSwitch restarts. */
export const homingNeeded = (status) => {
  const homed = Object.values(status?.homed ?? {});
  return (
    !(homed.length && homed.every((axis) => axis === true)) &&
    !status?.hasHomedSinceStartup &&
    !status?.homingRecommendationDismissed &&
    !status?.homingLocked // SLM/DMD active: a vat may be in the way
  );
};

/**
 * @param {boolean} open
 * @param {boolean} busy - "Continue without homing" is being stored
 * @param {function} onDismiss - go on without homing; asks again after the next start
 * @param {function} onClose - homed: close
 * @param {function} onDetails - the page with the homing of a FRAME and its transport position
 */
const HomingPrompt = ({ open, busy, onDismiss, onClose, onDetails }) => {
  const t = useT();
  const dispatch = useDispatch();
  const homing = useSelector(getHomingState);
  const [asked, setAsked] = useState(false); // homing was started from here
  const [error, setError] = useState("");

  // the progress comes over the socket; asked for as well, in case that is down
  useEffect(() => {
    if (!asked) return undefined;
    const id = setInterval(
      () =>
        apiPositionerControllerGetFrameHomingState()
          .then((s) => dispatch(setHomingState(s)))
          .catch(() => {}),
      2000,
    );
    return () => clearInterval(id);
  }, [asked, dispatch]);

  useEffect(() => {
    if (!asked || homing.active) return;
    if (homing.phase === "done") {
      setAsked(false);
      onClose();
    } else if (homing.phase === "error" || homing.phase === "cancelled") {
      setAsked(false);
      setError(homing.message);
    }
  }, [asked, homing, onClose]);

  const start = () => {
    setError("");
    dispatch(resetHomingState()); // how an earlier run ended says nothing about this one
    apiPositionerControllerStartFrameHoming()
      .then((r) => {
        if (r?.success === false) throw new Error(r.error);
        setAsked(true);
      })
      .catch((e) => setError(errorText(e, t("Homing did not start."))));
  };
  const stop = () =>
    apiPositionerControllerCancelFrameHoming().catch((e) => setError(errorText(e, t("Homing was not stopped."))));

  const running = asked || homing.active;
  return (
    <Dialog open={open} onClose={running || busy ? undefined : onDismiss}>
      <DialogTitle>{t("Home the stage?")}</DialogTitle>
      <DialogContent>
        <DialogContentText>
          {t(
            "The stage was not homed since its motor boards started, so its positions may be wrong. Z goes to its end first, then X and Y. Make sure that nothing is in the way.",
          )}
        </DialogContentText>
        {running && (
          <>
            <LinearProgress sx={{ mt: 2, mb: 1 }} />
            <DialogContentText variant="body2">{homing.message}</DialogContentText>
          </>
        )}
        {error && (
          <Alert severity="error" sx={{ mt: 2 }}>
            {error}
          </Alert>
        )}
      </DialogContent>
      <DialogActions>
        {running ? (
          <Button color="error" variant="contained" onClick={stop}>
            {t("Stop")}
          </Button>
        ) : (
          <>
            <Button onClick={onDetails} disabled={busy} sx={{ mr: "auto" }}>
              {t("Details")}
            </Button>
            <Button onClick={onDismiss} disabled={busy}>
              {t("Continue without homing")}
            </Button>
            <Button variant="contained" onClick={start} disabled={busy}>
              {t("Home now")}
            </Button>
          </>
        )}
      </DialogActions>
    </Dialog>
  );
};

export default HomingPrompt;

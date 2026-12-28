import React, { useEffect, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import {
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  Typography,
} from "@mui/material";
import apiUC2ConfigControllerGetFirmwareUpdatePrompt from "../backendapi/apiUC2ConfigControllerGetFirmwareUpdatePrompt";
import apiUC2ConfigControllerRestartImSwitch from "../backendapi/apiUC2ConfigControllerRestartImSwitch";
import { getFirmwareUpdateState, setFirmwarePrompt } from "../state/slices/FirmwareUpdateSlice";
import { getConnectionSettingsState } from "../state/slices/ConnectionSettingsSlice";
import FirmwareUpdateDialog from "./FirmwareUpdateDialog";

// Per browser: the server version the user chose to skip.
const SKIP_KEY = "uc2.firmwareUpdate.skippedVersion";
const readSkipped = () => {
  try {
    return localStorage.getItem(SKIP_KEY);
  } catch {
    return null;
  }
};

// Asks once when the backend's opt-in check after startup found outdated
// boards (uc2Config.checkFirmwareOnConnect). The result is pulled on connect —
// the push signal is lost if no browser was open when the check ran.
// And says why there is no stage, laser or LED (prompt.problem): the update
// opens by itself when a firmware does not fit this ImSwitch.
const FirmwareUpdatePrompt = () => {
  const dispatch = useDispatch();
  const { prompt } = useSelector(getFirmwareUpdateState);
  const { ip, apiPort } = useSelector(getConnectionSettingsState);
  const [closed, setClosed] = useState(false);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [seen, setSeen] = useState(null); // the message of the problem the user has closed
  const [asked, setAsked] = useState(0);

  useEffect(() => {
    let cancelled = false;
    apiUC2ConfigControllerGetFirmwareUpdatePrompt()
      .then((result) => {
        if (!cancelled && result) dispatch(setFirmwarePrompt(result));
      })
      .catch(() => {}); // no UC2 board / older backend: nothing to offer
    return () => {
      cancelled = true;
    };
  }, [ip, apiPort, asked, dispatch]);

  const problem = prompt?.problem?.message !== seen ? prompt?.problem : null;
  const closeProblem = () => {
    setSeen(problem.message);
    setAsked((n) => n + 1); // after an update there may be something else to say
  };

  const outdated = (prompt?.devices || []).filter((d) => d.update_status === "update_available");
  const show =
    !closed && !prompt?.problem && outdated.length > 0 && prompt.server_version !== readSkipped();

  const skipVersion = () => {
    try {
      localStorage.setItem(SKIP_KEY, prompt.server_version);
    } catch {
      // private window / blocked storage: behaves like "Not now"
    }
    setClosed(true);
  };

  return (
    <>
      <Dialog open={show} onClose={() => setClosed(true)} maxWidth="xs" fullWidth>
        <DialogTitle>Firmware update available</DialogTitle>
        <DialogContent>
          <Typography variant="body2" gutterBottom>
            {outdated.length} board{outdated.length === 1 ? "" : "s"} run older firmware than the
            firmware server offers:
          </Typography>
          {outdated.map((d) => (
            <Typography key={`${d.connection}-${d.canId}`} variant="body2" color="text.secondary">
              {d.connection === "usb" ? `${d.deviceTypeStr} (USB master)` : `${d.deviceTypeStr} ${d.canId}`}
            </Typography>
          ))}
          <Typography variant="body2" sx={{ mt: 1.5, fontFamily: "monospace", fontSize: "0.8rem" }}>
            {prompt?.server_version}
          </Typography>
        </DialogContent>
        <DialogActions>
          <Button onClick={skipVersion}>Skip this version</Button>
          <Button onClick={() => setClosed(true)}>Not now</Button>
          <Button
            variant="contained"
            onClick={() => {
              setClosed(true);
              setReviewOpen(true);
            }}
          >
            Review…
          </Button>
        </DialogActions>
      </Dialog>
      {/* Re-checks on open: the startup result may be hours old. */}
      {reviewOpen && (
        <FirmwareUpdateDialog open initialMethod="can" onClose={() => setReviewOpen(false)} />
      )}
      {problem?.solution === "update" && (
        <FirmwareUpdateDialog open initialMethod="can" message={problem.message} onClose={closeProblem} />
      )}
      {problem && problem.solution !== "update" && (
        <Dialog open onClose={closeProblem} maxWidth="xs" fullWidth>
          <DialogTitle>
            {problem.solution === "restart" ? "Restart ImSwitch" : "The microscope is not connected"}
          </DialogTitle>
          <DialogContent>
            <Typography variant="body2">{problem.message}</Typography>
            {problem.solution !== "restart" && (
              <Typography variant="body2" sx={{ mt: 1.5 }}>
                There is no stage, laser or LED until it is. Check its USB cable and its power. The serial
                port is set in System, Board &amp; firmware.
              </Typography>
            )}
          </DialogContent>
          <DialogActions>
            <Button onClick={closeProblem}>Not now</Button>
            {problem.solution === "restart" && (
              <Button
                variant="contained"
                onClick={() => {
                  apiUC2ConfigControllerRestartImSwitch().catch(() => {}); // the connection drops by design
                  setSeen(problem.message);
                }}
              >
                Restart ImSwitch
              </Button>
            )}
          </DialogActions>
        </Dialog>
      )}
    </>
  );
};

export default FirmwareUpdatePrompt;

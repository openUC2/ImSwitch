import React, { useEffect, useRef, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import {
  Alert,
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  Snackbar,
  Typography,
} from "@mui/material";
import apiUC2ConfigControllerGetFirmwareUpdatePrompt from "../backendapi/apiUC2ConfigControllerGetFirmwareUpdatePrompt";
import apiUC2ConfigControllerGetFirmwareUpdateStatus from "../backendapi/apiUC2ConfigControllerGetFirmwareUpdateStatus";
import apiUC2ConfigControllerRestartImSwitch from "../backendapi/apiUC2ConfigControllerRestartImSwitch";
import apiUC2ConfigControllerSetSerialConfig from "../backendapi/apiUC2ConfigControllerSetSerialConfig";
import apiUC2ConfigControllerUpdateFirmwareToFit from "../backendapi/apiUC2ConfigControllerUpdateFirmwareToFit";
import { getFirmwareUpdateState, setFirmwarePrompt } from "../state/slices/FirmwareUpdateSlice";
import { getConnectionSettingsState } from "../state/slices/ConnectionSettingsSlice";
import FirmwareUpdateDialog from "./FirmwareUpdateDialog";
import FirmwareUpdateRun from "./FirmwareUpdateRun";
import { isOutdated } from "./firmwareStatus";

// Per browser: the server version the user chose to skip.
const SKIP_KEY = "uc2.firmwareUpdate.skippedVersion";
const readSkipped = () => {
  try {
    return localStorage.getItem(SKIP_KEY);
  } catch {
    return null;
  }
};

const POLL_MS = 2000;
const UPDATING = ["waiting", "running", "restarting"]; // prompt.problem.automatic.state

const WHAT_HAPPENS =
  "The update takes about a minute per board. Keep power and USB connected. Then ImSwitch restarts. " +
  "As after switching the microscope on, it may home the focus and the lens changer by itself: keep " +
  "the stage clear.";

// "Update now", or an update that started by itself: nothing to decide any more, only to wait for.
const AutomaticUpdate = ({ state, onHide }) => {
  const [run, setRun] = useState(null);

  useEffect(() => {
    const ask = () => apiUC2ConfigControllerGetFirmwareUpdateStatus().then(setRun).catch(() => {});
    ask();
    const id = setInterval(ask, POLL_MS);
    return () => clearInterval(id);
  }, []);

  return (
    <Dialog open maxWidth="md" fullWidth>
      <DialogTitle>The microscope gets a new firmware</DialogTitle>
      <DialogContent dividers>
        <Typography variant="body2" sx={{ mb: 2 }}>
          Its firmware does not fit this ImSwitch, so there is no stage, laser or LED. {WHAT_HAPPENS}
        </Typography>
        {state === "waiting" && <Typography variant="body2">Starting in a few seconds…</Typography>}
        {state === "restarting" && <Typography variant="body2">Done. ImSwitch restarts…</Typography>}
        {state === "running" && run && <FirmwareUpdateRun run={run} />}
      </DialogContent>
      <DialogActions>
        <Button onClick={onHide}>Hide (keeps running)</Button>
      </DialogActions>
    </Dialog>
  );
};

// Asks once when the backend's opt-in check after startup found outdated
// boards (uc2Config.checkFirmwareOnConnect). The result is pulled on connect —
// the push signal is lost if no browser was open when the check ran.
// And says why there is no stage, laser or LED (prompt.problem), until it is
// gone. A firmware that does not fit is updated once the user says so; the update
// dialog with its choices is there for whoever wants them, or when that did not work.
const FirmwareUpdatePrompt = () => {
  const dispatch = useDispatch();
  const { prompt } = useSelector(getFirmwareUpdateState);
  const { ip, apiPort } = useSelector(getConnectionSettingsState);
  const [closed, setClosed] = useState(false);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [choosing, setChoosing] = useState(false); // the update dialog instead of "Update now"
  const [failure, setFailure] = useState(""); // of the request for the update
  const [seen, setSeen] = useState(null); // what the user has closed: a problem's message, or "updating"
  const broken = Boolean(prompt?.problem);
  const wasBroken = useRef(false);
  const [search, setSearch] = useState({ running: false, failed: "" });

  useEffect(() => {
    let cancelled = false;
    const ask = () =>
      apiUC2ConfigControllerGetFirmwareUpdatePrompt()
        .then((result) => {
          if (!cancelled && result) dispatch(setFirmwarePrompt(result));
        })
        .catch(() => {}); // no UC2 board / older backend: nothing to offer
    ask();
    const id = broken && setInterval(ask, POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [ip, apiPort, broken, dispatch]);

  // The problem goes with a restart of ImSwitch. The page does not know the stage it has now.
  useEffect(() => {
    if (!broken && wasBroken.current) window.location.reload();
    wasBroken.current = broken;
  }, [broken]);

  const problem = prompt?.problem;
  const automatic = problem?.automatic;
  const updating = UPDATING.includes(automatic?.state);
  const topic = updating ? "updating" : problem?.message;
  const asking = problem?.solution === "update" && !automatic && !choosing;
  const show = topic !== seen ? (updating && "updating") || (asking && "ask") || problem?.solution || "none" : null;
  const closeProblem = () => {
    setSeen(topic);
    setChoosing(false);
  };

  const updateNow = () =>
    apiUC2ConfigControllerUpdateFirmwareToFit()
      .then((result) => dispatch(setFirmwarePrompt(result)))
      .catch((e) => setFailure(`The update did not start: ${e.message}`));

  // For a setup that names the port of another computer, or a cable that came later. The setup
  // keeps "auto", so ImSwitch finds the board after the restart, too. The poll sees that it is there.
  const searchPorts = async () => {
    setSearch({ running: true, failed: "" });
    const answer = await apiUC2ConfigControllerSetSerialConfig("auto").catch((e) => ({ message: e.message }));
    setSearch({ running: false, failed: answer.connected ? "" : answer.message });
  };

  const outdated = (prompt?.devices || []).filter(isOutdated);
  const offer =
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
      <Dialog open={offer} onClose={() => setClosed(true)} maxWidth="xs" fullWidth>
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
      {problem && !show && (
        <Snackbar open anchorOrigin={{ vertical: "bottom", horizontal: "center" }}>
          <Alert
            severity="warning"
            action={<Button color="inherit" size="small" onClick={() => setSeen(null)}>Show</Button>}
          >
            {updating ? "The microscope gets a new firmware. Keep power and USB connected."
              : asking ? "The microscope needs a new firmware. Until then there is no stage, laser or LED."
              : problem.message}
          </Alert>
        </Snackbar>
      )}
      {problem && show === "updating" && <AutomaticUpdate state={automatic.state} onHide={closeProblem} />}
      {problem && show === "ask" && (
        <Dialog open onClose={closeProblem} maxWidth="sm" fullWidth>
          <DialogTitle>The microscope needs a new firmware</DialogTitle>
          <DialogContent>
            <Typography variant="body2">
              The firmware of its boards does not fit this ImSwitch. Until it is updated there is no stage,
              laser or LED.
            </Typography>
            <Typography variant="body2" sx={{ mt: 1.5 }}>{WHAT_HAPPENS}</Typography>
            {failure && <Alert severity="warning" sx={{ mt: 1.5 }}>{failure}</Alert>}
          </DialogContent>
          <DialogActions>
            <Button onClick={() => setChoosing(true)}>Other ways…</Button>
            <Button onClick={closeProblem}>Not now</Button>
            <Button variant="contained" onClick={updateNow}>Update now</Button>
          </DialogActions>
        </Dialog>
      )}
      {problem && show === "update" && (
        <FirmwareUpdateDialog
          open
          initialMethod="can"
          message={[problem.message, automatic?.message].filter(Boolean).join(" ")}
          onClose={closeProblem}
        />
      )}
      {problem && ["restart", "none"].includes(show) && (
        <Dialog open onClose={closeProblem} maxWidth="xs" fullWidth>
          <DialogTitle>
            {problem.solution === "restart" ? "Restart ImSwitch" : "The microscope is not connected"}
          </DialogTitle>
          <DialogContent>
            <Typography variant="body2">{problem.message}</Typography>
            {problem.solution !== "restart" && (
              <Typography variant="body2" sx={{ mt: 1.5 }}>
                There is no stage, laser or LED until it is. Check its USB cable and its power, then search
                all serial ports for it.
              </Typography>
            )}
            {search.failed && <Alert severity="warning" sx={{ mt: 1.5 }}>{search.failed}</Alert>}
          </DialogContent>
          <DialogActions>
            <Button onClick={closeProblem}>Not now</Button>
            {problem.solution !== "restart" && (
              <Button variant="contained" onClick={searchPorts} disabled={search.running}>
                {search.running ? "Searching…" : "Search all ports"}
              </Button>
            )}
            {problem.solution === "restart" && (
              <Button
                variant="contained"
                onClick={() => {
                  apiUC2ConfigControllerRestartImSwitch().catch(() => {}); // the connection drops by design
                  closeProblem();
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

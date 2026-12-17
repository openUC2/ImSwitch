import { useEffect, useRef, useState } from "react";
import {
  Alert,
  Box,
  Button,
  DialogActions,
  DialogContent,
  IconButton,
  LinearProgress,
  List,
  ListItem,
  ListItemButton,
  ListItemIcon,
  ListItemText,
  Radio,
  Tooltip,
  Typography,
} from "@mui/material";
import AddOutlined from "@mui/icons-material/AddOutlined";
import DeleteOutlined from "@mui/icons-material/DeleteOutlined";
import EditOutlined from "@mui/icons-material/EditOutlined";
import { useSelection } from "../../../contexts/SelectionContext";
import { canSaveToFolder, saveToFolder } from "../../../api/saveToFolder";
import { getDataSize } from "../../../utils/getDataSize";
import {
  apiCancelUpload,
  apiDeleteUploadTarget,
  apiGetUploadStatus,
  apiGetUploadTargets,
  apiStartUpload,
} from "../../../../backendapi/apiStorageControllerUpload";
import TargetForm, { KINDS } from "./TargetForm";

const COMPUTER = " computer"; // no target can have this name: names are trimmed
const errorText = (e) => {
  const detail = e?.response?.data?.detail;
  return typeof detail === "string" ? detail : e?.message || String(e);
};
const active = (status) => ["running", "waiting"].includes(status?.state);

const duration = (s) =>
  s < 90 ? `${Math.max(1, Math.round(s))} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`;

const Progress = ({ status }) => {
  const { state, files, filesDone, skipped, bytes, bytesDone, bytesPerSecond } = status;
  const left = bytesPerSecond > 0 ? (bytes - bytesDone) / bytesPerSecond : null;
  return (
    <Box sx={{ mt: 2 }}>
      {state === "done" ? (
        <Alert severity="success">
          {files} file{files === 1 ? "" : "s"} ({getDataSize(bytes)}) copied to {status.target}
          {skipped > 0 && `, ${skipped} of them were there already`}.
        </Alert>
      ) : state === "error" ? (
        <Alert severity="error">
          {status.error ? `${status.error} ` : ""}
          {filesDone} of {files} files are copied; start again to go on from there.
        </Alert>
      ) : state === "cancelled" ? (
        <Alert severity="info">
          Stopped after {filesDone} of {files} files.
        </Alert>
      ) : (
        <>
          <Typography variant="body2" noWrap title={status.current || undefined}>
            {state === "waiting"
              ? `To ${status.target}: waits, ${status.reason}`
              : `To ${status.target}: ${status.current || ""}`}
          </Typography>
          <LinearProgress
            variant="determinate"
            aria-label="Copied"
            value={bytes > 0 ? Math.min(100, (100 * bytesDone) / bytes) : 0}
            sx={{ my: 0.75 }}
          />
          <Typography variant="caption" color="text.secondary">
            {filesDone} of {files} files, {getDataSize(bytesDone) || "0 KB"} of {getDataSize(bytes)}
            {state === "running" && left !== null && bytesDone > 0 &&
              ` · ${getDataSize(bytesPerSecond)}/s · ${duration(left)} left`}
          </Typography>
        </>
      )}
    </Box>
  );
};

// Copy the selection to a NAS, Dropbox, a disk at the microscope or a folder on this computer.
// The microscope does the first three by itself: the dialog, and the browser, can be closed.
const CopyToAction = ({ triggerAction }) => {
  const { selectedFiles } = useSelection();
  const [targets, setTargets] = useState(null);
  const [chosen, setChosen] = useState("");
  const [status, setStatus] = useState(null); // of the upload the microscope does
  const [mine, setMine] = useState(null); // of the copy this browser does
  const [editing, setEditing] = useState(null); // {} or a target
  const [error, setError] = useState("");
  const stop = useRef(null);

  useEffect(() => {
    apiGetUploadTargets()
      .then((found) => {
        setTargets(found);
        setChosen((c) => c || found[0]?.name || (canSaveToFolder() ? COMPUTER : ""));
      })
      .catch((e) => {
        setTargets([]);
        setError(errorText(e));
        if (canSaveToFolder()) setChosen(COMPUTER);
      });
    const ask = () => apiGetUploadStatus().then(setStatus).catch(() => {});
    ask();
    const timer = setInterval(ask, 1000);
    return () => {
      clearInterval(timer);
      stop.current?.abort();
    };
  }, []);

  const start = async () => {
    setError("");
    setMine(null);
    if (chosen !== COMPUTER) {
      try {
        setStatus(await apiStartUpload(chosen, selectedFiles.map((f) => f.path)));
      } catch (e) {
        setError(errorText(e));
      }
      return;
    }
    stop.current = new AbortController();
    try {
      await saveToFolder(selectedFiles, { onProgress: setMine, signal: stop.current.signal });
    } catch (e) {
      // AbortError: stopped, or no folder picked
      const stopped = e.name === "AbortError";
      setMine((m) => m && { ...m, state: stopped ? "cancelled" : "error", error: errorText(e) });
      if (!stopped) setError(errorText(e));
    }
  };

  const forget = async (name) => {
    try {
      const left = await apiDeleteUploadTarget(name);
      setTargets(left);
      if (chosen === name) setChosen(left[0]?.name || "");
    } catch (e) {
      setError(errorText(e));
    }
  };

  if (editing) {
    return (
      <TargetForm
        target={editing}
        onCancel={() => setEditing(null)}
        onSaved={(all, name) => {
          setTargets(all);
          setChosen(name);
          setEditing(null);
        }}
      />
    );
  }

  const shown = mine || (status && status.state !== "idle" ? status : null);
  const busy = active(mine) || active(status);
  const count = selectedFiles.length;

  return (
    <>
      <DialogContent sx={{ pt: 1 }}>
        <Typography variant="body2" color="text.secondary">
          {count === 0
            ? "Select files or folders first, then choose where they go."
            : count === 1
              ? selectedFiles[0].name
              : `${count} items`}
        </Typography>
        <List dense aria-label="Copy to">
          {canSaveToFolder() && (
            <ListItem disablePadding>
              <ListItemButton onClick={() => setChosen(COMPUTER)} disabled={busy}>
                <ListItemIcon sx={{ minWidth: 40 }}>
                  <Radio
                    edge="start"
                    size="small"
                    checked={chosen === COMPUTER}
                    inputProps={{ "aria-label": "This computer" }}
                    tabIndex={-1}
                  />
                </ListItemIcon>
                <ListItemText
                  primary="This computer"
                  secondary="File by file into a folder you pick. Keep this window open."
                />
              </ListItemButton>
            </ListItem>
          )}
          {(targets || []).map((t) => (
            <ListItem
              key={t.name}
              disablePadding
              secondaryAction={
                <>
                  <Tooltip title="Edit">
                    <IconButton size="small" aria-label={`Edit ${t.name}`} onClick={() => setEditing(t)}>
                      <EditOutlined fontSize="small" />
                    </IconButton>
                  </Tooltip>
                  <Tooltip title="Forget this place (the copies stay)">
                    <IconButton size="small" aria-label={`Forget ${t.name}`} onClick={() => forget(t.name)}>
                      <DeleteOutlined fontSize="small" />
                    </IconButton>
                  </Tooltip>
                </>
              }
            >
              <ListItemButton onClick={() => setChosen(t.name)} disabled={busy} sx={{ "&&": { pr: 10 } }}>
                <ListItemIcon sx={{ minWidth: 40 }}>
                  <Radio
                    edge="start"
                    size="small"
                    checked={chosen === t.name}
                    inputProps={{ "aria-label": t.name }}
                    tabIndex={-1}
                  />
                </ListItemIcon>
                <ListItemText
                  primary={t.name}
                  secondary={t.path || t.url || `${KINDS.dropbox.label}/${t.folder || ""}`}
                  secondaryTypographyProps={{ noWrap: true }}
                />
              </ListItemButton>
            </ListItem>
          ))}
        </List>
        <Button size="small" startIcon={<AddOutlined />} onClick={() => setEditing({})}>
          Add a NAS, a disk or Dropbox
        </Button>
        {error && (
          <Alert severity="error" sx={{ mt: 2 }}>
            {error}
          </Alert>
        )}
        {shown && <Progress status={shown} />}
        {active(status) && !mine && (
          <Typography variant="caption" color="text.secondary" component="p" sx={{ mt: 1 }}>
            The microscope goes on when you close this window; Copy to shows how far it is.
          </Typography>
        )}
      </DialogContent>
      <DialogActions>
        <Button onClick={() => triggerAction.close()}>Close</Button>
        {busy ? (
          <Button
            variant="outlined"
            color="warning"
            onClick={() => (active(mine) ? stop.current?.abort() : apiCancelUpload().then(setStatus))}
          >
            Stop
          </Button>
        ) : (
          <Button variant="contained" disabled={!chosen || count === 0} onClick={start}>
            Copy
          </Button>
        )}
      </DialogActions>
    </>
  );
};

export default CopyToAction;

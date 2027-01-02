import React from "react";
import { useSelector } from "react-redux";
import {
  Alert,
  LinearProgress,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Typography,
} from "@mui/material";
import { getCanOtaState } from "../state/slices/canOtaSlice";
import { getUsbFlashState } from "../state/slices/usbFlashSlice";

export const mono = { fontFamily: "monospace", fontSize: "0.8rem", wordBreak: "break-all" };
export const rowKey = (d) => (d.connection === "usb" ? "usb" : `can-${d.canId}`);
export const boardLabel = (d) =>
  d.connection === "usb" ? `${d.deviceTypeStr} (USB master)` : `${d.deviceTypeStr} ${d.canId}`;

const STEP = {
  pending: { label: "Waiting", color: "text.secondary" },
  running: { label: "Updating", color: "text.primary" },
  done: { label: "Done", color: "success.main" },
  failed: { label: "Failed", color: "error.main" },
  skipped: { label: "Not updated", color: "text.secondary" },
};
const FINAL = { success: "success", failed: "error", cancelled: "warning" };

// An update of the boards as getFirmwareUpdateStatus tells it, with the live transfer bar.
const FirmwareUpdateRun = ({ run }) => {
  const canOta = useSelector(getCanOtaState);
  const usbFlash = useSelector(getUsbFlashState);
  const running = run?.state === "running";

  const liveProgress = (step) => {
    if (step.status !== "running") return null;
    if (step.connection === "usb") {
      return { progress: usbFlash.flashProgress, message: usbFlash.flashMessage };
    }
    return canOta.updateProgress?.[step.canId] || null;
  };

  return (
    <>
      {running && <LinearProgress sx={{ mb: 2 }} />}
      {!running && FINAL[run?.state] && (
        <Alert severity={FINAL[run.state]} sx={{ mb: 2 }}>{run.message}</Alert>
      )}
      {running && <Typography variant="body2" sx={{ mb: 1 }}>{run.message}</Typography>}
      <Table size="small">
        <TableHead>
          <TableRow>
            <TableCell>Board</TableCell>
            <TableCell>From → to</TableCell>
            <TableCell>Status</TableCell>
          </TableRow>
        </TableHead>
        <TableBody>
          {(run?.steps || []).map((step) => {
            const live = liveProgress(step);
            const look = STEP[step.status] || STEP.pending;
            return (
              <TableRow key={rowKey(step)}>
                <TableCell>{boardLabel(step)}</TableCell>
                <TableCell sx={mono}>{step.from_version || "—"} → {step.to_version || "?"}</TableCell>
                <TableCell sx={{ minWidth: 180 }}>
                  <Typography variant="body2" sx={{ color: look.color }}>{look.label}</Typography>
                  {live && (
                    <>
                      <LinearProgress variant="determinate" value={live.progress || 0} sx={{ my: 0.5 }} />
                      <Typography variant="caption" color="text.secondary">{live.message}</Typography>
                    </>
                  )}
                  {!live && step.message && (
                    <Typography variant="caption" color="text.secondary" sx={{ display: "block" }}>
                      {step.message}
                    </Typography>
                  )}
                </TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
      {run?.homing_required && !running && (
        <Alert severity="warning" sx={{ mt: 2 }}>
          The motor boards restarted. They kept their position but count as not homed: home the stage.
        </Alert>
      )}
    </>
  );
};

export default FirmwareUpdateRun;

// The WellPlate app's Overview tab: the overview camera's calibration with the
// stage, its state, and what keeps an overview from being taken now. The
// picture itself is taken with "New overview" on the plate map.
import React, { useState } from "react";
import { Alert, Button, LinearProgress, Paper, Stack, Typography } from "@mui/material";
import TuneIcon from "@mui/icons-material/Tune";

import useStageCalibration from "../components/slidescanner/useStageCalibration";
import { useOverviewCamera } from "./useTrayOverview";

const when = (timestamp) => (timestamp ? timestamp.replace("T", " ") : "");

/** "Calibrated 2026-12-17 22:43 with the stage: 60 µm rms, 1280 x 800 px, at Z 0 µm." */
export const calibrationSummary = (camera) => {
  const parts = [];
  if (camera.rmsUm != null) parts.push(`${Math.round(camera.rmsUm)} µm rms`);
  if (camera.size) parts.push(`${camera.size[0]} x ${camera.size[1]} px`);
  if (camera.z != null) parts.push(`at Z ${Math.round(camera.z)} µm`);
  const how = camera.source === "stage motion" ? "with the stage" : camera.source ? `(${camera.source})` : "";
  return `Calibrated ${when(camera.timestamp)} ${how}`.trim() + (parts.length ? `: ${parts.join(", ")}.` : ".");
};

const OverviewCalibrationPanel = () => {
  const { camera, reload } = useOverviewCamera();
  const [message, setMessage] = useState(null);

  const calibration = useStageCalibration((s) => {
    reload();
    setMessage(
      s.error
        ? { severity: "error", text: s.error }
        : {
            severity: "success",
            text: `Calibrated: ${Math.round(s.result.rmsUm)} µm rms over the picture. Take a new overview on the Plate Map.`,
          },
    );
  });

  if (!camera?.name) return null;
  const run = calibration.state;
  const problems = camera.problems || [];
  return (
    <Paper variant="outlined" sx={{ p: 2 }}>
      <Typography variant="subtitle1" sx={{ mb: 1 }}>
        Overview camera
      </Typography>
      <Typography variant="body2" sx={{ mb: 1 }} color="text.secondary">
        Calibrating takes {camera.name} through the stage's whole X/Y range with slides in the tray and fits
        the picture's scale, tilt and lens distortion from what it sees move. Z stays where it is, and every
        overview is then taken at this Z: calibrate with the objective well away from the slides. Afterwards,
        "New overview" on the Plate Map takes the picture of slides 1-4.
      </Typography>
      {camera.calibrated && (
        <Typography variant="body2" sx={{ mb: 1 }}>
          {calibrationSummary(camera)}
        </Typography>
      )}
      <Stack direction="row" spacing={2} alignItems="center" flexWrap="wrap">
        {run.running ? (
          <Button variant="outlined" onClick={calibration.stop}>
            Stop calibration
          </Button>
        ) : (
          <Button variant="contained" startIcon={<TuneIcon />} onClick={calibration.start}>
            {camera.calibrated ? "Calibrate again" : "Calibrate with the stage"}
          </Button>
        )}
      </Stack>
      {run.running && (
        <LinearProgress
          sx={{ mt: 2 }}
          variant={run.step === "frames" && run.total ? "determinate" : "indeterminate"}
          value={run.total ? (run.done / run.total) * 100 : 0}
        />
      )}
      {!camera.calibrated && !run.running && (
        <Alert severity="info" sx={{ mt: 2 }}>
          The overview camera is not calibrated. Load slides with something on them and calibrate: the stage
          drives over its whole X/Y range, Z stays.
        </Alert>
      )}
      {camera.calibrated &&
        problems.map((text) => (
          <Alert key={text} severity="warning" sx={{ mt: 2 }}>
            {text}
          </Alert>
        ))}
      {camera.calibrated && camera.anchored === false && (
        <Alert severity="warning" sx={{ mt: 2 }}>
          The picture's scale is calibrated, its place on the map is not: it may lie off by some mm.
        </Alert>
      )}
      {camera.calibrated && camera.lightChanged && (
        <Alert severity="warning" sx={{ mt: 2 }}>
          The overview light was changed: calibrate again.
        </Alert>
      )}
      {message && (
        <Alert severity={message.severity} sx={{ mt: 2 }} onClose={() => setMessage(null)}>
          {message.text}
        </Alert>
      )}
    </Paper>
  );
};

export default OverviewCalibrationPanel;

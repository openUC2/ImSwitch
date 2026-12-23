// The WellPlate app's Overview tab: the overview camera's calibration with the
// stage (scale, tilt, lens), lining its picture up with the microscope's own
// pictures (its place on the map), its state, and what keeps an overview from
// being taken now. The picture itself is taken with "New overview" on the
// plate map.
import React, { useState } from "react";
import { Alert, Box, Button, CircularProgress, Divider, LinearProgress, Paper, Typography } from "@mui/material";
import TuneIcon from "@mui/icons-material/Tune";
import CenterFocusStrongIcon from "@mui/icons-material/CenterFocusStrong";

import useStageCalibration from "../components/slidescanner/useStageCalibration";
import { useAlignOverview, useOverviewCamera } from "./useTrayOverview";
import { english, useT } from "../i18n";

const when = (timestamp) => (timestamp ? timestamp.replace("T", " ") : "");

/** "Calibrated 2026-12-17 22:43 with the stage: 60 µm rms, 1280 x 800 px, at Z 0 µm." */
export const calibrationSummary = (camera, t = english) => {
  const parts = [];
  if (camera.rmsUm != null) parts.push(`${Math.round(camera.rmsUm)} µm rms`);
  if (camera.size) parts.push(`${camera.size[0]} x ${camera.size[1]} px`);
  if (camera.z != null) parts.push(t("at Z {z} µm", { z: Math.round(camera.z) }));
  const time = when(camera.timestamp);
  const done =
    camera.source === "stage motion"
      ? t("Calibrated {time} with the stage", { time })
      : `${t("Calibrated {time}", { time })} ${camera.source ? `(${camera.source})` : ""}`;
  return done.trim() + (parts.length ? `: ${parts.join(", ")}.` : ".");
};

const Step = ({ title, text, children }) => (
  <Box sx={{ mt: 2 }}>
    <Typography variant="subtitle2">{title}</Typography>
    <Typography variant="body2" color="text.secondary" sx={{ mb: 1 }}>
      {text}
    </Typography>
    {children}
  </Box>
);

const OverviewCalibrationPanel = () => {
  const t = useT();
  const { camera, reload } = useOverviewCamera();
  const { busy: aligning, align } = useAlignOverview();
  const [message, setMessage] = useState(null);

  const calibration = useStageCalibration((s) => {
    reload();
    setMessage(
      s.error
        ? { severity: "error", text: s.error }
        : {
            severity: "success",
            text: t("Calibrated: {rmsUm} µm rms over the picture. Take a new overview on the Plate Map.", { rmsUm: Math.round(s.result.rmsUm) }),
          },
    );
  });

  if (!camera?.name) return null;
  const run = calibration.state;
  const problems = camera.problems || [];
  const lineUp = async () => {
    setMessage(null);
    setMessage(await align());
    reload();
  };
  return (
    <Paper variant="outlined" sx={{ p: 2 }}>
      <Typography variant="subtitle1">{t("Overview camera")}</Typography>
      <Typography variant="body2" sx={{ mt: 0.5 }}>
        {camera.calibrated ? calibrationSummary(camera, t) : t("Not calibrated yet.")}
      </Typography>

      {camera.calibrated &&
        problems.map((text) => (
          <Alert key={text} severity="warning" sx={{ mt: 1.5 }}>
            {text}
          </Alert>
        ))}
      {camera.calibrated && camera.lightChanged && (
        <Alert severity="warning" sx={{ mt: 1.5 }}>
          {t("The overview light was changed: calibrate again.")}
        </Alert>
      )}

      <Step
        title={t("1 · Scale and lens")}
        text={
          t("With slides in the tray, the stage carries them through the camera's view over its whole X/Y range, and the camera's scale, tilt and lens distortion are fitted from what it sees move. Z stays where it is, and every overview is then taken at this Z: calibrate with the objective well away from the slides.")
        }
      >
        {run.running ? (
          <Button variant="outlined" onClick={calibration.stop}>
            {t("Stop calibration")}
          </Button>
        ) : (
          <Button
            variant={camera.calibrated ? "outlined" : "contained"}
            startIcon={<TuneIcon />}
            onClick={calibration.start}
            disabled={aligning}
          >
            {camera.calibrated ? t("Calibrate again") : t("Calibrate with the stage")}
          </Button>
        )}
        {run.running && (
          <LinearProgress
            sx={{ mt: 1.5 }}
            variant={run.step === "frames" && run.total ? "determinate" : "indeterminate"}
            value={run.total ? (run.done / run.total) * 100 : 0}
          />
        )}
      </Step>

      <Divider sx={{ mt: 2 }} />

      <Step
        title={t("2 · Place on the map")}
        text={
          t("If the overview lies beside what the microscope shows, line it up: prescan or scan a part of a slide with pen marks or tissue edges, take an overview of that slide, then line up. The overview is moved onto the microscope's pictures; the stage does not move.")
        }
      >
        <Button
          variant={camera.calibrated && camera.anchored === false ? "contained" : "outlined"}
          startIcon={aligning ? <CircularProgress size={16} /> : <CenterFocusStrongIcon />}
          onClick={lineUp}
          disabled={!camera.calibrated || aligning || run.running}
        >
          {aligning ? t("Lining up…") : t("Line up with the microscope")}
        </Button>
        {camera.calibrated && camera.anchored === false && (
          <Alert severity="warning" sx={{ mt: 1.5 }}>
            {t("The picture's scale is calibrated, its place on the map is not yet: it may lie some mm off.")}
          </Alert>
        )}
      </Step>

      {message && (
        <Alert severity={message.severity} sx={{ mt: 2 }} onClose={() => setMessage(null)}>
          {message.text}
        </Alert>
      )}
    </Paper>
  );
};

export default OverviewCalibrationPanel;

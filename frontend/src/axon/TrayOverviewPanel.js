// The slides on the plate map as the overview camera sees them: one click takes the
// picture (a few stage positions) and switches the map's overview layer on.
import React, { useCallback, useEffect, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import { Alert, Button, LinearProgress, Paper, Stack, Typography } from "@mui/material";
import PhotoCameraIcon from "@mui/icons-material/PhotoCamera";

import apiGetOverviewOverlayData from "../backendapi/apiGetOverviewOverlayData.js";
import { apiSlideScannerCaptureTray, apiSlideScannerGetInfo } from "../backendapi/apiSlideScannerController";
import { errorText } from "../components/slidescanner/slideScanner";
import useStageCalibration from "../components/slidescanner/useStageCalibration";
import * as overviewRegSlice from "../state/slices/OverviewRegistrationSlice.js";

const ALL_SLIDES = [1, 2, 3, 4];

const TrayOverviewPanel = () => {
  const dispatch = useDispatch();
  const { overlayData } = useSelector(overviewRegSlice.getOverviewRegistrationState);
  const [camera, setCamera] = useState(null); // getSlideScannerInfo().overviewCamera
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState(null);

  const loadInfo = useCallback(() => {
    apiSlideScannerGetInfo()
      .then((info) => setCamera(info.overviewCamera || {}))
      .catch(() => setCamera(null)); // no slide scanner in this setup
  }, []);
  useEffect(loadInfo, [loadInfo]);

  const calibration = useStageCalibration((s) => {
    loadInfo();
    setMessage(
      s.error
        ? { severity: "error", text: s.error }
        : { severity: "success", text: `Calibrated: ${Math.round(s.result.rmsUm)} µm rms over the picture.` },
    );
  });

  const take = async () => {
    setBusy(true);
    setMessage(null);
    try {
      const res = await apiSlideScannerCaptureTray(ALL_SLIDES);
      dispatch(overviewRegSlice.setOverlayData(await apiGetOverviewOverlayData()));
      dispatch(overviewRegSlice.setOverlayEnabled(true));
      const hidden = Math.round((1 - res.shown) * 100);
      setMessage({
        severity: hidden > 0 ? "warning" : "success",
        text:
          `Taken from ${res.shots} stage position${res.shots === 1 ? "" : "s"} in ${Math.round(res.seconds)} s.` +
          (hidden > 0 ? ` ${hidden} % of the slides never lie on lit background and stay black.` : ""),
      });
    } catch (e) {
      setMessage({ severity: "error", text: errorText(e, "The overview picture failed.") });
    } finally {
      setBusy(false);
    }
  };

  if (!camera?.name) return null;
  const run = calibration.state;
  const tray = Object.values(overlayData?.slides || {}).find((s) => s.source === "tray overview");
  return (
    <Paper variant="outlined" sx={{ p: 2 }}>
      <Typography variant="subtitle1" sx={{ mb: 1 }}>
        Slides from above
      </Typography>
      <Typography variant="body2" sx={{ mb: 1 }} color="text.secondary">
        A picture of the four slides from the overview camera, drawn on the plate map. The stage
        drives to a few X/Y positions and back.
        {tray && ` Last taken ${tray.updatedAt.replace("T", " ")}.`}
      </Typography>
      <Stack direction="row" spacing={2} alignItems="center" flexWrap="wrap">
        <Button
          variant="contained"
          startIcon={<PhotoCameraIcon />}
          onClick={take}
          disabled={busy || run.running || !camera.calibrated}
        >
          {busy ? "Taking the picture…" : "Take overview"}
        </Button>
        {run.running ? (
          <Button size="small" variant="outlined" onClick={calibration.stop}>
            Stop calibration
          </Button>
        ) : (
          <Button size="small" variant="outlined" onClick={calibration.start} disabled={busy}>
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

export default TrayOverviewPanel;

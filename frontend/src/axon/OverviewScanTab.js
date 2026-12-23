import React from "react";
import { useDispatch, useSelector } from "react-redux";
import { Box, Button, FormControlLabel, Paper, Slider, Stack, Switch, Typography } from "@mui/material";
import RefreshIcon from "@mui/icons-material/Refresh";

import OverviewCalibrationPanel from "./OverviewCalibrationPanel";
import DetectorToggle from "./DetectorToggle";
import LiveViewControlWrapper from "./LiveViewControlWrapper";
import * as overviewRegSlice from "../state/slices/OverviewRegistrationSlice.js";
import apiGetOverviewOverlayData from "../backendapi/apiGetOverviewOverlayData.js";
import { useT } from "../i18n";

/** The WellPlate app's Overview tab: the overview camera live (the workspace switches to it),
 *  its calibration, and its layer on the plate map. "New overview" sits on the plate map. */
const OverviewScanTab = () => {
  const t = useT();
  const dispatch = useDispatch();
  const state = useSelector(overviewRegSlice.getOverviewRegistrationState);

  const loadOverlay = async () => {
    try {
      dispatch(overviewRegSlice.setOverlayData(await apiGetOverviewOverlayData(state.cameraName, state.layoutName)));
    } catch (e) {
      console.warn("Failed to load overlay data:", e);
    }
  };

  const handleOverlayToggle = (e) => {
    dispatch(overviewRegSlice.setOverlayEnabled(e.target.checked));
    if (e.target.checked && !Object.keys(state.overlayData?.slides || {}).length) loadOverlay();
  };

  return (
    <Box sx={{ p: 2 }}>
      <Stack spacing={2}>
        <Box>
          <DetectorToggle />
          <LiveViewControlWrapper />
          <Typography variant="caption" color="text.secondary">
            {t("Double-click in the overview camera's picture: the stage brings that place under the objective.")}
          </Typography>
        </Box>
        <OverviewCalibrationPanel />
        <Paper variant="outlined" sx={{ p: 2 }}>
          <Typography variant="subtitle1" sx={{ mb: 1 }}>
            {t("On the plate map")}
          </Typography>
          <Stack direction="row" spacing={2} alignItems="center" flexWrap="wrap">
            <FormControlLabel
              control={<Switch checked={state.overlayEnabled} onChange={handleOverlayToggle} size="small" />}
              label={t("Show overview")}
            />
            <Button size="small" variant="outlined" startIcon={<RefreshIcon />} onClick={loadOverlay}>
              {t("Reload")}
            </Button>
          </Stack>
          {state.overlayEnabled && (
            <Box sx={{ mt: 2, display: "flex", alignItems: "center", gap: 2 }}>
              <Typography variant="caption" sx={{ minWidth: 60 }}>
                {t("Opacity:")}
              </Typography>
              <Slider
                value={state.overlayOpacity}
                onChange={(_e, v) => dispatch(overviewRegSlice.setOverlayOpacity(v))}
                min={0}
                max={1}
                step={0.05}
                size="small"
                sx={{ maxWidth: 240 }}
              />
              <Typography variant="caption">{Math.round(state.overlayOpacity * 100)}%</Typography>
            </Box>
          )}
        </Paper>
      </Stack>
    </Box>
  );
};

export default OverviewScanTab;

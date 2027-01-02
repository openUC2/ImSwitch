import React from "react";
import { useDispatch, useSelector } from "react-redux";
import {
  Box,
  Typography,
  Slider,
  FormControl,
  Link,
  Select,
  MenuItem,
  Switch,
  FormControlLabel,
  Accordion,
  AccordionSummary,
  AccordionDetails,
  Chip,
  Tooltip,
} from "@mui/material";
import { useTheme, alpha } from "@mui/material/styles";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import InfoOutlinedIcon from "@mui/icons-material/InfoOutlined";

import * as experimentSlice from "../../state/slices/ExperimentSlice";
import * as wellSelectorSlice from "../../state/slices/WellSelectorSlice";
import * as focusMapSlice from "../../state/slices/FocusMapSlice";
import { DIMENSIONS, setDimensionEnabled } from "../../state/slices/ExperimentUISlice";
import { getParameterRangeState } from "../../state/slices/ParameterRangeSlice";
import useMotorSteps from "../../hooks/useMotorSteps";
import { useT } from "../../i18n";
import { speedText } from "../../utils/motorSpeed.js";

/**
 * TilingDimension - Tiling/mosaic configuration interface
 *
 * Contains:
 * - Overlap X / Y
 * - Scan order (snake/raster)
 * - What becomes of the fields (chosen in the Output step)
 */
const TilingDimension = () => {
  const t = useT();
  const theme = useTheme();
  const dispatch = useDispatch();

  // Redux state
  const experimentState = useSelector(experimentSlice.getExperimentState);
  const wellSelectorState = useSelector(wellSelectorSlice.getWellSelectorState);
  const focusMapConfig = useSelector(focusMapSlice.getFocusMapConfig);
  // The instrument's tested XY speed (setup experiment.scanSpeedXY); a run
  // with speed 0 uses it, and only faster settings are worth a warning.
  const { motorSteps } = useMotorSteps();
  const instrumentSpeed = useSelector(getParameterRangeState)?.scanSpeedXY || 20000;
  const parameterValue = experimentState.parameterValue;
  // When a focus map is active it drives Z per-XY, so the manual Z override is
  // meaningless – grey it out (the backend also ignores it in that case).
  const focusMapEnabled = !!focusMapConfig?.enabled;

  let together = t("The fields are saved one by one, not put together.");
  if (parameterValue.ome_write_ashlar_stitch && parameterValue.ome_write_individual_tiffs) {
    together = t("The fields are put together with Ashlar: it needs an overlap of about 10 %.");
  } else if (parameterValue.ome_write_stitched_tiff || parameterValue.ome_write_tiff || parameterValue.ome_write_zarr) {
    together = t("The fields are put together into one image, each where the stage was.");
  }

  // Calculate overlap percentage for display
  const overlapPercent = Math.round((parameterValue.overlapWidth || 0) * 100);

  // Sync overlap values
  const handleOverlapChange = (value) => {
    const overlapValue = value / 100;
    // Update both experiment and well selector states
    dispatch(experimentSlice.setOverlapWidth(overlapValue));
    dispatch(experimentSlice.setOverlapHeight(overlapValue));
    dispatch(wellSelectorSlice.setOverlapWidth(overlapValue));
    dispatch(wellSelectorSlice.setOverlapHeight(overlapValue));
    // Keep areaSelectOverlap in sync so it isn't 0 when the run starts in area mode
    dispatch(wellSelectorSlice.setAreaSelectOverlap(overlapValue));
  };

  // Handle snakescan toggle
  const handleSnakescanChange = (checked) => {
    dispatch(experimentSlice.setIsSnakescan(checked));
    dispatch(wellSelectorSlice.setAreaSelectSnakescan(checked));
  };

  return (
    <Box sx={{ display: "flex", flexDirection: "column" }}>
      {/* Overlap Control */}
      <Box sx={{ mb: 3 }}>
        <Typography variant="subtitle2" sx={{ mb: 1, fontWeight: 600 }}>
          {t("Tile Overlap")}
        </Typography>
        
        <Typography variant="body2" color="textSecondary" sx={{ mb: 2 }}>
          {t("Set the overlap between adjacent tiles. Higher overlap improves stitching quality but increases acquisition time.")}
        </Typography>

        {/* Overlap slider */}
        <Box sx={{ display: "flex", alignItems: "center", gap: 2 }}>
          {/* gaps (negative overlap) are set below, under the advanced settings */}
          <Slider
            value={Math.max(0, overlapPercent)}
            min={0}
            max={50}
            step={5}
            onChange={(e, val) => handleOverlapChange(val)}
            marks={[
              { value: 0, label: "0%" },
              { value: 10, label: "10%" },
              { value: 20, label: "20%" },
              { value: 30, label: "30%" },
              { value: 40, label: "40%" },
              { value: 50, label: "50%" },
            ]}
            sx={{ flex: 1, maxWidth: 400 }}
          />
          <Chip
            label={`${overlapPercent}%`}
            color="primary"
            variant="outlined"
            size="small"
          />
        </Box>

        {/* Quick presets */}
        <Box sx={{ display: "flex", gap: 0.5, mt: 1.5 }}>
          {[
            { label: t("None"), value: 0 },
            { label: t("Minimal (10%)"), value: 10 },
            { label: t("Standard (20%)"), value: 20 },
            { label: t("High (30%)"), value: 30 },
          ].map((preset) => (
            <Chip
              key={preset.value}
              label={preset.label}
              size="small"
              onClick={() => handleOverlapChange(preset.value)}
              color={overlapPercent === preset.value ? "primary" : "default"}
              variant={overlapPercent === preset.value ? "filled" : "outlined"}
              sx={{ cursor: "pointer" }}
            />
          ))}
        </Box>
      </Box>

      {/* Scan Pattern */}
      <Box sx={{ mb: 3 }}>
        <Typography variant="subtitle2" sx={{ mb: 1, fontWeight: 600 }}>
          {t("Scan Pattern")}
        </Typography>

        <Box
          sx={{
            display: "flex",
            gap: 2,
            p: 2,
            border: `1px solid ${theme.palette.divider}`,
            borderRadius: 1,
          }}
        >
          {/* Raster pattern */}
          <Box
            onClick={() => handleSnakescanChange(false)}
            sx={{
              flex: 1,
              p: 2,
              textAlign: "center",
              borderRadius: 1,
              cursor: "pointer",
              border: `2px solid ${!parameterValue.is_snakescan ? theme.palette.primary.main : "transparent"}`,
              backgroundColor: !parameterValue.is_snakescan 
                ? alpha(theme.palette.primary.main, 0.08) 
                : "transparent",
              "&:hover": {
                backgroundColor: alpha(theme.palette.action.hover, 0.1),
              },
            }}
          >
            <Typography variant="body2" sx={{ fontWeight: 600, mb: 1 }}>
              {t("Raster")}
            </Typography>
            <Box sx={{ fontFamily: "monospace", fontSize: "0.8rem", color: theme.palette.text.secondary }}>
              → → → →<br />
              → → → →<br />
              → → → →
            </Box>
            <Typography variant="caption" color="textSecondary" sx={{ mt: 1, display: "block" }}>
              {t("Same direction each row")}
            </Typography>
          </Box>

          {/* Snake pattern */}
          <Box
            onClick={() => handleSnakescanChange(true)}
            sx={{
              flex: 1,
              p: 2,
              textAlign: "center",
              borderRadius: 1,
              cursor: "pointer",
              border: `2px solid ${parameterValue.is_snakescan ? theme.palette.primary.main : "transparent"}`,
              backgroundColor: parameterValue.is_snakescan 
                ? alpha(theme.palette.primary.main, 0.08) 
                : "transparent",
              "&:hover": {
                backgroundColor: alpha(theme.palette.action.hover, 0.1),
              },
            }}
          >
            <Typography variant="body2" sx={{ fontWeight: 600, mb: 1 }}>
              {t("Snake")}
            </Typography>
            <Box sx={{ fontFamily: "monospace", fontSize: "0.8rem", color: theme.palette.text.secondary }}>
              → → → →<br />
              ← ← ← ←<br />
              → → → →
            </Box>
            <Typography variant="caption" color="textSecondary" sx={{ mt: 1, display: "block" }}>
              {t("Alternating direction (faster)")}
            </Typography>
          </Box>
        </Box>
      </Box>

      {/* Stage & Z behaviour */}
      <Box sx={{ mb: 3 }}>
        <Typography variant="subtitle2" sx={{ mb: 1, fontWeight: 600 }}>
          {t("Stage & Z Behaviour")}
        </Typography>

        <FormControlLabel
          control={
            <Switch
              checked={!!parameterValue.returnToOrigin}
              onChange={(e) =>
                dispatch(experimentSlice.setReturnToOrigin(e.target.checked))
              }
            />
          }
          label={
            <Box>
              <Typography variant="body2">{t("Return to origin after scan")}</Typography>
              <Typography variant="caption" color="textSecondary">
                {t("When the scan finishes, move the stage back to the XYZ position it was at before the scan started.")}
              </Typography>
            </Box>
          }
          sx={{ alignItems: "flex-start", mb: 1, ml: 0 }}
        />

        <FormControlLabel
          disabled={focusMapEnabled}
          control={
            <Switch
              checked={!!parameterValue.overrideZWithCurrentZ}
              onChange={(e) =>
                dispatch(experimentSlice.setOverrideZWithCurrentZ(e.target.checked))
              }
            />
          }
          label={
            <Box>
              <Typography variant="body2">
                {t("Override per-group Z with current Z")}
              </Typography>
              <Typography variant="caption" color="textSecondary">
                {focusMapEnabled
                  ? t("Disabled while a focus map is active – the focus map drives Z.")
                  : t("Ignore each area's stored Z and use the microscope's current Z for every position (e.g. after re-focusing).")}
              </Typography>
            </Box>
          }
          sx={{ alignItems: "flex-start", ml: 0 }}
        />
      </Box>

      {/* How the fields become one image is chosen with the file formats, in one place */}
      <Typography variant="body2" color="text.secondary" sx={{ mb: 3 }}>
        {together}{" "}
        <Link
          component="button"
          variant="body2"
          onClick={() => dispatch(setDimensionEnabled({ dimension: DIMENSIONS.OUTPUT, enabled: true }))}
        >
          {t("Change this in “Output”")}
        </Link>
      </Typography>

      {/* Advanced Settings */}
      <Accordion
        disableGutters
        sx={{
          boxShadow: "none",
          border: `1px solid ${theme.palette.divider}`,
          "&:before": { display: "none" },
        }}
      >
        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
          <Typography variant="body2">{t("Advanced Settings")}</Typography>
        </AccordionSummary>
        <AccordionDetails>
          <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
            {/* Independent X/Y overlap */}
            <Typography variant="caption" color="textSecondary">
              {t("Independent X/Y overlap (advanced)")}
            </Typography>
            
            <Box sx={{ display: "flex", gap: 2 }}>
              <Box sx={{ flex: 1 }}>
                <Box sx={{ display: "flex", alignItems: "center", gap: 0.5 }}>
                  <Typography variant="caption" sx={{ fontWeight: 500 }}>
                    {t("Width Overlap")}
                  </Typography>
                  <Tooltip title={t("Horizontal overlap between adjacent tiles. Negative values create gaps, positive values overlap for stitching.")} arrow>
                    <InfoOutlinedIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                  </Tooltip>
                </Box>
                <Slider
                  value={Math.round(parameterValue.overlapWidth * 100)}
                  min={-1000}
                  max={50}
                  step={5}
                  onChange={(e, val) => {
                    dispatch(experimentSlice.setOverlapWidth(val / 100));
                    dispatch(wellSelectorSlice.setOverlapWidth(val / 100));
                    dispatch(wellSelectorSlice.setAreaSelectOverlap(val / 100));
                  }}
                  valueLabelDisplay="auto"
                  valueLabelFormat={(val) => `${val}%`}
                />
                <Typography variant="caption" color="textSecondary">
                  {t("Negative = gap, Positive = overlap")}
                </Typography>
              </Box>

              <Box sx={{ flex: 1 }}>
                <Box sx={{ display: "flex", alignItems: "center", gap: 0.5 }}>
                  <Typography variant="caption" sx={{ fontWeight: 500 }}>
                    {t("Height Overlap")}
                  </Typography>
                  <Tooltip title={t("Vertical overlap between adjacent tiles. Negative values create gaps, positive values overlap for stitching.")} arrow>
                    <InfoOutlinedIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                  </Tooltip>
                </Box>
                <Slider
                  value={Math.round(parameterValue.overlapHeight * 100)}
                  min={-1000}
                  max={50}
                  step={5}
                  onChange={(e, val) => {
                    dispatch(experimentSlice.setOverlapHeight(val / 100));
                    dispatch(wellSelectorSlice.setOverlapHeight(val / 100));
                    dispatch(wellSelectorSlice.setAreaSelectOverlap(val / 100));
                  }}
                  valueLabelDisplay="auto"
                  valueLabelFormat={(val) => `${val}%`}
                />
                <Typography variant="caption" color="textSecondary">
                  {t("Negative = gap, Positive = overlap")}
                </Typography>
              </Box>
            </Box>

            {/* Stage speed */}
            <Box>
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5 }}>
                <Typography variant="caption" sx={{ fontWeight: 500 }}>
                  {t("XY Speed")}
                </Typography>
                <Tooltip title={t("Speed of XY stage movement between tiles. Lower speeds reduce vibration but increase total scan time.")} arrow>
                  <InfoOutlinedIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                </Tooltip>
              </Box>
              <FormControl size="small" fullWidth sx={{ mt: 0.5 }}>
                <Select
                  value={Number(parameterValue.speed) || 0}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    dispatch(experimentSlice.setSpeed(v));
                    // Keep the wellplate "Move Camera Speed" in sync so both
                    // controls always agree on the XY scan speed.
                    dispatch(wellSelectorSlice.setMoveCameraSpeedXY(v || instrumentSpeed));
                  }}
                >
                  <MenuItem value={0}>{t("This instrument ({instrumentSpeed})", { instrumentSpeed: speedText(t, instrumentSpeed, motorSteps.X) })}</MenuItem>
                  {[10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000].map((speed) => (
                    <MenuItem key={speed} value={speed}>
                      {speedText(t, speed, motorSteps.X)}
                    </MenuItem>
                  ))}
                </Select>
              </FormControl>
              {(Number(parameterValue.speed) || 0) > Math.max(20000, instrumentSpeed) && (
                <Typography
                  variant="caption"
                  color="error"
                  sx={{ display: "block", mt: 0.5 }}
                >
                  {t("⚠ Faster than this instrument was tested at ({instrumentSpeed}): the stage may lose steps and positioning accuracy.", { instrumentSpeed: speedText(t, instrumentSpeed, motorSteps.X) })}
                </Typography>
              )}
            </Box>

            {/* Z speed */}
            <Box>
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5 }}>
                <Typography variant="caption" sx={{ fontWeight: 500 }}>
                  {t("Z Speed")}
                </Typography>
                <Tooltip title={t("Speed of Z stage movement during focus steps. Use lower values to minimize mechanical vibration.")} arrow>
                  <InfoOutlinedIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                </Tooltip>
              </Box>
              <FormControl size="small" fullWidth sx={{ mt: 0.5 }}>
                <Select
                  value={parameterValue.z_speed || 5000}
                  onChange={(e) => dispatch(experimentSlice.setZSpeed(Number(e.target.value)))}
                >
                  {[500, 1000, 2000, 5000, 10000, 20000].map((speed) => (
                    <MenuItem key={speed} value={speed}>
                      {speedText(t, speed, motorSteps.Z)}
                    </MenuItem>
                  ))}
                </Select>
              </FormControl>
            </Box>

            {/* XY acceleration */}
            <Box>
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5 }}>
                <Typography variant="caption" sx={{ fontWeight: 500 }}>
                  {t("XY Acceleration")}
                </Typography>
                <Tooltip title={t("Acceleration of the XY stage. Lower values ramp the stage up/down more gently, reducing vibration at the cost of slightly longer moves.")} arrow>
                  <InfoOutlinedIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                </Tooltip>
              </Box>
              <FormControl size="small" fullWidth sx={{ mt: 0.5 }}>
                <Select
                  value={parameterValue.acceleration || 1000000}
                  onChange={(e) => dispatch(experimentSlice.setAcceleration(Number(e.target.value)))}
                >
                  {[100000, 250000, 500000, 1000000, 2000000, 5000000].map((accel) => (
                    <MenuItem key={accel} value={accel}>
                      {speedText(t, accel, motorSteps.X, "s²")}
                    </MenuItem>
                  ))}
                </Select>
              </FormControl>
            </Box>

            {/* Z acceleration */}
            <Box>
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5 }}>
                <Typography variant="caption" sx={{ fontWeight: 500 }}>
                  {t("Z Acceleration")}
                </Typography>
                <Tooltip title={t("Acceleration of the Z stage during focus moves. Lower values reduce mechanical vibration before exposure.")} arrow>
                  <InfoOutlinedIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                </Tooltip>
              </Box>
              <FormControl size="small" fullWidth sx={{ mt: 0.5 }}>
                <Select
                  value={parameterValue.z_acceleration || 1000000}
                  onChange={(e) => dispatch(experimentSlice.setZAcceleration(Number(e.target.value)))}
                >
                  {[100000, 250000, 500000, 1000000, 2000000, 5000000].map((accel) => (
                    <MenuItem key={accel} value={accel}>
                      {speedText(t, accel, motorSteps.Z, "s²")}
                    </MenuItem>
                  ))}
                </Select>
              </FormControl>
            </Box>
          </Box>
        </AccordionDetails>
      </Accordion>
    </Box>
  );
};

export default TilingDimension;

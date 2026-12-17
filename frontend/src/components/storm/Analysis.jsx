// The settings of the localization, from their JSON schema (ranges and explanations).
import React from "react";
import {
  Box, Button, FormControl, FormControlLabel, InputLabel, MenuItem, Paper, Select, Switch, Tooltip,
  Typography,
} from "@mui/material";
import FreeNumberField from "../FreeNumberField";

export default function Analysis({ info, offsetInUse, onChange, onTest, testDisabled }) {
  const { parameters: p, schema } = info;
  const hint = (key) => schema.properties[key]?.description;
  const set = (key) => (value) => onChange({ ...p, [key]: value });
  const limits = (key) => ({
    min: schema.properties[key]?.minimum, max: schema.properties[key]?.maximum,
  });
  const field = (key, label) => (
    <FreeNumberField label={label} value={p[key]} onCommit={set(key)} tooltip={hint(key)} {...limits(key)} />
  );
  // null: ImSwitch finds the value itself and shows it
  const automatic = (key, label, found) => (
    <FreeNumberField
      label={label}
      value={p[key] ?? found}
      onCommit={set(key)}
      tooltip={hint(key)}
      min={0}
      helperText={p[key] == null ? "automatic" : (
        <Button size="small" sx={{ p: 0, minWidth: 0 }} onClick={() => set(key)(null)}>
          back to automatic
        </Button>
      )}
      FormHelperTextProps={{ component: "div" }}
    />
  );
  const option = (key, label) => p[key] != null && (
    <Tooltip title={hint(key) || ""} arrow placement="top-start">
      <FormControlLabel
        control={<Switch size="small" checked={p[key]} onChange={(e) => set(key)(e.target.checked)} />}
        label={label}
      />
    </Tooltip>
  );
  return (
    <Paper variant="outlined" sx={{ p: 2 }}>
      <Box sx={{ display: "flex", alignItems: "center", justifyContent: "space-between", mb: 1.5 }}>
        <Typography variant="subtitle1">Analysis</Typography>
        <Button size="small" variant="outlined" onClick={onTest} disabled={testDisabled}>
          Set up with test frames
        </Button>
      </Box>
      <Box sx={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 2 }}>
        {field("psf_sigma_px", "PSF sigma (px)")}
        {field("threshold", "Threshold (× noise)")}
        <Tooltip title={hint("fit") || ""} arrow placement="top-start">
          <FormControl size="small">
            <InputLabel id="storm-fit">Fit</InputLabel>
            <Select labelId="storm-fit" label="Fit" value={p.fit} onChange={(e) => set("fit")(e.target.value)}>
              <MenuItem value="mle">Maximum likelihood</MenuItem>
              <MenuItem value="phasor">Phasor (fast)</MenuItem>
            </Select>
          </FormControl>
        </Tooltip>
        {field("max_precision_nm", "Worst precision (nm)")}
        {field("super_resolution_pixel_size_nm", "Image pixel (nm)")}
        {automatic("pixel_size_nm", "Camera pixel (nm)", info.pixelSizeNm)}
        {field("electrons_per_adu", "Gain (e⁻/ADU)")}
        {automatic("offset_adu", "Camera offset (ADU)", offsetInUse)}
      </Box>
      <Box sx={{ mt: 1, display: "flex", flexDirection: "column" }}>
        {option("correct_drift", "Correct the drift")}
        {option("remove_static", "Ignore what does not blink")}
      </Box>
      <Typography variant="caption" color="text.secondary" component="div">
        Changes apply at once; pixel sizes and drift correction with the next run.
      </Typography>
    </Paper>
  );
}

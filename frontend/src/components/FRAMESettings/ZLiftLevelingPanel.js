// Lift leveling: the tilt of the last focus map, read as the height difference
// of the FRAME's two Z lifts (LZ40 stages 178 mm apart along Y on one driver).
// A large difference is the two lifts out of step: Z-Stage Sync above fixes
// it; what stays is a hand adjustment on one side. Backend:
// ExperimentController.getZLiftLeveling (model/z_leveling.py); moves nothing.
import React, { useState } from "react";
import { Alert, Box, Button, Paper, TextField, Typography } from "@mui/material";
import apiGetZLiftLeveling from "../../backendapi/apiExperimentControllerGetZLiftLeveling";

const fmt = (v, d = 1) => (v == null || !Number.isFinite(Number(v)) ? "—" : Number(v).toFixed(d));

export default function ZLiftLevelingPanel() {
  const [pitchUm, setPitchUm] = useState(500);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const read = async () => {
    setError(null);
    try {
      const r = await apiGetZLiftLeveling({ adjustPitchUm: Number(pitchUm) });
      if (r?.status !== "ok") throw new Error(r?.message || "no result");
      setResult(r);
    } catch (e) {
      setResult(null);
      setError(e?.response?.data?.detail || e?.message || String(e));
    }
  };

  return (
    <Paper sx={{ p: 2, mt: 2 }}>
      <Typography variant="subtitle1" gutterBottom>
        Lift leveling from the focus map
      </Typography>
      <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
        The sample plate rides on two lifts 178 mm apart along Y, driven together. When one
        loses steps the plate tilts along Y and the focus changes over the slide. Measure a
        focus map that spans the slide in Y (at least 3 points, not on one line), then read
        the tilt here. Above 50 µm run the Z-Stage Sync above and measure again; what stays is
        adjusted by hand on one side.
      </Typography>
      <Box sx={{ display: "flex", gap: 1, alignItems: "center", flexWrap: "wrap" }}>
        <TextField size="small" type="number" label="Adjustment pitch (µm/turn)" value={pitchUm}
          onChange={(e) => setPitchUm(e.target.value)} sx={{ width: 200 }}
          inputProps={{ min: 1, step: 50 }} />
        <Button variant="outlined" onClick={read}>Read tilt</Button>
      </Box>
      {error && <Alert severity="warning" sx={{ mt: 1.5 }}>{error}</Alert>}
      {result && (
        <Box sx={{ mt: 1.5 }}>
          <Typography variant="body2" sx={{ fontVariantNumeric: "tabular-nums" }}>
            Focus slope {fmt(result.slopeYUmPerMm, 2)} µm/mm along Y, {fmt(result.slopeXUmPerMm, 2)} µm/mm along X
            ({result.fit?.n} points over {fmt(result.fit?.span_x_mm)} × {fmt(result.fit?.span_y_mm)} mm,
            residual {fmt(result.fit?.rms_um)} µm).
          </Typography>
          <Typography variant="body2" sx={{ mt: 0.5, fontVariantNumeric: "tabular-nums" }}>
            The lifts differ by <b>{fmt(Math.abs(result.liftDifferenceUm), 0)} µm</b>; the {result.higherLift} lift
            stands higher ({fmt(result.adjustTurns, 2)} turns at {fmt(result.adjustPitchUm, 0)} µm/turn).
          </Typography>
          <Alert severity={Math.abs(result.liftDifferenceUm) > 50 ? "warning" : "info"} sx={{ mt: 1 }}>
            {result.advice}
          </Alert>
        </Box>
      )}
    </Paper>
  );
}

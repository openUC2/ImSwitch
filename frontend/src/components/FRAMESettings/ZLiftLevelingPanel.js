// Lift leveling: the tilt of the last focus map, read as the height difference
// of the FRAME's two Z lifts (LZ40 stages 178 mm apart along Y on one driver).
// A large difference is the two lifts out of step: Z-Stage Sync above fixes
// it; what stays is a hand adjustment on one side. Backend:
// ExperimentController.getZLiftLeveling (model/z_leveling.py); moves nothing.
import React, { useState } from "react";
import { Alert, Box, Button, Paper, TextField, Typography } from "@mui/material";
import apiGetZLiftLeveling from "../../backendapi/apiExperimentControllerGetZLiftLeveling";
import { InfoTitle } from "../InfoHint";
import { useT } from "../../i18n";

const fmt = (v, d = 1) => (v == null || !Number.isFinite(Number(v)) ? "—" : Number(v).toFixed(d));

export default function ZLiftLevelingPanel() {
  const t = useT();
  const [pitchUm, setPitchUm] = useState(500);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const read = async () => {
    setError(null);
    try {
      const r = await apiGetZLiftLeveling({ adjustPitchUm: Number(pitchUm) });
      if (r?.status !== "ok") throw new Error(r?.message || t("no result"));
      setResult(r);
    } catch (e) {
      setResult(null);
      setError(e?.response?.data?.detail || e?.message || String(e));
    }
  };

  return (
    <Paper sx={{ p: 2, mt: 2 }}>
      <InfoTitle variant="subtitle1"
        info={
          <>
            {t("The sample plate rides on two lifts 178 mm apart along Y, driven together. When one loses steps the plate tilts along Y and the focus changes over the slide. Measure a focus map that spans the slide in Y (at least 3 points, not on one line), then read the tilt here. Above 50 µm run the Z-Stage Sync above and measure again; what stays is adjusted by hand on one side.")}
          </>
        }
      >
        {t("Lift leveling from the focus map")}
      </InfoTitle>
      <Box sx={{ display: "flex", gap: 1, alignItems: "center", flexWrap: "wrap" }}>
        <TextField size="small" type="number" label={t("Adjustment pitch (µm/turn)")} value={pitchUm}
          onChange={(e) => setPitchUm(e.target.value)} sx={{ width: 200 }}
          inputProps={{ min: 1, step: 50 }} />
        <Button variant="outlined" onClick={read}>{t("Read tilt")}</Button>
      </Box>
      {error && <Alert severity="warning" sx={{ mt: 1.5 }}>{error}</Alert>}
      {result && (
        <Box sx={{ mt: 1.5 }}>
          <Typography variant="body2" sx={{ fontVariantNumeric: "tabular-nums" }}>
            {t("Focus slope {slopeYUmPerMm} µm/mm along Y, {slopeXUmPerMm} µm/mm along X ({n} points over {spanXMm} × {spanYMm} mm, residual {rmsUm} µm).", { slopeYUmPerMm: fmt(result.slopeYUmPerMm, 2), slopeXUmPerMm: fmt(result.slopeXUmPerMm, 2), n: result.fit?.n, spanXMm: fmt(result.fit?.span_x_mm), spanYMm: fmt(result.fit?.span_y_mm), rmsUm: fmt(result.fit?.rms_um) })}
          </Typography>
          <Typography variant="body2" sx={{ mt: 0.5, fontVariantNumeric: "tabular-nums" }}>
            {t("The lifts differ by {um} µm; the {lift} lift stands higher ({turns} turns at {pitch} µm/turn).", {
              um: fmt(Math.abs(result.liftDifferenceUm), 0), lift: result.higherLift,
              turns: fmt(result.adjustTurns, 2), pitch: fmt(result.adjustPitchUm, 0),
            })}
          </Typography>
          <Alert severity={Math.abs(result.liftDifferenceUm) > 50 ? "warning" : "info"} sx={{ mt: 1 }}>
            {result.advice}
          </Alert>
        </Box>
      )}
    </Paper>
  );
}

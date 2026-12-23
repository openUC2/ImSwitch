// Contact probe for the collision sensor (experimental).
//
// With a protective cap on the objective, one axis steps slowly towards a
// boundary (slide or stage plate in Z, the stage side in X/Y) while the
// sensor is read after every step; at contact it pushes a few µm further,
// then returns to where it started. The result recommends the board's
// threshold and shows where the contact was. Backend:
// UC2ConfigController.startCollisionProbe (model/collision_probe.py).
import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Alert,
  Box,
  Button,
  Checkbox,
  Chip,
  FormControlLabel,
  Grid,
  MenuItem,
  Paper,
  Switch,
  TextField,
  Typography,
} from "@mui/material";
import { useTheme } from "@mui/material/styles";

import apiStart from "../../backendapi/apiUC2ConfigControllerStartCollisionProbe";
import apiStatus from "../../backendapi/apiUC2ConfigControllerGetCollisionProbeStatus";
import apiStop from "../../backendapi/apiUC2ConfigControllerStopCollisionProbe";
import apiRezero from "../../backendapi/apiUC2ConfigControllerRezeroCollisionSensor";
import apiGetOnStart from "../../backendapi/apiUC2ConfigControllerGetCollisionProtectionOnStart";
import apiSetOnStart from "../../backendapi/apiUC2ConfigControllerSetCollisionProtectionOnStart";
import apiSetThreshold from "../../backendapi/apiUC2ConfigControllerSetCollisionThreshold";
import InfoHint from "../InfoHint";
import { useT } from "../../i18n";

const POLL_MS = 500;
const STATUS_TEXT = {
  rest: "Measuring the rest level…",
  approach: "Approaching…",
  push: "Contact — measuring the response…",
  retract: "Moving back…",
  contact: "Contact found",
  no_contact: "No contact",
  stopped: "Stopped",
  tripped: "The board tripped",
  error: "Error",
};

/** Deviation over travel, with the contact level; plain SVG, no chart library. */
function ProbePlot({ samples, contactLevel, contactTravel }) {
  const t = useT();
  const theme = useTheme();
  const W = 520;
  const H = 160;
  const pad = 32;
  if (!samples || samples.length === 0) return null;
  const maxX = Math.max(...samples.map((s) => s.travelUm), 1);
  const maxY = Math.max(...samples.map((s) => s.deviation), contactLevel || 0, 1) * 1.1;
  const x = (v) => pad + (v / maxX) * (W - pad - 8);
  const y = (v) => H - pad + 8 - (v / maxY) * (H - pad);
  const line = samples.map((s) => `${x(s.travelUm).toFixed(1)},${y(s.deviation).toFixed(1)}`).join(" ");
  const axis = theme.palette.text.secondary;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxWidth: W }} role="img"
      aria-label={t("Sensor deviation over travel")}>
      <line x1={pad} y1={H - pad + 8} x2={W - 8} y2={H - pad + 8} stroke={axis} strokeWidth="1" />
      <line x1={pad} y1={8} x2={pad} y2={H - pad + 8} stroke={axis} strokeWidth="1" />
      <text x={W - 8} y={H - 6} fontSize="11" textAnchor="end" fill={axis}>{t("travel {maxX} µm", { maxX: maxX.toFixed(0) })}</text>
      <text x={4} y={14} fontSize="11" fill={axis}>{t("counts")}</text>
      {contactLevel ? (
        <line x1={pad} x2={W - 8} y1={y(contactLevel)} y2={y(contactLevel)}
          stroke={theme.palette.warning.main} strokeDasharray="4 3" strokeWidth="1" />
      ) : null}
      {contactTravel != null ? (
        <line x1={x(contactTravel)} x2={x(contactTravel)} y1={8} y2={H - pad + 8}
          stroke={theme.palette.error.main} strokeWidth="1" />
      ) : null}
      <polyline points={line} fill="none" stroke={theme.palette.primary.main} strokeWidth="1.5" />
    </svg>
  );
}

const fmt = (v, d = 0) => (v == null || !Number.isFinite(Number(v)) ? "—" : Number(v).toFixed(d));

export default function CollisionProbePanel({ armed }) {
  const t = useT();
  const [axis, setAxis] = useState("Z");
  const [direction, setDirection] = useState(1);
  const [stepUm, setStepUm] = useState(5);
  const [maxTravelUm, setMaxTravelUm] = useState(500);
  const [pushUm, setPushUm] = useState(10);
  const [capOn, setCapOn] = useState(false);
  const [result, setResult] = useState(null);
  const [message, setMessage] = useState(null);
  const [armOnStart, setArmOnStart] = useState(false);
  const timer = useRef(null);

  const running = !!result?.running;

  const poll = useCallback(async () => {
    try {
      const r = await apiStatus();
      setResult(r);
      if (!r.running) {
        clearInterval(timer.current);
        timer.current = null;
      }
    } catch (e) {
      setMessage({ severity: "error", text: t("Status: {message}", { message: e?.message || e }) });
    }
  }, [t]);

  useEffect(() => {
    poll();
    apiGetOnStart().then((r) => setArmOnStart(!!r?.enabled)).catch(() => {});
    return () => clearInterval(timer.current);
  }, [poll]);

  const start = async () => {
    setMessage(null);
    try {
      const r = await apiStart({ axis, direction, stepUm: Number(stepUm),
        maxTravelUm: Number(maxTravelUm), pushUm: Number(pushUm) });
      if (r?.status !== "started") {
        setMessage({ severity: "error", text: r?.message || t("The probe did not start") });
        return;
      }
      clearInterval(timer.current);
      timer.current = setInterval(poll, POLL_MS);
      poll();
    } catch (e) {
      setMessage({ severity: "error", text: t("Start: {message}", { message: e?.message || e }) });
    }
  };

  const applyThreshold = async () => {
    try {
      await apiSetThreshold(result.recommendedThreshold);
      setMessage({ severity: "success", text: t("Threshold set to {recommendedThreshold} counts on the board", { recommendedThreshold: result.recommendedThreshold }) });
    } catch (e) {
      setMessage({ severity: "error", text: t("Threshold: {message}", { message: e?.message || e }) });
    }
  };

  const rezero = async () => {
    try {
      const r = await apiRezero();
      setMessage(r?.status === "ok"
        ? { severity: "success", text: t("Sensor re-zeroed at its current level") }
        : { severity: "error", text: r?.message || t("Re-zero failed") });
    } catch (e) {
      setMessage({ severity: "error", text: t("Re-zero: {message}", { message: e?.message || e }) });
    }
  };

  const toggleArmOnStart = async (e) => {
    const enabled = e.target.checked;
    try {
      const r = await apiSetOnStart(enabled);
      if (r?.status === "error") throw new Error(r.message);
      setArmOnStart(enabled);
    } catch (err) {
      setMessage({ severity: "error", text: t("Setting: {message}", { message: err?.message || err }) });
    }
  };

  const status = result?.status;
  const done = status === "contact";
  return (
    <Paper sx={{ p: 2 }}>
      <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1 }}>
        <Typography variant="subtitle1">{t("Contact probe")}</Typography>
        <InfoHint>
          {t("Moves one axis in small steps towards a boundary (Z: the slide or stage plate; X/Y: the side of the stage) and reads the sensor after every step. At contact it pushes a few µm further to measure the sensor's answer, then returns to the start.")}
        </InfoHint>
        <Chip size="small" label={t("experimental")} color="warning" variant="outlined" />
        {status && status !== "idle" && (
          <Chip size="small" label={t(STATUS_TEXT[status] || status)}
            color={done ? "success" : status === "error" || status === "tripped" ? "error" : "default"} />
        )}
      </Box>
      <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
        {t("Use it with a protective cap on the objective, slowly, and watch the stage.")}
      </Typography>
      {armed && (
        <Alert severity="warning" sx={{ mb: 1.5 }}>
          {t("The auto-stop is armed: if the board trips during the probe, bus power is cut and the stage stays at the contact until you reset the alarm.")}
        </Alert>
      )}
      <Grid container spacing={1.5} sx={{ mb: 1 }}>
        <Grid item xs={6} sm={2}>
          <TextField select fullWidth size="small" label={t("Axis")} value={axis}
            onChange={(e) => setAxis(e.target.value)} disabled={running}>
            {["Z", "X", "Y"].map((a) => <MenuItem key={a} value={a}>{a}</MenuItem>)}
          </TextField>
        </Grid>
        <Grid item xs={6} sm={2}>
          <TextField select fullWidth size="small" label={t("Towards")} value={direction}
            onChange={(e) => setDirection(Number(e.target.value))} disabled={running}>
            <MenuItem value={1}>{`+${axis}`}</MenuItem>
            <MenuItem value={-1}>{`-${axis}`}</MenuItem>
          </TextField>
        </Grid>
        <Grid item xs={4} sm={2}>
          <TextField fullWidth size="small" type="number" label={t("Step (µm)")} value={stepUm}
            onChange={(e) => setStepUm(e.target.value)} disabled={running}
            inputProps={{ min: 0.5, max: 50, step: 0.5 }} />
        </Grid>
        <Grid item xs={4} sm={3}>
          <TextField fullWidth size="small" type="number" label={t("Max travel (µm)")} value={maxTravelUm}
            onChange={(e) => setMaxTravelUm(e.target.value)} disabled={running}
            inputProps={{ min: 1, max: 20000, step: 50 }} />
        </Grid>
        <Grid item xs={4} sm={3}>
          <TextField fullWidth size="small" type="number" label={t("Push past contact (µm)")} value={pushUm}
            onChange={(e) => setPushUm(e.target.value)} disabled={running}
            inputProps={{ min: 0, max: 50, step: 1 }} />
        </Grid>
      </Grid>
      <Box sx={{ display: "flex", alignItems: "center", gap: 1, flexWrap: "wrap", mb: 1 }}>
        <FormControlLabel
          control={<Checkbox checked={capOn} onChange={(e) => setCapOn(e.target.checked)} disabled={running} />}
          label={t("The objective has its protective cap on")}
        />
        <Button variant="contained" color="warning" onClick={start} disabled={!capOn || running}>
          {t("Start probe")}
        </Button>
        <Button variant="outlined" onClick={() => apiStop().then(poll)} disabled={!running}>
          {t("Stop")}
        </Button>
        <Button variant="text" onClick={rezero} disabled={running}>
          {t("Re-zero sensor")}
        </Button>
      </Box>

      {result?.samples?.length > 0 && (
        <ProbePlot samples={result.samples} contactLevel={result.contactLevel}
          contactTravel={result.contactTravelUm} />
      )}
      {result && result.status !== "idle" && (
        <Typography variant="body2" sx={{ mt: 1, fontVariantNumeric: "tabular-nums" }}>
          {t("Rest {rest} counts, noise {noise}, contact level {level}", { rest: fmt(result.rest), noise: fmt(result.noise, 1), level: fmt(result.contactLevel) })}
          {result.contactTravelUm != null &&
            ` · ${t("contact after {travel} µm ({axis} = {position} µm)", { travel: fmt(result.contactTravelUm, 1), axis: result.params?.axis, position: fmt(result.contactPosition, 1) })}`}
          {result.countsPerUm != null && ` · ${t("{n} counts/µm", { n: fmt(result.countsPerUm, 1) })}`}
          {result.message ? ` · ${result.message}` : ""}
        </Typography>
      )}
      {result?.recommendedThreshold != null && !running && (
        <Box sx={{ display: "flex", alignItems: "center", gap: 1, mt: 1 }}>
          <Typography variant="body2">
            {t("Recommended threshold:")} <b>{result.recommendedThreshold}</b>{" "}
            {result.deviationAfterPush != null
              ? t("counts (half the {counts} counts {um} µm past contact)", { counts: fmt(result.deviationAfterPush), um: fmt(result.pushedUm) })
              : t("counts")}
          </Typography>
          <Button size="small" variant="outlined" onClick={applyThreshold}>{t("Apply")}</Button>
        </Box>
      )}
      <FormControlLabel sx={{ mt: 1 }}
        control={<Switch checked={armOnStart} onChange={toggleArmOnStart} />}
        label={t("Arm the auto-stop whenever ImSwitch starts (experimental, saved in the setup)")}
      />
      {message && <Alert severity={message.severity} sx={{ mt: 1 }}>{message.text}</Alert>}
    </Paper>
  );
}

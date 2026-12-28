import React, { useEffect, useState } from "react";
import {
  Alert,
  Box,
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  LinearProgress,
  TextField,
  Typography,
} from "@mui/material";
import { useTheme } from "@mui/material/styles";
import CenterFocusStrongIcon from "@mui/icons-material/CenterFocusStrong";

import {
  apiAutofocusControllerFindSample,
  apiAutofocusControllerGetAutofocusStatus,
  apiAutofocusControllerGetFindSampleDefaults,
  apiAutofocusControllerStopAutofocus,
} from "../backendapi/apiAutofocusControllerFindSample";
import apiPositionerControllerMovePositioner from "../backendapi/apiPositionerControllerMovePositioner";
import { useT } from "../i18n";

const ACTIVE = ["sweep", "refine"];
const fmt = (v) => (Number.isFinite(v) ? (Math.abs(v) < 0.05 ? 0 : v).toFixed(1) : "–");

/** Number of coarse steps from zMin up to zMax (the backend's positions()). */
export function stepCount(zMin, zMax, step) {
  if (!(step > 0) || !(zMax >= zMin)) return 0;
  return Math.floor((zMax - zMin) / step + 1e-6) + 1;
}

/**
 * The coarse curve as an SVG polyline in a width x height box (Z left to
 * right, sharpness bottom to top), with the x of each Z for the markers.
 */
export function sparkline(curve, zMin, zMax, width, height) {
  const pts = (curve || []).filter((p) => p.phase === "sweep" && Number.isFinite(p.score));
  const span = zMax - zMin || 1;
  const top = Math.max(...pts.map((p) => p.score), 1e-9);
  const x = (z) => ((z - zMin) / span) * width;
  const points = pts
    .map((p) => `${x(p.z).toFixed(1)},${(height - (p.score / top) * (height - 2) - 1).toFixed(1)}`)
    .join(" ");
  return { points, x };
}

/**
 * "Find sample": a coarse, bounded Z sweep for a slide whose focus is
 * unknown (AutofocusController.findSample). The dialog shows the window
 * before anything moves; Z goes up from "From Z" and never above "To Z"
 * (+Z moves the objective towards the slide on the FRAME). `light`
 * ({illumination, intensity}) is switched on for the sweep only.
 */
const FindSampleButton = ({ light = null, disabled = false, size = "small", variant = "outlined" }) => {
  const t = useT();
  const theme = useTheme();
  const [open, setOpen] = useState(false);
  const [plan, setPlan] = useState(null);
  const [form, setForm] = useState({ zMin: "", zMax: "", step: "" });
  const [run, setRun] = useState(null);
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(false);
  const active = Boolean(run?.running) && ACTIVE.includes(run?.phase);

  const handleOpen = () => {
    setOpen(true);
    setError("");
    setRun(null);
    apiAutofocusControllerGetFindSampleDefaults()
      .then((p) => {
        setPlan(p);
        setForm({ zMin: p.zMin.toFixed(1), zMax: p.zMax.toFixed(1), step: String(p.step) });
      })
      .catch(() => setError(t("Could not read the objective and Z window")));
    apiAutofocusControllerGetAutofocusStatus()
      .then((s) => s?.findSample?.running && setRun(s.findSample))
      .catch(() => {});
  };

  // Follow the sweep while it runs.
  useEffect(() => {
    if (!open || !active) return undefined;
    const id = setInterval(() => {
      apiAutofocusControllerGetAutofocusStatus()
        .then((s) => s?.findSample && setRun(s.findSample))
        .catch(() => {});
    }, 500);
    return () => clearInterval(id);
  }, [open, active]);

  const zMin = parseFloat(form.zMin);
  const zMax = parseFloat(form.zMax);
  const step = parseFloat(form.step);
  const n = stepCount(zMin, zMax, step);
  const valid = n >= 3;
  // The fields show 0.1 µm; anything within that is the default window.
  const aboveDefault = plan && zMax > plan.zMax + 0.1;

  const handleStart = () => {
    setStarting(true);
    setError("");
    apiAutofocusControllerFindSample({
      zMin,
      zMax,
      step,
      ...(light?.illumination ? light : {}),
    })
      .then((res) => {
        if (res?.status === "started") {
          setRun({ running: true, phase: "sweep", plan: res.plan, curve: [], peaks: [] });
        } else {
          setError(res?.message || t("Find sample did not start"));
        }
      })
      .catch(() => setError(t("Find sample did not start")))
      .finally(() => setStarting(false));
  };

  const handleStop = () => apiAutofocusControllerStopAutofocus().catch(() => {});

  const goTo = (z) =>
    apiPositionerControllerMovePositioner({ axis: "Z", dist: z, isAbsolute: true, isBlocking: false }).catch(
      () => setError(t("Could not move Z to {z} µm", { z: fmt(z) })),
    );

  const runPlan = run?.plan || plan;
  const sweepDone = (run?.curve || []).filter((p) => p.phase === "sweep").length;
  const W = 520;
  const H = 72;
  const line = runPlan ? sparkline(run?.curve, runPlan.zMin, runPlan.zMax, W, H) : null;

  return (
    <>
      <Button
        size={size}
        variant={variant}
        startIcon={<CenterFocusStrongIcon />}
        onClick={handleOpen}
        disabled={disabled}
        title={t("Coarse Z sweep that finds the focus of a slide whose focus is unknown")}
      >
        {t("Find sample")}
      </Button>
      <Dialog open={open} onClose={() => !active && setOpen(false)} maxWidth="sm" fullWidth>
        <DialogTitle>{t("Find sample")}</DialogTitle>
        <DialogContent>
          <Typography variant="body2" sx={{ mb: 1.5 }}>
            {t("Z sweeps upwards through the window in coarse steps and stops at the sharpest plane. +Z moves the objective towards the slide; Z never goes above \"To Z\".")}
          </Typography>
          {plan && (
            <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
              {plan.objective || t("Objective")}
              {plan.na ? ` (NA ${plan.na})` : ""}
              {plan.focusZ ? t(", stored focus {focusZ} µm", { focusZ: fmt(plan.focusZ) }) : t(", no stored focus")}
              {t(", Z now {z} µm", { z: fmt(plan.currentZ) })}
            </Typography>
          )}
          <Box sx={{ display: "flex", gap: 1.5, mb: 1 }}>
            {[
              ["zMin", "From Z (µm)"],
              ["zMax", "To Z (µm)"],
              ["step", "Step (µm)"],
            ].map(([key, label]) => (
              <TextField
                key={key}
                label={t(label)}
                size="small"
                type="number"
                value={form[key]}
                disabled={active}
                onChange={(e) => setForm((f) => ({ ...f, [key]: e.target.value }))}
                sx={{ flex: 1 }}
              />
            ))}
          </Box>
          <Typography variant="caption" color={valid ? "text.secondary" : "error"} component="div">
            {valid ? t("{n} steps, then a fine pass at the sharpest planes", { n }) : t("Too few steps: widen the window")}
            {light?.illumination ? ` · ${t("{light} on during the sweep", { light: light.illumination })}` : ""}
          </Typography>
          {aboveDefault && (
            <Alert severity="warning" sx={{ mt: 1 }}>
              {t("To Z is {zMax} µm above the default window. Make sure the objective cannot touch the slide there.", { zMax: fmt(zMax - plan.zMax) })}
            </Alert>
          )}

          {run && line && (
            <Box sx={{ mt: 2 }}>
              <svg viewBox={`0 0 ${W} ${H}`} width="100%" height={H} preserveAspectRatio="none" role="img"
                aria-label={t("Sharpness over Z")}>
                <rect x="0" y="0" width={W} height={H} fill="none" stroke={theme.palette.divider} />
                {(run.peaks || []).map((p) => (
                  <line key={p.z} x1={line.x(p.z)} x2={line.x(p.z)} y1="0" y2={H}
                    stroke={theme.palette.success.main} strokeDasharray="3 3" />
                ))}
                {Number.isFinite(run.z) && (
                  <line x1={line.x(run.z)} x2={line.x(run.z)} y1="0" y2={H} stroke={theme.palette.error.main} />
                )}
                <polyline points={line.points} fill="none" stroke={theme.palette.primary.main} strokeWidth="1.5" />
              </svg>
              <Box sx={{ display: "flex", justifyContent: "space-between" }}>
                <Typography variant="caption" color="text.secondary">{fmt(runPlan.zMin)} µm</Typography>
                <Typography variant="caption" color="text.secondary">{fmt(runPlan.zMax)} µm</Typography>
              </Box>
              {active && (
                <>
                  <LinearProgress
                    variant={run.phase === "sweep" ? "determinate" : "indeterminate"}
                    value={runPlan.nSteps ? (100 * sweepDone) / runPlan.nSteps : 0}
                    sx={{ mt: 1 }}
                  />
                  <Typography variant="caption" color="text.secondary">
                    {run.phase === "sweep"
                      ? t("Z {z} µm · step {sweepDone} of {nSteps}", { z: fmt(run.z), sweepDone, nSteps: runPlan.nSteps })
                      : t("Fine pass at Z {z} µm", { z: fmt(run.z) })}
                  </Typography>
                </>
              )}
            </Box>
          )}

          {run && !active && run.message && (
            <Alert severity={run.phase === "done" ? "success" : run.phase === "stopped" ? "info" : "error"} sx={{ mt: 2 }}>
              {run.message}
            </Alert>
          )}
          {run?.phase === "done" && (run.peaks || []).length > 1 && (
            <Box sx={{ mt: 1, display: "flex", flexWrap: "wrap", gap: 1, alignItems: "center" }}>
              <Typography variant="caption" color="text.secondary">{t("Go to another plane:")}</Typography>
              {run.peaks
                .filter((p) => Math.abs(p.z - run.bestZ) > 1e-6)
                .map((p) => (
                  <Button key={p.z} size="small" variant="text" onClick={() => goTo(p.z)}>
                    Z {fmt(p.z)}
                  </Button>
                ))}
              <Button size="small" variant="text" onClick={() => goTo(run.bestZ)}>
                {t("Back to {bestZ}", { bestZ: fmt(run.bestZ) })}
              </Button>
            </Box>
          )}
          {error && (
            <Alert severity="error" sx={{ mt: 2 }}>
              {error}
            </Alert>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setOpen(false)} disabled={active}>
            {t("Close")}
          </Button>
          {active ? (
            <Button color="error" variant="contained" onClick={handleStop}>
              {t("Stop")}
            </Button>
          ) : (
            <Button variant="contained" onClick={handleStart} disabled={!valid || starting || !plan}>
              {run ? t("Sweep again") : t("Find sample")}
            </Button>
          )}
        </DialogActions>
      </Dialog>
    </>
  );
};

export default FindSampleButton;

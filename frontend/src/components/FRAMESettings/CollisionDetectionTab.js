import React, { useState, useEffect, useCallback, useRef } from "react";
import {
  Box,
  Button,
  Typography,
  Grid,
  Paper,
  Alert,
  AlertTitle,
  Chip,
  TextField,
  Switch,
  FormControlLabel,
  ToggleButton,
  ToggleButtonGroup,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogContentText,
  DialogActions,
  Tooltip,
  CircularProgress,
} from "@mui/material";
import WarningAmberIcon from "@mui/icons-material/WarningAmber";
import CheckCircleIcon from "@mui/icons-material/CheckCircle";
import { useSelector } from "react-redux";
import { getUc2State } from "../../state/slices/UC2Slice";

import apiUC2ConfigControllerGetGpioStatus from "../../backendapi/apiUC2ConfigControllerGetGpioStatus";
import apiUC2ConfigControllerSetCollisionThreshold from "../../backendapi/apiUC2ConfigControllerSetCollisionThreshold";
import apiUC2ConfigControllerSetCollisionSensitivity from "../../backendapi/apiUC2ConfigControllerSetCollisionSensitivity";
import apiUC2ConfigControllerSetCollisionMode from "../../backendapi/apiUC2ConfigControllerSetCollisionMode";
import apiUC2ConfigControllerCalibrateCollisionReference from "../../backendapi/apiUC2ConfigControllerCalibrateCollisionReference";
import apiUC2ConfigControllerArmCollisionProtection from "../../backendapi/apiUC2ConfigControllerArmCollisionProtection";
import apiUC2ConfigControllerResetCollisionAlarm from "../../backendapi/apiUC2ConfigControllerResetCollisionAlarm";
import apiUC2ConfigControllerConfirmSafeHoming from "../../backendapi/apiUC2ConfigControllerConfirmSafeHoming";
import CollisionProbePanel from "./CollisionProbePanel";
import CollisionTracePlot, { limits } from "./CollisionTracePlot";
import { InfoTitle } from "../InfoHint";
import { useT } from "../../i18n";

/**
 * CollisionDetectionTab — microscope collision sensor (GPIO CAN slave)
 *
 * Two detection modes on the slave:
 *  - AUTO (default, recommended): adaptive baseline + robust-sigma z-score,
 *    capped at the threshold — tracks a slowly drifting background and trips
 *    on a deflection larger than min(6σ, threshold). No calibration needed;
 *    the contact probe below measures a threshold.
 *  - MANUAL: fixed reference +/- threshold, needs calibrating to the idle level.
 *
 * Collision events are pushed async over CAN and reach the frontend via the
 * sigCollisionStatusUpdate socket signal. A crash cuts bus power and (if armed)
 * stops all motors; recovery requires reset (restores power) + a safe frame
 * homing, tracked by requiresHoming.
 */
const MODE_AUTO = 0;
const MODE_MANUAL = 1;

const CollisionDetectionTab = () => {
  const t = useT();
  const uc2State = useSelector(getUc2State);
  const collisionLatched = uc2State?.collisionLatched ?? false;
  const collisionTrip = uc2State?.collisionTrip ?? false;
  const collisionArmedLive = uc2State?.collisionArmed ?? false;
  const collisionRequiresHoming = uc2State?.collisionRequiresHoming ?? false;
  const collisionEvent = uc2State?.collisionEvent ?? null;

  const [status, setStatus] = useState(null);
  const [pollError, setPollError] = useState(null);
  const [pollingPaused, setPollingPaused] = useState(false);

  const [thresholdInput, setThresholdInput] = useState("");
  const [sensitivityInput, setSensitivityInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState(null);

  const [crashDialogOpen, setCrashDialogOpen] = useState(false);
  const lastLatchedRef = useRef(false);

  useEffect(() => {
    if (collisionLatched && !lastLatchedRef.current) setCrashDialogOpen(true);
    lastLatchedRef.current = collisionLatched;
  }, [collisionLatched]);

  const mode = status?.mode ?? MODE_AUTO;
  const isAuto = mode === MODE_AUTO;

  // ── Poll ─────────────────────────────────────────────────────────────
  const applyStatus = useCallback((s) => {
    if (s && typeof s === "object" && !s.message) {
      setStatus(s);
      setPollError(null);
      setThresholdInput((p) => (p === "" ? String(s.threshold ?? "") : p));
      setSensitivityInput((p) => (p === "" ? String(s.sensitivity ?? "") : p));
    } else if (s && s.message) {
      setPollError(s.message);
    }
  }, []);

  // One read after an action; the live graph below keeps the status current
  // (it reads the sensor at 5 Hz while this tab is open, a second poll here
  // would double the CAN traffic).
  const pollStatus = useCallback(async () => {
    try {
      applyStatus(await apiUC2ConfigControllerGetGpioStatus());
    } catch (error) {
      setPollError(String(error));
    }
  }, [applyStatus]);

  // ── Actions ──────────────────────────────────────────────────────────
  const withBusy = async (fn, successMsg) => {
    setBusy(true);
    setFeedback(null);
    try {
      await fn();
      setFeedback({ severity: "success", text: successMsg });
      await pollStatus();
    } catch (error) {
      setFeedback({ severity: "error", text: String(error) });
    } finally {
      setBusy(false);
    }
  };

  const handleModeChange = (_e, newMode) => {
    if (newMode === null) return;
    withBusy(
      () => apiUC2ConfigControllerSetCollisionMode(newMode === MODE_MANUAL ? "manual" : "auto"),
      newMode === MODE_MANUAL
        ? t("Switched to MANUAL (fixed reference + threshold)")
        : t("Switched to AUTO (adaptive, parameter-free)"),
    );
  };

  const handleCalibrate = () =>
    withBusy(
      () => apiUC2ConfigControllerCalibrateCollisionReference(),
      t("Reference calibrated to current mean"),
    );

  const handleApplyThreshold = () =>
    withBusy(
      () => apiUC2ConfigControllerSetCollisionThreshold(parseInt(thresholdInput, 10)),
      t("Threshold set to {n} counts", { n: thresholdInput }),
    );

  const handleApplySensitivity = () =>
    withBusy(
      () => apiUC2ConfigControllerSetCollisionSensitivity(parseInt(sensitivityInput, 10)),
      t("Sensitivity set to {n} samples", { n: sensitivityInput }),
    );

  const handleArmToggle = (event) => {
    const arm = event.target.checked;
    return withBusy(
      async () => {
        const res = await apiUC2ConfigControllerArmCollisionProtection(arm);
        // Refused while the sensor already reports a collision (no new edge would come)
        if (arm && res?.armRefused) throw new Error(t("Not armed: {reason}", { reason: res.armRefused }));
      },
      arm
        ? t("Auto-stop ARMED — a collision cuts bus power and stops all motors")
        : t("Auto-stop disarmed"),
    );
  };

  const handleResetAlarm = () =>
    withBusy(async () => {
      await apiUC2ConfigControllerResetCollisionAlarm();
      setCrashDialogOpen(false);
    }, t("Collision alarm reset — bus power restored. Run safe frame homing next."));

  const handleConfirmHoming = () =>
    withBusy(
      () => apiUC2ConfigControllerConfirmSafeHoming(),
      t("Safe homing confirmed — collision recovery complete"),
    );

  // ── Derived display ──────────────────────────────────────────────────
  const mean = status?.mean;
  const baseline = status?.baseline ?? status?.mean;
  const sigma = status?.sigma;
  const deviation = status?.deviation;
  const reference = status?.reference;
  const threshold = status?.threshold;
  const tripped = collisionTrip || !!status?.trip;
  // AUTO trip band ≈ max(K·sigma, floor); K=10, floor=40 in firmware.
  // the firmware's AUTO band: min(max(6σ, 30), threshold); threshold 0 = no cap
  const autoBand = sigma !== undefined ? limits({ mode: 0, sigma, threshold }).trip : undefined;

  return (
    <Box>
      <InfoTitle
        info={
          <>
            {t("Resistive collision sensor on the CAN GPIO node. In Automatic mode the detector tracks the (slowly drifting) idle level itself and trips on a fast deflection — no calibration required.")}
          </>
        }
      >
        {t("Collision Detection")}
      </InfoTitle>

      {/* ── Post-crash recovery ────────────────────────────────────── */}
      {collisionRequiresHoming && (
        <Alert
          severity="warning"
          sx={{ mb: 2 }}
          action={
            <Button color="inherit" size="small" onClick={handleConfirmHoming} disabled={busy}>
              {t("HOMING DONE")}
            </Button>
          }
        >
          <AlertTitle>{t("Safe homing required")}</AlertTitle>
          {t("A collision invalidated the stage position. Run “Frame Homing & Transport”, then confirm here to complete recovery.")}
        </Alert>
      )}

      {/* ── Status banner ─────────────────────────────────────────── */}
      {collisionLatched ? (
        <Alert
          severity="error"
          icon={<WarningAmberIcon />}
          sx={{ mb: 2 }}
          action={
            <Button color="inherit" size="small" onClick={handleResetAlarm} disabled={busy}>
              {t("RESET ALARM")}
            </Button>
          }
        >
          {collisionEvent?.filtered !== undefined
            ? t("Collision detected (sensor value {value}).", { value: collisionEvent.filtered })
            : t("Collision detected.")}{" "}
          {collisionArmedLive ? t("Bus power cut, motors stopped.") : t("Auto-stop was NOT armed.")}{" "}
          {t("Inspect the stage, clear the obstruction, then reset (restores power).")}
        </Alert>
      ) : (
        <Alert
          severity={tripped ? "warning" : "success"}
          icon={tripped ? <WarningAmberIcon /> : <CheckCircleIcon />}
          sx={{ mb: 2 }}
        >
          {tripped ? t("Sensor currently out of band") : t("No collision — sensor within idle band")}
        </Alert>
      )}

      {/* ── Mode selector ─────────────────────────────────────────── */}
      <Box sx={{ mb: 2 }}>
        <ToggleButtonGroup
          value={mode}
          exclusive
          onChange={handleModeChange}
          size="small"
          disabled={busy}
        >
          <ToggleButton value={MODE_AUTO}>{t("Automatic (recommended)")}</ToggleButton>
          <ToggleButton value={MODE_MANUAL}>{t("Manual")}</ToggleButton>
        </ToggleButtonGroup>
      </Box>

      <Paper sx={{ p: 2, mb: 2 }}>
        <CollisionTracePlot paused={pollingPaused} onStatus={applyStatus} />
      </Paper>

      <Grid container spacing={2}>
        {/* ── Live values ───────────────────────────────────────────── */}
        <Grid item xs={12} md={6}>
          <Paper sx={{ p: 2 }}>
            <Typography variant="subtitle1" gutterBottom>
              {t("Live sensor values")}
            </Typography>
            {pollError && (
              <Alert severity="warning" sx={{ mb: 1 }}>
                {t("Poll failed: {pollError}", { pollError })}
              </Alert>
            )}
            {!status && !pollError && <CircularProgress size={24} />}
            {status && (
              <Grid container spacing={1}>
                <Grid item xs={6}>
                  <Typography variant="body2">
                    {t("Filtered:")} <b>{status.filtered}</b>
                  </Typography>
                </Grid>
                <Grid item xs={6}>
                  <Tooltip title={isAuto ? t("Adaptive baseline (tracks slow drift)") : t("Rolling mean — calibration source")}>
                    <Typography variant="body2">
                      {isAuto ? t("Baseline") : t("Mean")}: <b>{isAuto ? baseline : mean}</b>
                    </Typography>
                  </Tooltip>
                </Grid>
                <Grid item xs={6}>
                  <Typography variant="body2">
                    {t("Deviation:")}{" "}
                    <Chip
                      size="small"
                      label={
                        deviation !== undefined
                          ? `${deviation} / ${isAuto ? (autoBand ?? "?") : threshold}`
                          : "-"
                      }
                      color={
                        deviation !== undefined
                          ? deviation > (isAuto ? (autoBand ?? Infinity) : threshold)
                            ? "error"
                            : "success"
                          : "default"
                      }
                    />
                  </Typography>
                </Grid>
                <Grid item xs={6}>
                  {isAuto ? (
                    <Tooltip title={t("Robust noise scale (sigma). Trip band = max(10·sigma, 40).")}>
                      <Typography variant="body2">
                        {t("Noise σ:")} <b>{sigma}</b>
                      </Typography>
                    </Tooltip>
                  ) : (
                    <Typography variant="body2">
                      {t("Reference:")} <b>{reference}</b>
                    </Typography>
                  )}
                </Grid>
                <Grid item xs={6}>
                  <Typography variant="body2">
                    {t("E-stop:")} <b>{status.estop ? t("PRESSED") : t("released")}</b>
                  </Typography>
                </Grid>
                <Grid item xs={6}>
                  <FormControlLabel
                    control={
                      <Switch
                        size="small"
                        checked={pollingPaused}
                        onChange={(e) => setPollingPaused(e.target.checked)}
                      />
                    }
                    label={t("Pause polling")}
                  />
                </Grid>
              </Grid>
            )}
            {!isAuto && (
              <Button
                variant="contained"
                sx={{ mt: 2 }}
                onClick={handleCalibrate}
                disabled={busy || collisionLatched}
                fullWidth
              >
                {t("Calibrate — use current mean ({mean}) as reference", { mean: mean ?? "…" })}
              </Button>
            )}
            {isAuto && (
              <Typography variant="caption" color="text.secondary" sx={{ mt: 2, display: "block" }}>
                {t("Automatic mode needs no calibration — the baseline and noise scale adapt continuously; the threshold caps the trip band.")}
              </Typography>
            )}
          </Paper>
        </Grid>

        {/* ── Settings ──────────────────────────────────────────────── */}
        <Grid item xs={12} md={6}>
          <Paper sx={{ p: 2 }}>
            <Typography variant="subtitle1" gutterBottom>
              {isAuto ? t("Protection") : t("Detection settings")}
            </Typography>

            <Grid container spacing={1} alignItems="center" sx={{ mb: 1 }}>
              <Grid item xs={8}>
                <TextField
                  label={t("Threshold (ADC counts)")}
                  type="number"
                  size="small"
                  fullWidth
                  value={thresholdInput}
                  onChange={(e) => setThresholdInput(e.target.value)}
                  helperText={isAuto
                    ? t("The trip band stays between half of this and this (6σ in between). Raise it if moving the turret trips")
                    : t("Allowed deviation from the reference")}
                />
              </Grid>
              <Grid item xs={4}>
                <Button variant="outlined" onClick={handleApplyThreshold} disabled={busy || thresholdInput === ""} fullWidth>
                  {t("Apply")}
                </Button>
              </Grid>
            </Grid>
            <Grid container spacing={1} alignItems="center" sx={{ mb: 1 }}>
              <Grid item xs={8}>
                <TextField
                  label={t("Sensitivity (samples)")}
                  type="number"
                  size="small"
                  fullWidth
                  value={sensitivityInput}
                  onChange={(e) => setSensitivityInput(e.target.value)}
                  helperText={t("Consecutive readings (50/s) beyond the band to trip: a brief jolt, e.g. the turret starting, does not count")}
                />
              </Grid>
              <Grid item xs={4}>
                <Button variant="outlined" onClick={handleApplySensitivity} disabled={busy || sensitivityInput === ""} fullWidth>
                  {t("Apply")}
                </Button>
              </Grid>
            </Grid>

            <FormControlLabel
              control={
                <Switch
                  checked={collisionArmedLive}
                  onChange={handleArmToggle}
                  color="error"
                  disabled={busy}
                />
              }
              label={t("Arm auto-stop: a collision cuts bus power and stops ALL motors")}
            />
            <Typography variant="caption" color="text.secondary" sx={{ display: "block" }}>
              {status?.autostop === undefined
                ? t("The CAN master's own stop: not in this firmware (ImSwitch stops alone).")
                : status.autostop
                  ? t("The CAN master stops on its own too, without waiting for ImSwitch.")
                  : t("The CAN master's own stop is off (it follows this switch).")}
            </Typography>

            {feedback && (
              <Alert severity={feedback.severity} sx={{ mt: 1 }}>
                {feedback.text}
              </Alert>
            )}
          </Paper>
        </Grid>
      </Grid>

      <Box sx={{ mt: 2 }}>
        <CollisionProbePanel armed={collisionArmedLive} />
      </Box>

      {/* ── Crash popup ─────────────────────────────────────────────── */}
      <Dialog open={crashDialogOpen} onClose={() => setCrashDialogOpen(false)}>
        <DialogTitle sx={{ display: "flex", alignItems: "center", gap: 1 }}>
          <WarningAmberIcon color="error" />{" "}{t("Crash detected")}
        </DialogTitle>
        <DialogContent>
          <DialogContentText>
            {collisionEvent?.filtered !== undefined
              ? t("The collision sensor detected a crash (sensor value {value}).", { value: collisionEvent.filtered })
              : t("The collision sensor detected a crash.")}{" "}
            {collisionArmedLive
              ? t("Bus power was cut and all motors stopped.")
              : t("Auto-stop was not armed — check the stage immediately.")}
            <br />
            <br />
            {t("Recovery: inspect the microscope and remove the obstruction, then reset the alarm (this restores bus power). Afterwards run a safe “Frame Homing & Transport” — motor positions are no longer trustworthy after a crash.")}
          </DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setCrashDialogOpen(false)}>{t("Close")}</Button>
          <Button variant="contained" color="error" onClick={handleResetAlarm} disabled={busy}>
            {t("Situation cleared — reset & restore power")}
          </Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
};

export default CollisionDetectionTab;

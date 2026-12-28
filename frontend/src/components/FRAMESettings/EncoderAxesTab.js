// Encoder axes (experimental): motor axes whose CAN motor slave reads an
// encoder (e.g. the linear encoder on a FRAME's X). Per axis: the mode the
// slave runs it in, its live feedback, reset, calibration and the latest fault
// events. Backend: UC2ConfigController encoder endpoints (uc2config/encoder_api.py).
import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Alert,
  Box,
  Button,
  Chip,
  Dialog,
  DialogActions,
  DialogContent,
  DialogContentText,
  DialogTitle,
  MenuItem,
  Paper,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  TextField,
  Typography,
} from "@mui/material";

import apiStatus from "../../backendapi/apiUC2ConfigControllerGetAxisEncoderStatus";
import apiSetMode from "../../backendapi/apiUC2ConfigControllerSetAxisEncoderMode";
import apiReset from "../../backendapi/apiUC2ConfigControllerResetAxisEncoder";
import apiCalibrate from "../../backendapi/apiUC2ConfigControllerCalibrateAxisEncoder";
import apiEvents from "../../backendapi/apiUC2ConfigControllerGetAxisEncoderEvents";
import useStageAxes from "../../hooks/useStageAxes";
import InfoHint from "../InfoHint";
import { useT } from "../../i18n";

// Each axis read is ~11 SDO transfers over CAN: poll slowly, and only the
// axes that answered (Refresh all asks every axis again).
const POLL_MS = 5000;
const MODES = [
  { value: 0, name: "OPEN_LOOP", text: "Steps are the position, as without an encoder." },
  { value: 1, name: "MONITOR", text: "Moves open loop, compares with the encoder and reports a deviation. Never corrects." },
  { value: 2, name: "CORRECT", text: "Moves open loop, checks the end position and corrects within bounds; adopts the encoder." },
  { value: 3, name: "SERVO", text: "A control loop drives the axis to the target in encoder counts." },
];
const POLICIES = ["TRUST_ENCODER", "TRUST_STEPS", "FORCE_REHOME"];

export default function EncoderAxesTab() {
  const t = useT();
  const { axes: stageAxes } = useStageAxes();
  const [status, setStatus] = useState({});
  const [events, setEvents] = useState([]);
  const [message, setMessage] = useState(null);
  const [policy, setPolicy] = useState("TRUST_ENCODER");
  const [confirm, setConfirm] = useState(null); // {kind: "mode"|"calibrate", axis, mode}
  const [busy, setBusy] = useState(false);
  const silent = useRef(new Set()); // axes that did not answer: left out of the polling

  const poll = useCallback(async (all = false) => {
    if (all) silent.current.clear();
    const axes = stageAxes.filter((a) => !silent.current.has(a));
    const next = {};
    await Promise.all(axes.map(async (axis) => {
      try {
        next[axis] = await apiStatus(axis);
      } catch (e) {
        next[axis] = { status: "error", message: e?.message || String(e) };
      }
      if (next[axis]?.status === "error") silent.current.add(axis);
    }));
    setStatus((prev) => ({ ...prev, ...next }));
    try {
      setEvents((await apiEvents()) || []);
    } catch (e) {
      /* events are optional */
    }
  }, [stageAxes]);

  useEffect(() => {
    poll(true);
    const t = setInterval(() => poll(false), POLL_MS);
    return () => clearInterval(t);
  }, [poll]);

  const run = async (fn, ok) => {
    setBusy(true);
    setMessage(null);
    try {
      const r = await fn();
      if (r?.status === "error") throw new Error(r.message || "refused");
      setMessage({ severity: "success", text: ok(r) });
      poll();
    } catch (e) {
      setMessage({ severity: "error", text: e?.message || String(e) });
    } finally {
      setBusy(false);
    }
  };

  const changeMode = (axis, mode) => {
    if (mode >= 2) {
      setConfirm({ kind: "mode", axis, mode });  // CORRECT / SERVO move on their own
      return;
    }
    run(() => apiSetMode(axis, mode), () => `${axis}: ${MODES[mode].name}`);
  };

  const confirmed = () => {
    const c = confirm;
    setConfirm(null);
    if (c.kind === "mode") {
      run(() => apiSetMode(c.axis, c.mode), () => `${c.axis}: ${MODES[c.mode].name}`);
    } else {
      run(() => apiCalibrate(c.axis), (r) =>
        t("{axis} calibrated: {counts} counts/step, backlash {steps} steps", { axis: c.axis, counts: r?.countsPerStep != null ? r.countsPerStep.toFixed(4) : "?", steps: r?.backlashSteps ?? "?" }));
    }
  };

  return (
    <Box>
      <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1 }}>
        <Typography variant="h6">{t("Encoder axes")}</Typography>
        <InfoHint>
          {t("For motor axes whose driver reads an encoder (CAN nodes A=10, X=11, Y=12, Z=13 unless the setup says otherwise). Axes without an encoder stay open loop. Homing pauses the feedback in every mode and starts the encoder again at the new zero (firmware from 2026-11-30).")}
        </InfoHint>
        <Chip size="small" label={t("experimental")} color="warning" variant="outlined" />
      </Box>
      <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
        {t("Calibrate an axis before setting CORRECT or SERVO.")}
      </Typography>

      <Paper sx={{ mb: 2, overflowX: "auto" }}>
        <Table size="small">
          <TableHead>
            <TableRow>
              <TableCell>{t("Axis")}</TableCell>
              <TableCell>{t("Mode")}</TableCell>
              <TableCell align="right">{t("Error (steps)")}</TableCell>
              <TableCell>{t("Health / fault")}</TableCell>
              <TableCell>{t("Calibrated")}</TableCell>
              <TableCell />
            </TableRow>
          </TableHead>
          <TableBody>
            {stageAxes.map((axis) => {
              const s = status[axis] || {};
              const error = s.status === "error";
              return (
                <TableRow key={axis}>
                  <TableCell>{axis}{s.node != null ? ` (${t("node {n}", { n: s.node })})` : ""}</TableCell>
                  <TableCell sx={{ minWidth: 160 }}>
                    <TextField select size="small" fullWidth value={error ? "" : (s.mode ?? 0)}
                      disabled={busy || error}
                      onChange={(e) => changeMode(axis, Number(e.target.value))}>
                      {MODES.map((m) => (
                        <MenuItem key={m.value} value={m.value}>{`${m.value} ${m.name}`}</MenuItem>
                      ))}
                    </TextField>
                  </TableCell>
                  <TableCell align="right" sx={{ fontVariantNumeric: "tabular-nums" }}>
                    {error ? "—" : s.positionErrorSteps}
                  </TableCell>
                  <TableCell>
                    {error ? (
                      <Typography variant="caption" color="text.secondary">{s.message}</Typography>
                    ) : (
                      `${s.health_name || "?"}${s.fault_name && s.fault_name !== "NONE" ? ` / ${s.fault_name}` : ""}`
                    )}
                  </TableCell>
                  <TableCell>
                    {error ? "—" : s.calibration?.calibrated
                      ? t("{countsPerStep} counts/step", { countsPerStep: (s.calibration.countsPerStep || 0).toFixed(4) })
                      : t("no")}
                  </TableCell>
                  <TableCell sx={{ whiteSpace: "nowrap" }}>
                    <Button size="small" disabled={busy || error}
                      onClick={() => run(() => apiReset(axis, policy), () => t("{axis} reset ({policy})", { axis, policy }))}>
                      {t("Reset")}
                    </Button>
                    <Button size="small" disabled={busy || error}
                      onClick={() => setConfirm({ kind: "calibrate", axis })}>
                      {t("Calibrate")}
                    </Button>
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </Paper>

      <Box sx={{ display: "flex", gap: 2, alignItems: "flex-start", flexWrap: "wrap", mb: 2 }}>
        <Button variant="outlined" onClick={() => poll(true)} disabled={busy}>{t("Refresh all")}</Button>
        <TextField select size="small" label={t("Reset trusts")} value={policy} sx={{ minWidth: 200 }}
          onChange={(e) => setPolicy(e.target.value)}>
          {POLICIES.map((p) => <MenuItem key={p} value={p}>{p}</MenuItem>)}
        </TextField>
        <Box sx={{ flex: 1, minWidth: 260 }}>
          {MODES.map((m) => (
            <Typography key={m.value} variant="caption" display="block" color="text.secondary">
              <b>{m.value} {m.name}</b>: {t(m.text)}
            </Typography>
          ))}
        </Box>
      </Box>

      {message && <Alert severity={message.severity} sx={{ mb: 2 }}>{message.text}</Alert>}

      <Typography variant="subtitle1" gutterBottom>{t("Latest faults")}</Typography>
      {events.length === 0 ? (
        <Typography variant="body2" color="text.secondary">{t("None since ImSwitch started.")}</Typography>
      ) : (
        <Paper sx={{ overflowX: "auto" }}>
          <Table size="small">
            <TableHead>
              <TableRow>
                <TableCell>{t("Time")}</TableCell>
                <TableCell>{t("Axis / node")}</TableCell>
                <TableCell>{t("Fault")}</TableCell>
                <TableCell align="right">{t("Error (steps)")}</TableCell>
                <TableCell align="right">{t("Move (qid)")}</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {[...events].reverse().slice(0, 20).map((e, i) => (
                <TableRow key={`${e.time}-${i}`}>
                  <TableCell>{e.time ? new Date(e.time * 1000).toLocaleTimeString() : "—"}</TableCell>
                  <TableCell>{e.stepperid ?? e.axis}{e.node != null ? ` / ${e.node}` : ""}</TableCell>
                  <TableCell>{e.fault}</TableCell>
                  <TableCell align="right">{e.posErrSteps}</TableCell>
                  <TableCell align="right">{e.qid ?? "—"}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </Paper>
      )}

      <Dialog open={!!confirm} onClose={() => setConfirm(null)}>
        <DialogTitle>
          {confirm?.kind === "calibrate" ? t("Calibrate the {axis} encoder?", { axis: confirm?.axis }) : t("Set {axis} to {name}?", { axis: confirm?.axis, name: MODES[confirm?.mode ?? 0]?.name })}
        </DialogTitle>
        <DialogContent>
          <DialogContentText>
            {confirm?.kind === "calibrate"
              ? t("The axis moves back and forth (several mm) to measure counts per step and backlash. Make sure it is free to move.")
              : t("In this mode the board moves the axis on its own to correct it. Use it only with a calibrated encoder.")}
          </DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setConfirm(null)}>{t("Cancel")}</Button>
          <Button variant="contained" color="warning" onClick={confirmed}>
            {confirm?.kind === "calibrate" ? t("Calibrate") : t("Set mode")}
          </Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
}

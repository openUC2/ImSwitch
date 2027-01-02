// SiLA 2 settings (System page, "Lab automation"): switch the SiLA server on or off and edit
// the setup's sila2 block - name, address, UUID, discovery, TLS, UniteLabs cloud endpoint,
// hand-over position. "Save" writes the setup file (applies at the next ImSwitch start);
// "Save and restart" restarts the SiLA server with the new settings at once, which the
// backend refuses while a workcell holds the lock, a plate hand-over is open or a SiLA
// command runs. Below: what the server reports (addresses, state, readiness, lock).
import React, { useCallback, useEffect, useState } from "react";
import {
  Alert,
  Box,
  Button,
  FormControlLabel,
  Grid,
  Paper,
  Stack,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableRow,
  TextField,
  Typography,
} from "@mui/material";

import {
  apiSiLa2GetSettings,
  apiSiLa2GetStatus,
  apiSiLa2ReleaseLock,
  apiSiLa2SetSettings,
} from "../backendapi/apiSiLa2Controller";

const TEXT_FIELDS = [
  ["serverName", "Server name (shown in the workcell)"],
  ["serverDescription", "Description"],
  ["serverHost", "Bind address (0.0.0.0 = all interfaces)"],
  ["serverPort", "Port", "number"],
  ["serverUUID", "Server UUID (empty: derived from host name and port)"],
  ["cloudEndpoint", "UniteLabs cloud endpoint (host name; empty = local network only)"],
  ["cloudPort", "Cloud port", "number"],
  ["handoverPositionName", "Hand-over position name"],
];

const errorText = (e) => e?.response?.data?.detail || e?.message || String(e);

function StatusTable({ status, settings }) {
  if (!status) return null;
  const port = settings?.settings?.serverPort;
  const rows = [
    ["Server", status.running ? "running" : "not running"],
    ["Addresses", (settings?.addresses || []).map((a) => `${a}:${port}`).join(", ") || "-"],
    ["UUID", settings?.uuid || "-"],
  ];
  if (status.state) rows.push(["Instrument state", status.state]);
  if (status.handover) rows.push(["Plate hand-over", status.handover]);
  if (status.locked) {
    const left = status.lockRemainingS;
    rows.push(["Lock", `held by a workcell${left != null ? `, ${Math.round(left)} s left` : ""}`]);
  }
  if (status.focusGuard) {
    const g = status.focusGuard;
    const um = (z) => `${Math.round(z).toLocaleString()} µm`;
    rows.push(["Z limit", g.zLimit == null ? "none" : `${um(g.zLimit)} at the present place, set by the ${g.lens}. `
      + "Read only: clients see it as FocusCeiling, and only the Objective page can change it."]);
    if (g.retracted != null) rows.push(["Retracted lens", `${um(g.retracted)}. Clients see it as SafeFocusPosition.`]);
    rows.push(["Towards the sample", `${g.zTowardSample === "negative" ? "-Z" : "+Z"}${g.measured ? "" : " (not measured)"}`]);
  }
  (status.cloud || []).forEach((c) => rows.push([`Cloud ${c.name}`, `${c.target} - ${c.connected ? "connected" : "not connected"}`]));
  if (status.constraintRevision != null) rows.push(["Constraint revision", String(status.constraintRevision)]);
  return (
    <Table size="small">
      <TableBody>
        {rows.map(([k, v]) => (
          <TableRow key={k}>
            <TableCell sx={{ whiteSpace: "nowrap", width: 180 }}>{k}</TableCell>
            <TableCell>{v}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

export default function SiLA2Settings() {
  const [settings, setSettings] = useState(null);   // from getSiLA2Settings
  const [form, setForm] = useState({});              // edited values
  const [privateKey, setPrivateKey] = useState(null); // null = keep
  const [status, setStatus] = useState(null);
  const [message, setMessage] = useState(null);       // {severity, text}
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      const s = await apiSiLa2GetSettings();
      setSettings(s);
      setForm({ ...s.settings, enabled: s.enabled });
      setPrivateKey(null);
    } catch (e) {
      setMessage({ severity: "error", text: `SiLA settings not available: ${errorText(e)}` });
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    let stop = false;
    const poll = async () => {
      try {
        const st = await apiSiLa2GetStatus();
        if (!stop) setStatus(st);
      } catch (e) {
        if (!stop) setStatus(null);
      }
    };
    poll();
    const id = setInterval(poll, 3000);
    return () => {
      stop = true;
      clearInterval(id);
    };
  }, []);

  const save = async (restart) => {
    const body = { restart };
    Object.keys(form).forEach((k) => {
      const before = k === "enabled" ? settings.enabled : settings.settings[k];
      let v = form[k];
      if (k === "serverPort" || k === "cloudPort") v = Number(v);
      if (v !== before) body[k] = v ?? "";
    });
    if (privateKey !== null) body.privateKey = privateKey;
    setBusy(true);
    try {
      const r = await apiSiLa2SetSettings(body);
      setSettings(r);
      setForm({ ...r.settings, enabled: r.enabled });
      setPrivateKey(null);
      setMessage({ severity: restart && !r.restarted ? "warning" : "success", text: r.message });
    } catch (e) {
      setMessage({ severity: "error", text: errorText(e) });
    } finally {
      setBusy(false);
    }
  };

  const releaseLock = async () => {
    if (!window.confirm("Release the workcell's lock? Do this only when the workcell is gone; "
      + "its next call to the microscope then fails.")) return;
    try {
      const r = await apiSiLa2ReleaseLock();
      setMessage({ severity: r.released ? "success" : "info", text: r.released ? "Lock released." : "No lock held." });
    } catch (e) {
      setMessage({ severity: "error", text: errorText(e) });
    }
  };

  if (!settings) {
    return message ? <Alert severity={message.severity}>{message.text}</Alert> : null;
  }
  const set = (k) => (e) => setForm({ ...form, [k]: e.target.type === "checkbox" ? e.target.checked : e.target.value });

  return (
    <Box sx={{ p: 1, maxWidth: 1000 }}>
      <Typography variant="h6" gutterBottom>Lab automation (SiLA 2)</Typography>
      <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
        The microscope as a SiLA 2 device in a lab-automation workcell (e.g. UniteLabs). Clients
        find it by discovery or by address. While a workcell holds the lock or a plate hand-over
        is open, the user interface can read and stop but not move or switch light.
      </Typography>
      {!settings.cdkInstalled && (
        <Alert severity="warning" sx={{ mb: 2 }}>
          unitelabs-cdk is not installed in this ImSwitch: the settings can be saved, the server cannot run.
        </Alert>
      )}
      {settings.error && <Alert severity="error" sx={{ mb: 2 }}>{settings.error}</Alert>}
      {message && <Alert severity={message.severity} sx={{ mb: 2 }} onClose={() => setMessage(null)}>{message.text}</Alert>}

      <Paper variant="outlined" sx={{ p: 2, mb: 2 }}>
        <FormControlLabel control={<Switch checked={!!form.enabled} onChange={set("enabled")} />}
          label="SiLA 2 server on" />
        <Grid container spacing={2} sx={{ mt: 0 }}>
          {TEXT_FIELDS.map(([k, label, type]) => (
            <Grid item xs={12} sm={6} key={k}>
              <TextField size="small" fullWidth label={label} type={type || "text"} value={form[k] ?? ""}
                placeholder={k === "serverUUID" ? settings.uuid : undefined} onChange={set(k)} />
            </Grid>
          ))}
          <Grid item xs={12} sm={6}>
            <FormControlLabel control={<Switch checked={!!form.discovery} onChange={set("discovery")} />}
              label="Announce on the network (mDNS discovery)" />
          </Grid>
          <Grid item xs={12} sm={6}>
            <FormControlLabel control={<Switch checked={!!form.tls} onChange={set("tls")} />}
              label="TLS (encrypted)" />
          </Grid>
          {form.tls && (
            <>
              <Grid item xs={12} sm={6}>
                <TextField size="small" fullWidth label="Certificate chain (path or PEM)" value={form.certificateChain ?? ""}
                  onChange={set("certificateChain")} />
              </Grid>
              <Grid item xs={12} sm={6}>
                <TextField size="small" fullWidth type="password" label="Private key (path or PEM)"
                  placeholder={settings.privateKeySet ? "set - leave empty to keep" : ""}
                  value={privateKey ?? ""} onChange={(e) => setPrivateKey(e.target.value)} />
              </Grid>
            </>
          )}
        </Grid>
        <Stack direction="row" spacing={1} sx={{ mt: 2 }}>
          <Button variant="outlined" disabled={busy} onClick={() => save(false)}>Save (next start)</Button>
          <Button variant="contained" disabled={busy || !settings.cdkInstalled} onClick={() => save(true)}>
            Save and restart SiLA server
          </Button>
          <Button disabled={busy} onClick={load}>Discard changes</Button>
        </Stack>
      </Paper>

      <Paper variant="outlined" sx={{ p: 2 }}>
        <Stack direction="row" alignItems="center" sx={{ mb: 1 }}>
          <Typography variant="subtitle2" sx={{ flexGrow: 1 }}>Server status</Typography>
          {status?.locked && <Button size="small" color="error" onClick={releaseLock}>Release lock</Button>}
        </Stack>
        <StatusTable status={status} settings={settings} />
        {(status?.readiness || []).length > 0 && (
          <Box sx={{ mt: 1 }}>
            <Typography variant="subtitle2">Not ready for a workcell</Typography>
            {status.readiness.map((r) => (
              <Typography key={r.Code + r.Message} variant="body2" color="warning.main">{r.Code}: {r.Message}</Typography>
            ))}
          </Box>
        )}
      </Paper>
    </Box>
  );
}

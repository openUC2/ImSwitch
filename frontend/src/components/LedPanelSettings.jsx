// LED panel display of a FRAME (System page, "LED panel"; docs/LED_PANEL.md). The panel (64 x 32
// RGB LEDs on CAN node 32) shows the running experiment, Aufgaben job or SiLA command, else the
// advert. Here: what ImSwitch wants on it (a sketch, the panel draws and animates it itself),
// mode, brightness, a message for the people in front of it, and the advert's content.
// Brightness and advert are kept on the panel and in the setup file.
import React, { useCallback, useEffect, useState } from "react";
import {
  Alert,
  Box,
  Button,
  Checkbox,
  FormControlLabel,
  Grid,
  MenuItem,
  Paper,
  Slider,
  Stack,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from "@mui/material";

import {
  apiLedPanelClearMessage,
  apiLedPanelGetState,
  apiLedPanelGetStatus,
  apiLedPanelSetAdvert,
  apiLedPanelSetBrightness,
  apiLedPanelSetMode,
  apiLedPanelShowMessage,
} from "../backendapi/apiLedPanelController";

const SCENES = [
  ["logo", "Logo and website"],
  ["cubes", "Cubes"],
  ["scope", "Microscope scanning a plate"],
  ["ticker", "Running text"],
];
const LEVELS = ["info", "run", "ok", "warn", "error"];
// Panel colours (openUC2 turquoise, green, blue; amber and red for warnings and errors)
const LEVEL_COLOURS = { info: "#1A59D9", run: "#1F9C7C", ok: "#85B918", warn: "#F0A020", error: "#E03030" };
const SOURCE_TEXT = {
  alarm: "the E-stop", manual: "your message", sila: "a SiLA command", aufgaben: "an Aufgaben job",
  experiment: "the experiment", line: "the status line",
};

const errorText = (e) => e?.response?.data?.detail || e?.message || String(e);

// A sketch of the panel's screen (2:1, black): not the panel's pixels, which it draws itself.
export function PanelSketch({ display }) {
  const mode = display?.mode || "advert";
  const level = display?.level || "info";
  const box = {
    bgcolor: "#000", color: "#fff", fontFamily: "monospace", fontSize: 13, p: 1.2,
    width: 320, height: 160, borderRadius: 1, display: "flex", flexDirection: "column",
    overflow: "hidden", border: "6px solid #222",
  };
  if (mode === "off") return <Box sx={box} aria-label="panel sketch">{" "}</Box>;
  if (mode === "advert" || mode === "test") {
    return (
      <Box sx={{ ...box, alignItems: "center", justifyContent: "center", color: "#1F9C7C" }}
        aria-label="panel sketch">
        <Typography sx={{ fontFamily: "monospace", fontWeight: 700 }}>
          {mode === "test" ? "Test pattern" : "openUC2"}
        </Typography>
        <Typography sx={{ fontFamily: "monospace", fontSize: 11, color: "#bbb" }}>
          {mode === "test" ? "colour fields, current estimate" : "advert: logo, cubes, scope, text"}
        </Typography>
      </Box>
    );
  }
  const steps = display.steps || [];
  return (
    <Box sx={box} aria-label="panel sketch">
      <Stack direction="row" justifyContent="space-between">
        <span style={{ color: "#1F9C7C", fontWeight: 700 }}>{display.title}</span>
        <span style={{ color: LEVEL_COLOURS[level] || "#fff" }}>{level.toUpperCase()}</span>
      </Stack>
      {mode === "workflow" && steps.length > 0 && (
        <Stack direction="row" spacing={0.5} sx={{ my: 0.8 }}>
          {steps.map((s, i) => (
            <Box key={`${s}-${i}`} title={s} sx={{
              width: 12, height: 12, borderRadius: 0.5,
              bgcolor: i === display.step ? "#85B918" : i < display.step ? "#1F9C7C" : "#333",
            }} />
          ))}
        </Stack>
      )}
      <Box sx={{ mt: 1, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
        {display.status}
      </Box>
      <Box sx={{ color: "#bbb", fontSize: 11, mt: 0.5 }}>{display.detail}</Box>
      <Box sx={{ flexGrow: 1 }} />
      {display.progress >= 0 && (
        <Box sx={{ height: 6, bgcolor: "#333" }}>
          <Box sx={{ height: 6, width: `${display.progress}%`, bgcolor: "#85B918" }} />
        </Box>
      )}
    </Box>
  );
}

export default function LedPanelSettings() {
  const [status, setStatus] = useState(null);
  const [missing, setMissing] = useState(false);     // no LedPanelController in this setup
  const [panelState, setPanelState] = useState(null);
  const [message, setMessage] = useState(null);       // {severity, text}
  const [brightness, setBrightness] = useState(255);
  const [note, setNote] = useState({ title: "", status: "", level: "info", holdS: 0 });
  const [advert, setAdvert] = useState({ text: "", url: "", scenes: SCENES.map(([k]) => k) });
  const [busy, setBusy] = useState(false);

  const [loaded, setLoaded] = useState(false);       // form filled from the stored values

  const poll = useCallback(async () => {
    try {
      setStatus(await apiLedPanelGetStatus());
      setMissing(false);
    } catch (e) {
      if (e?.response?.status === 404) setMissing(true);
      setStatus(null);
    }
  }, []);

  useEffect(() => {
    if (!status || loaded) return;
    setLoaded(true);
    if (typeof status.brightness === "number") setBrightness(status.brightness);
    const a = status.advert || {};
    setAdvert((before) => ({
      text: (a.text || []).join("\n") || before.text,
      url: a.url || before.url,
      scenes: a.scenes || before.scenes,
    }));
  }, [status, loaded]);

  useEffect(() => {
    poll();
    const id = setInterval(poll, 2000);
    return () => clearInterval(id);
  }, [poll]);

  const run = async (call, okText) => {
    setBusy(true);
    try {
      const r = await call();
      if (r && typeof r === "object" && "configured" in r) setStatus(r);
      setMessage(r?.success === false
        ? { severity: "warning", text: `The panel did not take it: ${r.lastError || "no answer"}` }
        : okText ? { severity: "success", text: okText } : null);
      return r;
    } catch (e) {
      setMessage({ severity: "error", text: errorText(e) });
      return null;
    } finally {
      setBusy(false);
    }
  };

  const readPanel = async () => {
    const r = await run(apiLedPanelGetState);
    if (r) setPanelState(r);
  };

  if (missing) {
    return (
      <Alert severity="info" sx={{ m: 1, maxWidth: 800 }}>
        This setup has no LED panel. Add a "ledPanel" block to the setup file, e.g.{" "}
        <code>{"\"ledPanel\": {\"node\": 32}"}</code>, and restart ImSwitch (docs/LED_PANEL.md).
      </Alert>
    );
  }
  if (!status) return message ? <Alert severity={message.severity}>{message.text}</Alert> : null;

  const mode = status.auto ? "auto" : status.display?.mode || "advert";
  const connected = status.connected === true ? "answers"
    : status.connected === false ? `does not answer (${status.lastError})` : "not asked yet";
  const showing = status.source ? `shows ${SOURCE_TEXT[status.source] || status.source}`
    : `shows the ${status.display?.mode || "advert"}`;

  return (
    <Box sx={{ p: 1, maxWidth: 1000 }}>
      <Typography variant="h6" gutterBottom>LED panel</Typography>
      <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
        The 64 x 32 LED panel on the side of the FRAME (CAN node {status.node ?? "-"}). In "Auto"
        it shows what runs - an experiment, an Aufgaben job, a SiLA command, the E-stop - and the
        advert while nothing runs.
      </Typography>
      {message && (
        <Alert severity={message.severity} sx={{ mb: 2 }} onClose={() => setMessage(null)}>
          {message.text}
        </Alert>
      )}

      <Paper variant="outlined" sx={{ p: 2, mb: 2 }}>
        <Grid container spacing={2}>
          <Grid item xs={12} md="auto">
            <PanelSketch display={status.display} />
          </Grid>
          <Grid item xs={12} md>
            <Typography variant="body2">Panel {connected}; ImSwitch {showing}.</Typography>
            {status.messageLeftS != null && (
              <Typography variant="body2">Message for another {Math.ceil(status.messageLeftS)} s.</Typography>
            )}
            <ToggleButtonGroup size="small" exclusive value={mode} sx={{ my: 1.5 }}
              onChange={(_, m) => m && run(() => apiLedPanelSetMode(m))}>
              <ToggleButton value="auto">Auto</ToggleButton>
              <ToggleButton value="advert">Advert</ToggleButton>
              <ToggleButton value="test">Test</ToggleButton>
              <ToggleButton value="off">Off</ToggleButton>
            </ToggleButtonGroup>
            <Typography variant="body2" gutterBottom>Brightness</Typography>
            <Slider size="small" min={0} max={255} value={brightness} sx={{ maxWidth: 320 }}
              valueLabelDisplay="auto" aria-label="Brightness"
              onChange={(_, v) => setBrightness(v)}
              onChangeCommitted={(_, v) => run(() => apiLedPanelSetBrightness(v))} />
            <Typography variant="caption" color="text.secondary" display="block">
              Every frame stays within the panel's current limit (3 A).
            </Typography>
            <Button size="small" sx={{ mt: 1 }} disabled={busy} onClick={readPanel}>Read from the panel</Button>
            {panelState && (
              <Typography variant="body2" sx={{ mt: 0.5 }}>
                {panelState.present
                  ? `Mode ${panelState.mode}, brightness ${panelState.brightness}`
                    + `${panelState.limited ? ", current limit active" : ""}`
                    + `${panelState.idleFallback ? ", idle: shows the advert" : ""}`
                    + `, ${panelState.updates} updates`
                  : "The panel did not answer."}
              </Typography>
            )}
          </Grid>
        </Grid>
      </Paper>

      <Paper variant="outlined" sx={{ p: 2, mb: 2 }}>
        <Typography variant="subtitle2" gutterBottom>Message</Typography>
        <Grid container spacing={2}>
          <Grid item xs={12} sm={4}>
            <TextField size="small" fullWidth label="Title" value={note.title}
              inputProps={{ maxLength: 31 }} onChange={(e) => setNote({ ...note, title: e.target.value })} />
          </Grid>
          <Grid item xs={12} sm={8}>
            <TextField size="small" fullWidth label="Text (scrolls when long)" value={note.status}
              inputProps={{ maxLength: 63 }} onChange={(e) => setNote({ ...note, status: e.target.value })} />
          </Grid>
          <Grid item xs={6} sm={3}>
            <TextField size="small" select fullWidth label="Level" value={note.level}
              onChange={(e) => setNote({ ...note, level: e.target.value })}>
              {LEVELS.map((l) => <MenuItem key={l} value={l}>{l}</MenuItem>)}
            </TextField>
          </Grid>
          <Grid item xs={6} sm={3}>
            <TextField size="small" fullWidth type="number" label="For s (0: until cleared)"
              value={note.holdS} onChange={(e) => setNote({ ...note, holdS: Number(e.target.value) })} />
          </Grid>
        </Grid>
        <Stack direction="row" spacing={1} sx={{ mt: 2 }}>
          <Button variant="contained" disabled={busy || !note.status.trim()}
            onClick={() => run(() => apiLedPanelShowMessage(note))}>Show</Button>
          <Button disabled={busy || status.source !== "manual"}
            onClick={() => run(apiLedPanelClearMessage)}>Clear</Button>
        </Stack>
      </Paper>

      <Paper variant="outlined" sx={{ p: 2 }}>
        <Typography variant="subtitle2" gutterBottom>Advert</Typography>
        <Grid container spacing={2}>
          <Grid item xs={12} sm={8}>
            <TextField size="small" fullWidth multiline minRows={2}
              label="Advert text: one line per row, up to 4 rows of 47 characters"
              value={advert.text} onChange={(e) => setAdvert({ ...advert, text: e.target.value })} />
          </Grid>
          <Grid item xs={12} sm={4}>
            <TextField size="small" fullWidth label="Website" value={advert.url}
              inputProps={{ maxLength: 31 }} onChange={(e) => setAdvert({ ...advert, url: e.target.value })} />
          </Grid>
          <Grid item xs={12}>
            {SCENES.map(([k, label]) => (
              <FormControlLabel key={k} label={label} control={(
                <Checkbox size="small" checked={advert.scenes.includes(k)}
                  onChange={(e) => setAdvert({
                    ...advert,
                    scenes: e.target.checked ? SCENES.map(([s]) => s).filter((s) => s === k || advert.scenes.includes(s))
                      : advert.scenes.filter((s) => s !== k),
                  })} />
              )} />
            ))}
          </Grid>
        </Grid>
        <Button variant="outlined" sx={{ mt: 1 }}
          disabled={busy || advert.scenes.length === 0 || (!advert.text.trim() && !advert.url.trim())}
          onClick={() => {
            const body = { scenes: advert.scenes };
            const lines = advert.text.split("\n").map((l) => l.trim()).filter(Boolean).slice(0, 4);
            if (lines.length) body.text = lines;
            if (advert.url.trim()) body.url = advert.url.trim();
            run(() => apiLedPanelSetAdvert(body), "Advert saved on the panel and in the setup.");
          }}>
          Save advert
        </Button>
      </Paper>
    </Box>
  );
}

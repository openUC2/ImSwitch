// STORM / SMLM app: records every camera frame and shows the molecules localized meanwhile
// (STORMReconController, docs/STORM_INLOOP_ANALYSIS.md). Status is polled once a second, the
// pictures are JPEGs fetched when the number of analysed frames changed.
import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useSelector } from "react-redux";
import { Line } from "react-chartjs-2";
import {
  Alert, Box, Button, FormControl, FormControlLabel, Grid, InputLabel, MenuItem, Paper, Select,
  Switch, TextField, ToggleButton, ToggleButtonGroup, Tooltip, Typography,
} from "@mui/material";
import { useTheme } from "@mui/material/styles";
import { FiberManualRecord, Stop } from "@mui/icons-material";
import "../../utils/chartSetup";
import * as api from "../../backendapi/apiSTORMReconController";
import setDetectorROI from "../../backendapi/apiSettingsControllerSetDetectorROI";
import { getConnectionSettingsState } from "../../state/slices/ConnectionSettingsSlice";
import LiveViewControlWrapper from "../../axon/LiveViewControlWrapper";
import DetectorParameters from "../DetectorParameters";
import FreeNumberField from "../FreeNumberField";
import IlluminationController from "../IlluminationController";
import RecordingStatusLine from "../RecordingStatusLine";
import WebSMLMPanel from "./WebSMLMPanel";

const POLL_MS = 1000;
const REGIONS = [["full", "Full"], [1024, "1024²"], [512, "512²"], [256, "256²"], [128, "128²"]];
const VIEWS = [
  ["reconstruction", "Reconstruction"], ["frame", "Latest frame"], ["widefield", "Mean frame"],
  ["live", "Live view"],
];
const WAITING = {
  reconstruction: "The reconstruction grows here while a run is analysed.",
  frame: "The latest frame with its localizations circled.",
  widefield: "The mean of all analysed frames.",
};

const errorText = (e) => {
  const detail = e?.response?.data?.detail;
  if (Array.isArray(detail)) return detail.map((d) => `${d.loc?.at(-1)}: ${d.msg}`).join("; ");
  return detail || e?.message || String(e);
};

const number = (v, digits = 1) =>
  v == null ? "–" : v.toLocaleString("en", { maximumFractionDigits: digits });

function Tile({ label, value, unit, hint }) {
  return (
    <Tooltip title={hint} arrow>
      <Paper variant="outlined" sx={{ px: 1.5, py: 1, flex: "1 1 8.5rem" }}>
        <Typography variant="caption" color="text.secondary">{label}</Typography>
        <Typography variant="h6" sx={{ lineHeight: 1.2 }}>
          {value}
          {unit && <Typography component="span" variant="caption" color="text.secondary"> {unit}</Typography>}
        </Typography>
      </Paper>
    </Tooltip>
  );
}

// One quantity over the run; column of history [s, localizations per frame, photons, precision]
function History({ title, history, column }) {
  const theme = useTheme();
  const data = {
    datasets: [{
      label: title,
      data: history.filter((h) => h[column] != null).map((h) => ({ x: h[0], y: h[column] })),
      borderColor: theme.palette.primary.main, borderWidth: 2, pointRadius: 0, pointHitRadius: 12,
      tension: 0,
    }],
  };
  const axis = {
    beginAtZero: true, grid: { color: theme.palette.divider }, border: { display: false },
    ticks: { color: theme.palette.text.secondary, maxTicksLimit: 5 },
  };
  const options = {
    animation: false, maintainAspectRatio: false, parsing: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { display: false },
      tooltip: { displayColors: false, callbacks: { title: ([p]) => `${p.parsed.x.toFixed(0)} s` } },
    },
    scales: {
      y: axis,
      x: {
        ...axis, type: "linear", grid: { display: false },
        ticks: { ...axis.ticks, callback: (v) => `${v} s` },
      },
    },
  };
  return (
    <Box sx={{ flex: "1 1 16rem", minWidth: 0 }}>
      <Typography variant="caption" color="text.secondary">{title}</Typography>
      <Box sx={{ height: "9rem", position: "relative" }}>
        <Line data={data} options={options} aria-label={title} role="img" />
      </Box>
    </Box>
  );
}

function Analysis({ info, offsetInUse, onChange }) {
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
  return (
    <Paper variant="outlined" sx={{ p: 2 }}>
      <Typography variant="subtitle1" gutterBottom>Analysis</Typography>
      <Box sx={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 2 }}>
        {field("psf_sigma_px", "PSF sigma (px)")}
        {field("threshold", "Threshold (× noise)")}
        <Tooltip title={hint("fit")} arrow placement="top-start">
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
      <Tooltip title={hint("remove_static")} arrow placement="top-start">
        <FormControlLabel
          sx={{ mt: 1 }}
          control={<Switch size="small" checked={p.remove_static} onChange={(e) => set("remove_static")(e.target.checked)} />}
          label="Ignore what does not blink"
        />
      </Tooltip>
      <Typography variant="caption" color="text.secondary" component="div">
        Changes apply at once; the two pixel sizes with the next run.
      </Typography>
    </Paper>
  );
}

export default function STORMController() {
  const { ip, apiPort } = useSelector(getConnectionSettingsState);
  const [info, setInfo] = useState(null);
  const [status, setStatus] = useState(null);
  const [error, setError] = useState(null);
  const [missing, setMissing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [name, setName] = useState("storm");
  const [region, setRegion] = useState(null); // null: as the camera is
  const [stop, setStop] = useState("manual");
  const [frames, setFrames] = useState(10000);
  const [seconds, setSeconds] = useState(60);
  const [save, setSave] = useState(true);
  const [format, setFormat] = useState("tiff");
  const [view, setView] = useState("reconstruction");
  const [webSMLM, setWebSMLM] = useState(false);

  const attempt = useCallback(async (action) => {
    setBusy(true);
    try {
      setError(null);
      return await action();
    } catch (e) {
      setError(errorText(e));
      return null;
    } finally {
      setBusy(false);
    }
  }, []);

  const refresh = useCallback(async () => {
    try {
      setStatus(await api.apiSTORMGetStatus());
      setMissing(false);
    } catch (e) {
      setMissing(e?.response?.status === 404);
    }
  }, []);
  const loadInfo = useCallback(
    () => api.apiSTORMGetParameters().then(setInfo).catch(() => {}), []);

  useEffect(() => {
    loadInfo();
    refresh();
    const id = setInterval(() => !document.hidden && refresh(), POLL_MS);
    return () => clearInterval(id);
  }, [refresh, loadInfo]);

  const running = Boolean(status?.isReconstructing);
  const recording = status?.recording;
  const analysis = status?.analysis;
  const history = analysis?.history || [];

  const start = () => attempt(async () => {
    await api.apiSTORMStart({
      session_id: name,
      save_enabled: save,
      acquisition_parameters: {
        save_format: format,
        max_frames: stop === "frames" ? Math.round(frames) : -1,
        duration_s: stop === "time" ? seconds : null,
      },
    });
    if (view === "live") setView("reconstruction");
    await Promise.all([refresh(), loadInfo()]);
  });
  const end = () => attempt(async () => {
    const result = await api.apiSTORMStop();
    if (result.error) setError(result.error);
    await refresh();
  });
  const changeRegion = (value) => attempt(async () => {
    await setDetectorROI(value === "full" ? null : value);
    setRegion(value);
  });
  const changeParameters = (parameters) => attempt(async () => {
    const result = await api.apiSTORMSetParameters(parameters);
    setInfo((old) => ({ ...old, parameters: result.parameters }));
    loadInfo(); // the camera pixel in use follows
  });

  const optics = useMemo(() => ({
    pixelNm: info?.pixelSizeNm,
    gain: info?.parameters.electrons_per_adu,
    offset: analysis?.offsetAdu,
    sigma: info?.parameters.psf_sigma_px,
  }), [info, analysis?.offsetAdu]);

  if (missing) {
    return (
      <Alert severity="info" sx={{ m: 2 }}>
        The loaded setup has no STORM. Add “STORMRecon” to its availableWidgets and restart ImSwitch; to
        try it without a microscope, load example_virtual_smlm.json.
      </Alert>
    );
  }

  const possibleFps = info?.exposureMs ? 1000 / info.exposureMs : null;
  const slow = running && recording?.received > 100 && possibleFps && recording.fps < 0.8 * possibleFps;

  return (
    <Box sx={{ p: { xs: 1, md: 2 }, width: "100%", minWidth: 0, boxSizing: "border-box" }}>
      {error && <Alert severity="error" onClose={() => setError(null)} sx={{ mb: 2 }}>{error}</Alert>}
      <Grid container spacing={2}>
        <Grid item xs={12} md={5} lg={4} xl={3}>
          <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
            <Paper variant="outlined" sx={{ p: 2, display: "flex", flexDirection: "column", gap: 2 }}>
              <Typography variant="subtitle1">Acquisition</Typography>
              <DetectorParameters hostIP={ip} hostPort={apiPort} />
              <Box>
                <Typography variant="caption" color="text.secondary" component="div">
                  {info?.croppable === false
                    ? "This camera has no adjustable region"
                    : "Camera region (fewer rows read out faster)"}
                </Typography>
                <ToggleButtonGroup
                  size="small" exclusive value={region} disabled={running || busy || info?.croppable === false}
                  onChange={(_, value) => value && changeRegion(value)} aria-label="Camera region"
                >
                  {REGIONS.map(([value, label]) => <ToggleButton key={value} value={value}>{label}</ToggleButton>)}
                </ToggleButtonGroup>
              </Box>
              <Box sx={{ display: "flex", gap: 1, alignItems: "center", flexWrap: "wrap" }}>
                <ToggleButtonGroup
                  size="small" exclusive value={stop} disabled={running}
                  onChange={(_, value) => value && setStop(value)} aria-label="When to stop"
                >
                  <ToggleButton value="manual">Until stopped</ToggleButton>
                  <ToggleButton value="frames">Frames</ToggleButton>
                  <ToggleButton value="time">Time</ToggleButton>
                </ToggleButtonGroup>
                {stop === "frames" && (
                  <FreeNumberField label="Frames" value={frames} onCommit={setFrames} min={1}
                    fullWidth={false} disabled={running} sx={{ width: "7rem" }} />
                )}
                {stop === "time" && (
                  <FreeNumberField label="Seconds" value={seconds} onCommit={setSeconds} min={0.1}
                    fullWidth={false} disabled={running} sx={{ width: "7rem" }} />
                )}
              </Box>
              <Box sx={{ display: "flex", gap: 1, alignItems: "center", flexWrap: "wrap" }}>
                <FormControlLabel
                  control={<Switch size="small" checked={save} disabled={running} onChange={(e) => setSave(e.target.checked)} />}
                  label="Save"
                />
                {save && (
                  <>
                    <TextField size="small" label="Name" value={name} disabled={running} sx={{ flex: "1 1 7rem" }}
                      onChange={(e) => setName(e.target.value)} />
                    <Select size="small" value={format} disabled={running} onChange={(e) => setFormat(e.target.value)}
                      inputProps={{ "aria-label": "Format of the raw frames" }}>
                      <MenuItem value="tiff">OME-TIFF (fastest)</MenuItem>
                      <MenuItem value="omezarr">OME-Zarr</MenuItem>
                    </Select>
                  </>
                )}
              </Box>
              <Button
                variant="contained" size="large" disabled={busy} color={running ? "error" : "primary"}
                startIcon={running ? <Stop /> : <FiberManualRecord />} onClick={running ? end : start}
              >
                {running ? (busy ? "Writing the last frames…" : "Stop") : save ? "Record and localize" : "Localize (preview)"}
              </Button>
              <Box>
                <RecordingStatusLine status={recording} />
                {slow && (
                  <Typography variant="caption" component="div" color="warning.main">
                    {`The exposure would allow ${number(possibleFps, 0)} fps: choose a smaller camera region.`}
                  </Typography>
                )}
                {status?.data_directory && (
                  <Typography variant="caption" component="div" color="text.secondary" sx={{ wordBreak: "break-all" }}>
                    {status.data_directory}
                  </Typography>
                )}
              </Box>
            </Paper>
            <Paper variant="outlined" sx={{ p: 2 }}>
              <Typography variant="subtitle1" gutterBottom>Light</Typography>
              <IlluminationController hostIP={ip} hostPort={apiPort} />
            </Paper>
            {info && <Analysis info={info} offsetInUse={analysis?.offsetAdu} onChange={changeParameters} />}
          </Box>
        </Grid>
        <Grid item xs={12} md={7} lg={8} xl={9}>
          <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
            <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap" }}>
              <Tile label="Per frame" value={number(analysis?.locsPerFrame)} unit="localizations"
                hint="In the last second. Too many overlap and cannot be told apart; too few make the run long." />
              <Tile label="Total" value={number(analysis?.localizations, 0)} unit="localizations"
                hint={`In ${number(analysis?.frames, 0)} analysed frames`} />
              <Tile label="Precision" value={number(analysis?.precision_nm)} unit="nm"
                hint="Median localization precision of the latest blinks, from the fit" />
              <Tile label="Photons" value={number(analysis?.photons, 0)} unit="per blink"
                hint="Median per molecule and frame; right only with the camera's gain set" />
              <Tile label="Width" value={number(analysis?.sigma_px, 2)} unit="px"
                hint="Median fitted sigma. Larger than the PSF sigma set: out of focus, or the setting is too small" />
            </Box>
            {analysis?.error && <Alert severity="error">{analysis.error}</Alert>}
            {analysis?.skipped > 0 && (
              <Alert severity="info">
                {`The live analysis skipped ${number(analysis.skipped, 0)} frames to keep up `
                  + `(${analysis.msPerFrame} ms per frame). The recording has all of them; the phasor fit or a `
                  + "smaller region is faster."}
              </Alert>
            )}
            <ToggleButtonGroup size="small" exclusive value={view} onChange={(_, v) => v && setView(v)} aria-label="Picture">
              {VIEWS.map(([key, label]) => <ToggleButton key={key} value={key}>{label}</ToggleButton>)}
            </ToggleButtonGroup>
            {view === "live" ? <LiveViewControlWrapper /> : (
              <Paper variant="outlined" sx={{
                bgcolor: "#000", display: "flex", alignItems: "center", justifyContent: "center",
                height: "60vh", overflow: "hidden",
              }}>
                {analysis?.frames ? (
                  <Box
                    component="img" alt={VIEWS.find(([key]) => key === view)[1]}
                    src={api.apiSTORMImageUrl(view, `${status.session_id}-${analysis.frames}`)}
                    sx={{ width: "100%", height: "100%", objectFit: "contain" }}
                  />
                ) : <Typography sx={{ color: "#bbb" }}>{WAITING[view]}</Typography>}
              </Paper>
            )}
            {history.length > 1 && (
              <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap" }}>
                <History title="Localizations per frame" history={history} column={1} />
                <History title="Precision (nm)" history={history} column={3} />
              </Box>
            )}
            <Paper variant="outlined" sx={{ p: 2 }}>
              <FormControlLabel
                control={<Switch checked={webSMLM} onChange={(e) => setWebSMLM(e.target.checked)} />}
                label="Cross-check with webSMLM in this browser"
              />
              {webSMLM && (
                <WebSMLMPanel running={running} optics={optics} bridge={status?.webSMLM}
                  ownLocsPerFrame={analysis?.locsPerFrame} />
              )}
            </Paper>
          </Box>
        </Grid>
      </Grid>
    </Box>
  );
}

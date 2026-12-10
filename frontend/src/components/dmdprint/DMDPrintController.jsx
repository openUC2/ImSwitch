// DMD 3D Print app (DMDPrintController backend): micro 3D printing with the DMD of the SLM
// app. The STL part sits on the print field (3D view with µm axes, the DMD field and the
// camera image; Top/Front/Side projections), is scaled to the field (the backend suggests
// the scale), sliced in ImSwitch and exposed layer by layer while Z steps. The live camera
// shows the layer where the light will fall (needs the camera <-> DMD calibration of the
// SLM app).
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Alert, Box, Button, Chip, FormControl, FormControlLabel, Grid, IconButton, InputLabel,
  LinearProgress, MenuItem, Paper, Select, Slider, Stack, Switch, TextField, ToggleButton,
  ToggleButtonGroup, Tooltip, Typography,
} from "@mui/material";
import PlayArrowIcon from "@mui/icons-material/PlayArrow";
import PauseIcon from "@mui/icons-material/Pause";
import StopIcon from "@mui/icons-material/Stop";
import DeleteIcon from "@mui/icons-material/Delete";
import CenterFocusStrongIcon from "@mui/icons-material/CenterFocusStrong";
import LiveViewControlWrapper from "../../axon/LiveViewControlWrapper";
import apiPositionerControllerGetPositions from "../../backendapi/apiPositionerControllerGetPositions";
import { apiSLMListSequences } from "../../backendapi/apiSLMController";
import * as api from "../../backendapi/apiDMDPrintController";
import { Overlay, errText } from "../SLMController.jsx";
import PrintScene from "./PrintScene";

const fmtTime = (s) => new Date(Math.max(0, s || 0) * 1000).toISOString().substring(11, 19);
const f1 = (v) => (v == null ? "–" : Number(v).toFixed(1));
const num = (v) => (v === "" || v == null ? null : Number(v));
const sides = (c) => (c ? [Math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1]), Math.hypot(c[2][0] - c[1][0], c[2][1] - c[1][1])] : null);

const DEFAULTS = {
  source: "model", model: "", sequence: "", unitUm: 1000, scale: 1, rotationDeg: 0, mirror: false,
  pixelSizeUm: 0, layerUm: 1, zStartUm: "", zDirection: 1, exposureMs: 1000, baseLayers: 1,
  baseExposureMs: 3000, waitMs: 500, pwm: "", value: 255,
};

/** SVG transform of the DMD frame (image px) onto the live stream (px): the display ->
 * camera affine (pixel centres at integers), then the camera image edge to edge onto the
 * stream, which is ``sub`` times smaller. */
const layerOnCamera = ([[a, c, e], [b, d, f]], sub) =>
  `matrix(${a / sub} ${b / sub} ${c / sub} ${d / sub} ${(e - (a + c) / 2 + 0.5) / sub} ${(f - (b + d) / 2 + 0.5) / sub})`;

const DMDPrintController = () => {
  const [models, setModels] = useState([]);
  const [sequences, setSequences] = useState([]);
  const [p, setP] = useState(DEFAULTS);
  const [field, setField] = useState(null);
  const [plan, setPlan] = useState(null);
  const [planError, setPlanError] = useState("");
  const [job, setJob] = useState({});
  const [layer, setLayer] = useState(0);
  const [view, setView] = useState("3d");
  const [frameNonce, setFrameNonce] = useState(0);
  const [modelNonce, setModelNonce] = useState(0);
  const [nonce, setNonce] = useState(0);  // a new plan: new layer images
  const [imageSize, setImageSize] = useState({ width: 0, height: 0 });
  const [error, setError] = useState("");

  const act = useCallback(async (fn) => {
    try {
      setError("");
      await fn();
    } catch (e) {
      setError(errText(e));
    }
  }, []);
  const edit = (patch) => setP((old) => ({ ...old, ...patch }));
  const reload = useCallback(async () => {
    const list = await api.apiPrintListModels().catch(() => []);
    setModels(list);
    setSequences(await apiSLMListSequences().catch(() => []));
    setP((old) => (old.model || !list.length ? old : { ...old, model: list[0].name }));
  }, []);
  useEffect(() => { reload(); }, [reload]);

  useEffect(() => {  // print status, fast while printing
    let alive = true;
    const poll = () => api.apiPrintGetStatus().then((s) => alive && setJob(s || {})).catch(() => {});
    poll();
    const id = setInterval(poll, job.running ? 400 : 2000);
    return () => { alive = false; clearInterval(id); };
  }, [job.running]);
  useEffect(() => { if (job.running) setLayer(job.layer || 0); }, [job.running, job.layer]);
  const adopted = useRef(null);
  useEffect(() => {  // a print started elsewhere or before this page opened: show its parameters
    const r = job.running && job.request;
    if (!r || adopted.current === job.t_start) return;
    adopted.current = job.t_start;
    setP((old) => ({ ...old, ...r, source: r.sequence ? "sequence" : "model", zStartUm: r.zStartUm ?? "", pwm: r.pwm ?? "" }));
  }, [job]);

  const pixelSizeUm = num(p.pixelSizeUm) || 0;
  useEffect(() => {  // the field: on opening and with another DMD pixel size
    const id = setTimeout(() => api.apiPrintGetField(pixelSizeUm).then(setField).catch((e) => setError(errText(e))), 300);
    return () => clearTimeout(id);
  }, [pixelSizeUm]);

  const body = useMemo(() => ({
    model: p.source === "model" ? p.model : "", sequence: p.source === "sequence" ? p.sequence : "",
    unitUm: num(p.unitUm), scale: num(p.scale), rotationDeg: num(p.rotationDeg) || 0, mirror: p.mirror,
    pixelSizeUm, layerUm: num(p.layerUm), zStartUm: num(p.zStartUm), zDirection: Number(p.zDirection),
    exposureMs: num(p.exposureMs), baseLayers: num(p.baseLayers) || 0, baseExposureMs: num(p.baseExposureMs),
    waitMs: num(p.waitMs) || 0, pwm: num(p.pwm), value: num(p.value),
  }), [p, pixelSizeUm]);
  const ready = Boolean(p.source === "model" ? p.model : p.sequence);
  useEffect(() => {  // slice on every change (moves and lights nothing)
    if (!ready || job.running) return undefined;
    const id = setTimeout(() => api.apiPrintPlan(body).then((r) => {
      setPlan(r);
      setPlanError("");
      setNonce((n) => n + 1);
      setLayer((l) => Math.min(l, Math.max(0, r.layers - 1)));
    }).catch((e) => {
      setPlan(null);
      setPlanError(errText(e));
    }), 300);
    return () => clearTimeout(id);
  }, [body, ready, job.running]);

  const onStl = (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => act(async () => {
      const info = await api.apiPrintUploadModel(file.name.replace(/\.stl$/i, ""), reader.result);
      await reload();
      edit({ source: "model", model: info.name });
      setModelNonce((n) => n + 1);
    });
    reader.readAsDataURL(file);
  };
  const takeCurrentZ = () => act(async () => {
    const pos = await apiPositionerControllerGetPositions();
    const z = Object.values(pos || {})[0]?.Z;
    if (z != null) edit({ zStartUm: Number(z).toFixed(2) });
  });
  const start = () => {
    if (!window.confirm(`Print ${plan.layers} layers: ${plan.axis} moves from ${plan.z_start.toFixed(2)} to `
      + `${plan.z_end.toFixed(2)} µm and the DMD light exposes every layer (UV). Start?`)) return;
    act(async () => setJob(await api.apiPrintStart(body)));
  };
  const call = (fn) => act(async () => setJob(await fn()));

  const numField = (key, label, width = 110, extra = {}) => (
    <TextField size="small" type="number" label={label} value={p[key]} sx={{ width }} disabled={job.running}
      onChange={(e) => edit({ [key]: e.target.value })} {...extra} />
  );
  const isModel = p.source === "model";
  const k = (num(p.unitUm) || 1) * (num(p.scale) || 1);
  const shown = (job.running && job.plan) || plan;  // while printing: the print's plan, whoever started it
  const fits = shown?.field_fill == null ? null : shown.field_fill <= 1;
  const imgNonce = job.running ? `${nonce}.${job.t_start}` : nonce;
  const layerZ = shown?.source === "model" ? (layer + 0.5) * shown.layer_um : null;
  const dmdSize = sides(field?.dmd_um);
  const camSize = sides(field?.camera_um);
  // stream px per camera px as measured: right whoever started the stream with whatever subsampling
  const sub = field?.camera_px && imageSize.width ? field.camera_px[0] / imageSize.width : 1;
  const state = job.running ? (job.paused ? "paused" : job.phase) : job.stopped ? "stopped" : job.error ? "failed" : "finished";
  const overlay = field?.display_to_camera && shown && imageSize.width ? (
    <Overlay imageSize={imageSize}>
      <defs>
        <filter id="dmdPrintTint" colorInterpolationFilters="sRGB">
          <feColorMatrix type="matrix" values="0 0 0 0 1  0 0 0 0 0.6  0 0 0 0 0.1  0.33 0.33 0.33 0 0" />
        </filter>
      </defs>
      <image aria-label="layer on the camera image" href={api.printLayerUrl(layer, 0, imgNonce)} width={field.dmd_px[0]} height={field.dmd_px[1]}
        preserveAspectRatio="none" transform={layerOnCamera(field.display_to_camera, sub)}
        filter="url(#dmdPrintTint)" opacity={0.65} style={{ imageRendering: "pixelated" }} />
    </Overlay>
  ) : null;

  return (
    <Box sx={{ p: 1 }}>
      {error && <Alert severity="error" sx={{ mb: 1 }} onClose={() => setError("")}>{error}</Alert>}
      <Grid container spacing={1}>
        <Grid item xs={12} md={4} lg={3}>
          <Paper sx={{ p: 1.5, mb: 1 }}>
            <Typography variant="subtitle2" gutterBottom>Part</Typography>
            <ToggleButtonGroup size="small" exclusive value={p.source} onChange={(e, v) => v && edit({ source: v })} sx={{ mb: 1.5 }}>
              <ToggleButton value="model">STL</ToggleButton>
              <ToggleButton value="sequence">Sliced elsewhere</ToggleButton>
            </ToggleButtonGroup>
            {isModel ? (
              <Stack direction="row" spacing={1} alignItems="center">
                <FormControl size="small" sx={{ flex: 1 }}>
                  <InputLabel>Model</InputLabel>
                  <Select label="Model" value={models.some((m) => m.name === p.model) ? p.model : ""}
                    onChange={(e) => edit({ model: e.target.value })} disabled={job.running}>
                    {models.map((m) => <MenuItem key={m.name} value={m.name}>{m.name}</MenuItem>)}
                  </Select>
                </FormControl>
                <Button size="small" variant="outlined" component="label" disabled={job.running}>
                  Upload STL<input hidden type="file" accept=".stl" onChange={onStl} />
                </Button>
                <IconButton size="small" disabled={!p.model || job.running}
                  onClick={() => act(async () => { setModels(await api.apiPrintDeleteModel(p.model)); edit({ model: "" }); })}>
                  <DeleteIcon fontSize="small" />
                </IconButton>
              </Stack>
            ) : (
              <FormControl size="small" fullWidth>
                <InputLabel>SLM sequence, one frame per layer</InputLabel>
                <Select label="SLM sequence, one frame per layer" value={sequences.some((q) => q.name === p.sequence) ? p.sequence : ""}
                  onChange={(e) => edit({ sequence: e.target.value })} disabled={job.running}>
                  {sequences.map((q) => <MenuItem key={q.name} value={q.name}>{q.name} ({q.count})</MenuItem>)}
                </Select>
              </FormControl>
            )}
            {isModel && (
              <>
                <Stack direction="row" spacing={1} sx={{ mt: 1.5 }} alignItems="center" flexWrap="wrap" useFlexGap>
                  <FormControl size="small" sx={{ width: 80 }}>
                    <InputLabel>Unit</InputLabel>
                    <Select label="Unit" value={p.unitUm} onChange={(e) => edit({ unitUm: e.target.value })} disabled={job.running}>
                      <MenuItem value={1000}>mm</MenuItem>
                      <MenuItem value={1}>µm</MenuItem>
                    </Select>
                  </FormControl>
                  {numField("scale", "Scale", 90)}
                  <Tooltip title="Scale the part to 90 % of the room in the DMD field (and in the camera image)">
                    <span>
                      <Button size="small" variant="outlined" disabled={!plan?.fit_scale || job.running}
                        onClick={() => edit({ scale: +plan.fit_scale.toPrecision(3) })}>
                        Fit to field{plan?.fit_scale ? ` ×${+plan.fit_scale.toPrecision(3)}` : ""}
                      </Button>
                    </span>
                  </Tooltip>
                  {numField("rotationDeg", "Rotation °", 90)}
                  <FormControlLabel label="Mirror"
                    control={<Switch size="small" checked={p.mirror} onChange={(e) => edit({ mirror: e.target.checked })} disabled={job.running} />} />
                </Stack>
                {plan?.size_um && (
                  <Typography variant="body2" sx={{ mt: 1 }}>
                    x × y × z {plan.size_um.map(f1).join(" × ")} µm · {plan.size_px.map((v) => v.toFixed(0)).join(" × ")} DMD px
                  </Typography>
                )}
                {plan?.field_fill != null && (
                  <Typography variant="caption" color={fits ? "text.secondary" : "error"}>
                    {fits ? `${Math.round(plan.field_fill * 100)} % of the room in the field`
                      : `${Math.round(plan.field_fill * 100)} % of the room: cut off at the field's edge`}
                  </Typography>
                )}
              </>
            )}
          </Paper>

          <Paper sx={{ p: 1.5, mb: 1 }}>
            <Stack direction="row" spacing={1} alignItems="center" sx={{ mb: 1.5 }}>
              <Typography variant="subtitle2">Field</Typography>
              <Chip size="small" color={field?.calibrated ? "success" : "warning"}
                label={field?.calibrated ? "camera ↔ DMD calibrated" : "not calibrated"} />
            </Stack>
            {numField("pixelSizeUm", "µm per DMD px (0 = calibration)", 220)}
            {field?.error ? <Alert severity="info" sx={{ mt: 1 }}>{field.error}</Alert> : dmdSize && (
              <Typography variant="body2" sx={{ mt: 1 }}>
                DMD {dmdSize.map(f1).join(" × ")} µm · {field.um_per_px.toFixed(3)} µm/px
                {camSize && <><br />camera {camSize.map(f1).join(" × ")} µm · {field.camera_um_per_px.toFixed(3)} µm/px</>}
              </Typography>
            )}
          </Paper>

          <Paper sx={{ p: 1.5, mb: 1 }}>
            <Typography variant="subtitle2" gutterBottom>Layers and Z</Typography>
            <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap alignItems="center">
              {numField("layerUm", "Layer dz µm", 100)}
              {numField("zStartUm", "Zero layer Z µm", 130, { placeholder: "current", InputLabelProps: { shrink: true } })}
              <Button size="small" onClick={takeCurrentZ} disabled={job.running}>Use current Z</Button>
              <FormControl size="small" sx={{ width: 130 }}>
                <InputLabel>Next layer</InputLabel>
                <Select label="Next layer" value={p.zDirection} onChange={(e) => edit({ zDirection: e.target.value })} disabled={job.running}>
                  <MenuItem value={1}>Z + dz</MenuItem>
                  <MenuItem value={-1}>Z − dz</MenuItem>
                </Select>
              </FormControl>
              {numField("exposureMs", "Exposure ms", 110)}
              {numField("baseLayers", "Base layers", 100)}
              {numField("baseExposureMs", "Base exposure ms", 130)}
              {numField("waitMs", "Wait after Z ms", 120)}
              {numField("pwm", "LED PWM", 100, { placeholder: "keep", InputLabelProps: { shrink: true } })}
            </Stack>
          </Paper>

          <Paper sx={{ p: 1.5 }}>
            {shown && (
              <Typography variant="body2">
                {job.running && job.plan ? `printing ${job.name}: ` : ""}
                {shown.layers} layers × {shown.layer_um} µm · {shown.axis} {shown.z_start.toFixed(2)} → {shown.z_end.toFixed(2)} µm
                <br />light {fmtTime(shown.exposure_s)} · about {fmtTime(shown.estimated_s)} in all
              </Typography>
            )}
            {planError && !job.running && planError !== field?.error && <Alert severity="info" sx={{ mt: 1 }}>{planError}</Alert>}
            {shown?.warnings.map((w) => <Alert key={w} severity="warning" sx={{ mt: 1 }}>{w}</Alert>)}
            <Stack direction="row" spacing={1} sx={{ mt: 1 }}>
              {!job.running && <Button variant="contained" color="secondary" startIcon={<PlayArrowIcon />} disabled={!plan} onClick={start}>Print</Button>}
              {job.running && !job.paused && <Button variant="outlined" startIcon={<PauseIcon />} onClick={() => call(api.apiPrintPause)}>Pause</Button>}
              {job.running && job.paused && <Button variant="outlined" startIcon={<PlayArrowIcon />} onClick={() => call(api.apiPrintResume)}>Resume</Button>}
              {job.running && <Button variant="contained" color="error" startIcon={<StopIcon />} onClick={() => call(api.apiPrintStop)}>Stop</Button>}
            </Stack>
            {(job.running || job.finished) && (
              <Box sx={{ mt: 1.5 }}>
                <Typography variant="body2">
                  {job.running && !job.paused
                    ? `${state} · layer ${Math.min((job.done || 0) + 1, job.total)}/${job.total}`
                    : `${state} after ${job.done || 0}/${job.total} layers`}
                  {job.z != null ? ` · Z ${job.z.toFixed(2)} µm` : ""}{job.running ? ` · ${fmtTime(job.remaining_s)} left` : ""}
                </Typography>
                <LinearProgress variant="determinate" value={(100 * (job.done || 0)) / Math.max(1, job.total)} sx={{ mt: 0.5 }} />
                {job.error && <Alert severity="error" sx={{ mt: 1 }}>{job.error}</Alert>}
              </Box>
            )}
            <Typography variant="caption" color="text.secondary" sx={{ display: "block", mt: 1 }}>
              Layer i is exposed with Z at zero + direction × i × dz. Pause holds after the layer being exposed;
              Stop switches the light off at once. The print ends with the light off.
            </Typography>
          </Paper>
        </Grid>

        <Grid item xs={12} md={8} lg={5}>
          <Paper sx={{ p: 1 }}>
            <Stack direction="row" spacing={1} alignItems="center" sx={{ mb: 1 }}>
              <ToggleButtonGroup size="small" exclusive value={view} onChange={(e, v) => v && setView(v)}>
                <ToggleButton value="3d">3D</ToggleButton>
                <ToggleButton value="top">Top (XY)</ToggleButton>
                <ToggleButton value="front">Front (XZ)</ToggleButton>
                <ToggleButton value="side">Side (YZ)</ToggleButton>
              </ToggleButtonGroup>
              <Tooltip title="Frame the field and the part">
                <IconButton size="small" onClick={() => setFrameNonce((n) => n + 1)}><CenterFocusStrongIcon fontSize="small" /></IconButton>
              </Tooltip>
            </Stack>
            <PrintScene modelUrl={isModel && p.model ? api.printModelFileUrl(p.model, modelNonce) : ""} k={k}
              rotationDeg={num(p.rotationDeg) || 0} mirror={p.mirror} field={field} layerZ={layerZ}
              view={view} fits={fits} frameNonce={frameNonce} />
            <Typography variant="caption" color="text.secondary">
              x right and y up as the camera shows them, 0 = where the part's centre goes · orange: DMD field · dashed: camera image
            </Typography>
            {shown && (
              <Stack direction="row" spacing={2} alignItems="center" sx={{ mt: 1 }}>
                <Typography variant="caption" sx={{ minWidth: 130 }}>
                  Layer {layer + 1}/{shown.layers}{layerZ != null ? ` · z ${layerZ.toFixed(2)} µm` : ""}
                </Typography>
                <Slider size="small" min={0} max={Math.max(0, shown.layers - 1)} value={Math.min(layer, shown.layers - 1)}
                  onChange={(e, v) => setLayer(v)} disabled={job.running} />
              </Stack>
            )}
          </Paper>
        </Grid>

        <Grid item xs={12} lg={4}>
          <Paper sx={{ p: 1 }}>
            <Typography variant="subtitle2" gutterBottom>Camera</Typography>
            <Box sx={{ border: "1px solid #444", borderRadius: 1, overflow: "hidden", position: "relative" }}>
              <LiveViewControlWrapper onImageLoad={(w, h) => setImageSize({ width: w, height: h })} overlayContent={overlay}
                enableStageMovement={false} enableZoomPan={false} />
            </Box>
            <Typography variant="caption" color="text.secondary">
              {field?.display_to_camera ? "Orange: the layer where the light falls."
                : "Calibrate the camera to the DMD (SLM app, Calibrate) to see the layer on the camera image."}
            </Typography>
            {shown && (
              <>
                <Typography variant="caption" sx={{ display: "block", mt: 1 }}>Layer {layer + 1} on the DMD</Typography>
                <Box component="img" src={api.printLayerUrl(layer, 480, imgNonce)} alt={`layer ${layer + 1}`}
                  sx={{ width: "100%", imageRendering: "pixelated", bgcolor: "#000", border: "1px solid #444" }} />
              </>
            )}
          </Paper>
        </Grid>
      </Grid>
    </Box>
  );
};

export default DMDPrintController;

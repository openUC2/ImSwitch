// DMD 3D Print app (DMDPrintController backend): micro 3D printing with the DMD of the SLM
// app. Steps (camera <-> DMD, part, layers, zero layer, calibration of the print) beside the part
// on the print field in 3D (moved, turned and laid flat there; sliced in ImSwitch), below it what
// happens right now (PrintProcess), and the live camera with the layer where its light falls. The
// part is an STL, a text, test squares or posts drawn here (drawnParts.js), or layers sliced
// elsewhere; larger than the DMD field, it is printed in tiles. In a vat with a film as its floor
// the part hangs from above and Z lifts it after every layer. The print bar stays on top. What is
// set here is kept in the browser. Opening the app switches the DMD's UV light off.
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Alert, Box, Button, Collapse, Dialog, DialogContent, DialogTitle, FormControl, FormControlLabel, Grid, IconButton,
  InputLabel, LinearProgress, MenuItem, Paper, Select, Slider, Stack, Step, StepButton, StepContent,
  Stepper, Switch, TextField, ToggleButton, ToggleButtonGroup, Tooltip, Typography,
} from "@mui/material";
import PlayArrowIcon from "@mui/icons-material/PlayArrow";
import PauseIcon from "@mui/icons-material/Pause";
import StopIcon from "@mui/icons-material/Stop";
import DeleteIcon from "@mui/icons-material/Delete";
import CloseIcon from "@mui/icons-material/Close";
import VerticalAlignTopIcon from "@mui/icons-material/VerticalAlignTop";
import Rotate90DegreesCcwIcon from "@mui/icons-material/Rotate90DegreesCcw";
import LiveViewControlWrapper from "../../axon/LiveViewControlWrapper";
import apiPositionerControllerGetPositions from "../../backendapi/apiPositionerControllerGetPositions";
import movePositionerXYZ from "../../backendapi/apiPositionerControllerMovePositionerXYZ";
import { apiSLMListSequences, apiSLMMeasureArea } from "../../backendapi/apiSLMController";
import * as api from "../../backendapi/apiDMDPrintController";
import useStoredState from "../../hooks/useStoredState";
import { CalibrateTab, LightCard, Overlay, errText, useSLM } from "../SLMController.jsx";
import HomeZ from "./HomeZ";
import PrintCalibration, { NOT_CALIBRATED, suggestLight } from "./PrintCalibration";
import PrintProcess from "./PrintProcess";
import PrintScene from "./PrintScene";
import { TEST_LAYERS, postsSize, postsStl, testStl, textStl } from "./drawnParts";
import { turn } from "./orientation";

const nTiles = (plan) => `${plan.tiles.length} ${plan.tiles.length > 1 ? "tiles" : "tile"}`;
const inTiles = (plan) => Boolean(plan?.tiles?.some(([x, y]) => x || y));  // X and Y move
const fmtTime = (s) => new Date(Math.max(0, s || 0) * 1000).toISOString().substring(11, 19);
const um = (v) => v.toFixed(v < 100 ? 1 : 0);
const num = (v) => (v === "" || v == null ? null : Number(v));
const raftUm = (plan) => (plan?.raft_layers || 0) * (plan?.raft_um || 0);
/** "3 layers of 1 µm", with its raft. */
const layersOf = (plan, of = "of") => `${plan.raft_layers ? `a raft of ${plan.raft_layers} × ${plan.raft_um} µm and ` : ""}${
  plan.layers - (plan.raft_layers || 0)} layers ${of} ${plan.layer_um} µm`;
const sides = (c) => (c ? [Math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1]), Math.hypot(c[2][0] - c[1][0], c[2][1] - c[1][1])] : null);

const TURN = { tiltXDeg: 0, tiltYDeg: 0, rotationDeg: 0, mirror: false };
const CENTRE = { offsetXUm: 0, offsetYUm: 0 };
const PLACE = { scale: 1, stretch: [1, 1, 1], ...TURN, ...CENTRE };  // another model starts as it is in its file, on the DMD's centre
const DRAWN = { text: "drawn_text", test: "test_squares", posts: "calibration_posts" };  // the names of the parts drawn here in the model store
const DEFAULTS = {
  source: "model", model: "", sequence: "", text: "openUC2", textX: "", textY: 300, textZ: 50,
  unitUm: 1000, ...PLACE, linked: true, pixelSizeUm: 0, area: null,
  tiles: false, overlapUm: 20, layerUm: 1, zDirection: 1, exposureMs: 50, baseLayers: 0,
  baseExposureMs: 100, waitMs: 500, pwm: "", returnZ: false, raftLayers: 0, raftUm: 100, raftMarginUm: 100,
  lift: false, liftUm: 1000, liftSpeedUmS: 500, returnSpeedUmS: 1000, approachUm: 200, approachSpeedUmS: 20,
  restMs: 500, baseWaitMs: 15000, endLiftUm: 5000,
  other: { layerUm: 50, baseLayers: 3, waitMs: 2000, zDirection: -1 },  // LAYERS of the mode that is off: the vat
};
const VAT = ["liftUm", "liftSpeedUmS", "returnSpeedUmS", "approachUm", "approachSpeedUmS", "restMs", "baseWaitMs", "endLiftUm"];
/** Glass slide <-> vat: each keeps its own layer settings. */
const LAYERS = ["layerUm", "baseLayers", "waitMs", "zDirection", "exposureMs", "baseExposureMs", "raftLayers"];
const switchMode = (p) => ({ ...p, ...p.other, lift: !p.lift, other: Object.fromEntries(LAYERS.map((key) => [key, p[key]])) });
const VAT_RULES = "While the vat is in: no homing (it is locked), no change of the objective, and X and Y stay within ±7 mm.";
const TOOLS = {
  "": "Drag to orbit, right-drag to pan, scroll to zoom.",
  move: "Drag the arrows, or click on the camera image: the part's centre goes there.",
  rotate: "Drag a ring to turn the part (steps of 5°).",
  flat: "Click the face the part should stand on.",
};

/** SVG transform of the DMD frame (image px) onto the live stream (px): the display ->
 * camera affine (pixel centres at integers), then the camera image edge to edge onto the
 * stream, which is ``sub`` times smaller. */
const layerOnCamera = ([[a, c, e], [b, d, f]], sub) =>
  `matrix(${a / sub} ${b / sub} ${c / sub} ${d / sub} ${(e - (a + c) / 2 + 0.5) / sub} ${(f - (b + d) / 2 + 0.5) / sub})`;

/** A number that counts once the field is left or Enter is pressed. */
const SizeField = ({ label, value, onCommit, disabled, valid = (v) => v > 0 }) => {
  const [text, setText] = useState(null);
  const commit = () => {
    if (text && valid(Number(text))) onCommit(Number(text));
    setText(null);
  };
  return (
    <TextField size="small" type="number" label={label} value={text ?? value} sx={{ width: 96 }} disabled={disabled}
      onChange={(e) => setText(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
  );
};

const DMDPrintController = () => {
  const { status, error, setError, act, refresh } = useSLM();
  const [models, setModels] = useState([]);
  const [sequences, setSequences] = useState([]);
  const [p, setP] = useStoredState("dmdPrint.params", DEFAULTS);
  // an old absolute Z is dangerous: forgotten when the browser tab closes
  const [zStartUm, setZStartUm] = useStoredState("dmdPrint.zStartUm", "", window.sessionStorage);
  const [step, setStep] = useStoredState("dmdPrint.step", 0);
  const [view, setView] = useStoredState("dmdPrint.view", "3d");
  const [showOverlay, setShowOverlay] = useStoredState("dmdPrint.overlay", true);
  const [field, setField] = useState(null);
  const [plan, setPlan] = useState(null);
  const [planError, setPlanError] = useState("");
  const [job, setJob] = useState({});
  const [layer, setLayer] = useState(0);
  const [tool, setTool] = useState("");
  const [frame, setFrame] = useState({ part: false });
  const [calibrating, setCalibrating] = useState(false);
  const [modelNonce, setModelNonce] = useState(0);
  const [drawn, setDrawn] = useState("");  // "text" or "test", once it is in the model store
  const [tryLayers, setTryLayers] = useState(1);
  const [zTry, setZTry] = useState(null);  // {from, now}: Z before and after the steps tried out
  const [nonce, setNonce] = useState(0);  // a new plan: new layer images
  const [advanced, setAdvanced] = useState(false);
  const [imageSize, setImageSize] = useState({ width: 0, height: 0 });
  const [layerSteps, setLayerSteps] = useState([]);  // of the layer on the slider
  const [cal, setCal] = useState(NOT_CALIBRATED);  // what was measured on prints
  const [marks, setMarks] = useState(null);  // points clicked on the camera image to measure a print, null = off

  const edit = useCallback((patch) => setP((old) => ({ ...old, ...patch })), [setP]);
  const reload = useCallback(async () => {
    const list = await api.apiPrintListModels();
    setModels(list);
    setSequences(await apiSLMListSequences());
    setP((old) => (list.some((m) => m.name === old.model) ? old : { ...old, ...PLACE, model: list[0]?.name || "" }));
  }, [setP]);
  useEffect(() => { act(reload); }, [act, reload]);
  useEffect(() => { act(api.apiPrintDarken); }, [act]);  // no UV light on the resin before the print
  useEffect(() => { api.apiPrintGetCalibration().then((c) => c && setCal(c)).catch(() => {}); }, []);
  const saveCal = async (patch) => setCal(await api.apiPrintSetCalibration({ ...cal, ...patch }));

  useEffect(() => {  // print status, fast while printing
    let alive = true;
    const poll = () => api.apiPrintGetStatus().then((s) => alive && setJob(s || {})).catch(() => {});
    poll();
    const id = setInterval(poll, job.running ? 400 : 2000);
    return () => { alive = false; clearInterval(id); };
  }, [job.running]);
  useEffect(() => { if (job.running) setLayer(job.layer || 0); }, [job.running, job.layer]);
  const adopted = useRef(null);  // t_start of the print whose parameters are shown, "own" while ours starts
  useEffect(() => {  // a print started elsewhere or before this page opened: show its parameters
    const r = job.running && job.request;
    if (!r || adopted.current === "own" || adopted.current === job.t_start) return;
    adopted.current = job.t_start;
    const known = Object.keys(DEFAULTS).filter((key) => key in r).map((key) => [key, r[key] ?? ""]);
    setP((old) => ({ ...(Boolean(r.lift) === old.lift ? old : switchMode(old)), ...Object.fromEntries(known),
      source: r.sequence ? "sequence" : "model" }));
    setZStartUm(r.zStartUm ?? "");
  }, [job, setP, setZStartUm]);

  const pixelSizeUm = num(p.pixelSizeUm) || 0;
  const calibration = status?.calibrated ? status.calibration?.time : "";
  useEffect(() => {  // the field: on opening, after a calibration, with another DMD pixel size
    const id = setTimeout(() => api.apiPrintGetField(pixelSizeUm).then(setField).catch((e) => setError(errText(e))), 300);
    return () => clearTimeout(id);
  }, [pixelSizeUm, calibration, setError]);

  const isModel = p.source !== "sequence";
  const isFile = p.source === "model";
  const isText = p.source === "text";
  const isTest = p.source === "test";
  const isPosts = p.source === "posts";
  const dmdPx = field?.dmd_px || [0, 0];
  const area = p.area || [0, 0, ...dmdPx];  // what prints: x0, y0, x1, y1 px of the DMD
  const [areaW, areaH] = [area[2] - area[0], area[3] - area[1]].map((v) => v * (field?.um_per_px || 0));
  const drawable = isText ? Boolean(p.text.trim()) && num(p.textY) > 0 && num(p.textZ) > 0 : (isTest || isPosts) && areaW > 0 && areaH > 0;
  const body = useMemo(() => ({
    model: isFile ? p.model : drawable && drawn === p.source ? DRAWN[drawn] : "", sequence: isModel ? "" : p.sequence,
    unitUm: isFile ? num(p.unitUm) : 1000, scale: isFile ? num(p.scale) : 1, stretch: isFile ? p.stretch : [1, 1, 1],
    mirror: p.mirror, tiltXDeg: num(p.tiltXDeg) || 0,
    tiltYDeg: num(p.tiltYDeg) || 0, rotationDeg: num(p.rotationDeg) || 0, offsetXUm: num(p.offsetXUm) || 0,
    offsetYUm: num(p.offsetYUm) || 0, pixelSizeUm, area: p.area || null, tiles: p.tiles && !p.lift,
    overlapUm: num(p.overlapUm) || 0, layerUm: isTest ? 1 : num(p.layerUm), zStartUm: num(zStartUm),
    zDirection: Number(p.zDirection), exposureMs: num(p.exposureMs), baseLayers: isTest ? 0 : num(p.baseLayers) || 0,
    baseExposureMs: num(p.baseExposureMs), waitMs: num(p.waitMs) || 0, pwm: num(p.pwm), returnZ: p.returnZ && !p.lift,
    raftLayers: isTest || !isModel ? 0 : num(p.raftLayers) || 0, raftUm: num(p.raftUm), raftMarginUm: num(p.raftMarginUm) || 0,
    lift: p.lift, ...(p.lift ? { ...Object.fromEntries(VAT.map((key) => [key, num(p[key]) || 0])), testGapUm: isTest ? num(p.layerUm) : 0 } : {}),
  }), [p, pixelSizeUm, zStartUm, drawn, drawable, isModel, isFile, isTest]);
  const ready = Boolean(body.model || body.sequence);
  const planned = useCallback((r) => {
    setPlan(r);
    setPlanError("");
    setNonce((n) => n + 1);
    setLayer((l) => Math.min(l, Math.max(0, r.layers - 1)));
  }, []);
  useEffect(() => {  // slice on every change (moves and lights nothing)
    if (!ready || job.running) return undefined;
    const id = setTimeout(() => api.apiPrintPlan(body).then(planned).catch((e) => setPlanError(errText(e))), 300);
    return () => clearTimeout(id);
  }, [body, field, modelNonce, ready, job.running, planned, cal]);
  useEffect(() => {  // what happens in the layer on the slider
    if (!plan || job.running) return undefined;
    let alive = true;
    api.apiPrintGetSteps(layer).then((r) => alive && setLayerSteps(r || [])).catch(() => alive && setLayerSteps([]));
    return () => { alive = false; };
  }, [plan, layer, job.running]);

  const draw = useCallback(async () => {  // the text or the test squares as an STL: sliced in ImSwitch like any other
    await api.apiPrintUploadModel(DRAWN[p.source], await (p.source === "text"
      ? textStl(p.text, num(p.textX), num(p.textY), num(p.textZ)) : (p.source === "test" ? testStl : postsStl)(areaW, areaH)));
    setDrawn(p.source);
    setModelNonce((n) => n + 1);
  }, [p.source, p.text, p.textX, p.textY, p.textZ, areaW, areaH]);
  useEffect(() => {
    if (!drawable || job.running) return undefined;
    const id = setTimeout(() => act(draw), 300);
    return () => clearTimeout(id);
  }, [drawable, draw, job.running, act]);

  const onStl = (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => act(async () => {
      const info = await api.apiPrintUploadModel(file.name.replace(/\.stl$/i, ""), reader.result);
      edit({ source: "model", model: info.name, ...(info.name === p.model ? {} : { ...PLACE, ...centre }) });
      await reload();
      setModelNonce((n) => n + 1);
    });
    reader.readAsDataURL(file);
  };
  const getZ = async () => {
    const z = Object.values((await apiPositionerControllerGetPositions()) || {})[0]?.Z;
    if (z == null) throw new Error("The stage does not say where Z is");
    return Number(z);
  };
  const takeCurrentZ = () => act(async () => {
    setZStartUm((await getZ()).toFixed(2));
    setZTry(null);
  });
  const tryZ = (dz) => act(async () => {  // a step the print would make, to see which way it goes
    const from = zTry?.from ?? await getZ();
    const { position } = await movePositionerXYZ({ z: dz, isAbsolute: false, isBlocking: true });
    setZTry({ from, now: position.Z });
  });
  const zBack = () => act(async () => {
    await movePositionerXYZ({ z: zTry.from, isBlocking: true });
    setZTry(null);
  });
  const onCamera = (x, y, w, h) => {  // a click on the live image: the part's centre goes there, or a point to measure
    const c = field?.camera_um;
    if (!c) return;
    const at = [0, 1].map((i) => +(c[0][i] + (x / w) * (c[1][i] - c[0][i]) + (y / h) * (c[3][i] - c[0][i])).toFixed(1));
    if (marks) setMarks([...(marks.length > 1 ? [] : marks), { um: at, x: x / w, y: y / h }]);
    else if (tool === "move" && !job.running) edit({ offsetXUm: at[0], offsetYUm: at[1] });
  };
  const measureArea = () => act(async () => {
    if (!window.confirm("Light the whole DMD for one camera image, to see where its light arrives? It is UV: do not look "
      + "into the beam. Something that shows the light, such as a fluorescent slide, has to be in focus.")) return;
    edit({ area: (await apiSLMMeasureArea()).area });
  });
  const toggleVat = () => {
    setP(switchMode);
    setZStartUm("");  // the focus on the glass is not where the film is
  };
  const start = () => act(async () => {
    if (drawable) await draw();  // what was typed last
    const r = await api.apiPrintPlan(body);  // as it is now: what is asked is what is printed
    planned(r);
    const z = (v) => v.toFixed(2);
    const aside = inTiles(r);
    const notes = r.warnings.map((w) => `\n\nNote: ${w}.`).join("");
    if (!window.confirm(r.lift ? `Print ${r.name}, ${layersOf(r)}, in the vat? `
      + `${r.axis} moves from ${z(r.z_now)} to the first layer at ${z(r.z_first)} µm, ${body.testGapUm ? "stays there for all of them"
        : `lifts the part by ${body.liftUm} µm after every layer (the last one is at ${z(r.z_end)})`} and ends at its highest, ${z(r.z_top)} µm. `
      + `The DMD's UV light exposes every layer.\n\n${VAT_RULES}${notes}` : `Print ${r.name}, ${layersOf(r)}${aside ? ` in ${nTiles(r)}` : ""}? `
      + `${r.axis} moves from ${z(r.z_now ?? r.z_start)} to the zero layer at ${z(r.z_start)}, then to ${z(r.z_end)} µm`
      + `${p.returnZ ? " and back to the zero layer" : ""}.${aside ? ` X and Y move for the tiles, ${r.axis} starts again for each.` : ""} `
      + `The DMD's UV light exposes every layer.${notes}`)) return;
    adopted.current = "own";  // the status may show it before this returns
    let s;
    try {
      s = await api.apiPrintStart({ ...body, zStartUm: r.z_start });
    } finally {
      adopted.current = s?.t_start;  // an empty zero layer stays "Z now": this print's Z may hit the next sample
    }
    setZTry(null);
    setJob(s);
  });
  const call = (fn) => act(async () => setJob(await fn()));

  const numField = (key, label, width = 110, extra = {}) => (
    <TextField size="small" type="number" label={label} value={p[key]} sx={{ width }} disabled={job.running}
      onChange={(e) => edit({ [key]: e.target.value })} {...extra} />
  );
  const fitButton = (patch) => (  // patch(k): what changes; k(v) = v as large as fits
    <Tooltip title="In the middle of the print area, 90 % of what it and the camera image have room for">
      <span>
        <Button size="small" variant="outlined" disabled={!plan?.fit_scale || job.running}
          onClick={() => edit({ ...patch((v) => +(v * plan.fit_scale).toPrecision(3)), ...centre })}>Fit to field</Button>
      </span>
    </Tooltip>
  );
  const shown = (job.running && job.plan) || plan;  // while printing: the print's plan, whoever started it
  const imgNonce = job.running ? `${nonce}.${job.t_start}` : nonce;
  const nRaft = shown?.raft_layers || 0;
  const layerZ = shown?.source !== "model" ? null
    : layer < nRaft ? (layer + 0.5) * shown.raft_um : raftUm(shown) + (layer - nRaft + 0.5) * shown.layer_um;
  const pwmNow = num(p.pwm) ?? status?.device?.light?.pwm;
  const light = p.lift ? suggestLight(cal, num(p.layerUm), body.raftLayers ? body.raftUm : num(p.layerUm), pwmNow) : null;
  const posts = postsSize(areaW, areaH);
  const stretched = isFile && p.stretch.some((v) => v !== 1);
  const resize = (i, v) => {  // a size typed in: all of the part, or only this side of it
    const k = v / plan.size_um[i];
    edit(p.linked ? { scale: +(body.scale * k).toPrecision(4) } : { stretch: p.stretch.map((old, j) => (j === i ? +(old * k).toPrecision(4) : old)) });
  };
  const dmd = sides(field?.dmd_um);
  const cam = sides(field?.camera_um);
  const centre = plan?.centre_um ? { offsetXUm: +plan.centre_um[0].toFixed(1) + 0, offsetYUm: +plan.centre_um[1].toFixed(1) + 0 } : CENTRE;
  // the DMD's middle from the camera image's (µm), and how much of the DMD the camera sees
  const aside = [0, 1].map((i) => (field?.camera_um ? -field.camera_um.reduce((sum, c) => sum + c[i], 0) / 4 : 0));
  const seen = field?.camera_area && ((field.camera_area[2] - field.camera_area[0]) * (field.camera_area[3] - field.camera_area[1])) / (dmdPx[0] * dmdPx[1]);
  // the layer's picture in DMD px and its tiles; as the stage is now, the tile that prints lies on the DMD
  const canvas = shown?.canvas || [0, 0, ...dmdPx];
  const tiles = shown?.tiles || [[0, 0]];
  const [tileX, tileY] = (job.running && tiles[job.tile]) || [0, 0];
  const lit = shown?.area || [0, 0, ...dmdPx];
  const litSize = { width: lit[2] - lit[0], height: lit[3] - lit[1] };
  // stream px per camera px as measured: right whoever started the stream with whatever subsampling
  const sub = field?.camera_px && imageSize.width ? field.camera_px[0] / imageSize.width : 1;
  const state = job.running ? (job.paused ? "paused" : job.phase) : job.stopped ? "stopped" : job.error ? "failed" : "finished";
  const row = { direction: "row", spacing: 1, alignItems: "center", flexWrap: "wrap", useFlexGap: true };

  const overlay = field?.display_to_camera && shown && imageSize.width ? (
    <Overlay imageSize={imageSize}>
      <defs>
        <filter id="dmdPrintTint" colorInterpolationFilters="sRGB">
          <feColorMatrix type="matrix" values="0 0 0 0 1  0 0 0 0 0.6  0 0 0 0 0.1  0.33 0.33 0.33 0 0" />
        </filter>
      </defs>
      <g aria-label="DMD on the camera image" transform={layerOnCamera(field.display_to_camera, sub)}>
        <image href={api.printLayerUrl(layer, 0, imgNonce)} x={canvas[0] - tileX} y={canvas[1] - tileY} width={canvas[2]} height={canvas[3]}
          preserveAspectRatio="none" filter="url(#dmdPrintTint)" opacity={0.65} style={{ imageRendering: "pixelated" }} />
        <rect width={dmdPx[0]} height={dmdPx[1]} fill="none" stroke="#ff9800" strokeDasharray="6 4" vectorEffect="non-scaling-stroke" />
        {p.area && <rect x={lit[0]} y={lit[1]} {...litSize} fill="none" stroke="#ff9800" vectorEffect="non-scaling-stroke" />}
      </g>
      {marks?.length > 0 && (
        <g aria-label="points to measure" stroke="#4dd0e1" strokeWidth={2}>
          {marks.length > 1 && <line x1={marks[0].x * imageSize.width} y1={marks[0].y * imageSize.height} x2={marks[1].x * imageSize.width} y2={marks[1].y * imageSize.height} vectorEffect="non-scaling-stroke" />}
          {marks.map((m, i) => <circle key={i} cx={m.x * imageSize.width} cy={m.y * imageSize.height} r={imageSize.width / 120} fill="none" vectorEffect="non-scaling-stroke" />)}
        </g>
      )}
    </Overlay>
  ) : null;

  const steps = [
    {
      label: "Camera ↔ DMD",
      done: field && !field.error,
      summary: field?.error ? "not calibrated" : dmd && `DMD ${dmd.map(um).join(" × ")} µm${pixelSizeUm ? ", set by hand" : ""}${p.area ? ", part of it prints" : ""}`,
      content: (
        <>
          {field?.error ? <Alert severity="warning">{field.error}</Alert> : dmd && (
            <Typography variant="body2">
              One DMD pixel is {field.um_per_px.toFixed(3)} µm.
              {cam && <><br />The camera sees {cam.map(um).join(" × ")} µm: {cam.map((v, i) => (v / dmd[i]).toFixed(2)).join(" × ")} of the DMD.</>}
              {seen != null && <><br />The DMD's middle is {um(Math.abs(aside[0]))} µm {aside[0] < 0 ? "left" : "right"} and {um(Math.abs(aside[1]))} µm {aside[1] < 0 ? "below" : "above"} the
                image's: {seen > 0.99 ? "all of it is in view" : `${Math.round(100 - 100 * seen)} % of it is out of view`}.</>}
              {status?.calibrated && <><br />Calibrated {status.calibration?.time}, {status.calibration?.residual_px?.toFixed(2)} px rms.</>}
            </Typography>
          )}
          <Button variant={field?.error ? "contained" : "outlined"} disabled={job.running} onClick={() => setCalibrating(true)}>Calibrate…</Button>
          {numField("pixelSizeUm", "µm per DMD px (0 = calibration)", "100%")}
          <Typography variant="body2" color="text.secondary">Print area: only these pixels of the DMD are lit.</Typography>
          <Stack {...row}>
            {["Left", "Top", "Right", "Bottom"].map((side, i) => (
              <SizeField key={side} label={`${side} px`} value={area[i]} valid={(v) => v >= 0} disabled={job.running || !field}
                onCommit={(v) => edit({ area: area.map((old, j) => (j === i ? Math.round(v) : old)) })} />
            ))}
          </Stack>
          <Stack {...row}>
            <Button size="small" variant="outlined" disabled={job.running} onClick={() => edit({ area: null })}>Whole DMD</Button>
            <Tooltip title="The largest area of the DMD that the camera sees">
              <span>
                <Button size="small" variant="outlined" disabled={job.running || !field?.camera_area} onClick={() => edit({ area: field.camera_area })}>Camera view</Button>
              </span>
            </Tooltip>
            <Tooltip title="Lights the DMD and finds where its light arrives on the camera image">
              <span>
                <Button size="small" variant="outlined" disabled={job.running || !status?.calibrated} onClick={measureArea}>Measure…</Button>
              </span>
            </Tooltip>
          </Stack>
        </>
      ),
    },
    {
      label: "Part",
      done: plan && plan.fits !== false,
      summary: isModel ? [isFile ? p.model : { text: "text", test: "test squares", posts: "posts" }[p.source], plan?.size_um && `${plan.size_um.map(um).join(" × ")} µm`].filter(Boolean).join(", ") : p.sequence,
      content: (
        <>
          <ToggleButtonGroup size="small" exclusive value={p.source} disabled={job.running}
            onChange={(e, v) => v && edit({ source: v, ...(DRAWN[v] ? { ...TURN, ...centre } : {}) })}>
            <ToggleButton value="model">STL</ToggleButton>
            <ToggleButton value="text">Text</ToggleButton>
            <ToggleButton value="test">Test</ToggleButton>
            <ToggleButton value="posts">Posts</ToggleButton>
            <ToggleButton value="sequence">Slices</ToggleButton>
          </ToggleButtonGroup>
          {isFile && (
            <Stack direction="row" spacing={1} alignItems="center">
              <FormControl size="small" sx={{ flex: 1 }}>
                <InputLabel>Model</InputLabel>
                <Select label="Model" value={models.some((m) => m.name === p.model) ? p.model : ""}
                  onChange={(e) => edit({ model: e.target.value, ...PLACE, ...centre })} disabled={job.running}>
                  {models.map((m) => <MenuItem key={m.name} value={m.name}>{m.name}</MenuItem>)}
                </Select>
              </FormControl>
              <Button size="small" variant="outlined" component="label" disabled={job.running}>
                Upload STL<input hidden type="file" accept=".stl" onChange={onStl} />
              </Button>
              <IconButton size="small" aria-label="delete the model" disabled={!p.model || job.running}
                onClick={() => act(async () => { await api.apiPrintDeleteModel(p.model); await reload(); })}>
                <DeleteIcon fontSize="small" />
              </IconButton>
            </Stack>
          )}
          {isText && (
            <>
              <TextField size="small" label="Text" multiline value={p.text} disabled={job.running} inputProps={{ maxLength: 200 }}
                onChange={(e) => edit({ text: e.target.value })} />
              <Stack {...row}>
                {numField("textX", "Width x µm", 104, { placeholder: "auto", InputLabelProps: { shrink: true } })}
                {numField("textY", "Letters y µm", 104)}
                {numField("textZ", "Height z µm", 104)}
                {fitButton((k) => ({ textX: num(p.textX) ? k(p.textX) : "", textY: k(p.textY) }))}
              </Stack>
            </>
          )}
          {isTest && (
            <Typography variant="body2">
              {TEST_LAYERS.length} squares, lit for {TEST_LAYERS.join(", ")} {p.lift ? "pictures" : "layers of 1 µm"}: {TEST_LAYERS.map((n) => n * body.exposureMs).join(", ")} ms
              of light. {p.lift ? `All at one height, ${p.layerUm} µm (the layer dz) above the film, with one lift at the end. Wash them. The first
              one that is firm with sharp edges shows the exposure of one layer: use that time as it is, not divided by the layers.`
                : "Print and wash them. The first one that stands firm with sharp edges shows how much light a spot needs in all."}
            </Typography>
          )}
          {isPosts && (
            <Typography variant="body2">
              Four posts {posts.x} × {posts.y} µm apart from middle to middle, {posts.z} µm high, with steps of 50 µm between them.
              Measured after the print (Calibrate the print, Size), they correct the size of all others.
            </Typography>
          )}
          {!isModel && (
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
              {isFile && (
                <Stack {...row}>
                  <FormControl size="small" sx={{ width: 80 }}>
                    <InputLabel>Unit</InputLabel>
                    <Select label="Unit" value={p.unitUm} onChange={(e) => edit({ unitUm: e.target.value })} disabled={job.running}>
                      <MenuItem value={1000}>mm</MenuItem>
                      <MenuItem value={1}>µm</MenuItem>
                    </Select>
                  </FormControl>
                  {numField("scale", "Scale", 96)}
                  {fitButton(() => ({ scale: +plan.fit_scale.toPrecision(3) }))}
                </Stack>
              )}
              {isFile && plan?.size_um && (
                <Stack {...row}>
                  {["x", "y", "z"].map((axis, i) => (
                    <SizeField key={axis} label={`Size ${axis} µm`} value={+plan.size_um[i].toFixed(2)} disabled={job.running}
                      onCommit={(v) => resize(i, v)} />
                  ))}
                  <Tooltip describeChild title="On: another size in x, y or z changes the whole part. Off: only that side of it, as it lies on the print">
                    <FormControlLabel label="Link x, y, z"
                      control={<Switch size="small" checked={p.linked} onChange={(e) => edit({ linked: e.target.checked })} disabled={job.running} />} />
                  </Tooltip>
                  {stretched && (
                    <Button size="small" sx={{ textTransform: "none" }} disabled={job.running} onClick={() => edit({ stretch: [1, 1, 1] })}>
                      Undo stretch {p.stretch.map((v) => +v.toFixed(3)).join(" × ")}
                    </Button>
                  )}
                </Stack>
              )}
              <Stack {...row}>
                {[["x", "tiltXDeg"], ["y", "tiltYDeg"], ["z", "rotationDeg"]].map(([axis, key]) => (
                  <Box key={axis} sx={{ display: "flex", alignItems: "center" }}>
                    {numField(key, `Turn ${axis} °`, 72)}
                    <Tooltip title={`90° more about ${axis}`}>
                      <span>
                        <IconButton size="small" aria-label={`90° about ${axis}`} disabled={job.running} onClick={() => edit(turn(body, axis, 90))}>
                          <Rotate90DegreesCcwIcon fontSize="small" />
                        </IconButton>
                      </span>
                    </Tooltip>
                  </Box>
                ))}
                <FormControlLabel label="Mirror"
                  control={<Switch size="small" checked={p.mirror} onChange={(e) => edit({ mirror: e.target.checked })} disabled={job.running} />} />
                <Button size="small" disabled={job.running} onClick={() => edit(TURN)}>As in the file</Button>
              </Stack>
              <Stack {...row}>
                {numField("offsetXUm", "Centre x µm", 92)}
                {numField("offsetYUm", "Centre y µm", 92)}
                <Button size="small" variant="outlined" disabled={job.running} onClick={() => edit(centre)}>Centre on {p.area ? "print area" : "DMD"}</Button>
              </Stack>
              {!p.lift && (
                <Stack {...row}>
                  <Tooltip describeChild title="A part larger than the print area: the stage moves X and Y from tile to tile, each is printed from the first layer to the last">
                    <FormControlLabel label="Print in tiles"
                      control={<Switch size="small" checked={p.tiles} onChange={(e) => edit({ tiles: e.target.checked })} disabled={job.running} />} />
                  </Tooltip>
                  {p.tiles && numField("overlapUm", "Overlap µm", 96)}
                  {p.tiles && plan?.fits && <Typography variant="body2">{inTiles(plan) ? nTiles(plan) : "fits without"}</Typography>}
                </Stack>
              )}
            </>
          )}
        </>
      ),
    },
    {
      label: "Layers and exposure",
      done: Boolean(plan),
      summary: shown && `${nRaft ? "raft, " : ""}${shown.layers - nRaft} × ${shown.layer_um} µm, ${p.exposureMs} ms each`,
      content: (
        <>
          <FormControlLabel label="Vat with film (lift between layers)"
            control={<Switch size="small" checked={p.lift} onChange={toggleVat} disabled={job.running} />} />
          {p.lift && <Alert severity="warning">{VAT_RULES}</Alert>}
          <Stack {...row}>
            {numField("layerUm", "Layer dz µm", 110, { disabled: job.running || (isTest && !p.lift) })}
            {numField("exposureMs", "Exposure ms", 120)}
            {numField("baseLayers", "Base layers", 110, { disabled: job.running || isTest })}
            {numField("baseExposureMs", "Base exposure ms", 140)}
            {numField("waitMs", "Wait after Z ms", 130)}
            {numField("pwm", "LED PWM", 100, { placeholder: "keep", InputLabelProps: { shrink: true } })}
          </Stack>
          {light && (light.exposureMs !== num(p.exposureMs) || light.baseExposureMs !== num(p.baseExposureMs)) && (
            <Button size="small" variant="outlined" sx={{ alignSelf: "flex-start", textTransform: "none" }} disabled={job.running} onClick={() => edit(light)}>
              Light as calibrated: {light.exposureMs} ms, base {light.baseExposureMs} ms
            </Button>
          )}
          {!isTest && isModel && (
            <Stack {...row}>
              <Tooltip describeChild title="Layers between the glass and the part, wider than it and without holes. They hold on the glass and get the base exposure and wait">
                <FormControlLabel label="Raft"
                  control={<Switch size="small" checked={num(p.raftLayers) > 0} onChange={(e) => edit({ raftLayers: e.target.checked ? 2 : 0 })} disabled={job.running} />} />
              </Tooltip>
              {num(p.raftLayers) > 0 && (
                <>
                  {numField("raftLayers", "Raft layers", 96)}
                  {numField("raftUm", "Raft layer µm", 116)}
                  {numField("raftMarginUm", "Wider by µm", 104)}
                </>
              )}
            </Stack>
          )}
          {p.lift && (
            <>
              <Stack {...row}>
                {numField("baseWaitMs", "Base wait ms", 130)}
                {numField("restMs", "Rest before lift ms", 150)}
                {numField("liftUm", "Lift µm", 100)}
                {numField("endLiftUm", "Last lift µm", 110)}
              </Stack>
              <Button size="small" sx={{ alignSelf: "flex-start" }} onClick={() => setAdvanced(!advanced)}>{advanced ? "Hide advanced" : "Advanced"}</Button>
              <Collapse in={advanced} unmountOnExit>
                <Stack {...row} sx={{ pt: 1 }}>
                  {numField("liftSpeedUmS", "Lift µm/s", 100)}
                  {numField("returnSpeedUmS", "Down µm/s", 100)}
                  {numField("approachUm", "Slow within µm", 130)}
                  {numField("approachSpeedUmS", "Slow µm/s", 100)}
                </Stack>
                <Typography variant="body2" color="text.secondary" sx={{ pt: 1 }}>
                  Slowly only while the glass is closer to the film than “Slow within”: then resin has to flow out from under all of it.
                  Once the part is higher, it goes down at full speed.
                </Typography>
              </Collapse>
            </>
          )}
          {p.lift ? <Typography variant="body2" color="text.secondary">
            A layer hardens in the gap between the film and the part, so each one needs its full exposure. A thinner layer needs less
            light, but not in proportion: below a certain amount nothing hardens at all. “Calibrate the print” measures both.
            The base layers hold the part on the glass: give them 3 to 10 times the light. They also wait longer, because the whole
            coverslip is close to the film: the resin takes about 2 s to flow out at 100 µm, 15 s at 50 µm and 4 min at 20 µm. A raft
            of 2 × 100 µm avoids that, and then thin layers are possible.
          </Typography> : <Typography variant="body2" color="text.secondary">
            The light of every layer passes through the whole drop, so it adds up{shown ? `: up to ${(shown.exposure_s / tiles.length).toFixed(2)} s
            at a spot that is lit in all layers` : ""}. Too much light closes gaps and leaves a skin around the part; with too little
            the part washes off. A start for clear resin under a 4x lens: 50 ms, no base layers. To find the right amount, print the
            test squares (Part, Test).
          </Typography>}
        </>
      ),
    },
    {
      label: "Zero layer",
      done: zStartUm !== "",
      summary: zStartUm === "" ? "Z as it is when the print starts" : `Z ${zStartUm} µm, next layer ${Number(p.zDirection) > 0 ? "+" : "−"}${p.layerUm} µm`,
      content: (
        <>
          <Typography variant="body2" color="text.secondary">
            {p.lift ? "Lower the printing plate slowly until it is in focus and just touches the film, and take that Z. The print goes from there back up towards home, so Z has to be homed first, before the vat is in."
              : "Focus on the surface the part grows on; a layer on the DMD helps to see it. Then take that Z."}
          </Typography>
          <HomeZ act={act} disabled={job.running} nonce={`${step}.${job.running}`} />
          <Stack {...row}>
            <Button size="small" variant="outlined" disabled={!plan || job.running} onClick={() => act(() => api.apiPrintShowLayer(layer))}>
              Show layer {layer + 1} on the DMD
            </Button>
          </Stack>
          {status?.backend === "network" && <LightCard status={status} act={act} />}
          <Stack {...row}>
            <TextField size="small" type="number" label="Zero layer Z µm" placeholder="current" InputLabelProps={{ shrink: true }}
              value={zStartUm} sx={{ width: 140 }} disabled={job.running} onChange={(e) => setZStartUm(e.target.value)} />
            <Button size="small" variant="outlined" onClick={takeCurrentZ} disabled={job.running}>Use current Z</Button>
            <FormControl size="small" sx={{ width: 110 }}>
              <InputLabel>Next layer</InputLabel>
              <Select label="Next layer" value={p.zDirection} onChange={(e) => edit({ zDirection: e.target.value })} disabled={job.running}>
                <MenuItem value={1}>Z + dz</MenuItem>
                <MenuItem value={-1}>Z − dz</MenuItem>
              </Select>
            </FormControl>
          </Stack>
          <Typography variant="body2" color="text.secondary">
            See which way that is. With the objective below: a part that stands on the glass needs the glass to come closer to the
            objective, one that hangs from above needs it to move away.
          </Typography>
          <Stack {...row}>
            <SizeField label="Layers" value={tryLayers} onCommit={setTryLayers} disabled={job.running} />
            {[1, -1].map((sign) => (
              <Button key={sign} size="small" variant="outlined" sx={{ textTransform: "none" }} disabled={job.running || !(body.layerUm > 0)}
                onClick={() => tryZ((sign * tryLayers * body.layerUm) / (plan?.z_scale || 1))}>
                Z {sign > 0 ? "+" : "−"} {+(tryLayers * body.layerUm).toFixed(2)} µm
              </Button>
            ))}
            <Button size="small" variant="outlined" disabled={job.running || !zTry} onClick={zBack}>Back</Button>
            {zTry && <Typography variant="caption">Z {zTry.now.toFixed(2)} µm, was {zTry.from.toFixed(2)}</Typography>}
          </Stack>
          {!p.lift && (
            <FormControlLabel label="Back to the zero layer after the print"
              control={<Switch size="small" checked={p.returnZ} onChange={(e) => edit({ returnZ: e.target.checked })} disabled={job.running} />} />
          )}
        </>
      ),
    },
    {
      label: "Calibrate the print",
      done: cal.z !== 1 && Boolean(cal.depthUm),
      summary: ["x", "y", "z"].map((axis) => `${axis} ${+cal[axis].toFixed(3)}`).join(", ") + (cal.depthUm ? `, light ${cal.depthUm} µm deep` : ""),
      content: (
        <PrintCalibration cal={cal} save={saveCal} p={p} edit={(patch) => edit({ ...patch, ...TURN, ...centre })} field={[areaW, areaH]}
          pwm={pwmNow} getZ={getZ} act={act} marks={marks} setMarks={setMarks} disabled={Boolean(job.running)} />
      ),
    },
  ];

  return (
    <Box sx={{ p: 1 }}>
      {error && <Alert severity="error" sx={{ mb: 1 }} onClose={() => setError("")}>{error}</Alert>}
      <Paper elevation={4} sx={{ p: 1.5, mb: 1, position: "sticky", top: 0, zIndex: 5 }}>
        <Stack {...row} spacing={1.5}>
          {!job.running && <Button variant="contained" color="secondary" startIcon={<PlayArrowIcon />} disabled={!plan || !ready || Boolean(planError)} onClick={start}>Print</Button>}
          {!job.running && job.request?.lift && (job.stopped || job.error) && (
            <Tooltip describeChild title={`The part may stick to the film: lifts it slowly, by ${job.request.liftUm} µm`}>
              <span><Button variant="outlined" startIcon={<VerticalAlignTopIcon />} disabled={Boolean(job.lifting)} onClick={() => call(api.apiPrintLiftPart)}>Lift the part</Button></span>
            </Tooltip>
          )}
          {job.running && !job.paused && !job.request?.testGapUm && <Tooltip describeChild title={job.request?.lift ? "After this layer, with the part lifted off the film" : "After the layer that is being exposed"}><Button variant="outlined" startIcon={<PauseIcon />} onClick={() => call(api.apiPrintPause)}>Pause</Button></Tooltip>}
          {job.running && job.paused && <Button variant="outlined" startIcon={<PlayArrowIcon />} onClick={() => call(api.apiPrintResume)}>Resume</Button>}
          {job.running && <Tooltip describeChild title="Light off at once"><Button variant="contained" color="error" startIcon={<StopIcon />} onClick={() => call(api.apiPrintStop)}>Stop</Button></Tooltip>}
          <Box sx={{ flex: 1, minWidth: 240 }}>
            {shown && ready && (
              <Typography variant="body2">
                {job.running && job.plan ? `printing ${job.name}: ` : ""}
                {layersOf(shown, "×")}{inTiles(shown) ? ` in ${nTiles(shown)}` : ""} · {shown.axis} {(shown.z_first ?? shown.z_start).toFixed(2)} → {shown.z_end.toFixed(2)} µm{shown.lift ? `, lifted up to ${shown.z_top.toFixed(2)}` : ""}
                · light {shown.exposure_s < 60 ? `${+shown.exposure_s.toFixed(2)} s` : fmtTime(shown.exposure_s)} · about {fmtTime(shown.estimated_s)} in all
              </Typography>
            )}
            {(job.running || job.finished) && (
              <Typography variant="body2" color="text.secondary">
                {job.running && !job.paused
                  ? `${state} · ${tiles.length > 1 ? `tile ${(job.tile || 0) + 1}/${tiles.length} · ` : ""}layer ${(job.layer || 0) + 1}/${shown?.layers ?? job.total}`
                  : `${job.running ? "" : "last print: "}${state} after ${job.done || 0}/${job.total} layers`}
                {job.z != null ? ` · Z ${job.z.toFixed(2)} µm` : ""}{job.running ? ` · ${fmtTime(job.remaining_s)} left` : ""}
              </Typography>
            )}
          </Box>
        </Stack>
        {job.running && <LinearProgress variant="determinate" value={(100 * (job.done || 0)) / Math.max(1, job.total)} sx={{ mt: 1 }} />}
        {job.error && <Alert severity="error" sx={{ mt: 1 }}>{job.error}</Alert>}
        {planError && !job.running && <Alert severity="info" sx={{ mt: 1 }}>{planError}</Alert>}
        {!planError && shown?.warnings.map((w) => <Alert key={w} severity="warning" sx={{ mt: 1 }}>{w}</Alert>)}
      </Paper>

      <Grid container spacing={1}>
        <Grid item xs={12} md={4} lg={3}>
          <Paper sx={{ p: 1.5 }}>
            <Stepper nonLinear orientation="vertical" activeStep={step}>
              {steps.map(({ label, done, summary, content }, i) => (
                <Step key={label} completed={Boolean(done)}>
                  <StepButton onClick={() => setStep(i)}
                    optional={<Typography variant="caption" color="text.secondary">{summary}</Typography>}>{label}</StepButton>
                  <StepContent><Stack spacing={1.5} sx={{ pt: 1 }} alignItems="stretch">{content}</Stack></StepContent>
                </Step>
              ))}
            </Stepper>
          </Paper>
        </Grid>

        <Grid item xs={12} md={8} lg={5}>
          <Paper sx={{ p: 1 }}>
            <Stack {...row} sx={{ mb: 1 }}>
              <ToggleButtonGroup size="small" exclusive value={view} onChange={(e, v) => v && setView(v)}>
                <ToggleButton value="3d">3D</ToggleButton>
                <ToggleButton value="top">Top (XY)</ToggleButton>
                <ToggleButton value="front">Front (XZ)</ToggleButton>
                <ToggleButton value="side">Side (YZ)</ToggleButton>
              </ToggleButtonGroup>
              <Button size="small" onClick={() => setFrame({ part: false })}>See all</Button>
              <Button size="small" onClick={() => setFrame({ part: true })} disabled={!isModel}>See the part</Button>
              <ToggleButtonGroup size="small" exclusive value={tool} onChange={(e, v) => setTool(v || "")} disabled={!isModel || job.running}>
                <ToggleButton value="move">Move</ToggleButton>
                <ToggleButton value="rotate">Turn</ToggleButton>
                <ToggleButton value="flat">Lay flat</ToggleButton>
              </ToggleButtonGroup>
            </Stack>
            <PrintScene modelUrl={body.model ? api.printModelFileUrl(body.model, modelNonce) : ""} place={body}
              field={field} tiles={shown?.tiles_um} layerZ={layerZ} view={view} fits={shown?.fits} frame={frame}
              raftUm={raftUm(shown)} raftMarginUm={body.raftMarginUm}
              tool={isModel && !job.running ? tool : ""} onPlace={edit} height="max(400px, calc(100vh - 360px))" />
            <Typography variant="caption" color="text.secondary" component="div">
              {TOOLS[tool]} 0 is the DMD's centre, x right and y up as on the camera. Orange: DMD and tiles, dashed: camera image.
            </Typography>
            {shown && (
              <Stack direction="row" spacing={2} alignItems="center" sx={{ mt: 1, pr: 1 }}>
                <Typography variant="caption" sx={{ minWidth: 150 }}>
                  Layer {layer + 1}/{shown.layers}{layerZ != null ? ` · z ${layerZ.toFixed(2)} µm` : ""}
                </Typography>
                <Slider size="small" min={0} max={Math.max(0, shown.layers - 1)} value={Math.min(layer, shown.layers - 1)}
                  onChange={(e, v) => setLayer(v)} disabled={job.running} />
              </Stack>
            )}
          </Paper>
          {ready && <PrintProcess job={job} plan={shown} layer={layer} planned={layerSteps} />}
        </Grid>

        <Grid item xs={12} lg={4}>
          <Paper sx={{ p: 1 }}>
            <Box sx={{ position: "relative", width: "100%", aspectRatio: imageSize.width ? `${imageSize.width} / ${imageSize.height}` : "16 / 10" }}>
              <Box sx={{ position: "absolute", inset: 0 }}>
                {!calibrating && (
                  <LiveViewControlWrapper fill onClick={onCamera} onImageLoad={(w, h) => setImageSize({ width: w, height: h })}
                    overlayContent={showOverlay ? overlay : null} enableStageMovement={false} enableZoomPan={false} />
                )}
              </Box>
            </Box>
            {field?.display_to_camera ? (
              <>
                <FormControlLabel label="Layer on the camera image" sx={{ display: "flex" }}
                  control={<Switch size="small" checked={showOverlay} onChange={(e) => setShowOverlay(e.target.checked)} />} />
                {showOverlay && (
                  <Typography variant="caption" color="text.secondary">Orange: where the layer's light falls; dashed: the DMD's edge{p.area ? "; solid: the print area" : ""}.</Typography>
                )}
              </>
            ) : (
              <Typography variant="caption" color="text.secondary">Calibrate the camera to the DMD to see the layer on the camera image.</Typography>
            )}
            {shown && (
              <>
                <Typography variant="caption" sx={{ display: "block", mt: 1 }}>Layer {layer + 1} on the DMD{tiles.length > 1 ? ", tile by tile" : ""}</Typography>
                <Box component="svg" role="img" aria-label={`layer ${layer + 1}`} viewBox={canvas.join(" ")}
                  sx={{ display: "block", width: "100%", bgcolor: "#000", border: "1px solid #444" }}>
                  <image href={api.printLayerUrl(layer, 480, imgNonce)} x={canvas[0]} y={canvas[1]} width={canvas[2]} height={canvas[3]}
                    preserveAspectRatio="none" style={{ imageRendering: "pixelated" }} />
                  {tiles.length > 1 && tiles.map(([x, y], i) => (
                    <rect key={`${x},${y}`} x={lit[0] + x} y={lit[1] + y} {...litSize} fill="none" stroke="#ff9800"
                      strokeWidth={job.running && i === job.tile ? 3 : 1} vectorEffect="non-scaling-stroke" />
                  ))}
                </Box>
              </>
            )}
          </Paper>
        </Grid>
      </Grid>

      <Dialog open={calibrating} onClose={() => setCalibrating(false)} fullWidth maxWidth="lg">
        <DialogTitle sx={{ display: "flex", justifyContent: "space-between" }}>
          Calibrate the camera to the DMD
          <IconButton aria-label="close" onClick={() => setCalibrating(false)}><CloseIcon /></IconButton>
        </DialogTitle>
        <DialogContent>
          {error && <Alert severity="error" sx={{ mb: 1 }} onClose={() => setError("")}>{error}</Alert>}
          {status?.backend === "network" && <LightCard status={status} act={act} />}
          <CalibrateTab status={status} act={act} refresh={refresh} />
        </DialogContent>
      </Dialog>
    </Box>
  );
};

export default DMDPrintController;

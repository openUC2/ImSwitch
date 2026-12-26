// src/components/FrameCalibrationApp.jsx
//
// One-button FRAME calibration (backend: FrameCalibrationController). Put the
// FRAME calibration plate in the holder (well-label side up, A1 notch at the
// stage origin), press Start. The map shows the plate in stage coordinates,
// where the microscope looks right now (red cross) and every position the
// routine visited; the step list says what it is doing and why a step failed.
import React, { useCallback, useEffect, useRef, useState } from "react";
import { useSelector } from "react-redux";
import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Checkbox,
  Chip,
  Dialog,
  FormControlLabel,
  Grid,
  LinearProgress,
  MenuItem,
  Paper,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableRow,
  TextField,
  Tooltip,
  Typography,
} from "@mui/material";
import LiveViewControlWrapper from "../axon/LiveViewControlWrapper";
import CameraSettingsDialog from "./CameraSettingsDialog";
import DetectorStreamToggle from "./DetectorStreamToggle.jsx";
import LensProtectionNote from "./objective/LensProtectionNote.jsx";
import * as positionSlice from "../state/slices/PositionSlice";
import {
  apiFrameCalibrationAnswer,
  apiFrameCalibrationContinue,
  apiFrameCalibrationGetFigure,
  apiFrameCalibrationGetFigures,
  apiFrameCalibrationGetPlate,
  apiFrameCalibrationGetReportPdf,
  apiFrameCalibrationGetReportZip,
  apiFrameCalibrationGetSettings,
  apiFrameCalibrationGetStatus,
  apiFrameCalibrationMoveToLandmark,
  apiFrameCalibrationSetSettings,
  apiFrameCalibrationStart,
  apiFrameCalibrationStop,
} from "../backendapi/apiFrameCalibrationController";
import { useT } from "../i18n";

const STEP_COLOR = { ok: "success", warn: "warning", failed: "error", running: "info", aborted: "error" };
const TRACE_COLOR = { tile: "#5b8def", via: "#ffd54f", edge: "#ff7043", overview: "#b39ddb", axes: "#4db6ac", tilt: "#f06292" };
const ACTIVE = ["running", "waiting"];

// Settings shown in the UI (all of them are stored in the setup JSON).
const FIELDS = [
  ["searchRadiusUm", "Search radius (µm)"],
  ["searchRadius2Um", "Search radius 2nd objective (µm)"],
  ["focusSearchUm", "Focus search from home (µm)"],
  ["focusStepUm", "Focus step (µm)"],
  ["viaExposureFactor", "Via exposure (× live exposure)"],
  ["minExposureMs", "Shortest exposure (ms; less gain below)"],
  ["tiltSearchUm", "Z tilt: focus window per point (± µm)"],
  ["illumination", "Light source"],
  ["illuminationValue", "Light value (0 = keep)"],
  ["overviewIlluminationValue", "Light for overview camera (room light)"],
  ["overviewExposureMs", "Overview exposure at full light (ms)"],
  ["travelMaxUm", "Travel probe: max distance from home (µm)"],
  ["travelMarginUm", "Travel limit margin inside the end switch (µm)"],
  ["zProbeUm", "Z direction check: move off the end switch (µm)"],
  ["focusCeilingMarginUm", "Focus ceiling: margin beyond the nearest focus (µm)"],
];
const FLAGS = [
  ["maxGain", "Maximum camera gain during the run"],
  ["autoExposure", "Set the camera exposure automatically"],
  ["homeTurret", "Home turret"],
  ["measureTravel", "Measure X/Y travel range (drives to the far end switches)"],
  ["secondObjective", "Second objective"],
  ["placementCheck", "Placement check"],
  ["measureTilt", "Z tilt: measure the focus plane, re-sync the Z lifts if > 50 µm apart"],
  ["measureBacklash", "Measure backlash"],
  ["setFocusGuard", "Store the Z direction and the focus ceiling (every interface stops there)"],
  ["applyBacklash", "Apply backlash"],
  ["manualFocusFallback", "Ask me when autofocus fails"],
];

function PlateMap({ plate, trace, stage, placement }) {
  const ref = useRef(null);
  useEffect(() => {
    const c = ref.current;
    if (!c || !plate) return;
    const ctx = c.getContext("2d");
    const margin = 8000;
    const s = Math.min((c.width - 20) / (plate.size[0] + 2 * margin), (c.height - 20) / (plate.size[1] + 2 * margin));
    const X = (x) => 10 + (x + margin) * s;
    const Y = (y) => 10 + (y + margin) * s;
    ctx.fillStyle = "#101820";
    ctx.fillRect(0, 0, c.width, c.height);

    const outline = (pts, color, dash) => {
      ctx.strokeStyle = color;
      ctx.setLineDash(dash);
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
      ctx.closePath();
      ctx.stroke();
      ctx.setLineDash([]);
    };
    outline(plate.outline, "#78909c", placement ? [6, 4] : []);
    if (placement) {
      // measured pose: rotated about the via (the offset anchor)
      const t = (placement.rotationDeg * Math.PI) / 180;
      const [vx, vy] = plate.via;
      const rot = ([x, y]) => [vx + (x - vx) * Math.cos(t) - (y - vy) * Math.sin(t), vy + (x - vx) * Math.sin(t) + (y - vy) * Math.cos(t)];
      outline(plate.outline.map(rot), Math.abs(placement.rotationDeg) > 0.3 ? "#ff7043" : "#66bb6a", []);
    }
    // landmarks: the plate's holes, or the insert's slide slots (loaded ones filled) and pinholes
    ctx.strokeStyle = "#cfd8dc";
    if (plate.roundHole) {
      ctx.beginPath();
      ctx.arc(X(plate.roundHole[0]), Y(plate.roundHole[1]), (plate.roundHoleDiameter / 2) * s, 0, 2 * Math.PI);
      ctx.stroke();
      const [rw, rh] = plate.rectHoleSize;
      ctx.strokeRect(X(plate.rectHole[0] - rw / 2), Y(plate.rectHole[1] - rh / 2), rw * s, rh * s);
    }
    (plate.slides || []).forEach(([cx, cy], i) => {
      const [sw, sh] = plate.slideSize;
      if ((plate.loadedSlots || []).includes(i + 1)) {
        ctx.fillStyle = "#263238";
        ctx.fillRect(X(cx - sw / 2), Y(cy - sh / 2), sw * s, sh * s);
      }
      ctx.strokeRect(X(cx - sw / 2), Y(cy - sh / 2), sw * s, sh * s);
    });
    ctx.fillStyle = "#cfd8dc";
    (plate.pinholes || []).forEach(([x, y]) => {
      ctx.beginPath();
      ctx.arc(X(x), Y(y), 2, 0, 2 * Math.PI);
      ctx.fill();
    });
    // measured pinholes (placement check), and on each slide which end the 0.2 mm one is at
    ctx.strokeStyle = "#66bb6a";
    Object.values(placement?.pinholes || {}).forEach(({ plate: [x, y] }) => {
      ctx.beginPath();
      ctx.arc(X(x), Y(y), 4, 0, 2 * Math.PI);
      ctx.stroke();
    });
    ctx.fillStyle = "#66bb6a";
    ctx.font = "bold 11px sans-serif";
    Object.entries(placement?.slides || {}).forEach(([slot, v]) => {
      const [cx, cy] = (plate.slides || [])[Number(slot) - 1] || [];
      if (cx == null) return;
      const ySmall = cy + (v.smallEnd === "-y" ? -19000 : 19000);
      ctx.fillText("0.2", X(cx) + 6, Y(ySmall) + 4);
      ctx.fillText("0.4", X(cx) + 6, Y(2 * cy - ySmall) + 4);
    });
    ctx.fillStyle = "#ffd54f";
    ctx.beginPath();
    ctx.arc(X(plate.via[0]), Y(plate.via[1]), 3, 0, 2 * Math.PI);
    ctx.fill();
    // stage axes and origin
    ctx.fillStyle = "#90a4ae";
    ctx.font = "11px sans-serif";
    ctx.fillText("0,0", X(0) + 3, Y(0) - 3);
    ctx.fillText("+x →", X(plate.size[0]) - 30, Y(0) - 3);
    ctx.fillText("+y ↓", X(0) - 30, Y(plate.size[1]));
    // visited positions
    (trace || []).forEach((p) => {
      ctx.fillStyle = TRACE_COLOR[p.kind] || "#888";
      ctx.fillRect(X(p.x) - 1.5, Y(p.y) - 1.5, 3, 3);
    });
    // where the objective looks now
    if (stage && Number.isFinite(stage.x) && Number.isFinite(stage.y)) {
      ctx.strokeStyle = "#ff1744";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(X(stage.x) - 8, Y(stage.y));
      ctx.lineTo(X(stage.x) + 8, Y(stage.y));
      ctx.moveTo(X(stage.x), Y(stage.y) - 8);
      ctx.lineTo(X(stage.x), Y(stage.y) + 8);
      ctx.stroke();
      ctx.lineWidth = 1;
    }
  }, [plate, trace, stage, placement]);
  return <canvas ref={ref} width={640} height={440} style={{ width: "100%", height: "auto", display: "block" }} />;
}

const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : "–");

// Buttons that drive X/Y to the target's landmarks (the slides: pinholes Left/Right 1..3,
// numbered top to bottom on the map; the plate: via and holes), to check a calibration by
// eye. Z stays. Positions are plate coordinates; measured ones after a placement check.
function GoToLandmarks({ landmarks, disabled, onError }) {
  const t = useT();
  const [moving, setMoving] = useState("");
  const names = Object.keys(landmarks || {});
  if (!names.length) return null;
  const groups = {};
  names.forEach((n) => {
    const m = /^(Left|Right) (\d+)$/.exec(n);
    const side = m && (m[1] === "Left" ? t("Left:") : t("Right:"));
    (groups[side || ""] ||= []).push({ name: n, label: m ? m[2] : t(n), title: m ? `${side} ${m[2]}` : t(n) });
  });
  const go = async (name) => {
    setMoving(name);
    try {
      const r = await apiFrameCalibrationMoveToLandmark(name);
      if (r && r.success === false) onError(r.error);
    } catch (e) {
      onError(t("Move to {name} failed: {message}", { name, message: e.response?.data?.detail || e.message || e }));
    } finally {
      setMoving("");
    }
  };
  return (
    <Box sx={{ mt: 1 }}>
      <Typography variant="caption" color="text.secondary" display="block">
        {t("Go to (X/Y only, Z stays). Pinholes numbered from the top of the map.")}
      </Typography>
      {Object.entries(groups).map(([group, list]) => (
        <Stack key={group || "plate"} direction="row" spacing={0.5} alignItems="center" sx={{ mt: 0.5 }} flexWrap="wrap">
          {group && <Typography variant="body2" sx={{ minWidth: 48 }}>{group}</Typography>}
          {list.map(({ name, label, title }) => {
            const lm = landmarks[name];
            const where = `(${fmt(lm.x, 0)}, ${fmt(lm.y, 0)}) µm, ${lm.measured ? t("measured") : t("nominal")}`
              + (lm.diameterUm ? `, ⌀ ${fmt(lm.diameterUm, 0)} µm` : "");
            return (
              <Tooltip key={name} title={`${title} · ${where}`}>
                <span>
                  <Button size="small" variant={moving === name ? "contained" : "outlined"} disabled={disabled || !!moving}
                    onClick={() => go(name)} sx={{ minWidth: 40 }}>
                    {label}
                  </Button>
                </span>
              </Tooltip>
            );
          })}
        </Stack>
      ))}
    </Box>
  );
}

// Report figures of the running or last run: the image with what was expected (yellow)
// and what was measured (green). Refetched when the backend adds figures or a run starts.
function ReportFigures({ nFigures, runKey, onError }) {
  const t = useT();
  const [figures, setFigures] = useState([]);
  const [urls, setUrls] = useState({});
  const [open, setOpen] = useState(null);
  const urlsRef = useRef({});

  useEffect(() => {           // new run: drop the old images
    Object.values(urlsRef.current).forEach((u) => URL.revokeObjectURL(u));
    urlsRef.current = {};
    setUrls({});
    setFigures([]);
  }, [runKey]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const list = await apiFrameCalibrationGetFigures();
        if (cancelled) return;
        setFigures(list || []);
        for (const f of list || []) {
          if (urlsRef.current[f.id]) continue;
          const blob = await apiFrameCalibrationGetFigure(f.id);
          if (cancelled) return;
          urlsRef.current[f.id] = URL.createObjectURL(blob);
          setUrls({ ...urlsRef.current });
        }
      } catch (e) {
        onError(t("Report figures not available: {message}", { message: e.message || e }));
      }
    })();
    return () => { cancelled = true; };
  }, [nFigures, runKey, onError, t]);

  if (!figures.length) return <Typography variant="body2" color="text.secondary">{t("No figures yet - they appear while the calibration runs.")}</Typography>;
  const shown = figures.find((f) => f.id === open);
  return (
    <>
      <Grid container spacing={1}>
        {figures.map((f) => (
          <Grid item xs={12} sm={6} lg={4} key={f.id}>
            <Card variant="outlined" sx={{ height: "100%" }}>
              {urls[f.id] && (
                <Box component="img" src={urls[f.id]} alt={f.title} onClick={() => setOpen(f.id)}
                  sx={{ width: "100%", display: "block", cursor: "zoom-in", bgcolor: "black" }} />
              )}
              <CardContent sx={{ p: 1, "&:last-child": { pb: 1 } }}>
                <Stack direction="row" spacing={1} alignItems="center" sx={{ mb: 0.5 }}>
                  {f.ok != null && <Chip size="small" label={f.ok ? t("ok") : t("failed")} color={f.ok ? "success" : "error"} />}
                  <Typography variant="subtitle2">{f.title}</Typography>
                </Stack>
                {f.expected && <Typography variant="caption" display="block" sx={{ color: "#b58900" }}>{t("Expected: {expected}", { expected: f.expected })}</Typography>}
                {f.measured && <Typography variant="caption" display="block" sx={{ color: "success.main" }}>{t("Measured: {measured}", { measured: f.measured })}</Typography>}
              </CardContent>
            </Card>
          </Grid>
        ))}
      </Grid>
      <Dialog open={!!shown} onClose={() => setOpen(null)} maxWidth="lg">
        {shown && urls[shown.id] && <Box component="img" src={urls[shown.id]} alt={shown.title} sx={{ maxWidth: "100%" }} onClick={() => setOpen(null)} />}
      </Dialog>
    </>
  );
}

function Results({ result }) {
  const t = useT();
  if (!result) return <Typography variant="body2" color="text.secondary">{t("No calibration stored yet.")}</Typography>;
  const rows = [];
  Object.entries(result.objectives || {}).forEach(([slot, o]) => {
    const m = o.metrics || {};
    rows.push([t("Objective {slot}", { slot }), t("{x} × {y} µm/px, rotation {rotation}°, shear {shear}°, residual {residual} px, focus Z {z} µm", {
      x: fmt(m.scale_x_um_per_pixel, 4), y: fmt(m.scale_y_um_per_pixel, 4), rotation: fmt(m.rotation_deg),
      shear: fmt(m.shear_deg), residual: fmt(o.rmsPx), z: fmt(o.z, 0),
    })]);
  });
  if (result.offset) rows.push([t("Stage offset"), `(${fmt(result.offset.offset[0], 0)}, ${fmt(result.offset.offset[1], 0)}) µm`]);
  if (result.placement) {
    const p = result.placement;
    rows.push([t("Placement"), [
      t("rotation {deg}°", { deg: fmt(p.rotationDeg) }),
      p.rectSize && t("rect hole {w} × {h} µm", { w: fmt(p.rectSize[0], 0), h: fmt(p.rectSize[1], 0) }),
      p.pinholes && t("stage scale over 90 mm {scale}", { scale: fmt(p.baselineScale, 5) }),
    ].filter(Boolean).join(", ")]);
    Object.entries(p.slides || {}).forEach(([slot, v]) => rows.push([t("Slide in slot {slot}", { slot }),
      v.smallEnd === "-y"
        ? t("0.2 mm pinhole towards {end} (top of the map), rotation in the slot {deg}°", { end: v.smallEnd, deg: fmt(v.rotationDeg) })
        : t("0.2 mm pinhole towards {end} (bottom of the map), rotation in the slot {deg}°", { end: v.smallEnd, deg: fmt(v.rotationDeg) })]));
  }
  if (result.backlash) rows.push([t("Backlash"), t("X {x} µm, Y {y} µm (measured, not applied)", { x: fmt(result.backlash.X, 1), y: fmt(result.backlash.Y, 1) })]);
  if (result.tilt) {
    const tilt = result.tilt.after || result.tilt.before;
    rows.push([t("Z tilt"), [
      t("slope X {x}, Y {y} µm/mm; Z lifts {um} µm apart", { x: fmt(tilt.slopeXUmPerMm), y: fmt(tilt.slopeYUmPerMm), um: fmt(tilt.liftDifferenceUm, 0) }),
      result.tilt.after && t("after the Z-Stage Sync (before {um} µm)", { um: fmt(result.tilt.before.liftDifferenceUm, 0) }),
      `- ${tilt.advice}`,
    ].filter(Boolean).join(" ")]);
  }
  if (result.parfocal) rows.push([t("Parfocal offset"), t("{um} µm, both objectives focused at ({x}, {y}) µm", { um: fmt(result.parfocal.dzUm, 1), x: fmt(result.parfocal.atUm[0], 0), y: fmt(result.parfocal.atUm[1], 0) })]);
  if (result.xyOffsets) rows.push([t("Parcentricity"), result.xyOffsets.map((o, i) => `${t("slot {n}", { n: i })}: (${fmt(o[0], 1)}, ${fmt(o[1], 1)})`).join(", ") + " µm"]);
  if (result.overview) rows.push([t("Overview camera"), t("homography from {n} points, residual {px} px", { n: result.overview.nPoints, px: fmt(result.overview.rmsPx) })]);
  if (Number.isFinite(result.verifyUm)) rows.push([t("Re-find via"), t("{um} µm from image centre", { um: fmt(result.verifyUm, 1) })]);
  if (result.focusGuard) rows.push([t("Focus guard"), t("towards the sample: {direction} ({source}); ceiling Z {z} µm, device frame (nearest focus + {margin} µm)", {
    direction: result.focusGuard.zTowardSample === "positive" ? "+Z" : "-Z", source: result.focusGuard.source,
    z: fmt(result.focusGuard.focusCeilingZ, 0), margin: fmt(result.focusGuard.marginUm, 0),
  })]);
  return (
    <Table size="small">
      <TableBody>
        <TableRow><TableCell colSpan={2}><Typography variant="caption">{result.timestamp} · {result.detector}{result.target ? ` · ${t("target: {name}", { name: result.target })}` : ""}</Typography></TableCell></TableRow>
        {rows.map(([k, v]) => (
          <TableRow key={k}><TableCell sx={{ whiteSpace: "nowrap" }}>{k}</TableCell><TableCell>{v}</TableCell></TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

export default function FrameCalibrationApp() {
  const t = useT();
  const position = useSelector(positionSlice.getPositionState);
  const [plate, setPlate] = useState(null);
  const [status, setStatus] = useState(null);
  const [settings, setSettings] = useState(null);
  const [error, setError] = useState("");
  const [cameraOpen, setCameraOpen] = useState(false);   // exposure/gain: the preflight needs a lit frame

  const refresh = useCallback(async () => {
    try {
      setStatus(await apiFrameCalibrationGetStatus());
    } catch (e) {
      setError(t("Backend not reachable: {message}", { message: e.message || e }));
    }
  }, [t]);

  useEffect(() => {
    (async () => {
      try {
        setPlate(await apiFrameCalibrationGetPlate());
        setSettings(await apiFrameCalibrationGetSettings());
      } catch (e) {
        setError(t("FrameCalibrationController not available: {message}", { message: e.message || e }));
      }
      refresh();
    })();
  }, [refresh, t]);

  const active = ACTIVE.includes(status?.state);
  useEffect(() => {
    if (!active) return undefined;
    const t = setInterval(refresh, 1000);
    return () => clearInterval(t);
  }, [active, refresh]);

  // a finished run may have measured the pinholes: the go-to buttons use those positions
  const wasActive = useRef(false);
  useEffect(() => {
    if (wasActive.current && !active) apiFrameCalibrationGetPlate().then(setPlate).catch(() => {});
    wasActive.current = active;
  }, [active]);

  const saveSetting = async (key, value) => {
    setSettings((s) => ({ ...s, [key]: value }));
    try {
      setSettings(await apiFrameCalibrationSetSettings({ [key]: value }));
      if (key === "target") setPlate(await apiFrameCalibrationGetPlate());     // the map shows the selected target
    } catch (e) {
      setError(t("Could not save setting: {message}", { message: e.message || e }));
    }
  };

  const download = async (fetcher, name) => {
    try {
      const blob = await fetcher();
      if (blob.type && blob.type.includes("json")) {      // the backend answered with an error
        setError(JSON.parse(await blob.text()).error || t("Download failed"));
        return;
      }
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = name;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    } catch (e) {
      setError(t("Download failed: {message}", { message: e.message || e }));
    }
  };
  const runName = `frame_calibration_${(status?.startedAt || "").replace(/[^0-9]/g, "")}`;
  const onFigureError = useCallback((msg) => setError(msg), []);

  const start = async () => {
    setError("");
    const r = await apiFrameCalibrationStart();
    if (r && r.success === false) setError(r.error);
    refresh();
  };

  const steps = status?.steps || [];
  const done = steps.filter((s) => !["pending", "running"].includes(s.status)).length;
  const preflightFailed = steps.find((s) => s.name === "preflight")?.status === "failed";
  const cameraButton = (
    <Button color="inherit" size="small" onClick={() => setCameraOpen(true)}>{t("Camera settings")}</Button>
  );

  return (
    <Box sx={{ p: 2 }}>
      <Typography variant="h5" gutterBottom>{t("FRAME Calibration")}</Typography>
      <Typography variant="body2" color="text.secondary" paragraph>
        {settings?.target === "slides"
          ? t("Put the 4-slide insert in the stage with a pinhole slide in the leftmost (1) and the rightmost (4) slot, pushed against the stops, and press Start. The microscope homes, finds slot 1's middle (0.3 mm) pinhole, calibrates pixel size, rotation and shear of the camera for each objective, the stage offset and the offset between the objectives, checks the insert rotation and the stage scale with the other pinholes, and stores everything in the setup file. The overview camera is not calibrated with the slides.")
          : t("Put the FRAME calibration plate in the holder — well-label side up, A1 notch in the stage-origin corner — and press Start. The microscope homes, finds the plate, calibrates pixel size, rotation and shear of the camera for each objective, the stage offset, the offset between the objectives and the overview camera, and stores everything in the setup file.")}
      </Typography>
      {error && <Alert severity="error" sx={{ mb: 2 }} onClose={() => setError("")}>{error}</Alert>}
      {status && ["finished", "failed", "aborted"].includes(status.state) && (
        <Alert severity={status.state === "finished" ? (/warnings|failed/.test(status.message) ? "warning" : "success") : "error"} sx={{ mb: 2 }}
          action={preflightFailed ? cameraButton : undefined}>
          {t(status.message)}{status.reportDir ? ` — ${t("report:")} ${status.reportDir}` : ""}
        </Alert>
      )}

      {!active && <LensProtectionNote sx={{ mb: 2 }} />}

      <Stack direction="row" spacing={1} sx={{ mb: 2 }} alignItems="center">
        {settings && plate?.targets && (
          <TextField select size="small" label={t("Calibration target")} value={settings.target || "plate"} disabled={active}
            onChange={(e) => saveSetting("target", e.target.value)} sx={{ minWidth: 260 }}>
            {Object.entries(plate.targets).map(([k, name]) => <MenuItem key={k} value={k}>{t(name)}</MenuItem>)}
          </TextField>
        )}
        {settings && (
          <TextField select size="small" label={t("Ask which way Z moves")} value={settings.askZDirection || "auto"}
            disabled={active} onChange={(e) => saveSetting("askZDirection", e.target.value)} sx={{ minWidth: 220 }}>
            <MenuItem value="auto">{t("Without an overview camera")}</MenuItem>
            <MenuItem value="always">{t("Always")}</MenuItem>
            <MenuItem value="never">{t("Never (the focus sweep measures it)")}</MenuItem>
          </TextField>
        )}
        <Button variant="contained" onClick={start} disabled={active || !plate}>{t("Start calibration")}</Button>
        <Button variant="outlined" color="error" onClick={() => apiFrameCalibrationStop().then(refresh)} disabled={!active}>{t("Abort")}</Button>
        <Button variant="outlined" onClick={() => setCameraOpen(true)} disabled={active}>{t("Camera settings")}</Button>
        <Typography variant="body2" color="text.secondary">
          {t("Stage X {x} · Y {y} · Z {z} µm", { x: fmt(position?.x, 0), y: fmt(position?.y, 0), z: fmt(position?.z, 0) })}
        </Typography>
      </Stack>
      {active && <LinearProgress variant="determinate" value={(100 * done) / Math.max(steps.length, 1)} sx={{ mb: 2 }} />}
      <CameraSettingsDialog open={cameraOpen} onClose={() => setCameraOpen(false)} />

      <Grid container spacing={2}>
        <Grid item xs={12} md={6}>
          <Paper variant="outlined" sx={{ p: 1, mb: 2 }}>
            <Typography variant="subtitle2">{t("Plate map (stage = plate coordinates, µm)")}</Typography>
            <PlateMap plate={plate} trace={status?.trace} stage={position} placement={status?.result?.placement} />
            <Typography variant="caption" color="text.secondary">
              {t("Red cross: where the objective looks now. Dots: blue search tiles, yellow via found, orange hole edges, purple overview-camera positions. Orange/green outline: measured plate pose.")}{" "}
              {plate?.slides && t("Grey dots: nominal pinholes; green circles: measured ones, with 0.2/0.4 at the ends where the 0.2 mm and 0.4 mm pinholes were found (the slides work either way round).")}
            </Typography>
            <GoToLandmarks landmarks={plate?.landmarks} disabled={active} onError={setError} />
          </Paper>
          <Paper variant="outlined" sx={{ p: 1 }}>
            <Typography variant="subtitle2">{t("Camera")}</Typography>
            {/* main or observation camera in the live view. Not while a run is active: a switch
                stops the other camera's acquisition, and the run grabs frames from both */}
            {!active && <DetectorStreamToggle label={t("Live view:")} sx={{ my: 0.5 }} />}
            {status?.camera && (
              <Typography variant="caption" color={active ? "info.main" : "text.secondary"} display="block">
                {active ? t("Set by the calibration") : t("Last run")}{": "}
                {t("exposure {ms} ms, gain {db} dB", { ms: fmt(status.camera.exposureMs, 2), db: fmt(status.camera.gainDb, 1) })}
                {" - "}{status.camera.note}
              </Typography>
            )}
            <Box sx={{ maxHeight: 360, overflow: "hidden" }}>
              <LiveViewControlWrapper useFastMode={true} />
            </Box>
          </Paper>
        </Grid>
        <Grid item xs={12} md={6}>
          <Paper variant="outlined" sx={{ p: 1, mb: 2 }}>
            <Typography variant="subtitle2" gutterBottom>{t("Steps")}</Typography>
            {steps.map((s) => (
              <Box key={s.name} sx={{ mb: 1 }}>
                <Stack direction="row" spacing={1} alignItems="center">
                  <Chip size="small" label={s.status === "running" && status.state === "waiting" ? t("waiting for you") : t(s.status)}
                    color={s.status === "running" && status.state === "waiting" ? "warning" : STEP_COLOR[s.status] || "default"}
                    variant={s.status === "pending" ? "outlined" : "filled"} />
                  <Typography variant="body2">{t(s.title)}</Typography>
                  {s.seconds != null && <Typography variant="caption" color="text.secondary">{s.seconds} s</Typography>}
                </Stack>
                {s.detail && <Typography variant="caption" sx={{ display: "block", ml: 1 }} color={s.status === "failed" ? "error" : "text.secondary"}>{s.detail}</Typography>}
                {(s.warnings || []).map((w) => <Typography key={w} variant="caption" sx={{ display: "block", ml: 1 }} color="warning.main">⚠ {w}</Typography>)}
                {s.status === "running" && status.state === "waiting" && !status.question && (
                  <Alert severity="warning" sx={{ mt: 1 }} action={<Button color="inherit" variant="outlined" onClick={() => apiFrameCalibrationContinue().then(refresh)}>{t("Continue")}</Button>}>
                    {t(status.message)}
                  </Alert>
                )}
                {s.status === "running" && status.state === "waiting" && status.question && (
                  <Alert severity="warning" sx={{ mt: 1 }}>
                    <Typography variant="body2" sx={{ mb: 1 }}>{t(status.question.template || status.question.text, status.question.values)}</Typography>
                    <Stack direction="row" spacing={1}>
                      {status.question.choices.map((c) => (
                        <Button key={c} size="small" color="inherit" variant="outlined"
                          onClick={() => apiFrameCalibrationAnswer(c).then(refresh)}>{t(c)}</Button>
                      ))}
                    </Stack>
                  </Alert>
                )}
              </Box>
            ))}
          </Paper>
          <Paper variant="outlined" sx={{ p: 1, mb: 2 }}>
            <Typography variant="subtitle2" gutterBottom>{t("Stored calibration")}</Typography>
            <Results result={status?.result} />
          </Paper>
          {settings && (
            <Paper variant="outlined" sx={{ p: 1 }}>
              <Typography variant="subtitle2" gutterBottom>{t("Settings (saved in the setup file)")}</Typography>
              <Grid container spacing={1}>
                {FIELDS.map(([k, label]) => (
                  <Grid item xs={6} key={k}>
                    <TextField
                      size="small"
                      fullWidth
                      label={t(label)}
                      defaultValue={settings[k]}
                      disabled={active}
                      onBlur={(e) => {
                        const v = typeof settings[k] === "number" ? Number(e.target.value) : e.target.value;
                        if (v !== settings[k]) saveSetting(k, v);
                      }}
                    />
                  </Grid>
                ))}
                {FLAGS.map(([k, label]) => (
                  <Grid item xs={6} key={k}>
                    <FormControlLabel
                      control={<Checkbox size="small" checked={!!settings[k]} disabled={active} onChange={(e) => saveSetting(k, e.target.checked)} />}
                      label={<Typography variant="body2">{t(label)}</Typography>}
                    />
                  </Grid>
                ))}
              </Grid>
            </Paper>
          )}
        </Grid>
      </Grid>

      <Paper variant="outlined" sx={{ p: 1, mt: 2 }}>
        <Stack direction="row" spacing={1} alignItems="center" sx={{ mb: 1 }} flexWrap="wrap">
          <Typography variant="subtitle2" sx={{ flexGrow: 1 }}>{t("Report: what was expected (yellow), what was measured (green)")}</Typography>
          <Button size="small" variant="outlined" onClick={() => download(apiFrameCalibrationGetReportPdf, `${runName}.pdf`)}>
            {t("Download PDF")}
          </Button>
          <Button size="small" variant="outlined" disabled={active} onClick={() => download(apiFrameCalibrationGetReportZip, `${runName}.zip`)}>
            {t("Download raw data (ZIP)")}
          </Button>
        </Stack>
        <ReportFigures nFigures={status?.nFigures} runKey={status?.startedAt} onError={onFigureError} />
      </Paper>
    </Box>
  );
}

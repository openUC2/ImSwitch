// STORM / SMLM app: records every camera frame and shows the molecules localized meanwhile
// (STORMReconController, docs/STORM_INLOOP_ANALYSIS.md). Status is polled once a second, the
// pictures are JPEGs fetched when the number of analysed frames changed.
import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useSelector } from "react-redux";
import {
  Alert, Box, Button, FormControlLabel, Grid, MenuItem, Paper, Select, Switch, TextField,
  ToggleButton, ToggleButtonGroup, Tooltip, Typography,
} from "@mui/material";
import { FiberManualRecord, FolderOpen, Stop } from "@mui/icons-material";
import * as api from "../../backendapi/apiSTORMReconController";
import { getConnectionSettingsState } from "../../state/slices/ConnectionSettingsSlice";
import { getDetectorParameters } from "../../state/slices/DetectorParametersSlice";
import useStoredState from "../../hooks/useStoredState";
import { openInFileManager } from "../../utils/openInFileManager";
import LiveViewControlWrapper from "../../axon/LiveViewControlWrapper";
import TouchStagePanel from "../touch/TouchStagePanel";
import DetectorParameters from "../DetectorParameters";
import FocusSlider from "../FocusSlider";
import FreeNumberField from "../FreeNumberField";
import IlluminationController from "../IlluminationController";
import RecordingStatusLine from "../RecordingStatusLine";
import Analysis from "./Analysis";
import CameraRegion from "./CameraRegion";
import Recordings from "./Recordings";
import { Curves, number, Tile } from "./RunCharts";
import SystemLoad from "./SystemLoad";
import TestFrames from "./TestFrames";
import WebSMLMPanel from "./WebSMLMPanel";

const POLL_MS = 1000;
const VIEWS = [
  ["reconstruction", "Reconstruction"], ["frame", "Latest frame"], ["widefield", "Mean frame"],
  ["live", "Live view"], ["websmlm", "webSMLM"], ["runs", "Recordings"],
];
// Who localizes: nobody, ImSwitch on its own computer, webSMLM in this browser, or both to compare
const ENGINES = [["none", "Nobody"], ["imswitch", "ImSwitch"], ["websmlm", "webSMLM"], ["both", "Both"]];
const ENGINE_HINTS = {
  none: "Only records, with the least load on the computer. Localize later from Recordings.",
  imswitch: "Localizes on the microscope's computer and saves the localizations.",
  websmlm: "Localizes in this browser only (webSMLM tab). ImSwitch records the frames but saves no localizations.",
  both: "Two independent analyses to compare. webSMLM has its own tab.",
};
const WAITING = {
  reconstruction: "The reconstruction grows here while a run is analysed.",
  frame: "The latest frame with its localizations circled.",
  widefield: "The mean of all analysed frames.",
};
const DEFAULTS = {
  engine: "imswitch", stop: "manual", frames: 10000, seconds: 60, save: true, format: "tiff",
  lightsOff: true, followFocus: false, focusEvery: 60, focusStep: 0.3,
};

const errorText = (e) => {
  const detail = e?.response?.data?.detail;
  if (Array.isArray(detail)) return detail.map((d) => `${d.loc?.at(-1)}: ${d.msg}`).join("; ");
  return detail || e?.message || String(e);
};

/** Who localizes; during a run what it was started with: `here` = ImSwitch does. */
const engineInUse = (chosen, running, here) => {
  if (!running) return chosen;
  if (here) return chosen === "both" ? "both" : "imswitch";
  return chosen === "none" ? "none" : "websmlm"; // webSMLM can join at any time
};

export default function STORMController() {
  const { ip, apiPort } = useSelector(getConnectionSettingsState);
  const { binning, exposure, region: cameraRegion, bitDepth } = useSelector(getDetectorParameters);
  // the lights of this page; false while they are not known
  const dark = useSelector(({ laserState }) => {
    const lights = Object.values(laserState.lasers);
    return lights.length > 0 && !lights.some((l) => l.enabled && l.power > 0);
  });
  const [run, setRun] = useStoredState("imswitch-storm-run", DEFAULTS);
  const [info, setInfo] = useState(null);
  const [status, setStatus] = useState(null);
  const [error, setError] = useState(null);
  const [missing, setMissing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [name, setName] = useState("storm");
  const [view, setView] = useState("live");
  const [testing, setTesting] = useState(false);
  const change = (key) => (value) => setRun((old) => ({ ...old, [key]: value }));
  const { stop, frames, seconds, format } = run;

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

  // binning switches the region off, the exposure limits the frame rate
  const regionKey = cameraRegion && [cameraRegion.frameStart, cameraRegion.shape].join();
  useEffect(() => { loadInfo(); }, [loadInfo, binning, exposure, regionKey]);
  useEffect(() => {
    refresh();
    const id = setInterval(() => !document.hidden && refresh(), POLL_MS);
    return () => clearInterval(id);
  }, [refresh]);
  // the region belongs to this page: other apps get the camera back as they left it
  useEffect(() => () => { api.apiSTORMRestoreRegion().catch(() => {}); }, []);

  const running = Boolean(status?.isReconstructing);
  const recording = status?.recording;
  const analysis = status?.analysis;
  const history = analysis?.history || [];
  const drift = analysis?.drift;
  const engine = engineInUse(run.engine, running, Boolean(analysis));
  const localizesHere = engine === "imswitch" || engine === "both";
  const webSMLM = engine === "websmlm" || engine === "both";
  const save = run.save || engine === "none"; // without frames or molecules nothing would be left
  const views = VIEWS.filter(([key]) =>
    ["live", "runs"].includes(key) || (key === "websmlm" ? webSMLM : localizesHere));
  const resultView = localizesHere ? "reconstruction" : webSMLM ? "websmlm" : "live";
  const shownView = views.some(([key]) => key === view) ? view : resultView;

  const start = () => attempt(async () => {
    await api.apiSTORMStart({
      session_id: name,
      save_enabled: save,
      acquisition_parameters: {
        save_format: format,
        max_frames: stop === "frames" ? Math.round(frames) : -1,
        duration_s: stop === "time" ? seconds : null,
        process_locally: localizesHere,
        lights_off_after: run.lightsOff,
        focus: run.followFocus && localizesHere
          ? { every_s: run.focusEvery, step_um: run.focusStep } : null,
      },
    });
    setView(resultView);
    await Promise.all([refresh(), loadInfo()]);
  });
  const end = () => attempt(async () => {
    const result = await api.apiSTORMStop();
    if (result.error) setError(result.error);
    await refresh();
  });
  const again = (request) => attempt(async () => {
    change("engine")(request.websmlm ? (request.process_locally ? "both" : "websmlm") : "imswitch");
    await api.apiSTORMReanalyse(request);
    setView(request.process_locally ? "reconstruction" : "websmlm");
    await refresh();
  });
  const changeRegion = (...region) => attempt(async () => {
    await api.apiSTORMSetRegion(...region);
    await loadInfo();
  });
  const changeParameters = (parameters) => attempt(async () => {
    const result = await api.apiSTORMSetParameters(parameters);
    setInfo((old) => ({ ...old, parameters: result.parameters }));
    loadInfo(); // the camera pixel in use follows
  });

  const optics = useMemo(() => ({
    pixelNm: info?.pixelSizeNm,
    gain: info?.parameters.electrons_per_adu,
    offset: status?.offsetAdu,
    sigma: info?.parameters.psf_sigma_px,
  }), [info, status?.offsetAdu]);

  if (missing) {
    return (
      <Alert severity="info" sx={{ m: 2 }}>
        The loaded setup has no STORM. Add “STORMRecon” to its availableWidgets and restart ImSwitch; to
        try it without a microscope, load example_virtual_smlm.json.
      </Alert>
    );
  }

  const possibleFps = info?.exposureMs ? 1000 / info.exposureMs : null;
  const slow = running && !recording?.replay && recording?.received > 100 && possibleFps && recording.fps < 0.8 * possibleFps;
  // the disk: what runs now, else what the settings would give
  const frameBytes = (running && recording?.frameBytes)
    || (info?.region ? info.region.shape[0] * info.region.shape[1] * (bitDepth <= 8 ? 1 : 2) : 0);
  const fps = (running && recording?.fps) || possibleFps || 0;
  const planned = stop === "frames" ? frames : stop === "time" ? seconds * fps : 0;
  const size = (planned * frameBytes) / 1e9; // GB
  const free = status?.system?.diskFreeGB;
  const full = free != null && size > free;

  const option = (key, label, hint) => (
    <Tooltip describeChild arrow placement="top-start" title={hint}>
      <FormControlLabel
        control={<Switch size="small" checked={run[key]} disabled={running} onChange={(e) => change(key)(e.target.checked)} />}
        label={label}
      />
    </Tooltip>
  );

  return (
    <Box sx={{ p: { xs: 1, md: 2 }, width: "100%", minWidth: 0, boxSizing: "border-box" }}>
      {error && <Alert severity="error" onClose={() => setError(null)} sx={{ mb: 2 }}>{error}</Alert>}
      <Grid container spacing={2}>
        <Grid item xs={12} md={5} lg={4} xl={3}>
          <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
            <Paper variant="outlined" sx={{ p: 2, display: "flex", flexDirection: "column", gap: 2 }}>
              <Typography variant="subtitle1">Acquisition</Typography>
              <DetectorParameters hostIP={ip} hostPort={apiPort} />
              <CameraRegion info={info} disabled={running || busy} onChange={changeRegion} />
              <Box>
                <Typography variant="caption" color="text.secondary" component="div">
                  Who localizes during the run
                </Typography>
                <ToggleButtonGroup
                  size="small" exclusive value={engine} aria-label="Localize with"
                  onChange={(_, value) => value && change("engine")(value)}
                >
                  {ENGINES.map(([value, label]) => (
                    <ToggleButton key={value} value={value}
                      disabled={running && engineInUse(value, running, Boolean(analysis)) !== value}>
                      {label}
                    </ToggleButton>
                  ))}
                </ToggleButtonGroup>
                <Typography variant="caption" color="text.secondary" component="div">
                  {ENGINE_HINTS[engine]}
                </Typography>
              </Box>
              <Box sx={{ display: "flex", gap: 1, alignItems: "center", flexWrap: "wrap" }}>
                <ToggleButtonGroup
                  size="small" exclusive value={stop} disabled={running}
                  onChange={(_, value) => value && change("stop")(value)} aria-label="When to stop"
                >
                  <ToggleButton value="manual">Until stopped</ToggleButton>
                  <ToggleButton value="frames">Frames</ToggleButton>
                  <ToggleButton value="time">Time</ToggleButton>
                </ToggleButtonGroup>
                {stop === "frames" && (
                  <FreeNumberField label="Frames" value={frames} onCommit={change("frames")} min={1}
                    fullWidth={false} disabled={running} sx={{ width: "7rem" }} />
                )}
                {stop === "time" && (
                  <FreeNumberField label="Seconds" value={seconds} onCommit={change("seconds")} min={0.1}
                    fullWidth={false} disabled={running} sx={{ width: "7rem" }} />
                )}
              </Box>
              <Box sx={{ display: "flex", gap: 1, alignItems: "center", flexWrap: "wrap" }}>
                {engine !== "none" && option("save", "Save", "Keep the raw frames and the localizations")}
                {save && (
                  <>
                    <TextField size="small" label="Name" value={name} disabled={running} sx={{ flex: "1 1 7rem" }}
                      onChange={(e) => setName(e.target.value)} />
                    <Select size="small" value={format} disabled={running} onChange={(e) => change("format")(e.target.value)}
                      inputProps={{ "aria-label": "Format of the raw frames" }}>
                      <MenuItem value="tiff">OME-TIFF (fastest)</MenuItem>
                      <MenuItem value="omezarr">OME-Zarr</MenuItem>
                    </Select>
                  </>
                )}
                {save && !running && size > 0 && (
                  <Typography variant="caption" component="div" color={full ? "error.main" : "text.secondary"}>
                    {`About ${number(size, size < 10 ? 1 : 0)} GB`
                      + (fps ? ` in ${number(planned / fps / 60)} min` : "")
                      + (full ? `: only ${number(free)} GB are free. Choose a smaller region or fewer frames.` : "")}
                  </Typography>
                )}
              </Box>
              <Box sx={{ display: "flex", flexDirection: "column" }}>
                {option("lightsOff", "Lights off when done", "Switches every laser and LED off when the run "
                  + "ends, also when it fails. It saves the dyes, and nobody has to be there.")}
                {localizesHere && option("followFocus", "Follow the focus (moves Z)", "When the blinks get "
                  + "wider, the focus goes a step up and down and stays where they are narrowest. It moves Z "
                  + "by itself, at most 3 µm from the start.")}
                {localizesHere && run.followFocus && (
                  <Box sx={{ display: "flex", gap: 1, mt: 1.5 }}>
                    <FreeNumberField label="Look every (s)" value={run.focusEvery} min={5} disabled={running}
                      onCommit={change("focusEvery")} />
                    <FreeNumberField label="Step (µm)" value={run.focusStep} min={0.01} max={2} disabled={running}
                      onCommit={change("focusStep")} />
                  </Box>
                )}
              </Box>
              <Button
                variant="contained" size="large" disabled={busy} color={running ? "error" : "primary"}
                startIcon={running ? <Stop /> : <FiberManualRecord />} onClick={running ? end : start}
              >
                {running ? (busy ? save ? "Writing the last frames…" : "Finishing…" : "Stop")
                  : !save ? "Localize (preview)" : localizesHere ? "Record and localize" : "Record"}
              </Button>
              <Box>
                {dark && !recording?.replay && (
                  <Typography variant="caption" component="div" color="warning.main">No light is on.</Typography>
                )}
                <RecordingStatusLine status={recording} />
                {slow && (
                  <Typography variant="caption" component="div" color="warning.main">
                    {`The exposure would allow ${number(possibleFps, 0)} fps: choose a smaller camera region.`}
                  </Typography>
                )}
                {status?.focus && (
                  <Typography variant="caption" component="div" color="text.secondary">
                    {`Focus: ${status.focus.message || "waits for the first blinks."} ${number(status.focus.movedUm, 2)} µm since the start.`}
                  </Typography>
                )}
                {status?.data_directory && (
                  <Typography variant="caption" component="div" color="text.secondary" sx={{ wordBreak: "break-all" }}>
                    {status.data_directory}
                  </Typography>
                )}
                {status?.data_folder && (
                  <Button size="small" startIcon={<FolderOpen />} onClick={() => openInFileManager(status.data_folder)}>
                    Show in File Manager
                  </Button>
                )}
              </Box>
            </Paper>
            <Paper variant="outlined" sx={{ p: 2 }}>
              <Typography variant="subtitle1" gutterBottom>Light</Typography>
              <IlluminationController hostIP={ip} hostPort={apiPort} />
            </Paper>
            <Paper variant="outlined" sx={{ p: 2 }}>
              <Typography variant="subtitle1" gutterBottom>Stage</Typography>
              <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap", justifyContent: "center" }}>
                <Box sx={{ flex: "1 1 14rem", minWidth: 0 }}><TouchStagePanel buttonSize={40} /></Box>
                <FocusSlider height={170} />
              </Box>
            </Paper>
            {info && (
              <Analysis info={info} offsetInUse={status?.offsetAdu} onChange={changeParameters}
                onTest={() => setTesting(true)} testDisabled={running || busy} />
            )}
          </Box>
        </Grid>
        <Grid item xs={12} md={7} lg={8} xl={9}>
          <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
            <SystemLoad system={status?.system}
              bytesPerSecond={running && status?.data_folder && !recording?.replay ? frameBytes * fps : 0} />
            {localizesHere && (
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
                {drift && (
                  <Tile label="Drift" unit="nm, corrected"
                    value={number(drift.trace.length ? Math.hypot(drift.xNm, drift.yNm) : null, 0)}
                    hint={"How far the sample moved since the start, measured from the localizations and taken "
                      + "out of the picture."
                      + (drift.errorNm != null ? ` Known to about ${number(drift.errorNm, 0)} nm.` : "")} />
                )}
              </Box>
            )}
            {analysis?.error && <Alert severity="error">{analysis.error}</Alert>}
            {analysis?.skipped > 0 && (
              <Alert severity="info">
                {`The live analysis skipped ${number(analysis.skipped, 0)} frames to keep up `
                  + `(${analysis.msPerFrame} ms per frame). The recording has all of them: localize it again `
                  + "afterwards from Recordings. The phasor fit or a smaller region is faster."}
              </Alert>
            )}
            <ToggleButtonGroup size="small" exclusive value={shownView} onChange={(_, v) => v && setView(v)}
              aria-label="Picture">
              {views.map(([key, label]) => <ToggleButton key={key} value={key}>{label}</ToggleButton>)}
            </ToggleButtonGroup>
            {shownView === "live" && <LiveViewControlWrapper />}
            {shownView === "runs" && <Recordings running={running} onAgain={again} errorText={errorText} />}
            {WAITING[shownView] && (
              <Paper variant="outlined" sx={{
                bgcolor: "#000", display: "flex", alignItems: "center", justifyContent: "center",
                height: "60vh", overflow: "hidden",
              }}>
                {analysis?.frames ? (
                  <Box
                    component="img" alt={VIEWS.find(([key]) => key === shownView)[1]}
                    src={api.apiSTORMImageUrl(shownView, `${status.session_id}-${analysis.frames}`)}
                    sx={{ width: "100%", height: "100%", objectFit: "contain" }}
                  />
                ) : <Typography sx={{ color: "#bbb" }}>{WAITING[shownView]}</Typography>}
              </Paper>
            )}
            {WAITING[shownView] && history.length > 1 && (
              <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap" }}>
                <Curves title="Localizations per frame"
                  series={[["Localizations", history.map((h) => [h[0], h[1]])]]} />
                <Curves title="Precision (nm)" series={[["Precision", history.map((h) => [h[0], h[3]])]]} />
                {drift?.trace.length > 1 && (
                  <Curves title="Drift (nm)" unit="frames" fromZero={false} series={[
                    ["X", drift.trace.map((t) => [t[0], t[1]])], ["Y", drift.trace.map((t) => [t[0], t[2]])],
                  ]} />
                )}
              </Box>
            )}
            {/* Stays mounted, with its size, behind the other tabs: webSMLM keeps analysing */}
            {webSMLM && (
              <Box sx={shownView === "websmlm" ? {} : { visibility: "hidden", height: 0, overflow: "hidden" }}>
                <WebSMLMPanel running={running} optics={optics} bridge={status?.webSMLM}
                  ownLocsPerFrame={analysis?.locsPerFrame} recorded={Boolean(status?.data_directory)} />
              </Box>
            )}
          </Box>
        </Grid>
      </Grid>
      {info && (
        <TestFrames open={testing} onClose={() => setTesting(false)} onApply={changeParameters}
          parameters={info.parameters} exposureMs={info.exposureMs} errorText={errorText} />
      )}
    </Box>
  );
}

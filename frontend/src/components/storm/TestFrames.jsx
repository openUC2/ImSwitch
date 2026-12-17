// Find the analysis settings with a few frames instead of a whole run: the light is on only while
// they are taken, then every change of a setting fits the same frames again.
import React, { useEffect, useRef, useState } from "react";
import { useSelector } from "react-redux";
import {
  Alert, Box, Button, Checkbox, CircularProgress, Dialog, DialogActions, DialogContent, DialogTitle,
  FormControlLabel, Slider, ToggleButton, ToggleButtonGroup, Typography,
} from "@mui/material";
import { PhotoCamera } from "@mui/icons-material";
import * as api from "../../backendapi/apiSTORMReconController";
import { getLaserState } from "../../state/slices/LaserSlice";
import { getParameterRangeState } from "../../state/slices/ParameterRangeSlice";
import FreeNumberField from "../FreeNumberField";
import { Distribution, number } from "./RunCharts";

const REFIT_MS = 300;

export default function TestFrames({ open, onClose, onApply, parameters, exposureMs, errorText }) {
  const { illuSources = [], illuSourceMaxIntensities = [] } = useSelector(getParameterRangeState) || {};
  const { lasers = {} } = useSelector(getLaserState) || {};
  const [lights, setLights] = useState({}); // name: {on, value}
  const [frames, setFrames] = useState(5);
  const [exposure, setExposure] = useState(null); // null: as the camera has it
  const [draft, setDraft] = useState(parameters);
  const [frame, setFrame] = useState(0);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(null); // "camera" | "fit"
  const [error, setError] = useState(null);
  const latest = useRef(0);
  const timer = useRef(null);

  // the lights as the page has them; those that are on are ticked
  useEffect(() => {
    if (!open) return;
    setLights(Object.fromEntries(illuSources.map((name) => [
      name, { on: Boolean(lasers[name]?.enabled), value: lasers[name]?.power || 0 },
    ])));
    setDraft(parameters);
    setResult(null);
    setError(null);
    setExposure(null);
    // only when it opens: what is typed here stays
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);
  useEffect(() => () => clearTimeout(timer.current), []);

  // only the answer to the last question counts
  const ask = async (kind, question) => {
    const id = ++latest.current;
    setBusy(kind);
    try {
      const answer = await question();
      if (id !== latest.current) return;
      setError(null);
      setResult(answer);
      setFrame(answer.frame);
      setDraft(answer.parameters);
    } catch (e) {
      if (id === latest.current) setError(errorText(e));
    } finally {
      if (id === latest.current) setBusy(null);
    }
  };
  const chosen = Object.fromEntries(
    Object.entries(lights).filter(([, l]) => l.on && l.value > 0).map(([name, l]) => [name, l.value]),
  );
  const take = () => ask("camera", () => api.apiSTORMSnapTest({
    lights: chosen, frames: Math.round(frames), exposure_time: exposure,
  }));
  const refit = (next, nextFrame = frame) => {
    setDraft(next);
    setFrame(nextFrame);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => ask("fit", () => api.apiSTORMFitTest(next, nextFrame)), REFIT_MS);
  };
  const setLight = (name, patch) => setLights((all) => ({ ...all, [name]: { ...all[name], ...patch } }));
  const seconds = ((exposure ?? exposureMs ?? 100) * (frames + 1)) / 1000;

  const slider = (key, label, min, max, step) => (
    <Box>
      <Typography variant="body2">{`${label}: ${number(draft?.[key], 2)}`}</Typography>
      <Slider size="small" min={min} max={max} step={step} value={draft?.[key] ?? min} aria-label={label}
        disabled={!result} onChange={(_, v) => refit({ ...draft, [key]: v })} />
    </Box>
  );
  return (
    <Dialog open={open} onClose={onClose} maxWidth="lg" fullWidth>
      <DialogTitle>Set up the analysis with test frames</DialogTitle>
      <DialogContent dividers>
        <Box sx={{ display: "grid", gridTemplateColumns: { xs: "1fr", md: "18rem 1fr" }, gap: 3 }}>
          <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
            <Box>
              <Typography variant="subtitle2">1. Take frames</Typography>
              <Typography variant="caption" color="text.secondary" component="div" sx={{ mb: 1 }}>
                {`The ticked lights are on for about ${number(seconds)} s, then back as they were.`}
              </Typography>
              {Object.entries(lights).map(([name, { on, value }]) => (
                <Box key={name} sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1 }}>
                  <FormControlLabel sx={{ flex: 1, minWidth: 0, mr: 0 }}
                    control={<Checkbox size="small" checked={on} onChange={(e) => setLight(name, { on: e.target.checked })} />}
                    label={name} />
                  <FreeNumberField label="Power" value={value} min={0} max={illuSourceMaxIntensities[illuSources.indexOf(name)]}
                    onCommit={(v) => setLight(name, { value: v, on: v > 0 })} fullWidth={false} sx={{ width: "6.5rem" }} />
                </Box>
              ))}
              <Box sx={{ display: "flex", gap: 1, mt: 1 }}>
                <FreeNumberField label="Exposure (ms)" value={exposure ?? exposureMs} min={0.01} onCommit={setExposure} />
                <FreeNumberField label="Frames" value={frames} min={1} max={50} onCommit={setFrames} />
              </Box>
              <Button fullWidth sx={{ mt: 1.5 }} variant={result ? "outlined" : "contained"} onClick={take}
                disabled={busy === "camera"} startIcon={busy === "camera" ? <CircularProgress size={16} /> : <PhotoCamera />}>
                {busy === "camera" ? "Taking frames…" : result ? "Take them again" : "Take test frames"}
              </Button>
              {!Object.keys(chosen).length && (
                <Typography variant="caption" color="text.secondary" component="div" sx={{ mt: 0.5 }}>
                  No light is ticked: the lights stay as they are now.
                </Typography>
              )}
            </Box>
            <Box>
              <Typography variant="subtitle2">2. Adjust the fit</Typography>
              <Typography variant="caption" color="text.secondary" component="div" sx={{ mb: 1 }}>
                The values are suggested from the frames. Right: every blink has one circle, noise has none.
              </Typography>
              {slider("threshold", "Threshold (× noise)", 2, 20, 0.5)}
              {slider("psf_sigma_px", "PSF sigma (px)", 0.6, 4, 0.05)}
              {slider("max_precision_nm", "Worst precision (nm)", 5, 100, 1)}
            </Box>
          </Box>

          <Box sx={{ minWidth: 0, display: "flex", flexDirection: "column", gap: 2 }}>
            {error && <Alert severity="error">{error}</Alert>}
            <Box sx={{ bgcolor: "#000", height: "45vh", display: "flex", alignItems: "center", justifyContent: "center" }}>
              {result
                ? <Box component="img" src={result.picture} alt={`Test frame ${frame + 1}, localizations circled`}
                  sx={{ width: "100%", height: "100%", objectFit: "contain", opacity: busy ? 0.6 : 1 }} />
                : <Typography sx={{ color: "#bbb" }}>The frames appear here with their localizations circled.</Typography>}
            </Box>
            {result && (
              <>
                <Box sx={{ display: "flex", alignItems: "center", gap: 1, flexWrap: "wrap" }}>
                  <ToggleButtonGroup size="small" exclusive value={frame} aria-label="Test frame"
                    onChange={(_, v) => v != null && refit(draft, v)}>
                    {Array.from({ length: Math.min(result.frames, 10) }, (_, i) => (
                      <ToggleButton key={i} value={i} sx={{ px: 1.25 }}>{i + 1}</ToggleButton>
                    ))}
                  </ToggleButtonGroup>
                  <Typography variant="body2">
                    {`${number(result.perFrame)} localizations per frame · brightest pixel ${number(result.brightest, 0)}`
                      + ` · camera offset ${number(result.offsetAdu, 0)}`}
                  </Typography>
                </Box>
                <Box sx={{ display: "flex", gap: 3, flexWrap: "wrap" }}>
                  <Distribution title="Photons" unit="median" value={number(result.photons, 0)} histogram={result.histograms.photons} />
                  <Distribution title="Precision (nm)" unit="median" value={number(result.precisionNm)} histogram={result.histograms.precisionNm} mark={draft.max_precision_nm} />
                  <Distribution title="Width (px)" unit="median" value={number(result.sigmaPx, 2)} histogram={result.histograms.sigmaPx} mark={draft.psf_sigma_px} />
                </Box>
                {result.notes.map((note) => <Alert key={note} severity="warning">{note}</Alert>)}
              </>
            )}
          </Box>
        </Box>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="contained" disabled={!result || Boolean(busy)} onClick={() => { onApply(draft); onClose(); }}>
          Use these settings
        </Button>
      </DialogActions>
    </Dialog>
  );
}

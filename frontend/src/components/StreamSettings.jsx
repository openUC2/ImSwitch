// Settings of the live stream of the shown camera: format, size, rate, brightness. Every change
// applies at once and is kept by the server for this camera. Recordings and snaps always get
// the camera's own pixels.
import React, { useEffect, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import {
  Alert, Box, FormControl, InputLabel, MenuItem, Select, Slider, ToggleButton, ToggleButtonGroup,
  Typography,
} from "@mui/material";
import { useT } from "../i18n";
import { getLiveFrame } from "../state/slices/LiveFrameSlice";
import * as liveStream from "../state/slices/LiveStreamSlice";
import { getLiveViewState } from "../state/slices/LiveViewSlice";
import { useStreamParameters, useSwitchFormat } from "../hooks/useLiveStream";
import getStreamParameters from "../backendapi/apiLiveViewControllerGetStreamParameters";
import DisplayRangeControl from "./DisplayRangeControl";

export const FORMATS = [
  ["jpeg", "JPEG", "8 bits, small. The server sets the brightness from all bits of the camera."],
  ["binary", "Raw", "Every bit of the camera, for dim samples. Needs several times the bandwidth."],
  ["mjpeg", "MJPEG", "JPEG over plain HTTP, for networks that block WebSockets. No histogram."],
];
export const SIZES = [
  [0, "Automatic"], [1, "Every pixel"], [2, "Every 2nd pixel"], [3, "Every 3rd pixel"],
  [4, "Every 4th pixel"], [8, "Every 8th pixel"],
];
const RATES = [[33, "30"], [50, "20"], [100, "10"], [200, "5"], [500, "2"]]; // ms, frames/s
export const COMPRESSIONS = [["lz4", "LZ4 (fast)"], ["zstd", "Zstandard (smaller)"], ["none", "None"]];

const nearest = (options, value) =>
  options.reduce((a, b) => (Math.abs(b[0] - value) < Math.abs(a[0] - value) ? b : a))[0];

function Choice({ label, value, options, onChange, unit = "" }) {
  return (
    <FormControl size="small" sx={{ minWidth: "11rem" }}>
      <InputLabel id={`stream-${label}`}>{label}</InputLabel>
      <Select labelId={`stream-${label}`} label={label} value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map(([v, text]) => <MenuItem key={v} value={v}>{`${text}${unit}`}</MenuItem>)}
      </Select>
    </FormControl>
  );
}

export default function StreamSettings() {
  const t = useT();
  const dispatch = useDispatch();
  const { imageFormat, perDetectorSettings, streamDetector, gamma, view } = useSelector(
    liveStream.getLiveStreamState,
  );
  const fps = useSelector((state) => getLiveFrame(state).stats.fps);
  const { detectors = [], activeTab = 0 } = useSelector(getLiveViewState) || {};
  const setParameters = useStreamParameters();
  const switchFormat = useSwitchFormat();
  const [error, setError] = useState(null);
  const [defaults, setDefaults] = useState({});

  useEffect(() => {
    Promise.resolve(getStreamParameters())
      .then((r) => {
        dispatch(liveStream.setPerDetectorSettings(r?.per_detector || {}));
        setDefaults(r?.protocols?.[imageFormat] || {});
      })
      .catch((e) => setError(t("The stream settings could not be read: {error}", { error: e.message })));
  }, [dispatch, imageFormat, t]);

  const detector = detectors[activeTab] || streamDetector;
  const used = { ...defaults, ...perDetectorSettings?.[detector] };
  const change = async (format) => {
    if (!format) return;
    try {
      setError(null);
      await switchFormat(format);
    } catch (e) {
      setError(t("Could not change to {format}: {error}", { format, error: e.message }));
    }
  };
  const raw = imageFormat === "binary";
  const shown = view && `${Math.ceil(view.width / view.subsampling)} × ${Math.ceil(view.height / view.subsampling)} px`;
  return (
    <Box sx={{ p: 2, display: "flex", flexDirection: "column", gap: 2.5 }}>
      {error && <Alert severity="error" onClose={() => setError(null)}>{error}</Alert>}
      <Box>
        <Typography variant="subtitle2" gutterBottom>{t("Brightness")}</Typography>
        <Box sx={{ maxWidth: "32rem" }}><DisplayRangeControl /></Box>
        {raw && (
          <Box sx={{ maxWidth: "20rem", mt: 1 }}>
            <Typography variant="caption" color="text.secondary">{t("Gamma: {gamma}", { gamma: Number(gamma).toFixed(1) })}</Typography>
            <Slider size="small" min={0.2} max={3} step={0.1} value={gamma || 1} aria-label="Gamma"
              onChange={(_, v) => dispatch(liveStream.setGamma(v))} />
          </Box>
        )}
      </Box>
      <Box>
        <Typography variant="subtitle2" gutterBottom>{t("Format")}</Typography>
        <ToggleButtonGroup exclusive size="small" value={imageFormat} onChange={(_, v) => change(v)} aria-label={t("Format")}>
          {FORMATS.map(([v, label]) => <ToggleButton key={v} value={v}>{t(label)}</ToggleButton>)}
        </ToggleButtonGroup>
        <Typography variant="caption" color="text.secondary" component="div" sx={{ mt: 0.5 }}>
          {t(FORMATS.find(([v]) => v === imageFormat)?.[2] || "")}
        </Typography>
      </Box>
      <Box>
        <Typography variant="subtitle2" sx={{ mb: 1.5 }}>{t("Size and rate")}</Typography>
        <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap" }}>
          <Choice label={t("Pixels sent")} options={SIZES.map(([v, text]) => [v, t(text)])} value={nearest(SIZES, used.subsampling_factor ?? 0)}
            onChange={(v) => setParameters({ subsampling_factor: v })} />
          <Choice label={t("At most")} unit={` ${t("frames/s")}`} options={RATES} value={nearest(RATES, used.throttle_ms ?? 50)}
            onChange={(v) => setParameters({ throttle_ms: v })} />
          {raw ? (
            <Choice label={t("Compression")} options={COMPRESSIONS.map(([v, text]) => [v, t(text)])} value={used.compression_algorithm || "lz4"}
              onChange={(v) => setParameters({ compression_algorithm: v })} />
          ) : (
            <Choice label={t("JPEG quality")} options={[[50, "50"], [65, "65"], [80, "80"], [95, "95"]]}
              value={nearest([[50], [65], [80], [95]], used.jpeg_quality ?? 80)}
              onChange={(v) => setParameters({ jpeg_quality: v })} />
          )}
        </Box>
        <Typography variant="caption" color="text.secondary" component="div" sx={{ mt: 1 }}>
          {shown
            ? t("Now {shown} at {fps} frames/s, 1 of {step} pixels each way of {width} × {height} px.", {
              shown, fps: Number(fps || 0).toFixed(0), step: view.subsampling, width: view.width, height: view.height,
            })
            : t("The live view is stopped.")}
          {" "}
          {t("Automatic sends about 800 px, and every pixel of a detail window. Fewer pixels help a slow Wi-Fi more than a lower JPEG quality.")}
        </Typography>
      </Box>
    </Box>
  );
}

import React, { useRef, useState } from "react";
import { Box, Button, FormControlLabel, Switch, Tooltip, Typography } from "@mui/material";
import { useSelector } from "react-redux";
import { getDetectorParameters } from "../state/slices/DetectorParametersSlice";
import { useLiveLevels } from "../hooks/useLiveStream";
import { useT } from "../i18n";
import FreeNumberField from "./FreeNumberField";

const WIDTH = 256;
const HEIGHT = 72;

// The outline of the histogram as an SVG path, filled down to the axis
export function histogramPath(counts, log) {
  const value = log ? (c) => Math.log1p(c) : (c) => c;
  const highest = Math.max(1e-9, ...counts.map(value));
  const points = counts.map(
    (c, i) => `${((i + 0.5) / counts.length) * WIDTH},${(HEIGHT * (1 - value(c) / highest)).toFixed(1)}`,
  );
  return `M0,${HEIGHT} L${points.join(" L")} L${WIDTH},${HEIGHT} Z`;
}

/**
 * Brightness of the live image, as in Micro-Manager: the histogram in camera counts with the two
 * levels as handles in it (drag; double-click = Auto), number fields, Auto, and Follow to keep
 * the levels at the image's own range. Changes only what is shown, not what the camera records.
 * onDark: for an overlay on the image.
 */
export default function DisplayRangeControl({ onDark = false }) {
  const t = useT();
  const { bitDepth } = useSelector(getDetectorParameters);
  const { low, high, follow, histogram, auto, set, setFollow, full } = useLiveLevels();
  const [log, setLog] = useState(true);
  const [dragged, setDragged] = useState(null); // "low" | "high"
  const svgRef = useRef(null);

  const from = histogram?.from ?? 0;
  const to = histogram?.to ?? 255;
  const top = bitDepth > 8 ? 2 ** bitDepth - 1 : histogram?.top ?? 255;
  const toX = (v) => Math.min(WIDTH, Math.max(0, ((v - from) / (to - from)) * WIDTH));
  const valueAt = (event) => {
    const box = svgRef.current.getBoundingClientRect();
    const share = Math.min(1, Math.max(0, (event.clientX - box.left) / (box.width || 1)));
    return from + share * (to - from);
  };
  const move = (which, v) =>
    which === "low" ? set(Math.min(v, high - 1), high) : set(low, Math.max(v, low + 1));

  const onPointerDown = (event) => {
    const v = valueAt(event);
    const which = Math.abs(v - low) < Math.abs(v - high) ? "low" : "high";
    event.currentTarget.setPointerCapture?.(event.pointerId);
    setDragged(which);
    move(which, v);
  };

  const ink = onDark ? "#fff" : "text.primary";
  const faint = onDark ? "#bbb" : "text.secondary";
  const line = onDark ? "#ffeb3b" : "#e65100";
  const field = (label, value, commit) => (
    <FreeNumberField
      label={label}
      value={Math.round(value)}
      onCommit={commit}
      min={0}
      max={65535}
      fullWidth={false}
      InputLabelProps={{ shrink: true, sx: { color: ink } }}
      sx={{
        width: "5.2rem",
        "& input": { py: "4px", color: ink },
        ...(onDark && { "& fieldset": { borderColor: "rgba(255,255,255,0.4)" } }),
      }}
    />
  );
  // Keep clicks and drags off the image below (click-to-move, pan, zoom).
  const stop = (e) => e.stopPropagation();
  return (
    <Box
      onPointerDown={stop} onMouseDown={stop} onClick={stop} onWheel={stop} onDoubleClick={stop}
      sx={{ color: ink }}
    >
      {histogram ? (
        <>
          <svg
            ref={svgRef} viewBox={`0 0 ${WIDTH} ${HEIGHT}`} preserveAspectRatio="none" role="img"
            aria-label={t("Histogram of the live image")}
            style={{ width: "100%", height: 90, display: "block", cursor: "ew-resize", touchAction: "none" }}
            onPointerDown={onPointerDown}
            onPointerMove={(e) => dragged && move(dragged, valueAt(e))}
            onPointerUp={() => setDragged(null)}
            onPointerCancel={() => setDragged(null)}
            onDoubleClick={auto}
          >
            <path d={histogramPath(histogram.counts, log)} fill={onDark ? "rgba(255,255,255,0.55)" : "#90a4ae"} />
            <path
              d={`M${toX(low)},${HEIGHT} L${toX(high)},0`} stroke={line} strokeWidth="1"
              strokeDasharray="3 3" vectorEffect="non-scaling-stroke" fill="none"
            />
            {[low, high].map((v, i) => (
              <line
                key={i} x1={toX(v)} x2={toX(v)} y1="0" y2={HEIGHT} stroke={line} strokeWidth="2"
                vectorEffect="non-scaling-stroke"
              />
            ))}
          </svg>
          <Box sx={{ display: "flex", justifyContent: "space-between", color: faint }}>
            <Typography variant="caption">{Math.round(from)}</Typography>
            <Typography variant="caption">{t("camera counts, of {top}", { top })}</Typography>
            <Typography variant="caption">{Math.round(to)}</Typography>
          </Box>
        </>
      ) : (
        <Typography variant="caption" sx={{ color: faint }}>
          {t("No histogram: the live view is stopped, or its format (MJPEG, WebRTC) has none.")}
        </Typography>
      )}
      <Box sx={{ display: "flex", gap: 1, alignItems: "center", flexWrap: "wrap", mt: 1 }}>
        {field(t("Black"), low, (v) => set(Math.min(v, high - 1), high))}
        {field(t("White"), high, (v) => set(low, Math.max(v, low + 1)))}
        <Tooltip describeChild arrow title={t("Set black and white once from the image")}>
          <Button size="small" variant="contained" onClick={auto} sx={{ minWidth: 0 }}>{t("Auto")}</Button>
        </Tooltip>
        <Tooltip describeChild arrow title={t("The whole range of the camera: brightness is comparable, dim images look black")}>
          <Button size="small" onClick={() => full(top)} sx={{ minWidth: 0, color: ink }}>{t("Full")}</Button>
        </Tooltip>
        <Tooltip describeChild arrow title={t("Keep black and white at the darkest and brightest pixels while the image changes")}>
          <FormControlLabel
            control={<Switch size="small" checked={follow} onChange={(e) => setFollow(e.target.checked)} />}
            label={<Typography variant="caption">{t("Follow")}</Typography>}
            sx={{ m: 0 }}
          />
        </Tooltip>
        <FormControlLabel
          control={<Switch size="small" checked={log} onChange={(e) => setLog(e.target.checked)} />}
          label={<Typography variant="caption">{t("Log")}</Typography>}
          sx={{ m: 0 }}
        />
      </Box>
    </Box>
  );
}

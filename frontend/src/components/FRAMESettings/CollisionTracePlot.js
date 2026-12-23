// Live graph of the collision sensor, laid out like the plots of the collision
// tests (uc2-esp32 PR #137): the signal and its rest level on top, the
// deviation against the trip limit below, red where the board reports a
// collision. Data from UC2ConfigController.getCollisionTrace, which reads the
// sensor at 5 Hz only while this graph asks; plain SVG, at most WINDOW_S.
import React, { useEffect, useRef, useState } from "react";
import { Box, ToggleButton, ToggleButtonGroup, Typography } from "@mui/material";
import { useTheme } from "@mui/material/styles";
import createAxiosInstance from "../../backendapi/createAxiosInstance";
import { useT } from "../../i18n";

const POLL_MS = 1000;
const W = 720;
const PANEL_H = 140;
const PAD_L = 46;
const PAD_R = 8;

// The board's AUTO band: 6σ, kept between threshold/2 and threshold (30
// counts at least); clear at 5σ, between half the floor and 5/6 of the cap.
export const limits = (s) => {
  const thr = Number(s.threshold) || 0;
  if (Number(s.mode) === 1) return { trip: thr, clear: thr };
  const sigma = Number(s.sigma) || 0;
  const floor = thr > 0 ? Math.max(30, Math.floor(thr / 2)) : 30;
  const cap = thr > 0 ? Math.max(thr, 30) : Infinity;
  return {
    trip: Math.min(Math.max(6 * sigma, floor), cap),
    clear: Math.min(Math.max(5 * sigma, floor / 2), cap * (5 / 6)),
  };
};

function Panel({ samples, t0, t1, series, yLabel, trips, theme }) {
  const values = series.flatMap((sr) => samples.map(sr.get)).filter(Number.isFinite);
  if (values.length === 0) return null;
  let lo = Math.min(...values);
  let hi = Math.max(...values);
  if (hi - lo < 10) { hi += 5; lo -= 5; }
  const x = (t) => PAD_L + ((t - t0) / Math.max(t1 - t0, 1e-3)) * (W - PAD_L - PAD_R);
  const y = (v) => 6 + (1 - (v - lo) / (hi - lo)) * (PANEL_H - 22);
  const axis = theme.palette.text.secondary;
  const spans = [];
  let start = null;
  samples.forEach((s, i) => {
    if (trips(s) && start === null) start = s.t;
    if ((!trips(s) || i === samples.length - 1) && start !== null) {
      spans.push([start, s.t]);
      start = null;
    }
  });
  return (
    <svg viewBox={`0 0 ${W} ${PANEL_H}`} width="100%" role="img" aria-label={yLabel}>
      {spans.map(([a, b], i) => (
        <rect key={i} x={x(a)} y={4} width={Math.max(2, x(b) - x(a))} height={PANEL_H - 18}
          fill={theme.palette.error.main} opacity={0.18} />
      ))}
      <line x1={PAD_L} y1={PANEL_H - 14} x2={W - PAD_R} y2={PANEL_H - 14} stroke={axis} strokeWidth="0.6" />
      <text x={PAD_L - 4} y={10} fontSize="10" textAnchor="end" fill={axis}>{Math.round(hi)}</text>
      <text x={PAD_L - 4} y={PANEL_H - 16} fontSize="10" textAnchor="end" fill={axis}>{Math.round(lo)}</text>
      <text x={4} y={PANEL_H / 2} fontSize="10" fill={axis}>{yLabel}</text>
      {series.map((sr) => {
        const pts = samples
          .map((s) => [s.t, sr.get(s)])
          .filter(([, v]) => Number.isFinite(v))
          .map(([t, v]) => `${x(t).toFixed(1)},${y(v).toFixed(1)}`)
          .join(" ");
        return (
          <polyline key={sr.name} points={pts} fill="none" stroke={sr.color}
            strokeWidth={sr.width || 1.3} strokeDasharray={sr.dash || undefined} />
        );
      })}
    </svg>
  );
}

export default function CollisionTracePlot({ paused = false, onStatus }) {
  const t = useT();
  const theme = useTheme();
  const [windowS, setWindowS] = useState(60);
  const [samples, setSamples] = useState([]);
  const since = useRef(0);
  const statusCb = useRef(onStatus);
  statusCb.current = onStatus;

  useEffect(() => {
    if (paused) return undefined;
    let alive = true;
    const poll = async () => {
      try {
        const api = createAxiosInstance();
        const { data } = await api.get("/UC2ConfigController/getCollisionTrace", {
          params: { since: since.current },
        });
        if (!alive || !data) return;
        if (data.status && statusCb.current) statusCb.current(data.status);
        const fresh = data.samples || [];
        if (fresh.length) {
          since.current = fresh[fresh.length - 1].t;
          setSamples((prev) => {
            const keepFrom = since.current - 300; // at most 5 minutes in memory
            return [...prev, ...fresh].filter((s) => s.t >= keepFrom);
          });
        }
      } catch (e) {
        /* the tab shows the connection state */
      }
    };
    poll();
    const t = setInterval(poll, POLL_MS);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [paused]);

  const t1 = samples.length ? samples[samples.length - 1].t : 0;
  const t0 = t1 - windowS;
  const shown = samples.filter((s) => s.t >= t0);
  const trips = (s) => !!s.trip;
  const blue = theme.palette.primary.main;
  const red = theme.palette.error.main;

  return (
    <Box>
      <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 0.5 }}>
        <Typography variant="subtitle2" sx={{ flex: 1 }}>
          {t("Sensor signal (last {windowS} s, 5 readings/s)", { windowS })}
        </Typography>
        <ToggleButtonGroup size="small" exclusive value={windowS}
          onChange={(_e, v) => v && setWindowS(v)}>
          {[30, 60, 300].map((v) => (
            <ToggleButton key={v} value={v}>{v < 60 ? `${v} s` : t("{v} min", { v: v / 60 })}</ToggleButton>
          ))}
        </ToggleButtonGroup>
      </Box>
      {shown.length < 2 ? (
        <Typography variant="body2" color="text.secondary">{t("Waiting for the sensor…")}</Typography>
      ) : (
        <>
          <Panel samples={shown} t0={t0} t1={t1} theme={theme} trips={trips} yLabel={t("counts")}
            series={[
              { name: "raw", get: (s) => s.raw, color: theme.palette.text.disabled, width: 0.8 },
              { name: "filtered", get: (s) => s.filtered, color: blue },
              { name: "rest", get: (s) => (Number(s.mode) === 1 ? s.reference : s.mean),
                color: theme.palette.text.primary, dash: "5 3" },
            ]} />
          <Panel samples={shown} t0={t0} t1={t1} theme={theme} trips={trips} yLabel={t("deviation")}
            series={[
              { name: "deviation", get: (s) => s.deviation, color: blue },
              { name: "trip", get: (s) => limits(s).trip, color: red },
              { name: "clear", get: (s) => limits(s).clear, color: red, dash: "4 3", width: 1 },
            ]} />
          <Typography variant="caption" color="text.secondary">
            {t("Top: raw (grey), filtered (blue), rest level (dashed: AUTO baseline or MANUAL reference). Bottom: deviation from the rest level (blue), trip limit (red) and clear limit (dashed); red background: the board reports a collision.")}
          </Typography>
        </>
      )}
    </Box>
  );
}

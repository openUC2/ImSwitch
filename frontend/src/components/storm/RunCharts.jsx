// Numbers and curves of a STORM run.
import React from "react";
import { Line } from "react-chartjs-2";
import { Box, Paper, Tooltip, Typography } from "@mui/material";
import { useTheme } from "@mui/material/styles";
import "../../utils/chartSetup";

export const number = (v, digits = 1) =>
  v == null ? "–" : v.toLocaleString("en", { maximumFractionDigits: digits });

export function Tile({ label, value, unit, hint }) {
  return (
    <Tooltip describeChild title={hint} arrow>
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

// series: [[name, [[x, y], ...]], ...], at most two; unit of x: "s" or "frames"
export function Curves({ title, series, unit = "s", fromZero = true }) {
  const theme = useTheme();
  const colors = [theme.palette.primary.main, theme.palette.warning.main];
  const data = {
    datasets: series.map(([label, points], i) => ({
      label,
      data: points.filter(([, y]) => y != null).map(([x, y]) => ({ x, y })),
      borderColor: colors[i], backgroundColor: colors[i], borderWidth: 2, pointRadius: 0,
      pointHitRadius: 12, tension: 0,
    })),
  };
  const axis = {
    beginAtZero: fromZero, grid: { color: theme.palette.divider }, border: { display: false },
    ticks: { color: theme.palette.text.secondary, maxTicksLimit: 5 },
  };
  const options = {
    animation: false, maintainAspectRatio: false, parsing: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: {
        display: series.length > 1, align: "end",
        labels: { color: theme.palette.text.secondary, boxWidth: 12, boxHeight: 2 },
      },
      tooltip: {
        displayColors: series.length > 1,
        callbacks: { title: ([p]) => `${p.parsed.x.toLocaleString("en", { maximumFractionDigits: 0 })} ${unit}` },
      },
    },
    scales: {
      y: axis,
      x: {
        ...axis, type: "linear", grid: { display: false },
        ticks: { ...axis.ticks, callback: (v) => `${v.toLocaleString("en")} ${unit}` },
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

// A distribution as bars: {counts, edges}; mark: a value to show as a line, e.g. the setting
export function Distribution({ title, histogram, unit, value, mark }) {
  if (!histogram) return null;
  const { counts, edges } = histogram;
  const top = Math.max(...counts, 1);
  const last = edges[edges.length - 1];
  const at = (v) => (100 * (v - edges[0])) / (last - edges[0] || 1);
  return (
    <Box sx={{ flex: "1 1 8rem", minWidth: 0 }}>
      <Typography variant="caption" color="text.secondary">{title}</Typography>
      <Typography variant="body2" sx={{ fontWeight: 600 }}>{`${value} ${unit}`}</Typography>
      <Box component="svg" viewBox="0 0 100 40" preserveAspectRatio="none" role="img" aria-label={`Distribution: ${title}`}
        sx={{ width: "100%", height: "3.5rem", display: "block", color: "primary.main" }}>
        {counts.map((n, i) => (
          <rect key={edges[i]} x={at(edges[i]) + 0.3} width={100 / counts.length - 0.6}
            y={40 - (38 * n) / top} height={(38 * n) / top} fill="currentColor" />
        ))}
        {mark != null && mark < last && (
          <Box component="line" x1={at(mark)} x2={at(mark)} y1="0" y2="40" vectorEffect="non-scaling-stroke"
            sx={{ stroke: (t) => t.palette.warning.main, strokeWidth: 2 }} />
        )}
      </Box>
      <Box sx={{ display: "flex", justifyContent: "space-between", color: "text.secondary", typography: "caption" }}>
        <span>{number(edges[0], 0)}</span>
        <span>{number(last, last < 10 ? 1 : 0)}</span>
      </Box>
    </Box>
  );
}

import { FiberManualRecord } from "@mui/icons-material";
import { Chip, Typography } from "@mui/material";
import { keyframes } from "@mui/system";
import { useMemo } from "react";
import { useSelector } from "react-redux";

import { useT } from "../i18n";
import { getLiveFrame } from "../state/slices/LiveFrameSlice";
import { getLiveStreamState } from "../state/slices/LiveStreamSlice";
import DisplayRangeControl from "./DisplayRangeControl";
import HistogramOverlay from "./HistogramOverlay";

/**
 * The small displays that change with every picture of the stream. Each reads the
 * live frame by itself, so the page around them is not drawn again with it.
 */

const pulse = keyframes`
  0% { opacity: 1; }
  50% { opacity: 0.5; }
  100% { opacity: 1; }
`;

/** Red "LIVE • 12 FPS" chip on the picture. */
export const LiveBadge = () => {
  const t = useT();
  const fps = useSelector((state) => getLiveFrame(state).stats.fps);
  return (
    <Chip
      icon={<FiberManualRecord sx={{ animation: `${pulse} 1.5s ease-in-out infinite` }} />}
      label={fps > 0 ? t("LIVE • {fps} FPS", { fps: fps.toFixed(1) }) : t("LIVE")}
      size="small"
      sx={{ backgroundColor: "error.main", color: "white", fontWeight: "bold", "& .MuiChip-icon": { color: "white" } }}
    />
  );
};

const white = { color: "#fff", font: { size: 9 } };
const HISTOGRAM_OPTIONS = {
  responsive: true,
  maintainAspectRatio: false,
  animation: false,
  scales: {
    x: { display: true, grid: { display: false }, ticks: { ...white, maxRotation: 0, autoSkip: true, maxTicksLimit: 8 } },
    y: { beginAtZero: true, display: true, grid: { color: "rgba(255,255,255,0.1)" }, ticks: white },
  },
  plugins: { legend: { display: false }, tooltip: { enabled: false } },
};

/** Histogram of the live picture with the display range, over the picture. */
export const LiveHistogram = () => {
  const t = useT();
  const visible = useSelector((state) => getLiveStreamState(state).showHistogram);
  const x = useSelector((state) => getLiveFrame(state).histogramX);
  const y = useSelector((state) => getLiveFrame(state).histogramY);
  const data = useMemo(() => {
    const every = x.length > 500 ? 100 : 10; // 16-bit or 8-bit axis
    return {
      labels: x.map((v, i) => (i % every === 0 ? v : "")),
      datasets: [{
        label: t("Histogram"), data: y, backgroundColor: "rgba(75, 192, 192, 0.6)",
        barPercentage: 1.0, categoryPercentage: 1.0,
      }],
    };
  }, [x, y, t]);
  return (
    <HistogramOverlay active visible={visible} x={x} y={y} dataObj={data} options={HISTOGRAM_OPTIONS}>
      <DisplayRangeControl onDark />
    </HistogramOverlay>
  );
};

/** Number of the newest picture as a chip; nothing before the first one. */
export const FrameChip = () => {
  const t = useT();
  const currentFrameId = useSelector((state) => getLiveFrame(state).stats.currentFrameId);
  if (currentFrameId === null || currentFrameId === undefined) return null;
  return <Chip label={t("Frame: {currentFrameId}", { currentFrameId })} size="small" color="success" />;
};

/** Rate and number of the newest picture as two lines of text. */
export const FrameLines = () => {
  const t = useT();
  const { fps, bps, currentFrameId } = useSelector((state) => getLiveFrame(state).stats);
  const line = { variant: "caption", color: "textSecondary", sx: { display: "block" } };
  return (
    <>
      <Typography {...line}>
        FPS: {fps || 0} | {((bps || 0) / 1000000).toFixed(1)} Mbps
      </Typography>
      {currentFrameId !== null && currentFrameId !== undefined && (
        <Typography {...line}>{t("Frame ID: {currentFrameId}", { currentFrameId })}</Typography>
      )}
    </>
  );
};

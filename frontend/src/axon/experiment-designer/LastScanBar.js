import React, { useEffect, useState } from "react";
import { useDispatch } from "react-redux";
import { Box, Button, Typography } from "@mui/material";
import { useTheme, alpha } from "@mui/material/styles";
import ImageIcon from "@mui/icons-material/Image";
import FolderOpenIcon from "@mui/icons-material/FolderOpen";

import apiExperimentControllerGetExperimentRuns from "../../backendapi/apiExperimentControllerGetExperimentRuns";
import * as vizarrViewerSlice from "../../state/slices/VizarrViewerSlice";
import { openInFileManager } from "../../utils/openInFileManager";

const BUSY = ["running", "paused", "stopping"];

/** "20:54" for a run started today, "2026-11-27 20:54" otherwise (run ids are start times). */
export function runStartLabel(id, now = new Date()) {
  const m = /^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})/.exec(id || "");
  if (!m) return id || "";
  const [, y, mo, d, h, mi] = m;
  const today =
    Number(y) === now.getFullYear() && Number(mo) === now.getMonth() + 1 && Number(d) === now.getDate();
  return today ? `${h}:${mi}` : `${y}-${mo}-${d} ${h}:${mi}`;
}

/** "32 s", "5.8 min", "1 h 12 min". */
export function durationLabel(seconds) {
  if (!(seconds >= 0)) return "";
  if (seconds < 120) return `${Math.round(seconds)} s`;
  if (seconds < 3600) return `${(seconds / 60).toFixed(1)} min`;
  return `${Math.floor(seconds / 3600)} h ${Math.round((seconds % 3600) / 60)} min`;
}

/** One line about a finished run: start, frames and time, images. */
export function lastScanSummary(run, now = new Date()) {
  const parts = [runStartLabel(run.id, now)];
  if (run.wallS > 0 && run.sPerFrame > 0) {
    parts.push(`${Math.round(run.wallS / run.sPerFrame)} frames in ${durationLabel(run.wallS)}`);
  }
  const n = run.images?.length || 0;
  if (n) parts.push(n === 1 ? "1 image" : `${n} images`);
  return parts.join(" · ");
}

/**
 * The newest run, under the experiment controls once nothing is running:
 * open its image in the OME-Zarr viewer, or its folder in the File Manager.
 * It is read again every time a run ends, so a scan is one click away from
 * being looked at.
 */
const LastScanBar = ({ status }) => {
  const theme = useTheme();
  const dispatch = useDispatch();
  const [run, setRun] = useState(null);
  const busy = BUSY.includes(status);

  useEffect(() => {
    if (busy) return undefined;
    let live = true;
    apiExperimentControllerGetExperimentRuns(1)
      .then((res) => live && setRun(res?.runs?.[0] || null))
      .catch(() => live && setRun(null));
    return () => {
      live = false;
    };
  }, [busy]);

  if (busy || !run) return null;
  const image = run.images?.[0];
  return (
    <Box
      sx={{
        display: "flex",
        alignItems: "center",
        flexWrap: "wrap",
        columnGap: 1,
        px: 1.5,
        py: 0.5,
        borderBottom: `1px solid ${theme.palette.divider}`,
        backgroundColor: alpha(theme.palette.background.paper, 0.8),
      }}
    >
      <Typography variant="body2" color="text.secondary" noWrap sx={{ flex: "1 1 160px", minWidth: 0 }} title={run.dir}>
        Last scan {lastScanSummary(run)}
      </Typography>
      {image && (
        <Button
          size="small"
          startIcon={<ImageIcon />}
          onClick={() => dispatch(vizarrViewerSlice.openViewer({ url: image.path, fileName: image.name }))}
        >
          Open image
        </Button>
      )}
      <Button size="small" startIcon={<FolderOpenIcon />} onClick={() => openInFileManager(run.dir)}>
        Show in File Manager
      </Button>
    </Box>
  );
};

export default LastScanBar;

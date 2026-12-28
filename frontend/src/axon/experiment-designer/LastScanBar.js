import React, { useEffect, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import { Box, Button, Typography } from "@mui/material";
import { useTheme, alpha } from "@mui/material/styles";
import ImageIcon from "@mui/icons-material/Image";
import FolderOpenIcon from "@mui/icons-material/FolderOpen";

import apiExperimentControllerGetExperimentRuns from "../../backendapi/apiExperimentControllerGetExperimentRuns";
import { getExperimentStatusState } from "../../state/slices/ExperimentStatusSlice";
import * as vizarrViewerSlice from "../../state/slices/VizarrViewerSlice";
import { openInFileManager } from "../../utils/openInFileManager";
import { english, useT } from "../../i18n";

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

/** The images of a run, one per slide or area: its OME-Zarr if there is one, else its TIFF. */
export function runImages(run) {
  const areas = new Map();
  (run?.images || []).forEach((image) => {
    const area = image.area || image.path;
    if (!areas.has(area)) areas.set(area, image);
  });
  return [...areas.values()];
}

/** One line about a finished run: start, frames and time, images. */
export function lastScanSummary(run, now = new Date(), t = english) {
  const parts = [runStartLabel(run.id, now)];
  if (run.wallS > 0 && run.sPerFrame > 0) {
    const n = Math.round(run.wallS / run.sPerFrame);
    parts.push(t(n === 1 ? "1 frame in {time}" : "{n} frames in {time}", { n, time: durationLabel(run.wallS) }));
  }
  const images = runImages(run).length;
  if (images) parts.push(images === 1 ? t("1 image") : t("{n} images", { n: images }));
  return parts.join(" · ");
}

/**
 * The newest run, under the experiment controls once nothing is running:
 * open its images (the first four) in the viewer, or its folder in the File Manager.
 * It is read again every time a run ends and when its stitched image is written
 * (in the background, minutes later), so a scan is one click away from being
 * looked at. `onPace` gets what the last scan took per field, for the estimate.
 */
const LastScanBar = ({ status, onPace }) => {
  const t = useT();
  const theme = useTheme();
  const dispatch = useDispatch();
  const [run, setRun] = useState(null);
  const busy = BUSY.includes(status);
  const pending = useSelector((state) => getExperimentStatusState(state)?.writer?.stitchedPending || 0);

  useEffect(() => {
    if (busy) return undefined;
    let live = true;
    apiExperimentControllerGetExperimentRuns(1)
      .then((res) => {
        if (!live) return;
        setRun(res?.runs?.[0] || null);
        onPace?.(res?.pace || null);
      })
      .catch(() => live && setRun(null));
    return () => {
      live = false;
    };
  }, [busy, pending, onPace]);

  if (busy || !run) return null;
  const images = runImages(run);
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
        {t("Last scan {run}", { run: lastScanSummary(run, undefined, t) })}
      </Typography>
      {images.slice(0, 4).map((image) => (
        <Button
          key={image.path}
          size="small"
          startIcon={<ImageIcon />}
          onClick={() => dispatch(vizarrViewerSlice.openViewer({ url: image.path, fileName: image.area || image.name }))}
        >
          {images.length === 1 ? t("Open image") : image.area || image.name}
        </Button>
      ))}
      <Button size="small" startIcon={<FolderOpenIcon />} onClick={() => openInFileManager(run.dir)}>
        {t("Show in File Manager")}
      </Button>
    </Box>
  );
};

export default LastScanBar;

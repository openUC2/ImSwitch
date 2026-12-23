// What the background writer of the stitched images is doing
// (getExperimentStatus().writer, see model/io/background_finalizer.py):
// areas still being written - also after the run ended or was stopped -, and
// when imaging waited for it, because it fell behind, the disk was too slow or
// free RAM ran low.
// Nothing to say: renders nothing.
import React from "react";
import { Box, Typography } from "@mui/material";

const seconds = (s) => (s >= 60 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`);

export function writerLines(writer) {
  if (!writer) return [];
  const lines = [];
  if (writer.waitingForMemory) {
    lines.push({
      color: "warning.main",
      text: `Imaging waits: free memory is below the ${writer.reserveMB} MB reserve until the `
        + `writer catches up (${writer.framesQueued} frames queued).`,
    });
  }
  if (writer.framesQueued >= 2) {
    const mb = writer.queuedMB;
    lines.push({
      color: "text.secondary",
      text: `${writer.framesQueued} frames${mb ? ` (${mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${mb} MB`})` : ""} `
        + "wait in memory to be written to disk.",
    });
  }
  if (writer.stitchedPending > 0) {
    const share = writer.writingProgress;
    const now = writer.writing
      ? ` (now ${writer.writing}${share != null ? `, ${Math.round(100 * share)} %` : ""})`
      : "";
    lines.push({
      color: "text.secondary",
      text: `Writing ${writer.stitchedPending} stitched image${writer.stitchedPending > 1 ? "s" : ""} `
        + `in the background${now}. You can start the next run meanwhile.`,
    });
  }
  const waits = [];
  if (writer.waitedForDiskS >= 1) waits.push(`${seconds(writer.waitedForDiskS)} for the disk`);
  if (writer.waitedForWriterS >= 1) waits.push(`${seconds(writer.waitedForWriterS)} for the writer`);
  if (writer.waitedForMemoryS >= 1) waits.push(`${seconds(writer.waitedForMemoryS)} for free memory`);
  if (waits.length) {
    lines.push({ color: "text.secondary", text: `Imaging waited ${waits.join(" and ")} in this run.` });
  }
  if (writer.waitedForDiskS >= 5) {
    lines.push({
      color: "warning.main",
      text: "The disk is slower than the camera, so the stage waits. Fewer outputs (one format) or a "
        + "USB SSD as data folder keep it moving.",
    });
  }
  (writer.errors || []).slice(-1).forEach((e) => {
    lines.push({ color: "error.main", text: `Stitched image failed: ${e}` });
  });
  return lines;
}

export default function WriterStatusLine({ writer }) {
  const lines = writerLines(writer);
  if (!lines.length) return null;
  return (
    <Box sx={{ px: 1.5, py: 0.5 }}>
      {lines.map((l) => (
        <Typography key={l.text} variant="caption" component="div" color={l.color}>
          {l.text}
        </Typography>
      ))}
    </Box>
  );
}

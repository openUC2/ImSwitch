// What the background writer of the stitched images is doing
// (getExperimentStatus().writer, see model/io/background_finalizer.py):
// areas still being written - also after the run ended or was stopped -, and
// when imaging waited for it, because it fell behind or free RAM ran low.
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
  if (writer.stitchedPending > 0) {
    lines.push({
      color: "text.secondary",
      text: `Writing ${writer.stitchedPending} stitched image${writer.stitchedPending > 1 ? "s" : ""} `
        + `in the background${writer.writing ? ` (now ${writer.writing})` : ""}.`,
    });
  }
  const waits = [];
  if (writer.waitedForWriterS >= 1) waits.push(`${seconds(writer.waitedForWriterS)} for the writer`);
  if (writer.waitedForMemoryS >= 1) waits.push(`${seconds(writer.waitedForMemoryS)} for free memory`);
  if (waits.length) {
    lines.push({ color: "text.secondary", text: `Imaging waited ${waits.join(" and ")} in this run.` });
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

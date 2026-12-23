// What the background writer of the stitched images is doing
// (getExperimentStatus().writer, see model/io/background_finalizer.py):
// areas still being written - also after the run ended or was stopped -, and
// when imaging waited for it, because it fell behind, the disk was too slow or
// free RAM ran low.
// Nothing to say: renders nothing.
import React from "react";
import { Box, Typography } from "@mui/material";
import { english, useT } from "../../i18n";

const seconds = (s) => (s >= 60 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`);

export function writerLines(writer, t = english) {
  if (!writer) return [];
  const lines = [];
  if (writer.waitingForMemory) {
    lines.push({
      color: "warning.main",
      text: t("Imaging waits: free memory is below the {reserve} MB reserve until the writer catches up ({n} frames queued).", {
        reserve: writer.reserveMB, n: writer.framesQueued,
      }),
    });
  }
  if (writer.framesQueued >= 2) {
    const mb = writer.queuedMB;
    lines.push({
      color: "text.secondary",
      text: t("{n} frames{size} wait in memory to be written to disk.", {
        n: writer.framesQueued,
        size: mb ? ` (${mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${mb} MB`})` : "",
      }),
    });
  }
  if (writer.stitchedPending > 0) {
    const share = writer.writingProgress;
    const now = writer.writing
      ? ` (${t("now {what}", { what: writer.writing })}${share != null ? `, ${Math.round(100 * share)} %` : ""})`
      : "";
    const n = writer.stitchedPending;
    lines.push({
      color: "text.secondary",
      text: n > 1
        ? t("Writing {n} stitched images in the background{now}. You can start the next run meanwhile.", { n, now })
        : t("Writing 1 stitched image in the background{now}. You can start the next run meanwhile.", { now }),
    });
  }
  const waits = [];
  if (writer.waitedForDiskS >= 1) waits.push(t("{time} for the disk", { time: seconds(writer.waitedForDiskS) }));
  if (writer.waitedForWriterS >= 1) waits.push(t("{time} for the writer", { time: seconds(writer.waitedForWriterS) }));
  if (writer.waitedForMemoryS >= 1) waits.push(t("{time} for free memory", { time: seconds(writer.waitedForMemoryS) }));
  if (waits.length) {
    lines.push({ color: "text.secondary", text: t("Imaging waited {waits} in this run.", { waits: waits.join(` ${t("and")} `) }) });
  }
  if (writer.waitedForDiskS >= 5) {
    lines.push({
      color: "warning.main",
      text: t("The disk is slower than the camera, so the stage waits. Fewer outputs (one format) or a USB SSD as data folder keep it moving."),
    });
  }
  (writer.errors || []).slice(-1).forEach((e) => {
    lines.push({ color: "error.main", text: t("Stitched image failed: {error}", { error: e }) });
  });
  return lines;
}

export default function WriterStatusLine({ writer }) {
  const t = useT();
  const lines = writerLines(writer, t);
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

// What a recording at full camera speed is doing (BurstRecorder.status in
// model/io/burst.py): frames, rate, and above all whether every frame is there.
// Used by Live View, the experiment designer and the STORM app.
import React from "react";
import { Typography } from "@mui/material";

export function recordingLines(status) {
  if (!status || (!status.running && !status.received)) return [];
  const lost = (status.lostCamera || 0) + (status.lostDisk || 0);
  const lines = [{
    color: "text.secondary",
    text: `${status.received.toLocaleString("en")} frames`
      + `${status.target ? ` of ${status.target.toLocaleString("en")}` : ""}`
      + ` · ${status.fps.toFixed(status.fps < 10 ? 2 : 0)} fps`
      + `${status.targetSeconds ? ` · ${status.seconds.toFixed(0)} of ${status.targetSeconds} s` : ""}`
      + `${lost ? "" : status.lossless ? " · none lost" : ""}`,
  }];
  if (status.lostCamera) {
    lines.push({
      color: "warning.main",
      text: `${status.lostCamera} frames lost by the camera link: crop the sensor or expose longer.`,
    });
  }
  if (status.lostDisk) {
    lines.push({
      color: "warning.main",
      text: `${status.lostDisk} frames lost because the disk is too slow: record OME-TIFF, crop or use a faster drive.`,
    });
  }
  if (!status.lossless) {
    lines.push({
      color: "warning.main",
      text: "This camera can only be polled, so frames can be missing.",
    });
  }
  if (status.running && status.queueFill > 0.5) {
    lines.push({
      color: "warning.main",
      text: `The disk falls behind: the memory buffer is ${Math.round(100 * status.queueFill)} % full.`,
    });
  }
  if (status.error) lines.push({ color: "error.main", text: status.error });
  return lines;
}

export default function RecordingStatusLine({ status, sx }) {
  return recordingLines(status).map((line) => (
    <Typography key={line.text} variant="caption" component="div" color={line.color} sx={sx}>
      {line.text}
    </Typography>
  ));
}

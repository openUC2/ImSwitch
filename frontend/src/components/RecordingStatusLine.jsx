// What a recording at full camera speed is doing (BurstRecorder.status in
// model/io/burst.py): frames, rate, and above all whether every frame is there.
// Used by Live View, the experiment designer and the STORM app.
import React from "react";
import { Typography } from "@mui/material";
import { english, useT } from "../i18n";

export function recordingLines(status, t = english) {
  if (!status || (!status.running && !status.received)) return [];
  const lost = (status.lostCamera || 0) + (status.lostDisk || 0);
  const lines = [{
    color: "text.secondary",
    text: [
      status.target
        ? t("{n} frames of {target}", { n: status.received.toLocaleString("en"), target: status.target.toLocaleString("en") })
        : t("{n} frames", { n: status.received.toLocaleString("en") }),
      `${status.fps.toFixed(status.fps < 10 ? 2 : 0)} fps`,
      status.targetSeconds && t("{seconds} of {target} s", { seconds: status.seconds.toFixed(0), target: status.targetSeconds }),
      !lost && status.lossless && t("none lost"),
    ].filter(Boolean).join(" · "),
  }];
  if (status.lostCamera) {
    lines.push({
      color: "warning.main",
      text: t("{n} frames lost by the camera link: crop the sensor or expose longer.", { n: status.lostCamera }),
    });
  }
  if (status.lostDisk) {
    lines.push({
      color: "warning.main",
      text: t("{n} frames lost because the disk is too slow: record OME-TIFF, crop or use a faster drive.", { n: status.lostDisk }),
    });
  }
  if (!status.lossless) {
    lines.push({
      color: "warning.main",
      text: t("This camera can only be polled, so frames can be missing."),
    });
  }
  if (status.running && status.queueFill > 0.5) {
    lines.push({
      color: "warning.main",
      text: t("The disk falls behind: the memory buffer is {n} % full.", { n: Math.round(100 * status.queueFill) }),
    });
  }
  if (status.error) lines.push({ color: "error.main", text: status.error });
  return lines;
}

export default function RecordingStatusLine({ status, sx }) {
  const t = useT();
  return recordingLines(status, t).map((line) => (
    <Typography key={line.text} variant="caption" component="div" color={line.color} sx={sx}>
      {line.text}
    </Typography>
  ));
}

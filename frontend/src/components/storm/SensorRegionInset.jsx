// Where the region that the camera reads out lies on the sensor: the live view then shows only
// this region, so its outline is drawn on a small map of the whole sensor.
// region: {frameStart, shape, fullShape}, each [x, y] in px
import React from "react";
import { Box, Typography } from "@mui/material";

export const isCropped = (region) =>
  Boolean(region) && region.shape.some((v, i) => v < region.fullShape[i]);

export default function SensorRegionInset({ region }) {
  if (!isCropped(region)) return null;
  const { frameStart: [x, y], shape: [w, h], fullShape: [width, height] } = region;
  return (
    <Box sx={{
      position: "absolute", top: 48, right: 10, zIndex: 4, pointerEvents: "none", p: 1,
      borderRadius: 1, bgcolor: "rgba(0,0,0,0.7)", color: "#fff", width: 130,
    }}>
      <svg viewBox={`0 0 ${width} ${height}`} width="100%" role="img" aria-label="Active camera region"
        style={{ display: "block" }}>
        <rect width={width} height={height} fill="rgba(255,255,255,0.12)" stroke="#bbb"
          vectorEffect="non-scaling-stroke" />
        <rect x={x} y={y} width={w} height={h} fill="rgba(255,235,59,0.35)" stroke="#ffeb3b"
          strokeWidth="2" vectorEffect="non-scaling-stroke" />
      </svg>
      <Typography variant="caption" component="div" sx={{ mt: 0.5, lineHeight: 1.3 }}>
        {`Live view: ${w} × ${h} of ${width} × ${height} px`}
      </Typography>
    </Box>
  );
}

// Scale bar over a camera image. `px` is the width of the image on the page in CSS pixels before
// any zoom (offsetWidth): the bar lies in the same zoomed box and grows with the image.
import React from "react";
import { Box, Typography } from "@mui/material";

/** The longest of 1, 2, 5, 10, … µm that takes at most 100 px, and its length in px. */
export const scaleBar = (um, px) => {
  const target = (100 * um) / px;
  if (!(target > 0) || !Number.isFinite(target)) return null;
  const decade = 10 ** Math.floor(Math.log10(target));
  const length = [1, 2, 5].map((m) => m * decade).filter((v) => v <= target * 1.0001).pop() || decade;
  const label = length >= 1000 ? `${length / 1000} mm`
    : length < 1 ? `${Number((length * 1000).toPrecision(2))} nm` : `${Number(length.toPrecision(2))} µm`;
  return { label, px: (length / um) * px };
};

/** um: width of the whole image on the sample in µm (null: unknown, no bar) */
export default function ScaleBar({ um, px }) {
  const bar = um && px ? scaleBar(um, px) : null;
  if (!bar) return null;
  return (
    <Box sx={{
      position: "absolute", bottom: 50, left: "50%", transform: "translateX(-50%)", zIndex: 4,
      display: "flex", alignItems: "center", gap: 1.5, color: "#fff", pointerEvents: "none",
      filter: "drop-shadow(0 0 2px #000)",
    }}>
      <Box sx={{ width: `${bar.px}px`, height: 8, bgcolor: "#fff" }} />
      <Typography variant="body2">{bar.label}</Typography>
    </Box>
  );
}

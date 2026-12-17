// A small map of a camera's whole field with the part that is shown or read out; drag or click
// in the map to put that part elsewhere. Lies on the live view (position: absolute).
import React, { useEffect, useRef, useState } from "react";
import { Box, IconButton, Tooltip, Typography } from "@mui/material";
import { Close } from "@mui/icons-material";

const SETTLE_MS = 2000; // the camera needs a moment to go where the map was dragged to

/** Top left corner of a [w, h] window around (cx, cy), kept inside a [width, height] field. */
export const windowAt = (cx, cy, [w, h], [width, height]) => [
  Math.round(Math.min(Math.max(cx - w / 2, 0), width - w)),
  Math.round(Math.min(Math.max(cy - h / 2, 0), height - h)),
];

/**
 * full: [width, height] and region: {x, y, width, height} in camera pixels
 * picture: image of the whole field (data URL), optional
 * onMove(x, y, done): the new corner; `done` when the pointer is let go
 * onClose: back to the whole field; closeTitle says so
 */
export default function RegionMap({
  full, region, picture, caption, label, onMove, onClose, closeTitle, sx,
}) {
  const svgRef = useRef(null);
  const [dragged, setDragged] = useState(null); // [x, y] under the pointer or just let go
  const dragging = useRef(false);
  const settle = useRef(null);
  useEffect(() => {
    if (!dragging.current) setDragged(null); // the camera has arrived
  }, [region.x, region.y]);
  useEffect(() => () => clearTimeout(settle.current), []);
  const size = [region.width, region.height];
  const [x, y] = dragged || [region.x, region.y];
  const at = (event) => {
    const box = svgRef.current.getBoundingClientRect();
    return windowAt(
      ((event.clientX - box.left) / box.width) * full[0],
      ((event.clientY - box.top) / box.height) * full[1],
      size, full,
    );
  };
  const follow = (event, done) => {
    const corner = at(event);
    dragging.current = !done;
    setDragged(corner);
    clearTimeout(settle.current);
    if (done) settle.current = setTimeout(() => setDragged(null), SETTLE_MS);
    onMove(corner[0], corner[1], done);
  };
  const stop = (e) => e.stopPropagation(); // keep drags off the image below
  return (
    <Box
      onPointerDown={stop} onMouseDown={stop} onClick={stop} onDoubleClick={stop}
      sx={{
        position: "absolute", zIndex: 4, p: 0.75, borderRadius: 1, bgcolor: "rgba(0,0,0,0.7)",
        color: "#fff", width: "9.5rem", ...sx,
      }}
    >
      <Box sx={{ display: "flex", alignItems: "center", justifyContent: "space-between", mb: 0.5 }}>
        <Typography variant="caption" sx={{ lineHeight: 1.2 }}>{caption}</Typography>
        {onClose && (
          <Tooltip arrow title={closeTitle}>
            <IconButton size="small" onClick={onClose} aria-label={closeTitle} sx={{ color: "#fff", p: 0.25 }}>
              <Close fontSize="inherit" />
            </IconButton>
          </Tooltip>
        )}
      </Box>
      <svg
        ref={svgRef} viewBox={`0 0 ${full[0]} ${full[1]}`} width="100%" role="img" aria-label={label}
        style={{ display: "block", cursor: onMove ? "move" : "default", touchAction: "none" }}
        onPointerDown={onMove && ((e) => {
          e.currentTarget.setPointerCapture?.(e.pointerId);
          follow(e, false);
        })}
        onPointerMove={(e) => dragging.current && follow(e, false)}
        onPointerUp={(e) => dragging.current && follow(e, true)}
        onPointerCancel={() => { dragging.current = false; setDragged(null); }}
      >
        <rect width={full[0]} height={full[1]} fill="rgba(255,255,255,0.12)" stroke="#bbb"
          vectorEffect="non-scaling-stroke" />
        {picture && <image href={picture} width={full[0]} height={full[1]} preserveAspectRatio="none" />}
        <rect x={x} y={y} width={size[0]} height={size[1]} fill="rgba(255,235,59,0.18)" stroke="#ffeb3b"
          strokeWidth="2" vectorEffect="non-scaling-stroke" />
      </svg>
    </Box>
  );
}

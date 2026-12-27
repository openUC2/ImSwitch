// The part of the sensor that is read out: a size, and a map to drag it to its place. What was
// set before is given back when the page is left.
import React, { useEffect, useRef } from "react";
import { useSelector } from "react-redux";
import { Box, Button, ToggleButton, ToggleButtonGroup, Typography } from "@mui/material";
import { getLiveFrame } from "../../state/slices/LiveFrameSlice";
import { useDetailWindow } from "../../hooks/useLiveStream";
import RegionMap from "../RegionMap";

const REGIONS = [["full", "Full"], [1024, "1024²"], [512, "512²"], [256, "256²"], [128, "128²"]];

export const isCropped = (region) =>
  Boolean(region) && region.shape.some((v, i) => v < region.fullShape[i]);

/** The button of REGIONS that matches what the camera reads out; null: another region. */
export const regionValue = (region) => {
  if (!region) return null;
  if (!isCropped(region)) return "full";
  const [w, h] = region.shape;
  return w === h && REGIONS.some(([value]) => value === w) ? w : null;
};

/** onChange(width, height, x, y): camera pixels; width 0 is the whole sensor. */
export default function CameraRegion({ info, disabled, onChange }) {
  const liveViewImage = useSelector((state) => getLiveFrame(state).image);
  const { view, cropped: detail, close } = useDetailWindow();
  const region = info?.region;
  const cropped = isCropped(region);

  // the last picture of the whole sensor stays as the background of the map
  const whole = useRef(null);
  const showsAll = region && !cropped && view && !detail
    && view.sensorWidth === region.fullShape[0] && view.sensorHeight === region.fullShape[1];
  useEffect(() => {
    if (showsAll && typeof liveViewImage === "string" && liveViewImage) {
      whole.current = `data:image/jpeg;base64,${liveViewImage}`;
    }
  }, [showsAll, liveViewImage]);

  const choose = (value) => {
    if (value === "full") return onChange(0, 0);
    const size = [Math.min(value, region.fullShape[0]), Math.min(value, region.fullShape[1])];
    // around the middle of what is read out now
    const start = region.frameStart.map((v, i) => Math.round(v + (region.shape[i] - size[i]) / 2));
    return onChange(...size, ...start);
  };
  const readDetail = async () => {
    await onChange(view.width, view.height, view.x, view.y);
    close();
  };
  if (info?.croppable === false) {
    return <Typography variant="caption" color="text.secondary">This camera has no adjustable region.</Typography>;
  }
  return (
    <Box>
      <Typography variant="caption" color="text.secondary" component="div">
        Camera region (fewer rows read out faster)
      </Typography>
      <ToggleButtonGroup
        size="small" exclusive value={regionValue(region)} disabled={disabled || !region}
        onChange={(_, value) => value && choose(value)} aria-label="Camera region"
      >
        {REGIONS.map(([value, label]) => <ToggleButton key={value} value={value}>{label}</ToggleButton>)}
      </ToggleButtonGroup>
      {detail && !cropped && region && (
        <Button size="small" disabled={disabled} onClick={readDetail}>
          {`Read out only the detail window (${view.width} × ${view.height})`}
        </Button>
      )}
      {cropped && (
        <RegionMap
          sx={{ position: "relative", mt: 1 }}
          label="Camera region on the sensor"
          full={region.fullShape}
          region={{ x: region.frameStart[0], y: region.frameStart[1], width: region.shape[0], height: region.shape[1] }}
          picture={whole.current}
          caption={disabled ? "On the sensor" : "Drag it to its place"}
          onMove={disabled ? undefined : (x, y, done) => done && onChange(...region.shape, x, y)}
        />
      )}
      {region && (
        <Typography variant="caption" color="text.secondary" component="div">
          {`Reads ${region.shape.join(" × ")} of ${region.fullShape.join(" × ")} px`
            + (cropped ? ". All of it again when you leave this page." : "")}
        </Typography>
      )}
    </Box>
  );
}

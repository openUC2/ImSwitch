// Calibrate the print, a step of the DMD 3D Print app: how far Z really goes (Z), how much light
// the resin needs (Light), and how large a printed part comes out (Size). What was measured is
// stored in ImSwitch (setPrintCalibration) and every print goes by it.
import React, { useEffect, useState } from "react";
import { Alert, Button, FormControl, InputLabel, MenuItem, Select, Stack, TextField, ToggleButton, ToggleButtonGroup, Typography } from "@mui/material";
import useStoredState from "../../hooks/useStoredState";
import { TEST_LAYERS, postsSize } from "./drawnParts";

export const NOT_CALIBRATED = { x: 1, y: 1, z: 1, depthUm: null, startMs: null, pwm: null, note: "" };
const LEAST = { layer: 1.5, base: 4 };  // times the light that just reaches through a layer

/** The light just enough to harden ``um`` of resin at once (ms), from the calibration
 * (E = Ec exp(d / Dp)); the LED gives light in proportion to its PWM. */
const reach = (cal, um, pwm) => cal.startMs * Math.exp(um / cal.depthUm) * (cal.pwm && pwm ? cal.pwm / pwm : 1);
const round = (ms) => (ms < 100 ? Math.round(ms) : Math.round(ms / 10) * 10);

/** Exposures (ms) for layers of ``um`` µm and base (or raft) layers of ``baseUm``; null uncalibrated. */
export const suggestLight = (cal, um, baseUm, pwm) => (cal?.depthUm && cal?.startMs && um > 0 ? {
  exposureMs: round(LEAST.layer * reach(cal, um, pwm)), baseExposureMs: round(LEAST.base * reach(cal, baseUm || um, pwm)),
} : null);

/** Dp (µm) and the exposure at which hardening begins (ms) from [{gap, ms}]: ms of light just
 * reach through gap µm. Straight line through ln(ms) over the gap; null if they do not rise. */
export const fitLight = (points) => {
  const used = points.filter((p) => p.gap > 0 && p.ms > 0);
  if (new Set(used.map((p) => p.gap)).size < 2) return null;
  const mean = (f) => used.reduce((sum, p) => sum + f(p), 0) / used.length;
  const [gap, ln] = [mean((p) => p.gap), mean((p) => Math.log(p.ms))];
  const slope = mean((p) => (p.gap - gap) * (Math.log(p.ms) - ln)) / mean((p) => (p.gap - gap) ** 2);
  return slope > 0 ? { depthUm: +(1 / slope).toFixed(1), startMs: +Math.exp(ln - slope * gap).toPrecision(3) } : null;
};

const row = { direction: "row", spacing: 1, alignItems: "center", flexWrap: "wrap", useFlexGap: true };
const Say = ({ children }) => <Typography variant="body2" color="text.secondary">{children}</Typography>;
const Num = ({ label, value, onChange, width = 110, ...rest }) => (
  <TextField size="small" type="number" label={label} value={value ?? ""} sx={{ width }} InputLabelProps={{ shrink: true }}
    onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))} {...rest} />
);

/**
 * cal: the stored calibration; save(patch): stores it changed; edit(patch): the print's
 * parameters p; field: [width, height] µm of the print area; getZ: Z of the stage now (µm);
 * marks: the two points clicked on the camera image ([{um: [x, y]}], null = off), setMarks.
 */
const PrintCalibration = ({ cal, save, p, edit, field, pwm, getZ, act, marks, setMarks, disabled }) => {
  const [part, setPart] = useStoredState("dmdPrint.calibrate", "z");
  const [known, setKnown] = useState(1000);
  const [z, setZ] = useState([null, null]);
  const [light, setLight] = useStoredState("dmdPrint.light", [{ gap: 50 }, { gap: 150 }, { gap: 300 }]);
  const [measured, setMeasured] = useState({ x: null, y: null, z: null });
  const intended = postsSize(...field);
  const { x: ix, y: iy, z: iz } = intended;
  const [wanted, setWanted] = useState(intended);
  useEffect(() => { setWanted({ x: ix, y: iy, z: iz }); }, [ix, iy, iz]);

  const way = z[0] != null && z[1] != null ? Math.abs(z[1] - z[0]) : 0;
  const zScale = way > 0 && known > 0 ? +(known / way).toFixed(4) : null;
  const inRange = (v) => v >= 0.2 && v <= 5;
  const fit = fitLight(light);
  const setRow = (i, patch) => setLight(light.map((old, j) => (j === i ? { ...old, ...patch } : old)));
  const sizes = ["x", "y", "z"].filter((axis) => measured[axis] > 0 && wanted[axis] > 0)
    .map((axis) => [axis, +(cal[axis] * (measured[axis] / wanted[axis])).toFixed(4)]);
  const apart = marks?.length === 2 ? [0, 1].map((i) => +Math.abs(marks[1].um[i] - marks[0].um[i]).toFixed(1)) : null;

  return (
    <>
      <Typography variant="body2">
        Stored: x {cal.x.toFixed(3)}, y {cal.y.toFixed(3)}, z {cal.z.toFixed(3)} (real µm per µm){cal.depthUm
          ? `; the light goes ${cal.depthUm} µm deep, hardening begins at ${cal.startMs} ms${cal.pwm ? ` (PWM ${cal.pwm})` : ""}` : "; light not measured"}.
        {" "}<Button size="small" disabled={disabled} onClick={() => act(() => save(NOT_CALIBRATED))}>Reset</Button>
      </Typography>
      <ToggleButtonGroup size="small" exclusive value={part} onChange={(e, v) => v && setPart(v)}>
        <ToggleButton value="z">1 Z</ToggleButton>
        <ToggleButton value="light">2 Light</ToggleButton>
        <ToggleButton value="size">3 Size</ToggleButton>
      </ToggleButtonGroup>

      {part === "z" && (
        <>
          <Say>
            How far Z really goes, without the vat. Take two surfaces a known distance apart, such as the undersides of two glass
            slides glued on top of each other, one a little to the side (measure the thickness of a slide: about 1000 µm). Focus
            on one and take Z, then on the other. A 4x lens focuses to about ±25 µm, so the distance should be large.
          </Say>
          <Stack {...row}>
            <Num label="Distance µm" value={known} onChange={setKnown} disabled={disabled} />
            {[0, 1].map((i) => (
              <Button key={i} size="small" variant="outlined" sx={{ textTransform: "none" }} disabled={disabled}
                onClick={() => act(async () => { const now = await getZ(); setZ((old) => old.map((v, j) => (j === i ? now : v))); })}>
                {i ? "Second" : "First"} surface{z[i] != null ? `: Z ${z[i].toFixed(1)}` : ""}
              </Button>
            ))}
          </Stack>
          {zScale && (
            <Alert severity={inRange(zScale) ? "info" : "warning"} action={inRange(zScale) && (
              <Button size="small" disabled={disabled} onClick={() => act(() => save({ z: zScale }))}>Use it</Button>)}>
              The stage counted {way.toFixed(0)} µm for {known} µm: 1 µm of Z is {zScale} µm.{!inRange(zScale) && " That cannot be right."}
            </Alert>
          )}
        </>
      )}

      {part === "light" && (p.lift ? (
        <>
          <Say>
            How much light it takes to harden the resin from the film up to the glass, at two or three heights. For each height: set
            up the squares, print them (the zero layer has to be right), wash them and choose the first square that is firm.
          </Say>
          {light.map(({ gap, n, ms }, i) => (
            <Stack {...row} key={i}>
              <Num label="Height µm" value={gap} width={90} disabled={disabled} onChange={(v) => setRow(i, { gap: v, n: "", ms: null })} />
              <Button size="small" variant="outlined" disabled={disabled || !(gap > 0)}
                onClick={() => edit({ source: "test", layerUm: gap })}>Set up</Button>
              <FormControl size="small" sx={{ width: 100 }}>
                <InputLabel shrink>First firm</InputLabel>
                <Select notched label="First firm" value={n ?? ""} disabled={disabled}
                  onChange={(e) => setRow(i, { n: e.target.value, ms: e.target.value * Number(p.exposureMs) })}>
                  {TEST_LAYERS.map((v) => <MenuItem key={v} value={v}>{v}</MenuItem>)}
                </Select>
              </FormControl>
              <Num label="Its light ms" value={ms} width={100} disabled={disabled} onChange={(v) => setRow(i, { ms: v })} />
            </Stack>
          ))}
          {fit ? (
            <Alert severity="info" action={<Button size="small" disabled={disabled} onClick={() => act(() => save({ ...fit, pwm: pwm ?? null }))}>Use it</Button>}>
              The light goes {fit.depthUm} µm deep (Dp); hardening begins at {fit.startMs} ms. “Layers and exposure” then suggests
              the light for each layer height.
            </Alert>
          ) : light.filter(({ ms }) => ms > 0).length > 1 && (
            <Alert severity="warning">A greater height needs more light: check the squares, or take heights further apart.</Alert>
          )}
        </>
      ) : <Say>Only in a vat (“Layers and exposure”): on a glass slide the light passes through the whole drop.</Say>)}

      {part === "size" && (
        <>
          <Say>
            Print four posts {ix} × {iy} µm apart, with steps of 50 µm between them, and wash them. Measure from post to post, at the
            same edge of both, so that it does not matter how wide each came out: with two clicks on the camera image, or better with
            another microscope. The highest step ({iz} µm) shows the height.
          </Say>
          <Stack {...row}>
            <Button size="small" variant="outlined" disabled={disabled} onClick={() => edit({ source: "posts" })}>Set up the posts</Button>
            <Button size="small" variant={marks ? "contained" : "outlined"} onClick={() => setMarks(marks ? null : [])}>Measure on the camera image</Button>
          </Stack>
          {marks && (
            <Stack {...row}>
              <Typography variant="body2">{apart ? `${apart[0]} µm in x, ${apart[1]} µm in y` : "Click two points on the camera image."}</Typography>
              {apart && ["x", "y"].map((axis, i) => (
                <Button key={axis} size="small" sx={{ textTransform: "none" }} onClick={() => setMeasured({ ...measured, [axis]: apart[i] })}>Take as {axis}</Button>
              ))}
            </Stack>
          )}
          {["x", "y", "z"].map((axis) => (
            <Stack {...row} key={axis}>
              <Num label={`Intended ${axis} µm`} value={wanted[axis]} width={120} onChange={(v) => setWanted({ ...wanted, [axis]: v })} />
              <Num label={`Measured ${axis} µm`} value={measured[axis]} width={120} onChange={(v) => setMeasured({ ...measured, [axis]: v })} />
            </Stack>
          ))}
          {sizes.length > 0 && (
            <Alert severity={sizes.every(([, v]) => inRange(v)) ? "info" : "warning"} action={sizes.every(([, v]) => inRange(v)) && (
              <Button size="small" disabled={disabled} onClick={() => act(async () => {
                await save(Object.fromEntries(sizes));
                setMeasured({ x: null, y: null, z: null });  // counts for prints made with the old factors only
              })}>Use it</Button>)}>
              New factors: {sizes.map(([axis, v]) => `${axis} ${v}`).join(", ")}.
            </Alert>
          )}
        </>
      )}
    </>
  );
};

export default PrintCalibration;

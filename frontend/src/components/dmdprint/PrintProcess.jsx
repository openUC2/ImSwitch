// What a print does, below the 3D view of the DMD 3D Print app: a side view (schematic, heights
// to scale) in which the glass with the part goes down into the resin, is lit and is lifted, as
// it happens; the steps of the layer on a time bar; and where the time of the print goes. The
// backend says which step runs and since when (getPrintStatus), and between two of its answers
// the picture goes on by the browser's clock. Without a print: the layer on the slider, to play.
import React, { useEffect, useMemo, useState } from "react";
import { Box, Button, Paper, Stack, Table, TableBody, TableCell, TableHead, TableRow, Tooltip, Typography, useTheme } from "@mui/material";
import PlayArrowIcon from "@mui/icons-material/PlayArrow";
import StopIcon from "@mui/icons-material/Stop";

/** The phases of a layer in their order. Colours: told apart by colour-blind readers next to each
 * other in this order, on the dark and on the light theme. */
export const PHASES = {
  moving: { name: "Z step", dark: "#338ced", light: "#257de0", says: "Z goes on by one layer." },
  lowering: {
    name: "down", dark: "#338ced", light: "#257de0", says: "Down into the resin.",
    shorter: "lift less (Lift µm) or go down faster (Down µm/s)",
  },
  approaching: {
    name: "down slowly", dark: "#e76624", light: "#f47230", says: "The last stretch slowly: the resin flows out from under the glass.",
    shorter: "a smaller “Slow within” or more “Slow µm/s”; a raft keeps the glass away from the film, too",
  },
  waiting: {
    name: "wait", dark: "#00a888", light: "#00b894", says: "Waiting until the resin has flowed out and the film lies flat.",
    onGlass: "Waiting until the resin is still.",
    shorter: "shorter waits; only layers with the glass close to the film need long ones",
  },
  exposing: {
    name: "UV light", dark: "#9887ef", light: "#6a4ce2", says: "UV light on: the layer hardens.",
    shorter: "more light (LED PWM) and less time",
  },
  resting: { name: "rest", dark: "#d28e05", light: "#f2a600", says: "Light off, a moment of rest.", shorter: "a shorter rest before the lift" },
  lifting: {
    name: "up", dark: "#e24d8b", light: "#ee7fac", says: "Up: the layer peels off the film and fresh resin flows in.",
    shorter: "lift less (try 500 µm) or faster (Lift µm/s)",
  },
  other: { name: "other", dark: "#8a8a8a", light: "#8a8a8a", shorter: "fewer, thicker layers: this is what the stage and the DMD need for each" },
};
const SETTLE_S = 0.3;  // the stage has arrived a little later than its speed says

/** Which step runs ``s`` seconds after step ``step`` began, how far it is (0 to 1), and the height
 * of the glass over the zero layer (µm). */
export const follow = (steps, step, s) => {
  let i = step;
  let left = s;
  while (i < steps.length - 1 && left > steps[i].s + SETTLE_S) {
    left -= steps[i].s + SETTLE_S;
    i += 1;
  }
  const f = Math.min(1, Math.max(0, left) / Math.max(steps[i].s, 1e-6));
  return { i, f, over: steps[i].from_um + f * (steps[i].to_um - steps[i].from_um) };
};

/** µm that are hard once n layers are printed. */
const hard = (plan, n) => {
  const raft = plan.raft_layers || 0;
  return Math.min(n, raft) * (plan.raft_um || 0) + Math.max(0, n - raft) * plan.layer_um;
};

export const fmtS = (s) => (s < 10 ? `${s.toFixed(1)} s` : s < 60 ? `${Math.round(s)} s`
  : `${Math.floor(Math.round(s) / 60)}:${String(Math.round(s) % 60).padStart(2, "0")} min`);
const fmtUm = (v) => (v >= 1000 ? `${(v / 1000).toFixed(2)} mm` : `${v.toFixed(v < 100 ? 1 : 0)} µm`);

const [W, H, MID] = [480, 230, 240];
const FILM = 178;  // y of the film
const [NARROW, WIDE] = [56, 100];  // the part and its raft

/** Side view. n: layers that are hard; phase, f: the step that runs; over: height of the glass. */
const SideView = ({ plan, phase, f, over, n, colors, theme }) => {
  const raft = plan.raft_layers || 0;
  const lit = phase === "exposing";
  const test = plan.test_gap_um || 0;  // all layers in one gap
  const done = test ? (n > 0 ? test : 0) : hard(plan, n);
  const base = Math.min(done, raft * (plan.raft_um || 0));
  const width = n < raft ? WIDE : NARROW;
  const ink = theme.palette.text.secondary;
  const glass = { fill: theme.palette.mode === "dark" ? "#b3d4e0" : "#7fa9b8", opacity: 0.85 };
  const text = (x, y, words, anchor = "end") => <text x={x} y={y} fontSize="11" fill={ink} textAnchor={anchor}>{words}</text>;
  const block = (y, h, w, fill, opacity = 1) => h > 0 && <rect x={MID - w / 2} y={y} width={w} height={h} fill={fill} opacity={opacity} />;
  const objective = (
    <>
      <polygon points={`205,${H} 205,208 222,196 258,196 275,208 275,${H}`} fill="#757575" />
      {text(198, H - 8, "objective")}
    </>
  );
  const light = (to, w) => lit && (
    <polygon points={`226,196 254,196 ${MID + w / 2},${to} ${MID - w / 2},${to}`} fill={colors.exposing} opacity={0.55} />
  );
  if (!plan.lift) {  // on a glass slide: the light stays where it is, the glass comes down to it
    const focus = 108;
    const k = 60 / Math.max(plan.height_um, 1e-6);
    const y = focus + over * k;
    return (
      <>
        <path d={`M120,${y} Q${MID},${y - 190} 360,${y}`} fill="#a08a5b" opacity={0.35} />
        <rect x={80} y={y} width={320} height={8} {...glass} />
        {block(y - base * k, base * k, WIDE, "#8ab4f8")}
        {block(y - done * k, (done - base) * k, NARROW, "#8ab4f8")}
        {light(focus, width)}
        {block(focus - 3, 3, width, colors.exposing, lit ? 0.4 + 0.6 * f : 0)}
        {objective}
        {text(74, y + 8, "glass")}
        {text(366, y - 24, "resin", "start")}
      </>
    );
  }
  const k = 130 / Math.max((test || plan.height_um) + plan.lift_um, 1e-6);
  const y = FILM - Math.min(over * k, 150);  // underside of the glass
  // the film bends down under the resin that is pressed out, and up with the part until it lets go
  const bend = { approaching: 5 * f, waiting: 5 * (1 - Math.min(1, 2 * f)), lifting: f < 0.15 ? -60 * f : 0 }[phase] || 0;
  const flow = { lowering: ["←", "→"], approaching: ["←", "→"], lifting: ["→", "←"] }[phase];
  return (
    <>
      <path d={`M60,74 L420,74 L420,${FILM} Q${MID},${FILM + 2 * bend} 60,${FILM} Z`} fill="#a08a5b" opacity={0.35} />
      <path d={`M60,58 L60,${FILM} Q${MID},${FILM + 2 * bend} 420,${FILM} L420,58`} fill="none" stroke={ink} strokeWidth={2} />
      <rect x={MID - 14} y={0} width={28} height={Math.max(0, y - 7)} fill="#757575" />
      <rect x={130} y={y - 7} width={220} height={7} {...glass} />
      {block(y, base * k, WIDE, "#8ab4f8")}
      {block(y + base * k, (done - base) * k, NARROW, "#8ab4f8")}
      {light(FILM, width)}
      {lit && block(y + (test ? 0 : done * k), FILM - y - (test ? 0 : done * k), width, colors.exposing, 0.35 + 0.65 * f)}
      {flow && over < 3 * plan.lift_um && flow.map((arrow, i) => (
        <text key={i} x={i ? 398 : 82} y={Math.min(y + 14, FILM - 4)} fontSize="18" fill={ink} textAnchor="middle">{arrow}</text>
      ))}
      {objective}
      {text(124, y - 1, "glass")}
      {text(54, 88, "resin")}
      {text(54, FILM + 4, "film")}
    </>
  );
};

/** Parts of a whole as one bar: [{phase, s}]. ``at`` (0 to 1): where the time is now. */
const TimeBar = ({ label, parts, colors, height, at }) => {
  const total = parts.reduce((sum, p) => sum + p.s, 0) || 1;
  return (
    <Box role="img" aria-label={`${label}: ${parts.map((p) => `${PHASES[p.phase].name} ${fmtS(p.s)}`).join(", ")}`}
      sx={{ position: "relative", display: "flex", gap: "2px", height, width: "100%" }}>
      {parts.filter((p) => p.s > 0).map((p, i) => (
        <Tooltip key={i} title={`${PHASES[p.phase].name}: ${fmtS(p.s)}, ${Math.round((100 * p.s) / total)} %`}>
          <Box sx={{ flex: `${p.s} 0 2px`, bgcolor: colors[p.phase], borderRadius: "3px" }} />
        </Tooltip>
      ))}
      {at != null && <Box sx={{ position: "absolute", top: -4, bottom: -4, left: `calc(${100 * at}% - 1px)`, width: 2, bgcolor: "text.primary" }} />}
    </Box>
  );
};

/** job: getPrintStatus; plan: of the print that runs, or the last one planned; layer: shown when
 * nothing runs, planned: its steps (getPrintSteps). */
const PrintProcess = ({ job, plan, layer, planned }) => {
  const theme = useTheme();
  const colors = useMemo(() => Object.fromEntries(Object.entries(PHASES).map(([key, p]) => [key, p[theme.palette.mode] || p.dark])), [theme.palette.mode]);
  const live = Boolean(job.running && job.steps?.length);
  const steps = live ? job.steps : planned;
  const [playedAt, setPlayedAt] = useState(null);
  const playing = !live && playedAt != null;
  const heard = useMemo(() => performance.now(), [job]);  // eslint-disable-line react-hooks/exhaustive-deps
  const [now, setNow] = useState(0);
  const ticks = playing || (live && !job.paused);
  useEffect(() => {
    if (!ticks) return undefined;
    const id = setInterval(() => setNow(performance.now()), 50);
    return () => clearInterval(id);
  }, [ticks]);
  if (!plan || !steps?.length) return null;

  const all = steps.reduce((sum, s) => sum + s.s, 0) || 1;
  let state = { i: -1, f: 0, over: steps[0].from_um };  // the glass is up, nothing happens
  if (live && job.paused) state = { i: -1, f: 0, over: steps[steps.length - 1].to_um };
  else if (live) state = follow(steps, job.step, (job.step_s || 0) + Math.max(0, now - heard) / 1000);
  else if (playing) state = follow(steps, 0, (Math.max(0, now - playedAt) / 1000) % (all + steps.length * SETTLE_S));
  const phase = steps[state.i]?.phase;
  const exposing = steps.findIndex((s) => s.phase === "exposing");
  // the lifts before the first and after the last layer have no light: then what is done counts
  const before = live && exposing < 0 ? job.done || 0 : layer;
  const n = before + (exposing >= 0 && (state.i > exposing || (live && job.paused)) ? 1 : 0);
  const passed = state.i < 0 ? null : (steps.slice(0, state.i).reduce((sum, s) => sum + s.s, 0) + state.f * steps[state.i].s) / all;
  const inLayer = (key) => steps.filter((s) => s.phase === key).reduce((sum, s) => sum + s.s, 0);
  const whole = Object.keys(PHASES).filter((key) => plan.time_s?.[key] > 0).map((key) => ({ phase: key, s: plan.time_s[key] }));
  const total = whole.reduce((sum, p) => sum + p.s, 0);
  const most = whole.reduce((a, b) => (b.s > (a?.s || 0) ? b : a), null);
  const rows = Object.keys(PHASES).filter((key) => inLayer(key) > 0 || whole.some((p) => p.phase === key));
  const cell = { py: 0.25, px: 1, border: 0 };

  return (
    <Paper sx={{ p: 1.5, mt: 1 }}>
      <Stack direction="row" spacing={1} alignItems="center" sx={{ minHeight: 32 }}>
        <Typography variant="body2" sx={{ flex: 1 }} aria-live="off">
          <b>{live ? "Now" : "Layer"}{live && exposing < 0 ? "" : ` ${live ? "layer " : ""}${layer + 1}/${plan.layers}`}</b>{" · "}
          {job.running && job.paused ? "Paused." : phase ? (!plan.lift && PHASES[phase].onGlass) || PHASES[phase].says : "What happens in this layer:"}
          {phase && ` Glass ${fmtUm(state.over)} over ${plan.lift ? "the film" : "its start"}.`}
        </Typography>
        {!live && (
          <Button size="small" startIcon={playing ? <StopIcon /> : <PlayArrowIcon />}
            onClick={() => setPlayedAt(playing ? null : performance.now())}>{playing ? "Stop playing" : "Play this layer"}</Button>
        )}
      </Stack>
      <Box component="svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`side view: ${phase ? PHASES[phase].name : "at rest"}`}
        sx={{ display: "block", width: "100%", maxHeight: 260 }}>
        <SideView plan={plan} phase={phase} f={state.f} over={state.over} n={n} colors={colors} theme={theme} />
      </Box>
      <Stack spacing={1} sx={{ mt: 1 }}>
        <TimeBar label="this layer" parts={steps} colors={colors} height={12} at={passed} />
        <Table size="small" sx={{ width: "auto" }}>
          <TableHead>
            <TableRow>
              {["", "this layer", "all layers"].map((head) => <TableCell key={head} align="right" sx={{ ...cell, color: "text.secondary" }}>{head}</TableCell>)}
            </TableRow>
          </TableHead>
          <TableBody>
            {rows.map((key) => (
              <TableRow key={key}>
                <TableCell sx={cell}>
                  <Box component="span" sx={{ display: "inline-block", width: 10, height: 10, borderRadius: "3px", bgcolor: colors[key], mr: 1 }} />
                  {PHASES[key].name}
                </TableCell>
                <TableCell align="right" sx={cell}>{inLayer(key) > 0 ? fmtS(inLayer(key)) : ""}</TableCell>
                <TableCell align="right" sx={cell}>{plan.time_s?.[key] > 0 ? fmtS(plan.time_s[key]) : ""}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
        {total > 0 && (
          <>
            <TimeBar label="all layers" parts={whole} colors={colors} height={8} />
            <Typography variant="caption" color="text.secondary">
              About {fmtS(total)} in all{most.s > total / 5 ? `, most of it for “${PHASES[most.phase].name}”${PHASES[most.phase].shorter ? `. Shorter with: ${PHASES[most.phase].shorter}` : ""}` : ""}.
            </Typography>
          </>
        )}
      </Stack>
    </Paper>
  );
};

export default PrintProcess;

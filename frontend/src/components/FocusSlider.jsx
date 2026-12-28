// Z as a slider with absolute positions (µm, the frame of getPositionerPositions). It shows a
// window around the focus, not the whole travel, so that a slip of the finger stays small; the
// stage moves once, when the handle is let go. The travel limits and the Z limit of the lenses
// bound the slider, and the backend still refuses what is outside them.
import React, { useCallback, useEffect, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import { Box, IconButton, MenuItem, Select, Slider, Tooltip, Typography } from "@mui/material";
import { FilterCenterFocus, KeyboardArrowDown, KeyboardArrowUp } from "@mui/icons-material";
import { getPositionState, setPosition } from "../state/slices/PositionSlice";
import getPositions from "../backendapi/apiPositionerControllerGetPositions";
import movePositioner from "../backendapi/apiPositionerControllerMovePositioner";
import movePositionerXYZ from "../backendapi/apiPositionerControllerMovePositionerXYZ";
import useMotorSteps, { formatUm, MOTOR_STEP } from "../hooks/useMotorSteps";
import useStoredState from "../hooks/useStoredState";
import { useT } from "../i18n";
import useTravelLimits, { useStageMotionLock } from "../utils/useTravelLimits";
import FreeNumberField from "./FreeNumberField";
import useObjectiveGuard from "./objective/useObjectiveGuard";

// half of the window, and the step of the arrow buttons that goes with it (µm)
const SPANS = { 10: MOTOR_STEP, 50: 1, 200: 5, 1000: 20 };
const ARRIVAL_MS = 8000; // a target that is not reached by then is forgotten

/** [min, max] of the slider: `half` around `centre`, inside the enabled travel limits and, towards
 *  the sample, up to the Z limit here (`guard`, the state of the lens protection). */
export function focusWindow(centre, half, limits, guard) {
  let low = limits?.enabled && limits.min != null ? limits.min : -Infinity;
  let high = limits?.enabled && limits.max != null ? limits.max : Infinity;
  if (guard?.active && guard.limit) {
    if (guard.zTowardSample === "negative") low = Math.max(low, guard.limit.z);
    else high = Math.min(high, guard.limit.z);
  }
  return [Math.max(low, centre - half), Math.min(high, centre + half)];
}

export default function FocusSlider({ height = 220, onDark = false, speed }) {
  const t = useT();
  const dispatch = useDispatch();
  const { z } = useSelector(getPositionState);
  const { limits } = useTravelLimits();
  const { guard } = useObjectiveGuard(30000);
  const { locked, reasons } = useStageMotionLock();
  const { stepOf } = useMotorSteps();
  const [half, setHalf] = useStoredState("imswitch-focus-slider-range", 50);
  const [known, setKnown] = useState(false); // Redux starts with Z = 0, wherever the stage is
  const [centre, setCentre] = useState(0);
  const [draft, setDraft] = useState(null); // under the finger
  const [target, setTarget] = useState(null); // sent to the stage

  useEffect(() => {
    let left = false;
    Promise.resolve(getPositions())
      .then((all) => {
        const position = Object.values(all || {})[0];
        if (left || position?.Z == null) return;
        dispatch(setPosition({ z: position.Z }));
        setCentre(position.Z);
        setKnown(true);
      })
      .catch(() => {});
    return () => { left = true; };
  }, [dispatch]);

  const arrived = target == null || Math.abs(z - target) < Math.max(0.2, 1.5 * stepOf("Z", MOTOR_STEP));
  useEffect(() => {
    if (arrived) {
      setTarget(null);
      return undefined;
    }
    const id = setTimeout(() => setTarget(null), ARRIVAL_MS);
    return () => clearTimeout(id);
  }, [arrived, target]);

  // moved elsewhere (jog pad, autofocus): the window goes along
  const [min, max] = focusWindow(centre, half, limits.Z, guard);
  const outside = draft == null && target == null && (z < min || z > max);
  useEffect(() => {
    if (known && outside) setCentre(z);
  }, [known, outside, z]);

  const goTo = useCallback((value) => {
    setTarget(value);
    movePositionerXYZ({ z: value, isAbsolute: true, speed }).catch(() => setTarget(null));
  }, [speed]);

  const nudge = stepOf("Z", SPANS[half] ?? 1);
  const step = (sign) => movePositioner({ axis: "Z", dist: sign * nudge }).catch(() => {});
  const off = !known || locked;
  const color = onDark ? "#fff" : "text.primary";
  const value = draft ?? target ?? z;
  const stop = (e) => e.stopPropagation(); // keep drags off the image below

  const arrow = (sign, Icon) => (
    <Tooltip arrow title={sign > 0 ? t("Focus up by {um} µm", { um: formatUm(nudge) }) : t("Focus down by {um} µm", { um: formatUm(nudge) })}>
      <span>
        <IconButton size="small" disabled={off} onClick={() => step(sign)} sx={{ color }}
          aria-label={sign > 0 ? t("Focus up") : t("Focus down")}>
          <Icon />
        </IconButton>
      </span>
    </Tooltip>
  );
  return (
    <Box
      onPointerDown={stop} onMouseDown={stop} onClick={stop} onWheel={stop} onDoubleClick={stop}
      sx={{
        display: "flex", flexDirection: "column", alignItems: "center", gap: 0.5, color,
        width: "6.5rem",
        ...(onDark && { bgcolor: "rgba(0,0,0,0.6)", borderRadius: 1, p: 0.75 }),
      }}
    >
      <Typography variant="caption" sx={{ fontWeight: 700 }}>{t("Focus (µm)")}</Typography>
      {arrow(1, KeyboardArrowUp)}
      <Typography variant="caption" sx={{ opacity: 0.7 }}>{max.toFixed(0)}</Typography>
      <Slider
        orientation="vertical" size="small" track={false} disabled={off} aria-label={t("Focus position")}
        min={min} max={Math.max(max, min + 0.1)} step={Math.min(1, stepOf("Z", MOTOR_STEP))}
        value={Math.min(max, Math.max(min, value))}
        onChange={(_, v) => setDraft(v)}
        onChangeCommitted={(_, v) => { setDraft(null); goTo(v); }}
        valueLabelDisplay="auto" valueLabelFormat={(v) => v.toFixed(1)}
        marks={[{ value: Math.min(max, Math.max(min, z)) }]}
        sx={{
          height, color: onDark ? "#90caf9" : "primary.main",
          "& .MuiSlider-mark": { width: 14, height: 2, bgcolor: "warning.main", opacity: 1 },
        }}
      />
      <Typography variant="caption" sx={{ opacity: 0.7 }}>{min.toFixed(0)}</Typography>
      {arrow(-1, KeyboardArrowDown)}
      <FreeNumberField
        label="Z" value={Number(value.toFixed(2))} onCommit={goTo} disabled={off} fullWidth={false}
        InputLabelProps={{ shrink: true, sx: { color } }}
        sx={{ "& input": { py: "4px", color, textAlign: "center" } }}
      />
      <Box sx={{ display: "flex", alignItems: "center" }}>
        <Tooltip arrow placement="left" title={t("How far the slider reaches from its middle")}>
          <Select
            size="small" variant="standard" disableUnderline value={half} sx={{ color, fontSize: "0.8rem", "& svg": { color } }}
            onChange={(e) => { setHalf(e.target.value); setCentre(z); }}
            inputProps={{ "aria-label": t("Range of the focus slider") }}
          >
            {Object.keys(SPANS).map((v) => <MenuItem key={v} value={Number(v)}>{`± ${v}`}</MenuItem>)}
          </Select>
        </Tooltip>
        <Tooltip arrow title={t("Put the current focus in the middle")}>
          <IconButton size="small" onClick={() => setCentre(z)} sx={{ color }} aria-label={t("Centre the focus slider")}>
            <FilterCenterFocus fontSize="small" />
          </IconButton>
        </Tooltip>
      </Box>
      {locked && (
        <Typography variant="caption" sx={{ textAlign: "center", lineHeight: 1.2 }}>
          {t("Off: {reasons}", { reasons: reasons.join(", ") })}
        </Typography>
      )}
    </Box>
  );
}

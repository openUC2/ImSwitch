// A speed, typed and shown in mm/s; per="s²": an acceleration. `value`, `min`, `presets` and onCommit are
// in motor steps/s, as everywhere behind the page (utils/motorSpeed.js).
import React from "react";
import { InputAdornment } from "@mui/material";
import FreeNumberField from "./FreeNumberField";
import { useT } from "../i18n";
import { speedUnit, toMmPerS, toStepsPerS } from "../utils/motorSpeed.js";

export default function SpeedField({ value, stepUm, min = 1, presets, per = "s", onCommit, InputProps, ...props }) {
  const t = useT();
  const shown = (v) => (stepUm ? toMmPerS(v, stepUm) : Number(v));
  return (
    <FreeNumberField
      value={shown(value)}
      min={shown(min)}
      onCommit={(v) => onCommit(stepUm ? toStepsPerS(v, stepUm) : v)}
      inputProps={{ inputMode: "decimal", ...(presets ? { "data-keypad-presets": presets.map(shown).join(",") } : {}) }}
      InputProps={{ endAdornment: <InputAdornment position="end">{speedUnit(t, stepUm, per)}</InputAdornment>, ...InputProps }}
      {...props}
    />
  );
}

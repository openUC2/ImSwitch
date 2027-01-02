// src/components/objective/ObjectiveJogPanel.jsx
// Step the turret (A), the focus (Z) and the stored focus by a chosen distance. One step per
// tap, no hold-to-run: Z drives the objective towards the sample.
import React, { useState } from "react";
import { useSelector } from "react-redux";
import { Box, Button, ToggleButton, ToggleButtonGroup, Typography } from "@mui/material";
import RemoveRoundedIcon from "@mui/icons-material/RemoveRounded";
import AddRoundedIcon from "@mui/icons-material/AddRounded";
import MyLocationRoundedIcon from "@mui/icons-material/MyLocationRounded";
import { fmt } from "./objectiveSlots";
import { towards } from "./lensProtection";
import LensClearance from "./LensClearance.jsx";
import * as objectiveSlice from "../../state/slices/ObjectiveSlice.js";
import { useT } from "../../i18n";

const A_STEPS = [10, 100, 1000];
const Z_STEPS = [1, 10, 100, 1000];
const FOCUS_STEPS = [10, 100]; // the server takes no larger ones, and only this close to the stored focus

function JogRow({ label, hint, value, steps, step, onStep, onJog, minusLabel, plusLabel, disabled = false, children }) {
  return (
    <Box sx={{ display: "flex", flexDirection: "column", gap: 0.75 }}>
      <Box sx={{ display: "flex", alignItems: "baseline", gap: 1 }}>
        <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
          {label}
        </Typography>
        <Typography variant="caption" sx={{ color: "text.secondary", flex: 1 }}>
          {hint}
        </Typography>
        <Typography variant="body2" sx={{ fontFamily: "monospace", fontWeight: 600 }}>
          {fmt(value)} µm
        </Typography>
      </Box>
      <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
        <Button
          variant="outlined"
          aria-label={minusLabel}
          disabled={disabled}
          onClick={() => onJog(-step)}
          sx={{ minWidth: 52, height: 44, flexShrink: 0 }}
        >
          <RemoveRoundedIcon />
        </Button>
        <ToggleButtonGroup
          exclusive
          size="small"
          value={step}
          onChange={(_, v) => v !== null && onStep(v)}
          sx={{ flex: 1, "& .MuiToggleButton-root": { flex: 1, height: 44, fontVariantNumeric: "tabular-nums" } }}
        >
          {steps.map((s) => (
            <ToggleButton key={s} value={s}>
              {s}
            </ToggleButton>
          ))}
        </ToggleButtonGroup>
        <Button
          variant="outlined"
          aria-label={plusLabel}
          disabled={disabled}
          onClick={() => onJog(step)}
          sx={{ minWidth: 52, height: 44, flexShrink: 0 }}
        >
          <AddRoundedIcon />
        </Button>
        {children}
      </Box>
    </Box>
  );
}

export default function ObjectiveJogPanel({ position, hasMotor, onJog, onStepFocus, onUseCurrentFocus }) {
  const t = useT();
  const [aStep, setAStep] = useState(100);
  const [zStep, setZStep] = useState(10);
  const [focusStep, setFocusStep] = useState(10);
  const [stepping, setStepping] = useState(false);
  const { guard } = useSelector(objectiveSlice.getObjectiveState);
  const lens = guard?.lenses?.find((l) => l.slot === guard.slot);
  const far = lens && towards(guard) * (lens.focusHere - Number(position.z)) > Math.max(...FOCUS_STEPS);

  const stepFocus = async (distance) => {
    setStepping(true);
    await onStepFocus(distance);
    setStepping(false);
  };

  return (
    <Box sx={{ display: "flex", flexDirection: "column", gap: 1.5 }}>
      {hasMotor && (
        <JogRow
          label={t("Turret (A)")}
          hint={t("slides the revolver")}
          value={position.a}
          steps={A_STEPS}
          step={aStep}
          onStep={setAStep}
          onJog={(d) => onJog("A", d)}
          minusLabel={t("Move turret by {um} µm", { um: `-${aStep}` })}
          plusLabel={t("Move turret by {um} µm", { um: `+${aStep}` })}
        />
      )}
      <JogRow
        label={t("Focus (Z)")}
        hint={guard?.zTowardSample === "negative" ? t("− moves towards the sample") : t("+ moves towards the sample")}
        value={position.z}
        steps={Z_STEPS}
        step={zStep}
        onStep={setZStep}
        onJog={(d) => onJog("Z", d)}
        minusLabel={t("Move focus by {um} µm", { um: `-${zStep}` })}
        plusLabel={t("Move focus by {um} µm", { um: `+${zStep}` })}
      />
      {Number.isFinite(lens?.focus) && (
        <JogRow
          label={t("Stored focus")}
          hint={far ? t("first go to Z {z} µm", { z: fmt(lens.focusHere) }) : t("moves with Z, and the Z limit with it")}
          value={lens.focus}
          steps={FOCUS_STEPS}
          step={focusStep}
          onStep={setFocusStep}
          onJog={stepFocus}
          disabled={far || stepping}
          minusLabel={t("Move stored focus by {um} µm", { um: `-${focusStep}` })}
          plusLabel={t("Move stored focus by {um} µm", { um: `+${focusStep}` })}
        >
          <Button variant="outlined" startIcon={<MyLocationRoundedIcon />} onClick={onUseCurrentFocus} sx={{ height: 44, flexShrink: 0 }}>
            {t("Use current")}
          </Button>
        </JogRow>
      )}
      <LensClearance guard={guard} z={position.z} compact />
    </Box>
  );
}

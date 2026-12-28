// src/components/objective/SampleSurfacePanel.jsx
// Where the sample in place lies. The stored foci belong to the sample they were measured on;
// a thicker slide or another holder moves the surface, and the limits have to follow.
import React, { useState } from "react";
import { Alert, Box, Button, ButtonBase, Chip, Typography } from "@mui/material";
import { useTheme } from "@mui/material/styles";
import CenterFocusStrongRoundedIcon from "@mui/icons-material/CenterFocusStrongRounded";
import { fmt } from "./objectiveSlots";
import { length, towards } from "./lensProtection";
import { useT } from "../../i18n";

/** A slide over the tip of a lens; the sample (coloured) on its near or its far face. */
function SideSketch({ kind }) {
  const { palette } = useTheme();
  const glass = palette.mode === "dark" ? "#33434d" : "#d4e5ee";
  const edge = palette.mode === "dark" ? "#62808f" : "#94b5c6";
  const sampleY = kind === "far" ? 9 : 21;
  return (
    <svg viewBox="0 0 90 56" width="90" height="56" aria-hidden="true">
      <rect x={4} y={10} width={82} height={10} fill={glass} stroke={edge} strokeWidth={0.75} />
      {kind === "unknown" ? (
        <text x={45} y={19} textAnchor="middle" fontSize={11} fontWeight={700} fill={palette.text.primary}>?</text>
      ) : (
        <line x1={26} x2={64} y1={sampleY} y2={sampleY} stroke={palette.secondary.main} strokeWidth={3} />
      )}
      {kind !== "unknown" && <path d={`M38 42L45 ${sampleY}L52 42Z`} fill={palette.primary.main} fillOpacity={0.35} />}
      <path d="M36 42h18l5 5v9h-28v-9z" fill="#d9d6cf" stroke="rgba(0,0,0,0.45)" strokeWidth={0.75} />
    </svg>
  );
}

const SIDES = [
  { kind: "near", glass: 170, title: "Faces the lens", text: "or behind a cover slip" },
  { kind: "far", glass: 1000, title: "Seen through a slide", text: "1 mm of glass in between" },
  { kind: "unknown", glass: null, title: "Not sure", text: "the lens stops earlier" },
];
export const SIDE_LABELS = SIDES.flatMap((s) => [s.title, s.text]); // for the translation test

const kindOf = (surface) =>
  surface.kind === "none" ? "unknown" : (SIDES.find((s) => s.glass === surface.glassUm)?.kind ?? "unknown");

export default function SampleSurfacePanel({ guard, busy, onAdd, onClear }) {
  const t = useT();
  const { surface } = guard;
  const [kind, setKind] = useState(() => kindOf(surface));
  const chosen = SIDES.find((s) => s.kind === kind);
  const measured = surface.kind !== "none";
  // positive: the lens goes further than for the sample the foci were stored on
  const here = towards(guard) * (surface.here || 0);

  return (
    <Box>
      <Typography variant="body2" sx={{ color: "text.secondary", mb: 1.5 }}>
        {t("The limits count from the stored focus. A thicker slide or another holder moves the sample: focus on it once, best with the lower magnification, and the limits move along. Measure three places far apart and they follow a tilted slide too.")}
      </Typography>
      <Typography variant="body2" sx={{ mb: 0.75 }}>{t("Which side is the sample on?")}</Typography>
      <Box role="radiogroup" aria-label={t("Which side is the sample on?")} sx={{ display: "flex", gap: 1, flexWrap: "wrap", mb: 1.5 }}>
        {SIDES.map((s) => (
          <ButtonBase
            key={s.kind}
            role="radio"
            aria-checked={kind === s.kind}
            onClick={() => setKind(s.kind)}
            sx={{
              flex: "1 1 150px",
              maxWidth: 230,
              flexDirection: "column",
              p: 1,
              borderRadius: 2,
              border: 2,
              borderColor: kind === s.kind ? "primary.main" : "divider",
              bgcolor: kind === s.kind ? "action.selected" : "transparent",
            }}
          >
            <SideSketch kind={s.kind} />
            <Typography variant="body2" sx={{ fontWeight: 600 }}>{t(s.title)}</Typography>
            <Typography variant="caption" sx={{ color: "text.secondary" }}>{t(s.text)}</Typography>
          </ButtonBase>
        ))}
      </Box>
      <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap", alignItems: "center" }}>
        <Button
          variant="contained"
          startIcon={<CenterFocusStrongRoundedIcon />}
          onClick={() => onAdd(chosen.glass)}
          disabled={busy || guard.slot === null}
          sx={{ minHeight: 44 }}
        >
          {t("The sample is in focus here")}
        </Button>
        <Button onClick={onClear} disabled={busy || !(measured || surface.found)} sx={{ minHeight: 44 }}>
          {t("Another sample is in")}
        </Button>
      </Box>
      {guard.slot === null && (
        <Typography variant="body2" sx={{ color: "warning.main", mt: 1 }}>
          {t("Which lens is in the beam is not known: switch to one first.")}
        </Typography>
      )}
      <Box sx={{ mt: 1.5 }}>
        {measured ? (
          <>
            <Typography variant="body2">
              {Math.abs(here) < 1
                ? t("Here this sample lies where the stored focus is.")
                : here > 0
                  ? t("Here this sample lies {distance} further from the lens than the stored focus.", { distance: length(here) })
                  : t("Here this sample lies {distance} closer to the lens than the stored focus.", { distance: length(-here) })}
              {surface.kind === "plane"
                ? ` ${t("Tilt: {x} µm/mm in X, {y} µm/mm in Y.", { x: fmt(surface.tiltX, 2), y: fmt(surface.tiltY, 2) })}`
                : ""}
            </Typography>
            <Box sx={{ display: "flex", gap: 0.75, flexWrap: "wrap", mt: 0.75 }}>
              {surface.points.map((p) => (
                <Chip
                  key={`${p.x}/${p.y}`}
                  size="small"
                  variant="outlined"
                  label={`X ${fmt(p.x / 1000, 1)} · Y ${fmt(p.y / 1000, 1)} mm: Z ${fmt(p.z, 0)} µm`}
                />
              ))}
            </Box>
          </>
        ) : (
          <Typography variant="body2" sx={{ color: "text.secondary" }}>
            {t("Not measured: the sample counts as lying where the foci were stored.")}
          </Typography>
        )}
        {surface.found > 0 && (
          <Typography variant="body2" sx={{ color: "text.secondary", mt: 0.75 }}>
            {t("Places found by autofocus, which count too: {n}", { n: surface.found })}
          </Typography>
        )}
        {surface.warning === "pointsTooClose" && (
          <Alert severity="info" sx={{ mt: 1 }}>{t("The places are too close together to say how the slide is tilted. Measure further apart.")}</Alert>
        )}
        {surface.warning === "tooSteep" && (
          <Alert severity="warning" sx={{ mt: 1 }}>{t("The places do not fit a slide: one of them is probably out of focus. Until then the nearest one counts everywhere.")}</Alert>
        )}
      </Box>
    </Box>
  );
}

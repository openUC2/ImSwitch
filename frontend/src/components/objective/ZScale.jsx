// src/components/objective/ZScale.jsx
// The travel of Z around the sample as one bar: where the turret may turn, where each lens is in
// focus, where Z stops and where it is now. Towards the sample is always to the right.
import React from "react";
import { Box, Typography } from "@mui/material";
import { alpha, useTheme } from "@mui/material/styles";
import { towards } from "./lensProtection";
import { useT } from "../../i18n";

const LABEL = 15; // % of the width a label needs
const um = (v) => `${Math.round(v).toLocaleString()} µm`;

/** Label places (%), `gap` apart and in the order of the marks, inside 0…100. */
export const spread = (places, gap = LABEL) => {
  const order = places.map((at, i) => i).sort((a, b) => places[a] - places[b]);
  const out = [];
  order.forEach((i, k) => { out[i] = Math.max(places[i], k ? out[order[k - 1]] + gap : gap / 2); });
  [...order].reverse().forEach((i, k, all) => { out[i] = Math.min(out[i], k ? out[all[k - 1]] - gap : 100 - gap / 2); });
  return out;
};

export default function ZScale({ guard, z }) {
  const t = useT();
  const { palette } = useTheme();
  const now = Number(z);
  if (!guard.limit || guard.clearZ === null || !Number.isFinite(now)) return null;

  const sign = towards(guard);
  const marks = [
    ...guard.lenses.filter((l) => l.focusHere !== null)
      .map((l) => ({ z: l.focusHere, name: l.name, text: t("in focus"), color: palette.primary.main })),
    ...(guard.hasTurret ? [{ z: guard.clearZ, name: t("retracted"), color: palette.success.main }] : []),
    { z: guard.limit.z, name: t("Z stops here"), color: palette.error.main, bold: true },
  ];
  const all = [...marks.map((m) => sign * m.z), sign * now];
  const low = Math.min(...all);
  const span = Math.max(...all) - low || 1;
  const at = (value) => 6 + (86 * (sign * value - low)) / span;
  const labels = spread(marks.map((m) => at(m.z)));
  const [clear, stop] = [guard.hasTurret ? at(guard.clearZ) : 0, at(guard.limit.z)];
  const nowAt = at(now);

  return (
    <Box sx={{ overflowX: "auto", overflowY: "hidden" }}>
      <Box
        role="img"
        aria-label={t("Z is at {now} and stops at {limit}", { now: um(now), limit: um(guard.limit.z) })}
        sx={{ position: "relative", minWidth: 560, height: 126, "& > *": { position: "absolute" } }}
      >
        <Box sx={{ left: `clamp(48px, ${nowAt}%, calc(100% - 48px))`, top: 0, transform: "translateX(-50%)" }}>
          <Typography variant="body2" sx={{ fontWeight: 700, whiteSpace: "nowrap" }}>{t("now {z}", { z: um(now) })}</Typography>
        </Box>
        <Box sx={{ left: `${nowAt}%`, top: 21, ml: "-6px", border: "6px solid transparent", borderTopColor: "text.primary", borderBottom: 0 }} />
        <Box sx={{ left: 0, top: 28, width: `${clear}%`, height: 20, borderRadius: "10px 0 0 10px", bgcolor: alpha(palette.success.main, 0.45), overflow: "hidden", textAlign: "center" }}>
          {clear > 25 && <Typography variant="caption" sx={{ lineHeight: "20px", whiteSpace: "nowrap" }}>{t("the turret may turn")}</Typography>}
        </Box>
        <Box sx={{ left: `${clear}%`, top: 28, width: `${Math.max(0, stop - clear)}%`, height: 20, bgcolor: alpha(palette.primary.main, 0.45) }} />
        <Box sx={{ left: `${stop}%`, right: 0, top: 28, height: 20, borderRadius: "0 10px 10px 0", background: `repeating-linear-gradient(135deg, ${alpha(palette.error.main, 0.65)} 0 3px, ${alpha(palette.error.main, 0.15)} 3px 9px)` }} />
        <Box component="svg" viewBox="0 0 100 16" preserveAspectRatio="none" aria-hidden="true" sx={{ left: 0, top: 48, width: "100%", height: 16 }}>
          {marks.map((m, i) => (
            <path key={i} d={`M${at(m.z)} 0V5L${labels[i]} 16`} fill="none" stroke={m.color} strokeWidth={2} vectorEffect="non-scaling-stroke" />
          ))}
        </Box>
        {marks.map((m, i) => (
          <Box key={i} sx={{ left: `${labels[i]}%`, top: 64, width: `${LABEL - 1}%`, transform: "translateX(-50%)", textAlign: "center" }}>
            <Typography variant="caption" component="div" noWrap sx={{ fontWeight: m.bold ? 700 : 400, lineHeight: 1.3 }}>{m.name}</Typography>
            {m.text && <Typography variant="caption" component="div" noWrap sx={{ lineHeight: 1.3 }}>{m.text}</Typography>}
            <Typography variant="caption" component="div" noWrap sx={{ color: "text.secondary", lineHeight: 1.3, fontVariantNumeric: "tabular-nums" }}>{um(m.z)}</Typography>
          </Box>
        ))}
      </Box>
    </Box>
  );
}

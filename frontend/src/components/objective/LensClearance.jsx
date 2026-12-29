// src/components/objective/LensClearance.jsx
// How far the lens may still go towards the sample, live. `compact`: one line for the panels
// the stage is driven from (Live View, jog panel).
import React from "react";
import { Box, Button, Typography } from "@mui/material";
import ShieldRoundedIcon from "@mui/icons-material/ShieldRounded";
import WarningAmberRoundedIcon from "@mui/icons-material/WarningAmberRounded";
import VerticalAlignBottomRoundedIcon from "@mui/icons-material/VerticalAlignBottomRounded";
import { closeness, distanceLeft, length } from "./lensProtection";
import { useT } from "../../i18n";

/** Compact: which lens or part sets the limit, when it is not simply the lens in the beam. */
const reason = (guard, t) => {
  const { limit, slot } = guard;
  if (limit.why === "holder") return t("the sample holder is in the way here");
  if (slot === null) return t("the lens in the beam is not known, so both count");
  if (limit.slot !== slot) return t("because of {name} beside the beam", { name: limit.name });
  return "";
};

/** Where Z stops, which lens says so, and why. */
const sentence = (guard, t) => {
  const { limit, slot, holder } = guard;
  const values = { z: Math.round(limit.z).toLocaleString(), name: limit.name };
  if (limit.why === "holder") {
    return holder.hasModel
      ? t("Z stops at {z} µm here: the sample holder hangs below the sample, and the {name} stays clear of it.", values)
      : t("Z stops at {z} µm here: the sample holder hangs {depth} below the sample, and the {name} stays clear of it.", { ...values, depth: length(holder.rimDepthUm) });
  }
  if (!guard.flat && slot !== null && limit.slot !== slot) {
    return t("Z stops at {z} µm here, because of the {name} beside the beam: there the sample lies closer to it. The limit follows the stage.", values);
  }
  const lens = guard.lenses.find((l) => l.slot === limit.slot);
  values.past = length(lens?.allowed);
  return [
    !(lens?.workingDistance > 0)
      ? t("Z stops at {z} µm. There the {name} is {past} past its focus. Its working distance is not set, so that is all it gets.", values)
      : Math.abs(2 * lens.allowed - 1000 * lens.workingDistance) < 1
        ? t("Z stops at {z} µm. There the {name} is {past} past its focus, half its working distance.", values)
        : t("Z stops at {z} µm. There the {name} is {past} past its focus.", values),
    guard.hasTurret && guard.lenses.length > 1 ? t("It would touch the sample first, so it sets the limit for both lenses.") : "",
  ].filter(Boolean).join(" ");
};

export default function LensClearance({ guard, z, compact = false, onRetract, busy }) {
  const t = useT();
  const left = distanceLeft(guard, z);
  if (left === null) return null;
  const state = closeness(guard, z);
  const color = { ok: "success", near: "warning", past: "error" }[state];
  const Icon = state === "ok" ? ShieldRoundedIcon : WarningAmberRoundedIcon;
  const headline =
    state === "past"
      ? t("Too close by {distance}: Z only moves away from the sample", { distance: length(-left) })
      : t("{distance} left towards the sample", { distance: length(left) });
  const why = reason(guard, t);

  if (compact) {
    return (
      <Typography variant="caption" component="div" sx={{ mt: 1, display: "flex", alignItems: "center", gap: 0.5, color: state === "ok" ? "text.secondary" : `${color}.main` }}>
        <Icon sx={{ fontSize: 16 }} color={color} />
        <span>
          {headline}
          {why ? ` (${why})` : ""}
        </span>
      </Typography>
    );
  }

  return (
    <Box sx={{ display: "flex", alignItems: "center", gap: 2, flexWrap: "wrap" }}>
      <Icon color={color} sx={{ fontSize: 40 }} />
      <Box sx={{ flex: "1 1 260px", minWidth: 0 }}>
        <Typography variant="h6" component="div" sx={{ fontWeight: 700, fontVariantNumeric: "tabular-nums" }}>
          {headline}
        </Typography>
        <Typography variant="body2" sx={{ color: "text.secondary", maxWidth: "80ch" }}>
          {sentence(guard, t)}
        </Typography>
      </Box>
      {onRetract && (
        <Button variant="outlined" startIcon={<VerticalAlignBottomRoundedIcon />} onClick={onRetract} disabled={busy} sx={{ minHeight: 44 }}>
          {t("Retract lens")}
        </Button>
      )}
    </Box>
  );
}

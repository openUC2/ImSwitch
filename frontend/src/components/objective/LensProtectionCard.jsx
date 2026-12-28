// src/components/objective/LensProtectionCard.jsx
// One objective: drawn with its working distance, and the few values that decide how close it
// may get to the sample.
import React from "react";
import { Box, Button, Chip, Paper, Typography } from "@mui/material";
import CameraRoundedIcon from "@mui/icons-material/CameraRounded";
import MyLocationRoundedIcon from "@mui/icons-material/MyLocationRounded";
import LensDrawing from "./LensDrawing.jsx";
import NumberSetting from "./NumberSetting.jsx";
import { fmt } from "./objectiveSlots";
import { length, towards } from "./lensProtection";
import { useT } from "../../i18n";

export default function LensProtectionCard({ guard, lens, z, onChange, onPick, onUseFocus }) {
  const t = useT();
  const inBeam = guard.slot === lens.slot;
  const distance =
    inBeam && lens.gap && lens.focusHere !== null && Number.isFinite(Number(z))
      ? lens.gap - towards(guard) * (Number(z) - lens.focusHere)
      : null;

  return (
    <Paper
      variant="outlined"
      component="section"
      aria-label={lens.name}
      sx={{ p: 2, borderRadius: 2, borderWidth: inBeam ? 2 : 1, borderColor: inBeam ? "primary.main" : "divider", minWidth: 0 }}
    >
      <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1, flexWrap: "wrap" }}>
        <Typography variant="h6" sx={{ fontWeight: 700 }}>{t("Slot {n}", { n: lens.slot + 1 })}</Typography>
        <Typography sx={{ color: "text.secondary", flex: 1, minWidth: 0 }} noWrap>{lens.name}</Typography>
        {inBeam && <Chip size="small" color="primary" label={t("In beam")} />}
      </Box>

      <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap", alignItems: "flex-start" }}>
        <Box sx={{ flex: "1 1 260px", maxWidth: 380, minWidth: 0, mx: "auto" }}>
          <LensDrawing
            lens={lens}
            style={lens.gap ? undefined : { width: "51%", margin: "0 auto" }} // the same scale without the enlarged gap
            zone={lens.gap ? { gap: lens.gap, allowed: lens.allowed, distance } : null}
          />
          <Button fullWidth variant="outlined" startIcon={<CameraRoundedIcon />} onClick={onPick} sx={{ mt: 1, minHeight: 40 }}>
            {t("Choose lens…")}
          </Button>
        </Box>

        <Box sx={{ flex: "1 1 240px", minWidth: 0, display: "flex", flexDirection: "column", gap: 1.5 }}>
          <Box sx={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 1 }}>
            <NumberSetting
              label={t("Working distance")}
              value={lens.workingDistance}
              unit="mm"
              min={0.01}
              max={100}
              required
              presets="0.17,0.6,1,4,17"
              helper={
                lens.workingDistance
                  ? ""
                  : lens.suggestion
                    ? t("“WD” on the lens; {name} has {wd}", { name: lens.suggestion.name, wd: fmt(lens.suggestion.workingDistanceMm, 2) })
                    : t("“WD” on the lens")
              }
              onSave={(v) => onChange({ workingDistance: v })}
            />
            <NumberSetting
              label={t("Width of the front")}
              value={lens.noseDiameter}
              unit="mm"
              min={1}
              max={100}
              presets="12,16,20,22,26"
              onSave={(v) => onChange({ noseDiameter: v })}
            />
          </Box>

          <Box sx={{ display: "flex", alignItems: "center", gap: 1, flexWrap: "wrap" }}>
            <Box sx={{ flex: "1 1 120px" }}>
              <Typography variant="body2" sx={{ color: "text.secondary" }}>{t("In focus at Z")}</Typography>
              <Typography sx={{ fontWeight: 600, fontVariantNumeric: "tabular-nums" }}>
                {lens.focus === null ? t("not set") : `${fmt(lens.focus, 1)} µm`}
              </Typography>
            </Box>
            <Button size="small" variant="outlined" startIcon={<MyLocationRoundedIcon />} onClick={onUseFocus} disabled={!inBeam}>
              {t("Use current")}
            </Button>
          </Box>

          {lens.allowed !== null && (
            <Typography variant="body2">
              {lens.gap
                ? t("May go {past} past its focus. {rest} stay free to the glass.", {
                    past: length(lens.allowed),
                    rest: length(Math.max(0, lens.gap - lens.allowed)),
                  })
                : t("May go {past} past its focus, half the working distance once that is set.", { past: length(lens.allowed) })}
              {lens.depthOfField ? ` ${t("Depth of field: {dof}.", { dof: length(lens.depthOfField) })}` : ""}
            </Typography>
          )}
        </Box>
      </Box>
    </Paper>
  );
}

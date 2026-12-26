// src/components/objective/LensPickerDialog.jsx
// Pick the mounted objective from drawn lenses: fills in its working distance and the width of
// its front, and (unless the slot has them) name, magnification and NA.
import React, { useEffect, useMemo, useState } from "react";
import {
  Box,
  Button,
  ButtonBase,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from "@mui/material";
import LensDrawing from "./LensDrawing.jsx";
import { fmt } from "./objectiveSlots";
import { sameOptics } from "./lensProtection";
import { apiGetObjectiveLibrary } from "../../backendapi/apiObjectiveGuard.js";
import { useT } from "../../i18n";

export default function LensPickerDialog({ open, lens, onClose, onPick }) {
  const t = useT();
  const [library, setLibrary] = useState(null);
  const [failed, setFailed] = useState(false);
  const [magnification, setMagnification] = useState(null); // null: all

  useEffect(() => {
    if (!open) return;
    setFailed(false);
    apiGetObjectiveLibrary()
      .then((list) => {
        setLibrary(list);
        const mounted = Number(lens?.magnification);
        setMagnification(list.some((l) => l.magnification === mounted) ? mounted : null);
      })
      .catch(() => setFailed(true));
  }, [open, lens?.magnification]);

  const steps = useMemo(
    () => [...new Set((library || []).map((l) => l.magnification))].sort((a, b) => a - b),
    [library],
  );
  const shown = (library || []).filter((l) => magnification === null || l.magnification === magnification);
  const isSet = (l) =>
    sameOptics(lens, l) && l.workingDistanceMm === lens.workingDistance && l.noseDiameterMm === lens.noseDiameter;

  return (
    <Dialog open={open} onClose={onClose} fullWidth maxWidth="md">
      <DialogTitle>{t("Which lens is in slot {n}?", { n: (lens?.slot ?? 0) + 1 })}</DialogTitle>
      <DialogContent>
        <ToggleButtonGroup
          exclusive
          size="small"
          value={magnification ?? "all"}
          onChange={(_, v) => v !== null && setMagnification(v === "all" ? null : v)}
          aria-label={t("Magnification")}
          sx={{ mb: 1.5, flexWrap: "wrap" }}
        >
          <ToggleButton value="all">{t("All")}</ToggleButton>
          {steps.map((m) => (
            <ToggleButton key={m} value={m}>{`${m}×`}</ToggleButton>
          ))}
        </ToggleButtonGroup>
        {failed && <Typography color="error">{t("The list of lenses could not be loaded.")}</Typography>}
        <Box sx={{ display: "grid", gap: 1.5, gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))" }}>
          {shown.map((l) => (
            <ButtonBase
              key={l.id}
              onClick={() => onPick(l)}
              aria-current={isSet(l) || undefined}
              sx={{
                display: "block",
                p: 1,
                borderRadius: 2,
                border: 1,
                borderColor: isSet(l) ? "primary.main" : "divider",
                textAlign: "center",
                "&:hover, &.Mui-focusVisible": { borderColor: "primary.main", bgcolor: "action.hover" },
              }}
            >
              <LensDrawing
                lens={{ ...l, workingDistance: l.workingDistanceMm, noseDiameter: l.noseDiameterMm }}
                title={l.name}
              />
              <Typography variant="body2" sx={{ fontWeight: 600, mt: 0.5 }}>{l.name}</Typography>
              <Typography variant="caption" sx={{ color: "text.secondary", display: "block" }}>
                {t("WD {wd} mm · front ⌀ {nose} mm", { wd: fmt(l.workingDistanceMm, 2), nose: fmt(l.noseDiameterMm, 0) })}
              </Typography>
              {isSet(l) && (
                <Typography variant="caption" sx={{ color: "primary.main", fontWeight: 600, display: "block" }}>{t("Set now")}</Typography>
              )}
            </ButtonBase>
          ))}
        </Box>
        <Typography variant="body2" sx={{ color: "text.secondary", mt: 2 }}>
          {t("These are typical catalogue values. Compare the working distance with the one engraved on your lens (“WD”) or in its data sheet before you rely on it.")}
        </Typography>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>{t("Cancel")}</Button>
      </DialogActions>
    </Dialog>
  );
}

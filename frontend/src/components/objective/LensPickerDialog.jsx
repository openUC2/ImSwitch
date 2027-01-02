// src/components/objective/LensPickerDialog.jsx
// Pick the mounted objective from drawn lenses: fills in its working distance and the width of
// its front, and (unless the slot has them) name, magnification and NA. The observation camera can read
// the stickers on the lenses: then only the lens it sees in this slot is offered.
import React, { useEffect, useMemo, useState } from "react";
import {
  Alert,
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
import { apiGetObjectiveLibrary, apiReadLensTags, refusalText } from "../../backendapi/apiObjectiveGuard.js";
import { useT } from "../../i18n";

export default function LensPickerDialog({ open, lens, onClose, onPick }) {
  const t = useT();
  const [library, setLibrary] = useState(null);
  const [failed, setFailed] = useState(false);
  const [magnification, setMagnification] = useState(null); // null: all
  const [seen, setSeen] = useState(null); // the lenses whose stickers the camera sees in this slot
  const [reading, setReading] = useState(false);
  const [note, setNote] = useState(""); // why none is offered

  useEffect(() => {
    if (!open) return;
    setFailed(false);
    setSeen(null);
    setNote("");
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
  const shown = seen || (library || []).filter((l) => magnification === null || l.magnification === magnification);

  const readStickers = async () => {
    setReading(true);
    setSeen(null);
    setNote("");
    try {
      const tags = (await apiReadLensTags()).filter((tag) => tag.slot === null || tag.slot === lens.slot);
      const lenses = tags.map((tag) => tag.lens).filter(Boolean);
      if (lenses.length) setSeen(lenses);
      else if (tags.length) setNote(t("Sticker {n} is not in the lens list.", { n: tags[0].tag }));
      else setNote(t("The camera reads no sticker of this lens. Take the slides out, switch the light off and try again."));
    } catch (e) {
      setNote(refusalText(e));
    }
    setReading(false);
  };
  const other = Number(lens?.magnification) > 0 && seen?.find((l) => !sameOptics(lens, l)); // than the one set up here
  const isSet = (l) =>
    sameOptics(lens, l) && l.workingDistanceMm === lens.workingDistance && l.noseDiameterMm === lens.noseDiameter;

  return (
    <Dialog open={open} onClose={onClose} fullWidth maxWidth="md">
      <DialogTitle>{t("Which lens is in slot {n}?", { n: (lens?.slot ?? 0) + 1 })}</DialogTitle>
      <DialogContent>
        <ToggleButtonGroup
          exclusive
          size="small"
          value={seen ? null : magnification ?? "all"}
          onChange={(_, v) => {
            if (v === null) return;
            setSeen(null);
            setMagnification(v === "all" ? null : v);
          }}
          aria-label={t("Magnification")}
          sx={{ mb: 1.5, flexWrap: "wrap" }}
        >
          <ToggleButton value="all">{t("All")}</ToggleButton>
          {steps.map((m) => (
            <ToggleButton key={m} value={m}>{`${m}×`}</ToggleButton>
          ))}
        </ToggleButtonGroup>
        <Button variant="outlined" onClick={readStickers} disabled={reading} sx={{ mb: 1.5, ml: 1.5, minHeight: 40 }}>
          {reading ? t("Reading…") : t("Read the stickers")}
        </Button>
        {seen && !other && <Alert severity="success" sx={{ mb: 1.5 }}>{t("The camera sees this lens. Click it to take its values.")}</Alert>}
        {other && (
          <Alert severity="error" sx={{ mb: 1.5 }}>
            {t("The sticker stands for {name}, but slot {n} is set up for a {magnification}×/{NA}. Read what is engraved on the lens. If that is not {name}, it has the wrong sticker: do not take these values, the Z limit would be wrong.",
              { name: other.name, n: lens.slot + 1, magnification: fmt(lens.magnification, 1), NA: fmt(lens.NA, 2) })}
          </Alert>
        )}
        {note && <Alert severity="warning" sx={{ mb: 1.5 }}>{note}</Alert>}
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

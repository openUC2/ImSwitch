// src/components/objective/LensProtectionNote.jsx
// Before a FRAME calibration: whether its focus search knows how close each lens may come to
// the glass. It uses the working distances even while the protection is switched off.
import React from "react";
import { Alert, Button } from "@mui/material";
import useObjectiveGuard from "./useObjectiveGuard.js";
import { openApp } from "../../utils/openApp.js";
import { useT } from "../../i18n";

export default function LensProtectionNote({ sx }) {
  const t = useT();
  const { guard } = useObjectiveGuard(30000);
  if (!guard?.supported) return null;
  const without = guard.lenses.filter((l) => !(l.workingDistance > 0));
  const action = (
    <Button color="inherit" size="small" onClick={() => openApp("objective")}>
      {t("Lens protection")}
    </Button>
  );
  if (without.length) {
    return (
      <Alert severity="warning" action={action} sx={sx}>
        {t("The working distance of {names} is not set. The focus search cannot stop before the lens reaches the glass: set it first.", { names: without.map((l) => l.name).join(", ") })}
      </Alert>
    );
  }
  return (
    <Alert severity={guard.active ? "success" : "info"} action={action} sx={sx}>
      {guard.active
        ? t("Lens protection is on: the focus search keeps every lens away from the glass, and the limits follow the foci it measures.")
        : t("The focus search stops before the glass, from the working distances of the lenses. Lens protection for everything else is off.")}
    </Alert>
  );
}

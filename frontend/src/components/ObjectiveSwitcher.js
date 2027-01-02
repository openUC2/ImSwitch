// src/components/ObjectiveSwitcher.js
// Compact objective switcher for the Live View panel/dock. Configuration
// lives on the Objective page; switching logic is shared with it through
// objective/useObjectiveActions.
import React, { useEffect, useState } from "react";
import { Box, Button, Paper, Tooltip, Typography } from "@mui/material";
import ObjectiveSlotButtons from "./objective/ObjectiveSlotButtons.jsx";
import useObjectiveActions from "./objective/useObjectiveActions.js";
import { getSlots, fmt } from "./objective/objectiveSlots.js";
import { useT } from "../i18n";

export default function ObjectiveSwitcher({ hostIP, hostPort }) {
  const t = useT();
  const { objectiveState: obj, pendingSlot, switchTo, refresh, readCurrentAZ, storePosition, notify } =
    useObjectiveActions();
  const [withZ, setWithZ] = useState(true);

  useEffect(() => {
    refresh();
  }, [hostIP, hostPort, refresh]);

  const current =
    obj.currentObjective === 0 || obj.currentObjective === 1
      ? obj.currentObjective
      : null;

  const details = [
    obj.objectivName,
    obj.magnification ? `${fmt(obj.magnification, 0)}×` : null,
    obj.NA ? `NA ${fmt(obj.NA, 2)}` : null,
    obj.pixelsize ? `${fmt(obj.pixelsize, 3)} µm/px` : null,
  ].filter(Boolean);

  // Keep focus moves Z by the difference of the two stored foci, so both have
  // to be taken on the same spot of the same slide: focus, store, switch,
  // refocus, store. A difference from another slide or place misses the focus.
  const slots = getSlots(obj);
  const focusDiff = slots[1].focusPosition - slots[0].focusPosition;
  const storeFocus = async () => {
    if (current === null) return;
    try {
      const { z } = await readCurrentAZ();
      await storePosition(current === 0 ? "z0" : "z1", z);
    } catch (e) {
      notify(t("Could not read Z: {message}", { message: e?.message || e }), "error");
    }
  };

  return (
    <Paper variant="outlined" sx={{ p: 1.5 }}>
      <Box sx={{ display: "flex", alignItems: "baseline", gap: 1, mb: 1, flexWrap: "wrap" }}>
        <Typography variant="body2" sx={{ color: "text.secondary" }}>
          {t("In beam:")}
        </Typography>
        <Typography variant="body2" sx={{ fontWeight: 600 }}>
          {pendingSlot !== null
            ? t("switching…")
            : details.length > 0
              ? details.join(" · ")
              : t("unknown")}
        </Typography>
      </Box>
      <ObjectiveSlotButtons
        compact
        slots={slots}
        currentSlot={current}
        pendingSlot={pendingSlot}
        onSelect={(slot) => switchTo(slot, { withZ })}
        withZ={withZ}
        onWithZChange={setWithZ}
      />
      <Box sx={{ display: "flex", alignItems: "center", gap: 1, mt: 0.5, flexWrap: "wrap" }}>
        <Tooltip title={t("Store the current Z as the focus of the objective in the beam. Do it for both objectives on the same spot of one slide.")}>
          <span>
            <Button size="small" variant="outlined" onClick={storeFocus}
              disabled={current === null || pendingSlot !== null}>
              {t("Store focus")}
            </Button>
          </span>
        </Tooltip>
        <Typography variant="caption" sx={{ color: "text.secondary" }}>
          {Number.isFinite(focusDiff)
            ? t("Stored foci {focusPosition} / {focusPositionB} µm (difference {focusDiff} µm)", { focusPosition: fmt(slots[0].focusPosition, 0), focusPositionB: fmt(slots[1].focusPosition, 0), focusDiff: fmt(focusDiff, 0) })
            : t("No focus stored for one of the objectives")}
        </Typography>
      </Box>
    </Paper>
  );
}

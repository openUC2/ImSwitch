import React, { useEffect, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import { Alert, Box, Button, Typography } from "@mui/material";
import ObjectiveSwitcher from "../../components/ObjectiveSwitcher";
import * as experimentSlice from "../../state/slices/ExperimentSlice";
import * as objectiveSlice from "../../state/slices/ObjectiveSlice";
import apiObjectiveControllerGetStatus from "../../backendapi/apiObjectiveControllerGetStatus";
import { useT } from "../../i18n";

/** Exposures (ms) the lit channels keep for themselves; [] when they follow the camera. */
export const ownExposures = (parameterValue) => {
  const lit = parameterValue?.illuIntensities || [];
  const exposures = parameterValue?.exposureTimes || [];
  return exposures.filter((e, i) => e != null && (lit[i] ?? 0) > 0);
};

/**
 * ObjectiveDimension – renders the ObjectiveSwitcher inside the experiment
 * designer's dimension panel so the user can switch objectives without
 * leaving the designer. A channel with an exposure of its own keeps it when
 * the objective changes, and a 20x needs about 25 times a 4x's: the panel says
 * so and lets the channels follow each objective's stored exposure instead.
 */
const ObjectiveDimension = () => {
  const t = useT();
  const dispatch = useDispatch();
  const { parameterValue } = useSelector(experimentSlice.getExperimentState);
  const { currentObjective } = useSelector(objectiveSlice.getObjectiveState);
  const [stored, setStored] = useState(null);

  useEffect(() => {
    apiObjectiveControllerGetStatus()
      .then((s) => setStored(s))
      .catch(() => setStored(null));
  }, [currentObjective]);

  const own = ownExposures(parameterValue);
  const names = stored?.availableObjectivesNames || [];
  const exposures = stored?.availableObjectiveExposures || [];
  const perObjective = names
    .map((name, i) => (exposures[i] != null ? `${name || t("slot {n}", { n: i + 1 })} ${exposures[i]} ms` : null))
    .filter(Boolean)
    .join(", ");

  return (
    <Box>
      <Typography variant="subtitle2" sx={{ mb: 1 }}>
        {t("Objective Lens")}
      </Typography>
      <ObjectiveSwitcher />
      {own.length > 0 && (
        <Alert severity="warning" sx={{ mt: 2 }}>
          {t("The channels keep their own exposure ({exposures} ms) when the objective changes, and a 20x needs about 25 times the exposure of a 4x.", {
            exposures: [...new Set(own)].join(", "),
          })}
          {perObjective ? ` ${t("Each objective was last used at: {list}.", { list: perObjective })}` : ""}
          <Box sx={{ mt: 1 }}>
            <Button
              size="small"
              variant="outlined"
              onClick={() => {
                dispatch(experimentSlice.setExposureTimes([]));
                dispatch(experimentSlice.setGains([]));
              }}
            >
              {t("Follow the objective")}
            </Button>
          </Box>
        </Alert>
      )}
      {own.length === 0 && (
        <Typography variant="caption" color="text.secondary" component="div" sx={{ mt: 1 }}>
          {t("The channels follow the objective: each one is imaged with the exposure and gain it was last used with")}
          {perObjective ? ` (${perObjective})` : ""}.
        </Typography>
      )}
    </Box>
  );
};

export default ObjectiveDimension;

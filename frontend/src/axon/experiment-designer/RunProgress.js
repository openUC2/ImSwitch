import React from "react";
import { useSelector } from "react-redux";
import { Box, LinearProgress, Typography } from "@mui/material";
import { useTheme, alpha } from "@mui/material/styles";
import { getExperimentState } from "../../state/slices/ExperimentStateSlice";
import { Status } from "../../state/slices/ExperimentStatusSlice";
import { useT } from "../../i18n";

/**
 * The step of the running experiment: name, count, bar.
 *
 * A component of its own because the step changes several times a second and the
 * panel around it is large. Hidden when nothing runs: the last run's step would
 * stay beside "idle".
 */
const RunProgress = ({ status }) => {
  const t = useT();
  const theme = useTheme();
  const { stepId, stepName, totalSteps } = useSelector(getExperimentState);
  if (!(totalSteps > 0) || status === Status.IDLE) return null;

  // step_id of a "completed" event is the 0-based index of the step just
  // done, so the last step reports total-1: count it as done (was stuck at 99%).
  const done = Math.min(totalSteps, (Number(stepId) || 0) + 1);
  const percent = Math.floor((done / totalSteps) * 100);
  return (
    // its own full-width row so the step name and bar are readable
    <Box
      sx={{
        px: 1.5,
        py: 1,
        borderBottom: `1px solid ${theme.palette.divider}`,
        backgroundColor: alpha(theme.palette.background.paper, 0.8),
      }}
    >
      <Box sx={{ display: "flex", alignItems: "baseline", gap: 1, mb: 0.5 }}>
        <Typography variant="body2" noWrap title={stepName} sx={{ flex: 1, minWidth: 0 }}>
          {stepName}
        </Typography>
        <Typography variant="body2" color="text.secondary" sx={{ whiteSpace: "nowrap" }}>
          {t("{done} / {totalSteps} steps", { done, totalSteps })}
        </Typography>
        <Typography variant="body2" sx={{ fontWeight: 600, minWidth: 40, textAlign: "right" }}>
          {percent}%
        </Typography>
      </Box>
      <LinearProgress
        variant="determinate"
        value={percent}
        color={status === Status.PAUSED ? "warning" : "primary"}
        sx={{ height: 8, borderRadius: 4 }}
      />
    </Box>
  );
};

export default RunProgress;
